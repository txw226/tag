"""A satellite on a two-body orbit, tracked by 3D position fixes.

State: [x, y, z, vx, vy, vz] in km and km/s (ECI), time in s, with
``mu`` in km^3/s^2 (default ``EARTH_MU``).

The truth follows two-body motion plus a random acceleration held constant
over each timestep (unmodelled forces). Each step is the exact two-body
propagation of the previous state (:class:`~tag.propagation.TwoBodyOrbit`)
plus that acceleration's kick ``Gamma @ a``, with the same ``Gamma`` as the
projectile sims. This ignores gravity changing during the step, a relative
error of about (n dt)^2 in the kick (1e-4 for LEO at 10 s), so the filter's
``Q = sigma^2 Gamma Gamma^T`` matches the truth's noise.

The filter model's ``f`` is the same two-body propagation and ``F_jac`` its
closed-form state transition matrix. Both take an optional control
``u = [dv_x, dv_y, dv_z (ECI), tau]``, a known impulsive manoeuvre ``tau`` in
(0, dt] seconds into the step; ``None`` or an all-NaN row is no burn. The measurement is a 3D
:class:`~tag.filtering.sensors.GnssPosition` fix. An EKF update can produce
a posterior that is not an elliptic orbit (e >= 1, e.g. from a wild
measurement), which ``TwoBodyOrbit`` cannot propagate; :func:`make_filter`
therefore rejects such posteriors with ``accept_posterior`` (a rejected
update keeps the prior) instead of failing at the next predict.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from tag.filtering.kalman import ExtendedKalmanFilter
from tag.filtering.sensors import GnssPosition
from tag.propagation import EARTH_MU, TwoBodyOrbit

__all__ = [
    "EARTH_MU",
    "OrbitModel",
    "OrbitRun",
    "is_elliptic",
    "make_filter",
    "make_model",
    "simulate",
]


def is_elliptic(x: ArrayLike, mu: float = EARTH_MU) -> bool:
    """Whether state ``x`` is an orbit ``TwoBodyOrbit`` can propagate (finite, r > 0, e < 1)."""
    try:
        TwoBodyOrbit(np.asarray(x, dtype=float)[:6], mu)
    except ValueError:  # includes HyperbolicOrbitError
        return False
    return True


@dataclass
class OrbitModel:
    dt: float
    mu: float
    Q: NDArray  # (6, 6)
    Gamma: NDArray  # (6, 3) maps acceleration noise into the state
    gnss: GnssPosition
    # One-entry cache, so the EKF's f(x, u) and F_jac(x, u) for the same x and u share one
    # propagation. Keyed on dt and mu too, so reassigning either can't serve a stale result.
    _cache_key: tuple[bytes, float, float, bytes | None] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _cache: tuple[NDArray, NDArray] | None = field(default=None, init=False, repr=False, compare=False)

    def _manoeuvre_control(self, u: ArrayLike | None) -> NDArray | None:
        """Validated control ``[dv_x, dv_y, dv_z, tau]``, or None for no burn (``None`` or all NaN)."""
        if u is None:
            return None
        u = np.asarray(u, dtype=float)
        if u.shape != (4,):
            raise ValueError(f"control u must have shape (4,) [dv_x, dv_y, dv_z, tau], got {u.shape}")
        if np.isnan(u).all():
            return None
        if not np.isfinite(u).all():
            raise ValueError(f"control u must be all finite or all NaN (no burn), got {u}")
        if not 0.0 < u[3] <= self.dt:
            raise ValueError(f"burn offset tau must be in (0, dt = {self.dt}], got {u[3]}")
        return u

    def _propagate_with_stm(self, x: NDArray, u: ArrayLike | None) -> tuple[NDArray, NDArray]:
        x = np.ascontiguousarray(x, dtype=float)
        control = self._manoeuvre_control(u)
        key = (x.tobytes(), self.dt, self.mu, None if control is None else control.tobytes())
        if self._cache is None or key != self._cache_key:
            if control is None:
                self._cache = TwoBodyOrbit(x, self.mu).propagate_with_stm(self.dt)
            else:
                # Propagate to the burn, add dv, propagate the rest; dv is constant, so the
                # Jacobian is the chained state transition matrix.
                tau = float(control[3])
                x1, stm = TwoBodyOrbit(x, self.mu).propagate_with_stm(tau)
                x1 = x1.copy()
                x1[3:] += control[:3]
                if tau < self.dt:
                    x1, stm2 = TwoBodyOrbit(x1, self.mu).propagate_with_stm(self.dt - tau)
                    stm = stm2 @ stm
                self._cache = (x1, stm)
            self._cache_key = key
        return self._cache

    def f(self, x: NDArray, u: ArrayLike | None = None) -> NDArray:
        """Filter transition: two-body propagation over ``dt``, through a known burn if any.

        ``u = [dv_x, dv_y, dv_z, tau]`` is an impulsive manoeuvre: ``dv`` (km/s, ECI) added
        ``tau`` in (0, dt] seconds into the step (``tau = dt``: at its end). ``None`` or an
        all-NaN ``u`` is no burn. Raises ``ValueError`` for a wrong shape, a partly
        non-finite ``u`` or ``tau`` outside (0, dt], and ``HyperbolicOrbitError`` if ``x``
        (or the post-burn state) is not an elliptic orbit.
        """
        return self._propagate_with_stm(x, u)[0].copy()

    def F_jac(self, x: NDArray, u: ArrayLike | None = None) -> NDArray:
        """Exact Jacobian of :meth:`f`: the two-body state transition matrix over ``dt``,
        chained through the burn (``Phi2 @ Phi1``) when ``u`` has one."""
        return self._propagate_with_stm(x, u)[1].copy()

    def accept_posterior(self, x: NDArray, P: NDArray) -> bool:
        """``accept_posterior`` hook for the EKF: reject posteriors that aren't elliptic orbits."""
        return is_elliptic(x, self.mu)


@dataclass
class OrbitRun:
    t: NDArray  # (N,)
    truth: NDArray  # (N, 6)
    measurements: NDArray  # (N, 3) noisy positions; NaN rows off-rate
    model: OrbitModel


def make_model(
    dt: float,
    accel_noise_std: float,
    position_noise_std: float,
    mu: float = EARTH_MU,
    gnss_every: int = 1,
) -> OrbitModel:
    """Filter model: two-body dynamics, white acceleration noise ``accel_noise_std``
    (km/s^2, per axis, constant over each step), and a 3D position fix with noise
    ``position_noise_std`` (km, per axis) every ``gnss_every`` steps."""
    h = 0.5 * dt**2
    Gamma = np.vstack([h * np.eye(3), dt * np.eye(3)])
    return OrbitModel(
        dt=dt,
        mu=mu,
        Q=accel_noise_std**2 * Gamma @ Gamma.T,
        Gamma=Gamma,
        gnss=GnssPosition(position_noise_std, every=gnss_every, dim=3),
    )


def simulate(
    x0: ArrayLike,
    dt: float,
    accel_noise_std: float,
    position_noise_std: float,
    rng: np.random.Generator,
    t_max: float,
    mu: float = EARTH_MU,
    gnss_every: int = 1,
) -> OrbitRun:
    """Simulate from ``x0`` at t = 0 to ``t_max``: the true states and noisy 3D
    position fixes (``run.model.gnss``) at every step.

    Raises ``HyperbolicOrbitError`` if ``x0`` (or, improbably, a noisy truth
    state) is not an elliptic orbit.
    """
    m = make_model(dt, accel_noise_std, position_noise_std, mu, gnss_every)
    x = np.array(x0, dtype=float).reshape(6)
    n_steps = round(t_max / dt) + 1
    truth = np.empty((n_steps, 6))
    truth[0] = x
    for k in range(1, n_steps):
        gust = rng.normal(0.0, accel_noise_std, size=3)
        x = TwoBodyOrbit(x, mu).propagate(dt) + m.Gamma @ gust
        truth[k] = x
    return OrbitRun(
        t=dt * np.arange(n_steps),
        truth=truth,
        measurements=m.gnss.measure_series(truth, rng),
        model=m,
    )


def make_filter(
    run: OrbitRun,
    velocity_guess: ArrayLike,
    velocity_std: float,
    max_consecutive_unabsorbed: int | None = None,
) -> ExtendedKalmanFilter:
    """EKF initialized from the run's first measurement, rejecting non-elliptic posteriors.

    Position starts at the first fix with covariance R; velocity starts at
    ``velocity_guess`` (km/s) with standard deviation ``velocity_std`` per axis.
    ``accept_posterior`` is :meth:`OrbitModel.accept_posterior`, so an update that
    would leave a hyperbolic (or otherwise unpropagatable) state is a rejected
    update. Feed it ``run.measurements[1:]`` afterwards.
    """
    return _make_orbit_filter(run.model, run.measurements[0], velocity_guess, velocity_std, max_consecutive_unabsorbed)


def _make_orbit_filter(
    model: OrbitModel,
    z0: ArrayLike,
    velocity_guess: ArrayLike,
    velocity_std: float,
    max_consecutive_unabsorbed: int | None = None,
) -> ExtendedKalmanFilter:
    """Shared body of the orbit sims' ``make_filter``: an EKF on ``model`` started at the
    position fix ``z0`` (covariance R) and ``velocity_guess`` (``velocity_std`` per axis),
    rejecting non-elliptic posteriors. ``z0`` must not be missing (NaN)."""
    z0 = np.asarray(z0, dtype=float).reshape(3)
    if np.isnan(z0).any():
        raise ValueError("the first measurement is missing; make_filter initializes from it")
    x0 = np.concatenate([z0, np.asarray(velocity_guess, dtype=float).reshape(3)])
    P0 = np.zeros((6, 6))
    P0[:3, :3] = model.gnss.R
    P0[3:, 3:] = velocity_std**2 * np.eye(3)
    return ExtendedKalmanFilter(
        f=model.f,
        h=model.gnss.h,
        Q=model.Q,
        R=model.gnss.R,
        x0=x0,
        P0=P0,
        F_jac=model.F_jac,
        H_jac=model.gnss.H_jac,
        accept_posterior=model.accept_posterior,
        max_consecutive_unabsorbed=max_consecutive_unabsorbed,
    )
