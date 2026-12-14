"""Orbit filter model: two-body dynamics over any interval, with an optional known burn.

State: [x, y, z, vx, vy, vz] in km and km/s (ECI), time in s, with ``mu`` in km^3/s^2
(default ``EARTH_MU``).

The transition ``f(x, u, dt)`` is the exact two-body propagation over ``dt`` and ``F_jac``
its closed-form state transition matrix, both from
:func:`~tag.propagation.propagate_burn_step_with_stm`; ``dt = None`` means the model's own
``dt``. Both take an optional control ``u = [dv_x, dv_y, dv_z (ECI), tau]``, a known impulsive
manoeuvre ``tau`` in (0, dt] seconds into the interval; ``None`` or an all-NaN row is no burn.
The process noise ``process_noise(dt) = sigma^2 Gamma Gamma^T`` is that of a random
acceleration held constant over the interval. The measurement is a 3D
:class:`~tag.filtering.sensors.GnssPosition` fix. An EKF update can produce a posterior that
is not an elliptic orbit (e >= 1, e.g. from a wild measurement), which ``TwoBodyOrbit`` cannot
propagate; :func:`make_orbit_filter` therefore rejects such posteriors with
``accept_posterior`` (a rejected update keeps the prior) instead of failing at the next predict.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from tag.filtering.kalman import ExtendedKalmanFilter
from tag.filtering.sensors import GnssPosition
from tag.propagation import EARTH_MU, TwoBodyOrbit, propagate_burn_step_with_stm

__all__ = ["OrbitModel", "is_elliptic", "make_orbit_filter", "make_orbit_model"]


def is_elliptic(x: ArrayLike, mu: float = EARTH_MU) -> bool:
    """Whether state ``x`` is an orbit ``TwoBodyOrbit`` can propagate (finite, r > 0, e < 1)."""
    try:
        TwoBodyOrbit(np.asarray(x, dtype=float)[:6], mu)
    except ValueError:  # includes HyperbolicOrbitError
        return False
    return True


def _noise_gain(dt: float) -> NDArray:
    """(6, 3) map from an acceleration held over ``dt`` into the state change."""
    h = 0.5 * dt**2
    return np.vstack([h * np.eye(3), dt * np.eye(3)])


@dataclass
class OrbitModel:
    dt: float  # the fixed interval used when a call passes no dt
    mu: float
    accel_noise_std: float  # km/s^2 per axis, held over each interval
    gnss: GnssPosition
    # One-entry cache, so the EKF's f and F_jac for the same x, u and dt share one
    # propagation. Keyed on dt and mu too, so another dt or a reassigned mu can't serve a stale result.
    _cache_key: tuple[bytes, float, float, bytes | None] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _cache: tuple[NDArray, NDArray] | None = field(default=None, init=False, repr=False, compare=False)

    @property
    def Gamma(self) -> NDArray:
        """(6, 3) noise gain over the model's ``dt``."""
        return _noise_gain(self.dt)

    @property
    def Q(self) -> NDArray:
        """(6, 6) process noise over the model's ``dt``."""
        return self.process_noise()

    def process_noise(self, dt: float | None = None) -> NDArray:
        """(6, 6) process noise ``sigma^2 Gamma Gamma^T`` over ``dt`` (default: the model's)."""
        Gamma = _noise_gain(self.dt if dt is None else dt)
        return self.accel_noise_std**2 * Gamma @ Gamma.T

    def _manoeuvre_control(self, u: ArrayLike | None) -> NDArray | None:
        """Control ``[dv_x, dv_y, dv_z, tau]`` of shape (4,), all finite, or None for no burn (``None`` or all
        NaN); ``propagate_burn_step`` checks the burn itself."""
        if u is None:
            return None
        u = np.asarray(u, dtype=float)
        if u.shape != (4,):
            raise ValueError(f"control u must have shape (4,) [dv_x, dv_y, dv_z, tau], got {u.shape}")
        if np.isnan(u).all():
            return None
        if not np.isfinite(u).all():
            raise ValueError(f"control u must be all finite or all NaN (no burn), got {u}")
        return u

    def _propagate_with_stm(self, x: NDArray, u: ArrayLike | None, dt: float | None) -> tuple[NDArray, NDArray]:
        x = np.ascontiguousarray(x, dtype=float)
        dt = self.dt if dt is None else float(dt)
        control = self._manoeuvre_control(u)
        key = (x.tobytes(), dt, self.mu, None if control is None else control.tobytes())
        if self._cache is None or key != self._cache_key:
            if control is None:
                self._cache = propagate_burn_step_with_stm(x, dt, mu=self.mu)
            else:
                self._cache = propagate_burn_step_with_stm(x, dt, control[:3], float(control[3]), mu=self.mu)
            self._cache_key = key
        return self._cache

    def f(self, x: NDArray, u: ArrayLike | None = None, dt: float | None = None) -> NDArray:
        """Filter transition: two-body propagation over ``dt`` (default: the model's), through a
        known burn if any.

        ``u = [dv_x, dv_y, dv_z, tau]`` is an impulsive manoeuvre: ``dv`` (km/s, ECI) added
        ``tau`` in (0, dt] seconds into the interval (``tau = dt``: at its end). ``None`` or an
        all-NaN ``u`` is no burn. Raises ``ValueError`` for a wrong shape, a partly
        non-finite ``u`` or ``tau`` outside (0, dt], and ``HyperbolicOrbitError`` if ``x``
        (or the post-burn state) is not an elliptic orbit.
        """
        return self._propagate_with_stm(x, u, dt)[0].copy()

    def F_jac(self, x: NDArray, u: ArrayLike | None = None, dt: float | None = None) -> NDArray:
        """Exact Jacobian of :meth:`f`: the two-body state transition matrix over ``dt``,
        chained through the burn (``Phi2 @ Phi1``) when ``u`` has one."""
        return self._propagate_with_stm(x, u, dt)[1].copy()

    def accept_posterior(self, x: NDArray, P: NDArray) -> bool:
        """``accept_posterior`` hook for the EKF: reject posteriors that aren't elliptic orbits."""
        return is_elliptic(x, self.mu)


def make_orbit_model(
    dt: float,
    accel_noise_std: float,
    position_noise_std: float,
    mu: float = EARTH_MU,
    gnss_every: int = 1,
) -> OrbitModel:
    """Orbit filter model: two-body dynamics with fixed interval ``dt``, white acceleration noise
    ``accel_noise_std`` (km/s^2, per axis, constant over each interval), and a 3D position fix
    with noise ``position_noise_std`` (km, per axis) every ``gnss_every`` steps."""
    return OrbitModel(
        dt=dt,
        mu=mu,
        accel_noise_std=accel_noise_std,
        gnss=GnssPosition(position_noise_std, every=gnss_every, dim=3),
    )


def make_orbit_filter(
    model: OrbitModel,
    z0: ArrayLike,
    velocity_guess: ArrayLike,
    velocity_std: float,
    max_consecutive_unabsorbed: int | None = None,
) -> ExtendedKalmanFilter:
    """EKF on ``model`` started at the position fix ``z0`` (covariance R) and ``velocity_guess``
    (km/s, ``velocity_std`` per axis), rejecting non-elliptic posteriors.

    Its fixed ``dt`` is the model's and its process noise is :meth:`OrbitModel.process_noise`,
    so ``predict(dt=...)`` works over any interval. ``z0`` must not be missing (NaN).
    """
    z0 = np.asarray(z0, dtype=float).reshape(3)
    if np.isnan(z0).any():
        raise ValueError("the first measurement is missing; the orbit filter initializes from it")
    x0 = np.concatenate([z0, np.asarray(velocity_guess, dtype=float).reshape(3)])
    P0 = np.zeros((6, 6))
    P0[:3, :3] = model.gnss.R
    P0[3:, 3:] = velocity_std**2 * np.eye(3)
    return ExtendedKalmanFilter(
        f=model.f,
        h=model.gnss.h,
        Q=model.process_noise,
        R=model.gnss.R,
        x0=x0,
        P0=P0,
        F_jac=model.F_jac,
        H_jac=model.gnss.H_jac,
        accept_posterior=model.accept_posterior,
        max_consecutive_unabsorbed=max_consecutive_unabsorbed,
        dt=model.dt,
    )
