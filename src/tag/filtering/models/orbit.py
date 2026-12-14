"""Orbit filter model: two-body dynamics over any interval, with an optional known burn.

State: [x, y, z, vx, vy, vz] in km and km/s (ECI), time in s, with ``mu`` in km^3/s^2
(default ``EARTH_MU``).

The transition ``f(x, u, dt)`` is the exact two-body propagation over ``dt`` and ``F_jac``
its closed-form state transition matrix, both from
:func:`~tag.propagation.propagate_burn_step_with_stm`; ``dt = None`` means the model's own
``dt``. Both take an optional control ``u = [dv_x, dv_y, dv_z (ECI), tau]``, a known impulsive
manoeuvre ``tau`` in (0, dt] seconds into the interval; ``None`` or an all-NaN row is no burn.
The process noise ``process_noise(x, u, dt)`` is that of a white-noise acceleration of spectral
density ``accel_psd`` (:func:`~tag.propagation.white_noise_acceleration_covariance`, the formula
the truth's kicks come from), over intervals up to ``max_substep`` (default 10 s). That free-particle
formula ignores gravity's coupling, a relative error growing as (n dt)^2 (about 0.1 after 300 s in
LEO), so a longer interval is split into equal sub-steps along the trajectory from ``x`` (through
the burn in ``u``, if any): each sub-step's noise is added at its end and carried to the interval's
end through the state transition matrices. With an ``execution_error`` model (:class:`~tag.propagation
.ExecutionErrorModel`), a known burn is taken as commanded and its execution scatter is added to the process noise
at the burn. The mean and ``F_jac`` stay one exact step. The measurement is a 3D
:class:`~tag.filtering.sensors.GnssPosition` fix. An EKF update can produce a posterior that
is not an elliptic orbit (e >= 1, e.g. from a wild measurement), which ``TwoBodyOrbit`` cannot
propagate; :func:`make_orbit_filter` therefore rejects such posteriors with
``accept_posterior`` (a rejected update keeps the prior) instead of failing at the next predict.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray

from tag.filtering.kalman import ExtendedKalmanFilter
from tag.filtering.sensors import GnssPosition
from tag.propagation import (
    EARTH_MU,
    ExecutionErrorModel,
    TwoBodyOrbit,
    propagate_burn_step_with_stm,
    white_noise_acceleration_covariance,
)

__all__ = [
    "OrbitModel",
    "is_elliptic",
    "make_joint_orbit_filter_from",
    "make_orbit_filter",
    "make_orbit_filter_from",
    "make_orbit_model",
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
    dt: float  # the fixed interval used when a call passes no dt
    mu: float
    accel_psd: float  # km^2/s^3 per axis, spectral density of the white-noise acceleration
    gnss: GnssPosition
    max_substep: float = 10.0  # s, longest interval the process noise takes in one free-particle step
    # Assumed scatter of a known burn's execution: its covariance enters the process noise at the burn (None: none).
    execution_error: ExecutionErrorModel | None = None
    # One-entry cache, so the EKF's f and F_jac for the same x, u and dt share one
    # propagation. Keyed on dt and mu too, so another dt or a reassigned mu can't serve a stale result.
    _cache_key: tuple[bytes, float, float, bytes | None] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _cache: tuple[NDArray, NDArray] | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not (self.max_substep > 0):  # also rejects NaN; inf means never split
            raise ValueError(f"max_substep must be > 0, got {self.max_substep}")

    @property
    def Q(self) -> NDArray:
        """(6, 6) free-particle process noise over the model's ``dt`` (no sub-stepping, so state-free)."""
        return white_noise_acceleration_covariance(self.accel_psd, self.dt)

    def process_noise(self, x: ArrayLike, u: ArrayLike | None = None, dt: float | None = None) -> NDArray:
        """(6, 6) process noise over ``dt`` (default: the model's) from state ``x``, through the burn in ``u``.

        Up to ``max_substep`` it is :func:`~tag.propagation.white_noise_acceleration_covariance` ``(accel_psd,
        dt)`` (``x`` and ``u`` unused); a longer ``dt`` is split into ``ceil(dt / max_substep)`` equal sub-steps,
        ``P <- Phi P Phi^T + Q(h)`` along the trajectory from ``x``, starting from zero. With an
        ``execution_error`` model and a burn in ``u``, the burn's execution covariance
        (:meth:`~tag.propagation.ExecutionErrorModel.covariance` of the commanded Δv) is added to the velocity at
        the burn and carried to the interval's end through the state transition matrices (so ``x`` is used then
        even within one sub-step). Raises ``ValueError`` for a bad ``u`` (as :meth:`f`).
        """
        dt = self.dt if dt is None else float(dt)
        control = self._manoeuvre_control(u)
        if control is not None and not 0.0 < control[3] <= dt:
            raise ValueError(f"burn offset tau must be in (0, dt] = (0, {dt}], got {control[3]}")
        # A relative 1e-12 slack, so a dt that rounds a hair above a multiple of max_substep isn't split once more.
        steps = max(1, math.ceil(dt / self.max_substep * (1.0 - 1e-12)))
        burn_cov = None
        if control is not None and self.execution_error is not None:
            burn_cov = self.execution_error.covariance(control[:3])
        if steps == 1 and burn_cov is None:
            return white_noise_acceleration_covariance(self.accel_psd, dt)
        state = np.array(x, dtype=float).reshape(6)
        P = np.zeros((6, 6))
        start = 0.0
        for i in range(1, steps + 1):
            end = dt if i == steps else dt * i / steps
            h = end - start
            if control is not None and start < control[3] <= end:
                tau = min(control[3] - start, h)
                if burn_cov is None:
                    state, phi = propagate_burn_step_with_stm(state, h, control[:3], tau, mu=self.mu)
                else:
                    # The execution error enters the velocity at the burn and is carried to the sub-step's end.
                    state, phi = propagate_burn_step_with_stm(state, tau, control[:3], tau, mu=self.mu)
                    P = phi @ P @ phi.T
                    P[3:, 3:] += burn_cov
                    phi = np.eye(6)
                    if tau < h:
                        state, phi = propagate_burn_step_with_stm(state, h - tau, mu=self.mu)
            else:
                state, phi = propagate_burn_step_with_stm(state, h, mu=self.mu)
            P = phi @ P @ phi.T + white_noise_acceleration_covariance(self.accel_psd, h)
            start = end
        return P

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
    accel_psd: float,
    position_noise_std: float,
    mu: float = EARTH_MU,
    gnss_every: int = 1,
    max_substep: float = 10.0,
    execution_error: ExecutionErrorModel | None = None,
) -> OrbitModel:
    """Orbit filter model: two-body dynamics with fixed interval ``dt``, a white-noise acceleration of
    spectral density ``accel_psd`` (km^2/s^3, per axis; process noise sub-stepped past ``max_substep``
    seconds), and a 3D position fix with noise ``position_noise_std`` (km, per axis) every
    ``gnss_every`` steps; ``execution_error`` is the assumed scatter of known burns (process noise at the burn)."""
    return OrbitModel(
        dt=dt,
        mu=mu,
        accel_psd=accel_psd,
        gnss=GnssPosition(position_noise_std, every=gnss_every, dim=3),
        max_substep=max_substep,
        execution_error=execution_error,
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
    return make_orbit_filter_from(model, x0, P0, max_consecutive_unabsorbed)


def make_orbit_filter_from(
    model: OrbitModel, x0: ArrayLike, P0: ArrayLike, max_consecutive_unabsorbed: int | None = None
) -> ExtendedKalmanFilter:
    """EKF on ``model`` started at state ``x0`` (6,) with covariance ``P0`` (6, 6), e.g. an initial knowledge,
    rejecting non-elliptic posteriors; otherwise as :func:`make_orbit_filter`."""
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


class _JointOrbitModel:
    """``count`` independent orbits stacked in one state (6·count,): each block is ``model``'s dynamics and process
    noise (each on its own copy of the model, so their one-entry caches don't evict each other), with no coupling.
    A control is (4·count,): one orbit-model control row per block, an all-NaN row for a block without a burn."""

    def __init__(self, model: OrbitModel, count: int) -> None:
        self.models = [replace(model) for _ in range(count)]
        self.count = count

    def _controls(self, u: ArrayLike | None) -> list[NDArray | None]:
        if u is None:
            return [None] * self.count
        u = np.asarray(u, dtype=float)
        if u.shape != (4 * self.count,):
            raise ValueError(f"control u must have shape ({4 * self.count},), one (4,) row per orbit, got {u.shape}")
        return list(u.reshape(self.count, 4))

    def f(self, x: NDArray, u: ArrayLike | None = None, dt: float | None = None) -> NDArray:
        rows = self._controls(u)
        return np.concatenate([m.f(x[orbit_block(i)], rows[i], dt) for i, m in enumerate(self.models)])

    def F_jac(self, x: NDArray, u: ArrayLike | None = None, dt: float | None = None) -> NDArray:
        rows = self._controls(u)
        return block_diag(*(m.F_jac(x[orbit_block(i)], rows[i], dt) for i, m in enumerate(self.models)))

    def process_noise(self, x: ArrayLike, u: ArrayLike | None = None, dt: float | None = None) -> NDArray:
        x = np.asarray(x, dtype=float)
        rows = self._controls(u)
        return block_diag(*(m.process_noise(x[orbit_block(i)], rows[i], dt) for i, m in enumerate(self.models)))

    def accept_posterior(self, x: NDArray, P: NDArray) -> bool:
        return all(
            m.accept_posterior(x[orbit_block(i)], P[orbit_block(i), orbit_block(i)]) for i, m in enumerate(self.models)
        )


def orbit_block(i: int) -> slice:
    """The slice of orbit ``i``'s state (6,) in a joint state of stacked orbits; ``P[b, b]`` is its covariance."""
    return slice(6 * i, 6 * i + 6)


def block_diag(*blocks: NDArray) -> NDArray:
    """The block-diagonal matrix of square ``blocks``."""
    n = sum(b.shape[0] for b in blocks)
    out = np.zeros((n, n))
    i = 0
    for b in blocks:
        j = i + b.shape[0]
        out[i:j, i:j] = b
        i = j
    return out


def make_joint_orbit_filter_from(
    model: OrbitModel, x0: ArrayLike, P0: ArrayLike, max_consecutive_unabsorbed: int | None = None
) -> ExtendedKalmanFilter:
    """EKF on several orbits at once, e.g. a deputy and the chief it measures: state ``x0`` (6·S,), the S orbits'
    states stacked, with covariance ``P0`` (6·S, 6·S). Each orbit follows ``model``'s dynamics and process noise
    independently (block-diagonal transition and process noise); only measurements of several of them (relative
    sensors) correlate them. A control is (4·S,), one orbit-model control row per orbit (all NaN: no burn). It has
    no default measurement: every update needs a sensor acting on the stacked state. A posterior is rejected unless
    every orbit is elliptic. Raises ``ValueError`` unless ``x0`` is a whole number of orbits."""
    x0 = np.asarray(x0, dtype=float).reshape(-1)
    if x0.size == 0 or x0.size % 6:
        raise ValueError(f"x0 must stack whole orbit states (6·S,), got {x0.size} elements")
    joint = _JointOrbitModel(model, x0.size // 6)
    return ExtendedKalmanFilter(
        f=joint.f,
        h=None,
        Q=joint.process_noise,
        R=None,
        x0=x0,
        P0=P0,
        F_jac=joint.F_jac,
        accept_posterior=joint.accept_posterior,
        max_consecutive_unabsorbed=max_consecutive_unabsorbed,
        dt=model.dt,
    )
