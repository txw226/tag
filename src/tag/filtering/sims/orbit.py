"""A satellite on a two-body orbit, tracked by 3D position fixes.

State: [x, y, z, vx, vy, vz] in km and km/s (ECI), time in s, with
``mu`` in km^3/s^2 (default ``EARTH_MU``).

The truth follows two-body motion plus a random acceleration held constant
over each timestep (unmodelled forces). Each step is the exact two-body
propagation of the previous state (:func:`~tag.propagation.propagate_burn_step`)
plus that acceleration's kick ``Gamma @ a``, with the same ``Gamma`` as the
projectile sims. This ignores gravity changing during the step, a relative
error of about (n dt)^2 in the kick (1e-4 for LEO at 10 s), so the filter's
``Q = sigma^2 Gamma Gamma^T`` matches the truth's noise.

The filter model (:class:`~tag.filtering.models.OrbitModel`, its elliptic-posterior check and
the filter factory) lives in :mod:`tag.filtering.models`; :func:`make_filter` starts it from
the run's first fix.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from tag.filtering.kalman import ExtendedKalmanFilter
from tag.filtering.models import OrbitModel, is_elliptic, make_orbit_filter, make_orbit_model
from tag.propagation import EARTH_MU, propagate_burn_step

__all__ = [
    "EARTH_MU",
    "OrbitModel",
    "OrbitRun",
    "is_elliptic",
    "make_filter",
    "make_model",
    "simulate",
]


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
    """The orbit filter model the sim's truth matches: :func:`~tag.filtering.models.make_orbit_model`."""
    return make_orbit_model(dt, accel_noise_std, position_noise_std, mu, gnss_every)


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
        x = propagate_burn_step(x, dt, mu=mu) + m.Gamma @ gust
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
    ``accept_posterior`` is :meth:`~tag.filtering.models.OrbitModel.accept_posterior`, so an update that
    would leave a hyperbolic (or otherwise unpropagatable) state is a rejected
    update. Feed it ``run.measurements[1:]`` afterwards.
    """
    return make_orbit_filter(run.model, run.measurements[0], velocity_guess, velocity_std, max_consecutive_unabsorbed)
