"""Several satellites flying together from one calendar epoch, with impulsive manoeuvres and 3D position fixes.

Each satellite follows the orbit sim (:mod:`tag.filtering.sims.orbit`): state ``[x, y, z, vx, vy, vz]`` in km and km/s
(ECI), two-body motion plus a random acceleration held over each step, and a 3D
:class:`~tag.filtering.sensors.GnssPosition` fix. All satellites share one time grid, the acceleration noise and the
fix settings, and one :class:`~tag.filtering.sims.orbit.OrbitModel`.

A satellite's truth steps with the orbit model's control transition (``model.f(x, u)``): through any manoeuvre in
the step (a RIC Δv rotated to ECI with the true pre-burn state), then the step's noise kick ``Gamma @ a`` at the end,
so the truth and a filter told about the manoeuvre model a burn step identically. A manoeuvre on a grid time is in the
step ending there (``tau = dt``), so that row is post-burn; one at time zero is applied to row 0. Each satellite draws
its noise from its own child of ``rng.spawn``, so adding a satellite doesn't change another's truth or fixes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from numpy.typing import ArrayLike, NDArray

from tag.filtering.sims.orbit import OrbitModel, make_model
from tag.propagation import EARTH_MU, Ephemeris, Manoeuvre, Satellite, TwoBodyOrbit, vector_from_ric
from tag.propagation.epoch import calendar_epoch_utc

__all__ = ["FormationRun", "simulate"]


@dataclass
class FormationRun:
    epoch: datetime  # calendar epoch of t = 0
    t: NDArray  # (N,) s from the epoch
    satellites: tuple[Satellite, ...]  # in the order given
    initial_states: dict[Satellite, NDArray]  # (6,) ECI states at t = 0, as given (before any burn at t = 0)
    truth: dict[Satellite, Ephemeris]
    measurements: dict[Satellite, NDArray]  # (N, 3) noisy positions; NaN rows off-rate
    manoeuvres: dict[Satellite, tuple[Manoeuvre, ...]]  # in time order
    model: OrbitModel

    def virtual_chief(self, satellite: Satellite) -> Ephemeris:
        """The two-body Ephemeris of ``satellite``'s given initial state on the run's grid: no manoeuvres (not even
        one at time zero) and no noise."""
        orbit = TwoBodyOrbit(self.initial_states[satellite], self.model.mu)
        return Ephemeris.from_two_body_orbit(orbit, self.epoch, self.t)


def simulate(
    epoch: datetime,
    initial_states: Mapping[Satellite, ArrayLike],
    dt: float,
    t_max: float,
    accel_noise_std: float,
    position_noise_std: float,
    rng: np.random.Generator,
    manoeuvres: Mapping[Satellite, Sequence[Manoeuvre]] = {},
    mu: float = EARTH_MU,
    gnss_every: int = 1,
) -> FormationRun:
    """Simulate every satellite from its ECI state at ``epoch`` (t = 0) to ``t_max`` on a grid of step ``dt``.

    ``manoeuvres`` maps a satellite to its manoeuvres (times in s from ``epoch``, strictly increasing). Noise settings
    (km/s^2 and km, per axis) and the fix rate are shared, as in :func:`tag.filtering.sims.orbit.simulate`.

    Raises ``ValueError`` for a manoeuvre outside [0, t_max] or off the grid's end, manoeuvre times not strictly
    increasing, or a manoeuvre for a satellite not in ``initial_states``; ``HyperbolicOrbitError`` if an initial state
    (or, improbably, a noisy or post-burn truth state) is not an elliptic orbit.
    """
    model = make_model(dt, accel_noise_std, position_noise_std, mu, gnss_every)
    n_steps = round(t_max / dt) + 1
    t = dt * np.arange(n_steps)
    satellites = tuple(initial_states)
    schedule = _schedule(satellites, manoeuvres, t, t_max)
    starts = {sat: np.array(initial_states[sat], dtype=float).reshape(6) for sat in satellites}
    truth, measurements = {}, {}
    for sat, child in zip(satellites, rng.spawn(len(satellites)), strict=True):
        states = _true_states(model, t, starts[sat], schedule[sat], accel_noise_std, child)
        truth[sat] = Ephemeris(epoch, t, states)
        measurements[sat] = model.gnss.measure_series(states, child)
    return FormationRun(
        epoch=calendar_epoch_utc(epoch),
        t=t,
        satellites=satellites,
        initial_states=starts,
        truth=truth,
        measurements=measurements,
        manoeuvres=schedule,
        model=model,
    )


def _schedule(
    satellites: tuple[Satellite, ...],
    manoeuvres: Mapping[Satellite, Sequence[Manoeuvre]],
    t: NDArray,
    t_max: float,
) -> dict[Satellite, tuple[Manoeuvre, ...]]:
    """Each satellite's manoeuvres as a tuple, validated."""
    for sat in manoeuvres:
        if sat not in satellites:
            raise ValueError(f"manoeuvres given for {sat!r}, which is not in initial_states")
    schedule = {}
    for sat in satellites:
        burns = tuple(manoeuvres.get(sat, ()))
        for index, burn in enumerate(burns):
            if not 0.0 <= burn.t <= min(t_max, t[-1]):
                raise ValueError(
                    f"manoeuvre {index} of {sat!r} at t = {burn.t} is outside the simulated span "
                    f"[0, {min(t_max, t[-1])}] (t_max = {t_max})"
                )
            if index and burn.t <= burns[index - 1].t:
                raise ValueError(f"manoeuvre times of {sat!r} must be strictly increasing, fails at index {index}")
        schedule[sat] = burns
    return schedule


def _true_states(
    model: OrbitModel,
    t: NDArray,
    x0: NDArray,
    burns: tuple[Manoeuvre, ...],
    accel_noise_std: float,
    rng: np.random.Generator,
) -> NDArray:
    """One satellite's truth on grid ``t``: the control transition through each step's burns, plus a noise kick."""
    # Step k ends at grid time k; a burn at t_k belongs to step k (tau = dt), one at time zero to row 0.
    steps = np.searchsorted(t, [burn.t for burn in burns], side="left")
    states = np.empty((t.size, 6))
    x = x0.copy()
    for burn in (b for b, k in zip(burns, steps, strict=True) if k == 0):
        x[3:] += _dv_eci(burn, x)
    states[0] = x
    for k in range(1, t.size):
        gust = rng.normal(0.0, accel_noise_std, size=3)
        in_step = [burn for burn, step in zip(burns, steps, strict=True) if step == k]
        x = _noise_free_step(model, x, t[k - 1], in_step) + model.Gamma @ gust
        states[k] = x
    return states


def _dv_eci(burn: Manoeuvre, pre_burn: NDArray) -> NDArray:
    """The burn's Δv in ECI: rotated from RIC through the pre-burn state if it's given in RIC."""
    return vector_from_ric(pre_burn, burn.dv) if burn.frame == "ric" else np.asarray(burn.dv)


def _control_row(model: OrbitModel, x: NDArray, t_start: float, burn: Manoeuvre) -> NDArray:
    """The orbit model's control ``[dv_x, dv_y, dv_z (ECI), tau]`` for ``burn`` in the step from state ``x`` at
    ``t_start``: Δv rotated from RIC (if given so) through the true pre-burn state, ``tau = burn.t - t_start``."""
    tau = burn.t - t_start
    pre_burn = TwoBodyOrbit(x, model.mu).propagate(tau)
    return np.append(_dv_eci(burn, pre_burn), tau)


def _noise_free_step(model: OrbitModel, x: NDArray, t_start: float, burns: list[Manoeuvre]) -> NDArray:
    """``x`` at ``t_start`` stepped by ``model.dt`` through ``burns`` (in this step, in time order)."""
    if len(burns) <= 1:
        return model.f(x, _control_row(model, x, t_start, burns[0]) if burns else None)
    # Several burns in one step: split it at each (the filter's control model takes one burn per step).
    elapsed = 0.0
    for burn in burns:
        tau = burn.t - t_start
        x = TwoBodyOrbit(x, model.mu).propagate(tau - elapsed)
        x[3:] += _dv_eci(burn, x)
        elapsed = tau
    return TwoBodyOrbit(x, model.mu).propagate(model.dt - elapsed) if elapsed < model.dt else x
