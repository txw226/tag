"""Several satellites flying together from one calendar epoch, with impulsive manoeuvres and 3D position fixes.

Each satellite follows the orbit sim (:mod:`tag.filtering.sims.orbit`): state ``[x, y, z, vx, vy, vz]`` in km and km/s
(ECI), two-body motion plus a white-noise acceleration kicking it once per step, and a 3D
:class:`~tag.filtering.sensors.GnssPosition` fix. All satellites share one time grid, the acceleration noise and the
fix settings, and one :class:`~tag.filtering.models.OrbitModel`.

A satellite's truth steps with :func:`~tag.propagation.propagate_burn_step`, the same propagation as the orbit model's
control transition (``model.f(x, u)``): through any manoeuvre in the step (a RIC Δv rotated to ECI with the true
pre-burn state), then the step's white-noise acceleration kick at the end, so the truth and a filter told about the manoeuvre model a burn step identically. A manoeuvre on a grid time is in the
step ending there (``tau = dt``), so that row is post-burn; one at time zero is applied to row 0. A satellite may burn
at most once per step, the control model's limit. Each satellite draws its noise from its own child of ``rng.spawn``,
so adding a satellite doesn't change another's truth or fixes.

``run.controls`` holds those control rows, aligned with ``run.measurements[sat][1:]``, so :func:`make_filter`'s EKF
runs with the manoeuvres known (``filter(zs, us=run.controls[sat])``) or unmodelled (no ``us``). A burn at time zero is
in the first fix's truth row, absorbed by the initialization, and never a control.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike, NDArray

from tag.filtering.kalman import ExtendedKalmanFilter
from tag.filtering.models import OrbitModel, make_orbit_filter, make_orbit_model
from tag.propagation import (
    EARTH_MU,
    Ephemeris,
    Manoeuvre,
    Satellite,
    TwoBodyOrbit,
    WhiteNoiseAcceleration,
    check_manoeuvre_times,
    propagate_burn_step,
)
from tag.propagation.epoch import calendar_epoch_utc

__all__ = ["FormationRun", "make_filter", "simulate"]

_NO_MANOEUVRES: Mapping[Satellite, Sequence[Manoeuvre]] = MappingProxyType({})


@dataclass
class FormationRun:
    epoch: datetime  # calendar epoch of t = 0
    t: NDArray  # (N,) s from the epoch
    satellites: tuple[Satellite, ...]  # in the order given
    initial_states: dict[Satellite, NDArray]  # (6,) ECI states at t = 0, as given (before any burn at t = 0)
    truth: dict[Satellite, Ephemeris]
    measurements: dict[Satellite, NDArray]  # (N, 3) noisy positions; NaN rows off-rate
    # (N - 1, 4) orbit model controls [dv_x, dv_y, dv_z (ECI), tau], aligned with measurements[1:]; NaN rows: no burn
    controls: dict[Satellite, NDArray]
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
    accel_psd: float,
    position_noise_std: float,
    rng: np.random.Generator,
    manoeuvres: Mapping[Satellite, Sequence[Manoeuvre]] = _NO_MANOEUVRES,
    mu: float = EARTH_MU,
    gnss_every: int = 1,
) -> FormationRun:
    """Simulate every satellite from its ECI state at ``epoch`` (t = 0) to ``t_max`` on a grid of step ``dt``.

    ``manoeuvres`` maps a satellite to its manoeuvres (times in s from ``epoch``, strictly increasing). Noise settings
    (km^2/s^3 and km, per axis) and the fix rate are shared, as in :func:`tag.filtering.sims.orbit.simulate`.

    ``run.controls[sat]`` holds each step's manoeuvre as the orbit model's control (Δv rotated to ECI with the true
    pre-burn state, and its offset ``tau`` into the step), aligned with ``run.measurements[sat][1:]``: pass it as
    ``us`` to filter with the manoeuvres known, or leave it out to leave them unmodelled.

    Raises ``ValueError`` for a manoeuvre outside the grid's span [0, t[-1]], manoeuvre times not strictly
    increasing, two manoeuvres of one satellite in the same filter step, or a manoeuvre for a satellite not in
    ``initial_states``; ``HyperbolicOrbitError`` if an initial state (or, improbably, a noisy or post-burn truth state)
    is not an elliptic orbit.
    """
    model = make_orbit_model(dt, accel_psd, position_noise_std, mu, gnss_every)
    n_steps = round(t_max / dt) + 1
    t = dt * np.arange(n_steps)
    satellites = tuple(initial_states)
    schedule = _schedule(satellites, manoeuvres, t)
    starts = {sat: np.array(initial_states[sat], dtype=float).reshape(6) for sat in satellites}
    truth, measurements, controls = {}, {}, {}
    for sat, child in zip(satellites, rng.spawn(len(satellites)), strict=True):
        states, controls[sat] = _true_states(model, t, starts[sat], schedule[sat], accel_psd, child)
        truth[sat] = Ephemeris(epoch, t, states)
        measurements[sat] = model.gnss.measure_series(states, child)
    return FormationRun(
        epoch=calendar_epoch_utc(epoch),
        t=t,
        satellites=satellites,
        initial_states=starts,
        truth=truth,
        measurements=measurements,
        controls=controls,
        manoeuvres=schedule,
        model=model,
    )


def make_filter(
    run: FormationRun,
    satellite: Satellite,
    velocity_guess: ArrayLike,
    velocity_std: float,
    max_consecutive_unabsorbed: int | None = None,
) -> ExtendedKalmanFilter:
    """EKF for ``satellite``, initialized from its first fix, rejecting non-elliptic posteriors (as
    :func:`tag.filtering.sims.orbit.make_filter`).

    Feed it ``run.measurements[satellite][1:]``. Its manoeuvres are known if you also pass
    ``us=run.controls[satellite]`` to ``filter``, unmodelled if you don't. A manoeuvre at time zero is in the first
    fix's truth row, so the initialization absorbs it either way.
    """
    return make_orbit_filter(
        run.model, run.measurements[satellite][0], velocity_guess, velocity_std, max_consecutive_unabsorbed
    )


def _schedule(
    satellites: tuple[Satellite, ...],
    manoeuvres: Mapping[Satellite, Sequence[Manoeuvre]],
    t: NDArray,
) -> dict[Satellite, tuple[Manoeuvre, ...]]:
    """Each satellite's manoeuvres as a tuple, validated."""
    for sat in manoeuvres:
        if sat not in satellites:
            raise ValueError(f"manoeuvres given for {sat!r}, which is not in initial_states")
    schedule = {}
    for sat in satellites:
        sequence = tuple(manoeuvres.get(sat, ()))
        for index, manoeuvre in enumerate(sequence):
            if not 0.0 <= manoeuvre.t <= t[-1]:
                raise ValueError(
                    f"manoeuvre {index} of {sat!r} at t = {manoeuvre.t} is outside the simulated span [0, {t[-1]}]"
                )
        check_manoeuvre_times(sequence, of=f"of {sat!r}")
        steps = _step_of(t, sequence)
        for index in range(1, len(sequence)):
            if steps[index] == steps[index - 1]:
                raise ValueError(
                    f"manoeuvres {index - 1} and {index} of {sat!r} (t = {sequence[index - 1].t}, "
                    f"{sequence[index].t}) are in the same filter step ({t[steps[index] - 1]}, {t[steps[index]]}]; "
                    "the control model takes one manoeuvre per step"
                )
        schedule[sat] = sequence
    return schedule


def _step_of(t: NDArray, manoeuvres: tuple[Manoeuvre, ...]) -> NDArray:
    """The grid step holding each manoeuvre: step k ends at grid time k, so a manoeuvre at t_k is in step k
    (``tau = dt``) and one at time zero in step 0 (row 0, before any step)."""
    return np.searchsorted(t, [manoeuvre.t for manoeuvre in manoeuvres], side="left")


def _true_states(
    model: OrbitModel,
    t: NDArray,
    x0: NDArray,
    manoeuvres: tuple[Manoeuvre, ...],
    accel_psd: float,
    rng: np.random.Generator,
) -> tuple[NDArray, NDArray]:
    """One satellite's truth on grid ``t`` and its controls (N - 1, 4): the control transition through each step's
    manoeuvre, plus a noise kick. A control row is NaN where its step has no manoeuvre."""
    by_step = dict(zip(_step_of(t, manoeuvres).tolist(), manoeuvres, strict=True))
    states = np.empty((t.size, 6))
    controls = np.full((t.size - 1, 4), np.nan)
    noise = WhiteNoiseAcceleration(accel_psd, model.dt)
    x = x0.copy()
    if 0 in by_step:  # absorbed by the filter's initialization, so never a control
        x[3:] += by_step[0].dv_eci(x)
    states[0] = x
    for k in range(1, t.size):
        if k in by_step:
            u = controls[k - 1] = _control_row(model, x, t[k - 1], t[k], by_step[k])
            x = propagate_burn_step(x, model.dt, u[:3], float(u[3]), mu=model.mu)
        else:
            x = propagate_burn_step(x, model.dt, mu=model.mu)
        x = x + noise.draw(rng)
        states[k] = x
    return states, controls


def _control_row(model: OrbitModel, x: NDArray, t_start: float, t_end: float, manoeuvre: Manoeuvre) -> NDArray:
    """The orbit model's control ``[dv_x, dv_y, dv_z (ECI), tau]`` for ``manoeuvre`` in the step (t_start, t_end]
    from state ``x``: Δv rotated from RIC (if given so) through the true pre-burn state, ``tau = t - t_start``.

    Grid times are ``k * dt`` rounded, so ``t_end - t_start`` can differ from ``dt`` by an ulp: a manoeuvre on
    ``t_end`` gets ``tau = dt`` exactly, and any other ``tau`` is capped at ``dt`` (it is positive, as
    ``t > t_start``)."""
    tau = model.dt if manoeuvre.t >= t_end else min(manoeuvre.t - t_start, model.dt)
    pre = TwoBodyOrbit(x, model.mu).propagate(tau)
    return np.append(manoeuvre.dv_eci(pre), tau)
