"""Onboard navigation: a flight software's filter on its targets, fed the measurements of its wakes (each with its time
of validity).

An :class:`OrbitTracker` runs one orbit EKF (:mod:`tag.filtering.models`) on its targets with the flight software's
own assumed sensor models, looked up by sensor name. With several targets (e.g. a deputy and the chief it measures)
the filter is joint: their states stacked, each with its own dynamics and process noise, correlated by the relative
measurements, so the observer's own uncertainty enters its estimate of the target (ADR 0005). An absolute sensor's
model acts on its target's block (6,), a relative one's on the stacked [observer, target] blocks (12,). At each wake
it takes the measurements of its targets in time order: it predicts to each new measurement time over that interval's own length (``Clock.interval``, so equal tick
counts give equal intervals bit for bit), updates with every sample of that tick in the order given (the declared
sensor order), then predicts on to the wake time if no measurement was there. Its estimate's time of validity is
therefore the wake. Every predict is split at the target's known manoeuvres (its own commanded ones, for a flight
software tracking itself), each applied at its exact time. It starts from the initial knowledge handed over at reset, or
cold from its first position fix (:class:`ColdStart`).
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike, NDArray

from tag.filtering.kalman import ExtendedKalmanFilter, UpdateOutcome
from tag.filtering.kalman.extended import MeasurementModel
from tag.filtering.models import (
    OrbitModel,
    block_diag,
    make_joint_orbit_filter_from,
    make_orbit_filter,
    make_orbit_filter_from,
    orbit_block,
)
from tag.mission._frozen import F64, read_only
from tag.mission.boundary import Estimate, InitialKnowledge, Measurement, UpdateRecord
from tag.mission.clock import Clock
from tag.propagation import Manoeuvre, Satellite

__all__ = ["ColdStart", "OrbitTracker"]


@dataclass(frozen=True)
class ColdStart:
    """Start the filter from its first position fix (covariance the sensor's R) and a velocity guess (km/s) with
    ``velocity_std`` (km/s) per axis, instead of from initial knowledge."""

    velocity_guess: ArrayLike
    velocity_std: float


class _Embedded:
    """A measurement model on some blocks of a joint state: ``model`` sees ``x[index]`` and its Jacobian is
    scattered into the full width ``n``."""

    def __init__(self, model: MeasurementModel, index: NDArray[np.intp], n: int) -> None:
        self.model, self.index, self.n = model, index, n
        self.R = model.R

    def h(self, x: NDArray) -> ArrayLike:
        return self.model.h(x[self.index])

    def H_jac(self, x: NDArray) -> NDArray:
        J = np.asarray(self.model.H_jac(x[self.index]), dtype=float)
        H = np.zeros((J.shape[0], self.n))
        H[:, self.index] = J
        return H

    def residual(self, z: NDArray, z_pred: NDArray) -> ArrayLike:
        return self.model.residual(z, z_pred)


_NO_BURNS: Mapping[Satellite, Sequence[Manoeuvre]] = MappingProxyType({})


class OrbitTracker:
    """An orbit EKF on ``targets`` (one satellite, or several estimated jointly, each with its own block of 6 in
    the order given) built on ``model`` (dynamics and process noise of every target; its ``dt`` is only the filter's
    default), updating with ``sensors`` (sensor name -> assumed measurement model: on the target's state for an
    absolute sensor, on [observer, target] for a relative one). ``cold_start`` starts a single target from its first
    fix instead of initial knowledge; ``max_consecutive_unabsorbed`` is the filter's lock-out limit. Raises
    ``ValueError`` for no or repeated targets, or a cold start with several."""

    def __init__(
        self,
        targets: Satellite | Sequence[Satellite],
        model: OrbitModel,
        sensors: Mapping[str, MeasurementModel],
        *,
        cold_start: ColdStart | None = None,
        max_consecutive_unabsorbed: int | None = None,
    ) -> None:
        self.targets: tuple[Satellite, ...] = (targets,) if isinstance(targets, Satellite) else tuple(targets)
        if not self.targets or len(set(self.targets)) != len(self.targets):
            raise ValueError(f"a tracker needs distinct targets, got {self.targets!r}")
        if cold_start is not None and len(self.targets) > 1:
            raise ValueError("a cold start is for a single target; a joint tracker starts from initial knowledge")
        self._block = {sat: i for i, sat in enumerate(self.targets)}
        self.model = model
        self.sensors = dict(sensors)
        self.cold_start = cold_start
        self.max_consecutive_unabsorbed = max_consecutive_unabsorbed
        self.filter: ExtendedKalmanFilter | None = None
        self._k = 0  # tick of the filter's current estimate
        self._clock: Clock | None = None
        self._burns: list[tuple[int, float, int, NDArray]] = []  # (tick, tau, block, dv), by tick
        self._embedded: dict[tuple[str, Satellite, Satellite], MeasurementModel] = {}

    def reset(self, clock: Clock, knowledge: Mapping[Satellite, InitialKnowledge]) -> None:
        """Start an episode from the initial knowledge of every target (by target; the joint covariance is block
        diagonal, the draws being independent). Raises ``ValueError`` for a missing one unless it starts cold."""
        self._clock = clock
        self.filter = None
        if self.cold_start is not None:
            return
        missing = [sat.name for sat in self.targets if sat not in knowledge]
        if missing:
            raise ValueError(f"no initial knowledge of {', '.join(missing)}, and no cold start")
        given = [knowledge[sat] for sat in self.targets]
        if len({g.k for g in given}) > 1:
            raise ValueError("the initial knowledge of a joint tracker's targets must share one time of validity")
        if len(given) == 1:
            self.filter = make_orbit_filter_from(self.model, given[0].x, given[0].P, self.max_consecutive_unabsorbed)
        else:
            P0 = block_diag(*(g.P for g in given))
            x0 = np.concatenate([g.x for g in given])
            self.filter = make_joint_orbit_filter_from(self.model, x0, P0, self.max_consecutive_unabsorbed)
        self._k = given[0].k

    def state_of(self, target: Satellite) -> F64 | None:
        """The filter's current estimate of ``target`` (6,), read-only, valid at the tick it last processed to (a
        wake, or the initial knowledge's); None before a cold start's first fix."""
        if self.filter is None:
            return None
        return read_only(self.filter.x[orbit_block(self._block[target])])

    def _tracks(self, m: Measurement) -> bool:
        """Whether the filter uses ``m``: its target is tracked (and so is its observer, for a relative one)."""
        if m.target not in self._block:
            return False
        if m.observer != m.target and m.observer not in self._block:
            raise ValueError(
                f"relative measurement {m.sensor!r} of {m.target.name} by {m.observer.name}: the tracker doesn't "
                f"estimate the observer {m.observer.name}"
            )
        return True

    def process(
        self,
        measurements: Sequence[Measurement],
        k: int,
        burns: Mapping[Satellite, Sequence[Manoeuvre]] = _NO_BURNS,
    ) -> tuple[tuple[Estimate, ...], tuple[UpdateRecord, ...]]:
        """Take the measurements of the targets (others are ignored) up to wake tick ``k``, in the order given (time
        order); the estimate of every target at ``k`` (none before a cold start's first fix) and the updates made.
        ``burns`` are each target's known (commanded, ECI) manoeuvres: every predict is split at those it spans, each
        burn modelled at its exact time. Raises ``ValueError`` for a measurement of a target by a sensor it has no
        model of, or a relative one whose observer isn't tracked."""
        if self._clock is None:
            raise RuntimeError("reset the tracker before processing measurements")
        clock = self._clock
        self._burns = sorted(
            (*clock.tick_of(b.t), self._block[sat], b.dv)
            for sat, sat_burns in burns.items()
            if sat in self._block
            for b in sat_burns
        )
        records = []
        mine = [m for m in measurements if self._tracks(m)]
        for tick, group in itertools.groupby(mine, key=lambda m: m.k):
            samples = list(group)
            if self.filter is None:
                first = samples.pop(0)
                assert self.cold_start is not None
                self.filter = make_orbit_filter(
                    self.model,
                    first.z,
                    self.cold_start.velocity_guess,
                    self.cold_start.velocity_std,
                    self.max_consecutive_unabsorbed,
                )
            else:
                self._predict_to(tick)
            self._k = tick
            outcomes = []
            for m in samples:
                outcome, nis = self._update(m)
                outcomes.append(outcome)
                records.append(UpdateRecord(target=m.target, k=m.k, t=m.t, sensor=m.sensor, outcome=outcome, nis=nis))
            self.filter.end_step(outcomes)
        if self.filter is None:
            return (), tuple(records)
        self._predict_to(k)
        x, P, t = self.filter.x, self.filter.P, clock.time(k)
        estimates = tuple(
            Estimate(
                target=sat,
                k=k,
                t=t,
                x=x[orbit_block(i)],
                P=P[orbit_block(i), orbit_block(i)],
                unabsorbed_run=self.filter.consecutive_unabsorbed,
            )
            for i, sat in enumerate(self.targets)
        )
        return estimates, tuple(records)

    def _predict_to(self, k: int) -> None:
        """Predict from the filter's tick to ``k``, split at each tick in (t_{self._k}, t_k] that ends a known burn's
        step; each burn is applied at its offset into its piece (the burn-step control ``u = [dv, tau]``, one row per
        target in a joint filter, all NaN for one not burning)."""
        assert self.filter is not None and self._clock is not None
        clock = self._clock
        due = [b for b in self._burns if self._k < b[0] <= k]
        for tick, group in itertools.groupby(due, key=lambda b: b[0]):
            dt = clock.interval(self._k, tick)
            u = np.full((len(self.targets), 4), np.nan)
            for _, tau, block, dv in group:
                offset = dt if tau == clock.base_tick else min(clock.interval(self._k, tick - 1) + tau, dt)
                u[block] = np.append(dv, offset)
            self.filter.predict(u=u.reshape(-1), dt=dt)
            self._k = tick
        if k > self._k:
            self.filter.predict(dt=clock.interval(self._k, k))
            self._k = k

    def _model_of(self, m: Measurement) -> MeasurementModel:
        if m.sensor not in self.sensors:
            raise ValueError(f"no assumed model of sensor {m.sensor!r} for tracking {m.target.name}")
        model = self.sensors[m.sensor]
        if len(self.targets) == 1:
            return model
        key = (m.sensor, m.observer, m.target)
        if key not in self._embedded:
            blocks = (
                [self._block[m.target]] if m.observer == m.target else [self._block[m.observer], self._block[m.target]]
            )
            index = np.r_[tuple(orbit_block(b) for b in blocks)]
            self._embedded[key] = _Embedded(model, index, 6 * len(self.targets))
        return self._embedded[key]

    def _update(self, m: Measurement) -> tuple[UpdateOutcome, float]:
        assert self.filter is not None
        z = None if np.isnan(m.z).any() else m.z  # a measurement reported as NaN (no fix) is skipped
        outcome = self.filter.update(z, self._model_of(m))
        if outcome is UpdateOutcome.SKIPPED:
            return outcome, float("nan")
        return outcome, self.filter.nis
