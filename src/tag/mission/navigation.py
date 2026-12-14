"""Onboard navigation: a flight software's filter on one target, fed the timestamped measurements of its wakes.

An :class:`OrbitTracker` runs an orbit EKF (:mod:`tag.filtering.models`) on its target with the flight software's
own assumed sensor models, looked up by sensor name. At each wake it takes the measurements of its target in time
order: it predicts to each new measurement time over that interval's own length (``Clock.interval``, so equal tick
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

import numpy as np
from numpy.typing import ArrayLike, NDArray

from tag.filtering.kalman import ExtendedKalmanFilter, UpdateOutcome
from tag.filtering.kalman.extended import MeasurementModel
from tag.filtering.models import OrbitModel, make_orbit_filter, make_orbit_filter_from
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


class OrbitTracker:
    """An orbit EKF on ``target`` built on ``model`` (dynamics and process noise; its ``dt`` is only the filter's
    default), updating with ``sensors`` (sensor name -> assumed measurement model). ``cold_start`` starts from the
    first fix instead of initial knowledge; ``max_consecutive_unabsorbed`` is the filter's lock-out limit."""

    def __init__(
        self,
        target: Satellite,
        model: OrbitModel,
        sensors: Mapping[str, MeasurementModel],
        *,
        cold_start: ColdStart | None = None,
        max_consecutive_unabsorbed: int | None = None,
    ) -> None:
        self.target = target
        self.model = model
        self.sensors = dict(sensors)
        self.cold_start = cold_start
        self.max_consecutive_unabsorbed = max_consecutive_unabsorbed
        self.filter: ExtendedKalmanFilter | None = None
        self._k = 0  # tick of the filter's current estimate
        self._clock: Clock | None = None
        self._burns: list[tuple[tuple[int, float], NDArray]] = []

    def reset(self, clock: Clock, knowledge: InitialKnowledge | None) -> None:
        """Start an episode. Raises ``ValueError`` without knowledge unless it starts cold."""
        self._clock = clock
        self.filter = None
        if self.cold_start is None:
            if knowledge is None:
                raise ValueError(f"no initial knowledge of {self.target.name}, and no cold start")
            self.filter = make_orbit_filter_from(self.model, knowledge.x, knowledge.P, self.max_consecutive_unabsorbed)
            self._k = knowledge.k

    def process(
        self, measurements: Sequence[Measurement], k: int, burns: Sequence[Manoeuvre] = ()
    ) -> tuple[Estimate | None, tuple[UpdateRecord, ...]]:
        """Take the measurements of the target (others are ignored) up to wake tick ``k``, in the order given (time
        order); the estimate at ``k`` (None before a cold start's first fix) and the updates made. ``burns`` are the
        target's known (commanded, ECI) manoeuvres: every predict is split at those it spans, each burn modelled at
        its exact time. Raises ``ValueError`` for a measurement of the target by a sensor it has no model of."""
        if self._clock is None:
            raise RuntimeError("reset the tracker before processing measurements")
        clock = self._clock
        self._burns = sorted((clock.tick_of(b.t), b.dv) for b in burns)
        records = []
        mine = [m for m in measurements if m.target == self.target]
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
                records.append(
                    UpdateRecord(target=self.target, k=m.k, t=m.t, sensor=m.sensor, outcome=outcome, nis=nis)
                )
            self.filter.end_step(outcomes)
        if self.filter is None:
            return None, tuple(records)
        self._predict_to(k)
        estimate = Estimate(
            target=self.target,
            k=k,
            t=clock.time(k),
            x=self.filter.x,
            P=self.filter.P,
            unabsorbed_run=self.filter.consecutive_unabsorbed,
        )
        return estimate, tuple(records)

    def _predict_to(self, k: int) -> None:
        """Predict from the filter's tick to ``k``, split at each known burn in (t_{self._k}, t_k], which is applied
        at its offset into its piece (the burn-step control ``u = [dv, tau]``)."""
        assert self.filter is not None and self._clock is not None
        clock = self._clock
        for (tick, tau), dv in self._burns:
            if self._k < tick <= k:
                dt = clock.interval(self._k, tick)
                offset = dt if tau == clock.base_tick else min(clock.interval(self._k, tick - 1) + tau, dt)
                self.filter.predict(u=np.append(dv, offset), dt=dt)
                self._k = tick
        if k > self._k:
            self.filter.predict(dt=clock.interval(self._k, k))
            self._k = k

    def _update(self, m: Measurement) -> tuple[UpdateOutcome, float]:
        assert self.filter is not None
        if m.sensor not in self.sensors:
            raise ValueError(f"no assumed model of sensor {m.sensor!r} for tracking {self.target.name}")
        outcome = self.filter.update(m.z, self.sensors[m.sensor])
        if outcome is UpdateOutcome.SKIPPED:
            return outcome, float("nan")
        y, S = self.filter.y, self.filter.S
        assert y is not None and S is not None
        return outcome, float(y @ np.linalg.solve(S, y))
