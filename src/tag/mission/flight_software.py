"""Flight software implementations (the protocol is :class:`~tag.mission.boundary.FlightSoftware`).

:class:`OpenLoopFlightSoftware` navigates and flies a command schedule: one :class:`~tag.mission.navigation
.OrbitTracker` on its own satellite and a :class:`~tag.mission.schedule.CommandSchedule`, optionally filled at reset
with a fixed list of manoeuvres. Its :meth:`~OpenLoopFlightSoftware.guidance` hook (a no-op here) is where a subclass
queues, cancels or replans at a wake; more trackers plug in beside it. :class:`PlanningFlightSoftware` is such a
subclass: it also tracks a target and, at one wake, plans a manoeuvre plan from its own estimates of itself and of
the target, and queues it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

import numpy as np

from tag.filtering.kalman.extended import MeasurementModel
from tag.filtering.models import OrbitModel
from tag.mission._frozen import F64, read_only
from tag.mission.boundary import Estimate, FlightSoftwareInput, FlightSoftwareOutput, InitialKnowledge
from tag.mission.clock import Clock
from tag.mission.navigation import ColdStart, OrbitTracker
from tag.mission.schedule import CommandSchedule
from tag.propagation import Manoeuvre, ManoeuvrePlan, Satellite, TwoBodyOrbit

__all__ = ["OpenLoopFlightSoftware", "Planner", "PlanningFlightSoftware"]

type Planner = Callable[[F64, F64], ManoeuvrePlan]
"""A planner: (own ECI state, target ECI state) at departure -> a manoeuvre plan timed from departure, e.g.
``lambda own, target: plan_rendezvous(own, target, tof, target_ric_state)``."""


class OpenLoopFlightSoftware:
    """Flight software for ``satellite`` waking every ``wake_period`` seconds that runs its own orbit EKF on itself
    (``model``, assumed ``sensors`` by name; see :class:`~tag.mission.navigation.OrbitTracker`) and flies its
    command schedule ``schedule``. ``manoeuvres`` (times from the calendar epoch, ECI or RIC) are queued at reset;
    they must come after the first wake, when commands first reach the world (``ValueError`` otherwise).
    ``manoeuvres_known=False`` keeps the tracker from being told about the commanded manoeuvres: they fly
    unmodelled, as an undetected thruster firing would.

    Each wake: the tracker takes the measurements, its predicts split at the manoeuvres commanded at earlier wakes
    (the filter predicts with the commanded manoeuvre); the schedule drops what has executed; :meth:`guidance` runs;
    and every pending manoeuvre is emitted as an ECI command, RIC ones pointed with this wake's estimate. Starts
    from the initial knowledge of itself, or ``cold_start`` from its first fix.
    """

    def __init__(
        self,
        satellite: Satellite,
        wake_period: float,
        model: OrbitModel,
        sensors: Mapping[str, MeasurementModel],
        *,
        manoeuvres: Sequence[Manoeuvre] = (),
        cold_start: ColdStart | None = None,
        max_consecutive_unabsorbed: int | None = None,
        manoeuvres_known: bool = True,
    ) -> None:
        self._satellite = satellite
        self.manoeuvres_known = manoeuvres_known
        self._wake_period = float(wake_period)
        self.manoeuvres = tuple(manoeuvres)
        self.tracker = OrbitTracker(
            satellite, model, sensors, cold_start=cold_start, max_consecutive_unabsorbed=max_consecutive_unabsorbed
        )
        self.schedule = CommandSchedule(satellite.name, model.mu)
        self._commanded: tuple[Manoeuvre, ...] = ()

    @property
    def satellite(self) -> Satellite:
        return self._satellite

    @property
    def wake_period(self) -> float:
        return self._wake_period

    def reset(self, clock: Clock, knowledge: Mapping[Satellite, InitialKnowledge]) -> None:
        self.tracker.reset(clock, knowledge.get(self._satellite))
        self.schedule.reset(clock, now=clock.ticks(self._wake_period, f"wake period of {self._satellite.name}"))
        self.schedule.queue(self.manoeuvres)
        self._commanded = ()

    def guidance(self, inputs: FlightSoftwareInput, estimate: Estimate | None) -> None:
        """Decide at a wake, after navigation: queue, cancel or replan on :attr:`schedule`. Does nothing here."""

    def step(self, inputs: FlightSoftwareInput) -> FlightSoftwareOutput:
        known = self._commanded if self.manoeuvres_known else ()
        estimate, updates = self.tracker.process(inputs.measurements, inputs.k, known)
        self.schedule.advance(inputs.k)
        self.guidance(inputs, estimate)
        self._commanded = self.schedule.commands(None if estimate is None else estimate.x)
        return FlightSoftwareOutput(
            commands=self._commanded, estimates=() if estimate is None else (estimate,), updates=updates
        )


class PlanningFlightSoftware(OpenLoopFlightSoftware):
    """An :class:`OpenLoopFlightSoftware` that also tracks ``target`` (an orbit EKF from its initial knowledge of
    it, updated with ``target_sensors`` (sensor name -> assumed model; none: predicted forward without
    measurements)) and plans once from its own estimates: at the wake at ``plan_at`` (s from the epoch) it
    propagates both estimates two-body to ``depart_at`` (its own through the manoeuvres it has pending before then),
    calls ``planner(own, target)`` on those states and queues the plan shifted to ``depart_at``. Departure must be
    after the planning wake, since a command reaches the world only after the wake that made it.

    After planning, :attr:`plan` is the plan (timed from departure) and :attr:`planned_from` the estimated
    (own, target) states at departure it was planned from. Both estimates are reported at every wake. Raises
    ``ValueError`` at reset if ``plan_at`` isn't a wake or ``depart_at`` isn't after it, and from the planning wake
    if the plan's manoeuvres can't be queued.
    """

    def __init__(
        self,
        satellite: Satellite,
        wake_period: float,
        model: OrbitModel,
        sensors: Mapping[str, MeasurementModel],
        *,
        target: Satellite,
        planner: Planner,
        plan_at: float,
        depart_at: float,
        target_sensors: Mapping[str, MeasurementModel] | None = None,
        manoeuvres: Sequence[Manoeuvre] = (),
        cold_start: ColdStart | None = None,
        max_consecutive_unabsorbed: int | None = None,
    ) -> None:
        super().__init__(
            satellite,
            wake_period,
            model,
            sensors,
            manoeuvres=manoeuvres,
            cold_start=cold_start,
            max_consecutive_unabsorbed=max_consecutive_unabsorbed,
        )
        if target == satellite:
            raise ValueError(f"{satellite.name} can't plan to reach itself")
        self.target_tracker = OrbitTracker(target, model, target_sensors or {})
        self.planner = planner
        self.plan_at = float(plan_at)
        self.depart_at = float(depart_at)
        self.plan: ManoeuvrePlan | None = None
        self.planned_from: tuple[F64, F64] | None = None
        self._plan_tick = 0
        self._target_estimate: Estimate | None = None

    def reset(self, clock: Clock, knowledge: Mapping[Satellite, InitialKnowledge]) -> None:
        name = self.satellite.name
        wake = clock.ticks(self.wake_period, f"wake period of {name}")
        self._plan_tick = clock.ticks(self.plan_at, f"plan_at of {name}")
        if self._plan_tick % wake != 0:
            raise ValueError(f"plan_at of {name} = {self.plan_at} s is not a wake (every {self.wake_period} s)")
        if not self.depart_at > self.plan_at:
            raise ValueError(f"depart_at of {name} = {self.depart_at} s is not after plan_at = {self.plan_at} s")
        super().reset(clock, knowledge)
        self.target_tracker.reset(clock, knowledge.get(self.target_tracker.target))
        self.plan, self.planned_from, self._target_estimate = None, None, None

    def guidance(self, inputs: FlightSoftwareInput, estimate: Estimate | None) -> None:
        if inputs.k != self._plan_tick:
            return
        target = self._target_estimate
        if estimate is None or target is None:
            raise ValueError(f"{self.satellite.name} has no estimate to plan from at t = {inputs.t} s")
        mu = self.tracker.model.mu
        own, t = np.array(estimate.x), inputs.t
        for m in self.schedule.commands(estimate.x):  # its own pending burns before departure, in ECI
            if m.t > self.depart_at:
                break
            own = TwoBodyOrbit(own, mu).propagate(m.t - t)
            own[3:] += m.dv
            t = m.t
        own = TwoBodyOrbit(own, mu).propagate(self.depart_at - t)
        target_x = TwoBodyOrbit(np.array(target.x), mu).propagate(self.depart_at - inputs.t)
        self.planned_from = (read_only(own), read_only(target_x))
        plan = self.planner(*self.planned_from)
        self.schedule.queue_plan(plan, self.depart_at)
        self.plan = plan

    def step(self, inputs: FlightSoftwareInput) -> FlightSoftwareOutput:
        self._target_estimate, target_updates = self.target_tracker.process(inputs.measurements, inputs.k)
        output = super().step(inputs)
        extra = () if self._target_estimate is None else (self._target_estimate,)
        return replace(output, estimates=output.estimates + extra, updates=output.updates + target_updates)
