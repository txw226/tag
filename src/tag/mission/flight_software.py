"""Flight software implementations (the protocol is :class:`~tag.mission.boundary.FlightSoftware`).

:class:`OpenLoopFlightSoftware` navigates and flies a command schedule: one :class:`~tag.mission.navigation
.OrbitTracker` on its own satellite (jointly with any other satellites it tracks) and a
:class:`~tag.mission.schedule.CommandSchedule`, optionally filled at reset with a fixed list of manoeuvres. Its
:meth:`~OpenLoopFlightSoftware.guidance` hook (a no-op here) is where a subclass queues, cancels or replans at a
wake. :class:`PlanningFlightSoftware` is such a subclass: it also tracks a target and, at one wake, plans a
manoeuvre plan from its own estimates of itself and of the target, and queues it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np

from tag.filtering.kalman.extended import MeasurementModel
from tag.filtering.models import OrbitModel
from tag.mission._frozen import F64, read_only
from tag.mission.boundary import Estimate, FlightSoftwareInput, FlightSoftwareOutput, InitialKnowledge
from tag.mission.clock import Clock
from tag.mission.navigation import ColdStart, OrbitTracker
from tag.mission.schedule import CommandSchedule
from tag.propagation import Manoeuvre, ManoeuvrePlan, Satellite, TwoBodyOrbit, propagate_burn_step

__all__ = ["OpenLoopFlightSoftware", "Planner", "PlanningFlightSoftware"]

type Planner = Callable[[F64, F64], ManoeuvrePlan]
"""A planner: (own ECI state, target ECI state) at departure -> a manoeuvre plan timed from departure, e.g.
``lambda own, target: plan_rendezvous(own, target, tof, target_ric_state)``."""


class OpenLoopFlightSoftware:
    """Flight software for ``satellite`` waking every ``wake_period`` seconds that runs its own orbit EKF on itself
    (``model``, assumed ``sensors`` by name; see :class:`~tag.mission.navigation.OrbitTracker`), jointly with the
    other satellites in ``targets`` (each started from its initial knowledge, measured by relative sensors, assumed
    to coast), and flies its command schedule ``schedule``. ``manoeuvres`` (times from the calendar epoch, ECI or RIC) are queued at reset;
    they must come after the first wake, when commands first reach the world (``ValueError`` otherwise).
    ``manoeuvres_known=False`` keeps the tracker from being told about the commanded manoeuvres: they fly
    unmodelled, as an undetected thruster firing would.

    Each wake: the tracker takes the measurements, its predicts split at the manoeuvres commanded at earlier wakes
    (the filter predicts with the commanded manoeuvre); the schedule drops what has executed; :meth:`guidance` runs;
    and every pending manoeuvre is emitted as an ECI command, RIC ones pointed with this wake's estimate. Every
    tracked satellite's estimate is reported, and kept in :attr:`estimates` (by satellite) for guidance. Starts
    from the initial knowledge of itself, or ``cold_start`` from its first fix (only without ``targets``).
    """

    def __init__(
        self,
        satellite: Satellite,
        wake_period: float,
        model: OrbitModel,
        sensors: Mapping[str, MeasurementModel],
        *,
        targets: Sequence[Satellite] = (),
        manoeuvres: Sequence[Manoeuvre] = (),
        cold_start: ColdStart | None = None,
        max_consecutive_unabsorbed: int | None = None,
        manoeuvres_known: bool = True,
    ) -> None:
        self._satellite = satellite
        self.manoeuvres_known = manoeuvres_known
        self._wake_period = float(wake_period)
        self.manoeuvres = tuple(manoeuvres)
        if satellite in targets:
            raise ValueError(f"{satellite.name} tracks itself already; targets are the other satellites")
        self.tracker = OrbitTracker(
            (satellite, *targets),
            model,
            sensors,
            cold_start=cold_start,
            max_consecutive_unabsorbed=max_consecutive_unabsorbed,
        )
        self.estimates: dict[Satellite, Estimate] = {}
        self.schedule = CommandSchedule(satellite.name, model.mu)
        self._commanded: tuple[Manoeuvre, ...] = ()

    @property
    def satellite(self) -> Satellite:
        return self._satellite

    @property
    def wake_period(self) -> float:
        return self._wake_period

    def reset(self, clock: Clock, knowledge: Mapping[Satellite, InitialKnowledge]) -> None:
        self.tracker.reset(clock, knowledge)
        self.estimates = {}
        self.schedule.reset(clock, now=clock.ticks(self._wake_period, f"wake period of {self._satellite.name}"))
        self.schedule.queue(self.manoeuvres)
        self._commanded = ()

    def guidance(self, inputs: FlightSoftwareInput, estimate: Estimate | None) -> None:
        """Decide at a wake, after navigation: queue, cancel or replan on :attr:`schedule`. Does nothing here."""

    def _recommand(self) -> tuple[Manoeuvre, ...]:
        """Emit the pending manoeuvres again between wakes, after a decision changed :attr:`schedule` (the
        commands the tracker is told about at the next wake), RIC ones pointed with the tracker's current estimate of
        the satellite, which must be valid at the schedule's now (a wake, or tick 0)."""
        self._commanded = self.schedule.commands(self.tracker.state_of(self._satellite))
        return self._commanded

    def step(self, inputs: FlightSoftwareInput) -> FlightSoftwareOutput:
        known = {self._satellite: self._commanded} if self.manoeuvres_known else {}
        estimates, updates = self.tracker.process(inputs.measurements, inputs.k, known)
        self.estimates = {e.target: e for e in estimates}
        estimate = self.estimates.get(self._satellite)
        self.schedule.advance(inputs.k)
        self.guidance(inputs, estimate)
        self._commanded = self.schedule.commands(None if estimate is None else estimate.x)
        return FlightSoftwareOutput(commands=self._commanded, estimates=estimates, updates=updates)


class PlanningFlightSoftware(OpenLoopFlightSoftware):
    """An :class:`OpenLoopFlightSoftware` that also tracks ``target``, jointly with itself (from its initial
    knowledge of it, updated by the relative sensors among ``sensors``; without any it is only predicted forward),
    and plans once from its own estimates: at the wake at ``plan_at`` (s from the epoch) it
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
        manoeuvres: Sequence[Manoeuvre] = (),
        max_consecutive_unabsorbed: int | None = None,
    ) -> None:
        if target == satellite:
            raise ValueError(f"{satellite.name} can't plan to reach itself")
        super().__init__(
            satellite,
            wake_period,
            model,
            sensors,
            targets=(target,),
            manoeuvres=manoeuvres,
            max_consecutive_unabsorbed=max_consecutive_unabsorbed,
        )
        self.target = target
        self.planner = planner
        self.plan_at = float(plan_at)
        self.depart_at = float(depart_at)
        self.plan: ManoeuvrePlan | None = None
        self.planned_from: tuple[F64, F64] | None = None
        self._plan_tick = 0

    def reset(self, clock: Clock, knowledge: Mapping[Satellite, InitialKnowledge]) -> None:
        name = self.satellite.name
        wake = clock.ticks(self.wake_period, f"wake period of {name}")
        self._plan_tick = clock.ticks(self.plan_at, f"plan_at of {name}")
        if self._plan_tick % wake != 0:
            raise ValueError(f"plan_at of {name} = {self.plan_at} s is not a wake (every {self.wake_period} s)")
        if not self.depart_at > self.plan_at:
            raise ValueError(f"depart_at of {name} = {self.depart_at} s is not after plan_at = {self.plan_at} s")
        super().reset(clock, knowledge)
        self.plan, self.planned_from = None, None

    def guidance(self, inputs: FlightSoftwareInput, estimate: Estimate | None) -> None:
        if inputs.k != self._plan_tick:
            return
        target = self.estimates.get(self.target)
        if estimate is None or target is None:
            raise ValueError(f"{self.satellite.name} has no estimate to plan from at t = {inputs.t} s")
        mu = self.tracker.model.mu
        own, t = np.array(estimate.x), inputs.t
        for m in self.schedule.commands(estimate.x):  # its own pending burns before departure, in ECI
            if m.t > self.depart_at:
                break
            own, t = propagate_burn_step(own, m.t - t, m.dv, m.t - t, mu=mu), m.t
        own = TwoBodyOrbit(own, mu).propagate(self.depart_at - t)
        target_x = TwoBodyOrbit(np.array(target.x), mu).propagate(self.depart_at - inputs.t)
        self.planned_from = (read_only(own), read_only(target_x))
        plan = self.planner(*self.planned_from)
        self.schedule.queue_plan(plan, self.depart_at)
        self.plan = plan
