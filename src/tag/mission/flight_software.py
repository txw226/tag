"""Flight software implementations (the protocol is :class:`~tag.mission.boundary.FlightSoftware`).

:class:`OpenLoopFlightSoftware` navigates and flies a command schedule: one :class:`~tag.mission.navigation
.OrbitTracker` on its own satellite and a :class:`~tag.mission.schedule.CommandSchedule`, optionally filled at reset
with a fixed list of manoeuvres. Its :meth:`~OpenLoopFlightSoftware.guidance` hook (a no-op here) is where a subclass
queues, cancels or replans at a wake; more trackers plug in beside it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from tag.filtering.kalman.extended import MeasurementModel
from tag.filtering.models import OrbitModel
from tag.mission.boundary import Estimate, FlightSoftwareInput, FlightSoftwareOutput, InitialKnowledge
from tag.mission.clock import Clock
from tag.mission.navigation import ColdStart, OrbitTracker
from tag.mission.schedule import CommandSchedule
from tag.propagation import Manoeuvre, Satellite

__all__ = ["OpenLoopFlightSoftware"]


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
