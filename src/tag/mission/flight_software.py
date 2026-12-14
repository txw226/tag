"""Flight software implementations (the protocol is :class:`~tag.mission.boundary.FlightSoftware`).

:class:`OpenLoopFlightSoftware` navigates and never commands: one :class:`~tag.mission.navigation.OrbitTracker` on its
own satellite (more trackers, guidance and a command schedule plug in beside it).
"""

from __future__ import annotations

from collections.abc import Mapping

from tag.filtering.kalman.extended import MeasurementModel
from tag.filtering.models import OrbitModel
from tag.mission.boundary import FlightSoftwareInput, FlightSoftwareOutput, InitialKnowledge
from tag.mission.clock import Clock
from tag.mission.navigation import ColdStart, OrbitTracker
from tag.propagation import Satellite

__all__ = ["OpenLoopFlightSoftware"]


class OpenLoopFlightSoftware:
    """Flight software for ``satellite`` waking every ``wake_period`` seconds that runs its own orbit EKF on itself
    (``model``, assumed ``sensors`` by name; see :class:`~tag.mission.navigation.OrbitTracker`) and commands
    nothing. Starts from the initial knowledge of itself, or ``cold_start`` from its first fix."""

    def __init__(
        self,
        satellite: Satellite,
        wake_period: float,
        model: OrbitModel,
        sensors: Mapping[str, MeasurementModel],
        *,
        cold_start: ColdStart | None = None,
        max_consecutive_unabsorbed: int | None = None,
    ) -> None:
        self._satellite = satellite
        self._wake_period = float(wake_period)
        self.tracker = OrbitTracker(
            satellite, model, sensors, cold_start=cold_start, max_consecutive_unabsorbed=max_consecutive_unabsorbed
        )

    @property
    def satellite(self) -> Satellite:
        return self._satellite

    @property
    def wake_period(self) -> float:
        return self._wake_period

    def reset(self, clock: Clock, knowledge: Mapping[Satellite, InitialKnowledge]) -> None:
        self.tracker.reset(clock, knowledge.get(self._satellite))

    def step(self, inputs: FlightSoftwareInput) -> FlightSoftwareOutput:
        estimate, updates = self.tracker.process(inputs.measurements, inputs.k)
        return FlightSoftwareOutput(estimates=() if estimate is None else (estimate,), updates=updates)
