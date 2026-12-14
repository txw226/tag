"""Mission simulation: a synchronous fixed-tick loop of one world and one flight software per satellite (ADR 0005).

The world (:mod:`~tag.mission.world`) is the only holder of truth; each flight software
(:class:`~tag.mission.boundary.FlightSoftware`) sees only its initial knowledge and its own measurements (each with its time of
validity), through frozen values (:mod:`~tag.mission.boundary`). The loop (:class:`Mission`) runs on a :class:`Clock` and a
passive :class:`~tag.mission.recorder.Recorder` writes the :class:`MissionLog`.
"""

from tag.mission.boundary import (
    Estimate,
    FlightSoftware,
    FlightSoftwareInput,
    FlightSoftwareOutput,
    InitialKnowledge,
    Measurement,
    UpdateRecord,
)
from tag.mission.clock import Clock
from tag.mission.flight_software import OpenLoopFlightSoftware, Planner, PlanningFlightSoftware
from tag.mission.mission import Mission, Scenario
from tag.mission.navigation import ColdStart, OrbitTracker
from tag.mission.recorder import FilterLog, MissionLog, Recording
from tag.mission.referee import Referee, RefereeInput, Score
from tag.mission.schedule import CommandSchedule
from tag.mission.sensors import GnssSensor, RangeBearingSensor, TrueSensor
from tag.mission.world import CarriedOutManoeuvre

__all__ = [
    "CarriedOutManoeuvre",
    "Clock",
    "ColdStart",
    "CommandSchedule",
    "Estimate",
    "FilterLog",
    "FlightSoftware",
    "FlightSoftwareInput",
    "FlightSoftwareOutput",
    "GnssSensor",
    "InitialKnowledge",
    "Measurement",
    "Mission",
    "MissionLog",
    "OpenLoopFlightSoftware",
    "OrbitTracker",
    "Planner",
    "PlanningFlightSoftware",
    "RangeBearingSensor",
    "Recording",
    "Referee",
    "RefereeInput",
    "Scenario",
    "Score",
    "TrueSensor",
    "UpdateRecord",
]
