"""What crosses the world / flight software boundary (ADR 0005), and the flight software protocol.

Every value here is a frozen dataclass whose arrays are read-only copies, so a flight software can't reach the
world's truth by reference, nor change what it handed over. In: the initial knowledge at reset and the
measurements (each with its time of validity) at each wake (:class:`FlightSoftwareInput`). Out: the pending commanded manoeuvres and a report for the
recorder (:class:`FlightSoftwareOutput`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol

from numpy.typing import ArrayLike

from tag.filtering.kalman import UpdateOutcome
from tag.mission._frozen import F64, read_only
from tag.mission.clock import Clock
from tag.propagation import Manoeuvre, Satellite

__all__ = [
    "Estimate",
    "FlightSoftware",
    "FlightSoftwareInput",
    "FlightSoftwareOutput",
    "InitialKnowledge",
    "Measurement",
    "UpdateRecord",
]


def _freeze(obj: object, name: str, value: ArrayLike) -> None:
    object.__setattr__(obj, name, read_only(value))


@dataclass(frozen=True, eq=False)
class Measurement:
    """One sample of sensor ``sensor`` (its name), by ``observer`` of ``target``, taken at tick ``k`` (time ``t``,
    its time of validity) from the truth snapshot there. ``z`` is read-only. Compared by identity."""

    k: int
    t: float
    sensor: str
    observer: Satellite
    target: Satellite
    z: F64

    def __post_init__(self) -> None:
        _freeze(self, "z", self.z)


@dataclass(frozen=True, eq=False)
class InitialKnowledge:
    """An owner's starting estimate of ``target`` at tick ``k`` (time ``t``): state ``x`` (6,) and covariance ``P``
    (6, 6), drawn by the world from the truth at reset. Arrays read-only; compared by identity."""

    target: Satellite
    k: int
    t: float
    x: F64
    P: F64

    def __post_init__(self) -> None:
        _freeze(self, "x", self.x)
        _freeze(self, "P", self.P)


@dataclass(frozen=True, eq=False)
class Estimate:
    """A flight software's estimate of ``target`` with time of validity tick ``k`` (time ``t``): state ``x`` (6,),
    covariance ``P`` (6, 6), and its filter's lock-out counter ``unabsorbed_run`` after this wake. Arrays read-only;
    compared by identity."""

    target: Satellite
    k: int
    t: float
    x: F64
    P: F64
    unabsorbed_run: int

    def __post_init__(self) -> None:
        _freeze(self, "x", self.x)
        _freeze(self, "P", self.P)


@dataclass(frozen=True)
class UpdateRecord:
    """One measurement update of a flight software's filter on ``target``: the measurement's tick ``k`` and time
    ``t``, its sensor's name, what the update did, and its normalized innovation squared ``nis`` (yᵀS⁻¹y, NaN when
    skipped)."""

    target: Satellite
    k: int
    t: float
    sensor: str
    outcome: UpdateOutcome
    nis: float


@dataclass(frozen=True)
class FlightSoftwareInput:
    """What a flight software gets at a wake: the tick ``k`` and time ``t`` of the wake, and the measurements its
    satellite received since its last wake, in time order (same-tick samples in the declared sensor order)."""

    k: int
    t: float
    measurements: tuple[Measurement, ...]


@dataclass(frozen=True)
class FlightSoftwareOutput:
    """What a flight software returns from a wake: the full list of its pending commanded manoeuvres (ECI, in time
    order, after the wake and at most one per base tick; replacing what the world holds for its satellite, so an
    empty list cancels them all), and its report for the recorder: estimates (each at its
    time of validity) and the updates made this wake."""

    commands: tuple[Manoeuvre, ...] = ()
    estimates: tuple[Estimate, ...] = ()
    updates: tuple[UpdateRecord, ...] = field(default=())


class FlightSoftware(Protocol):
    """One satellite's decision-making. The mission calls :meth:`reset` once, then :meth:`step` on every tick that
    is a whole multiple of its wake period (never at tick 0). It never holds the world or any truth."""

    @property
    def satellite(self) -> Satellite:
        """The satellite it flies."""
        ...

    @property
    def wake_period(self) -> float:
        """Seconds between wakes, a whole multiple of the base tick."""
        ...

    def reset(self, clock: Clock, knowledge: Mapping[Satellite, InitialKnowledge]) -> None:
        """Start an episode: the mission's clock and the initial knowledge of each satellite it tracks (by target)."""
        ...

    def step(self, inputs: FlightSoftwareInput) -> FlightSoftwareOutput:
        """One wake."""
        ...
