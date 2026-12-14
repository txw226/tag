"""The referee: scores and ends episodes from truth, outside every flight software (ADR 0005).

The mission calls :meth:`Referee.score` in phase 4 of every tick it lands on (idle ticks it skips are not
scored, see ``k_from``), after the commit, with a :class:`RefereeInput`:
the truth snapshot and what this step added to the log (the manoeuvres carried out, the flight software reports). It
returns a :class:`Score` per satellite: reward, termination and truncation. The mission fills in what the referee
leaves out (reward 0, not terminated, not truncated) and reports reaching ``t_max`` as a truncation of every
satellite. Nothing a referee sees ever reaches a flight software; a policy gets only its reward.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Protocol

from tag.mission._frozen import F64
from tag.mission.boundary import FlightSoftwareOutput
from tag.mission.clock import Clock
from tag.propagation import Manoeuvre, Satellite

__all__ = ["Referee", "RefereeInput", "Score"]

_EMPTY: Mapping = MappingProxyType({})


@dataclass(frozen=True, eq=False)
class RefereeInput:
    """What the referee sees after tick ``k`` (time ``t``), the step from tick ``k_from`` (the previous score's; more
    than one tick back when the mission skipped idle ticks, so a referee scoring a rate weights it by the ticks
    covered, (k_from, k]): the ``satellites`` in world order, their ``truth`` (S, 6)
    ECI at t_k (read-only), the manoeuvres carried out in (k_from, k] as ``(satellite, commanded, executed)``, and the
    reports of the flight software that woke at k (by satellite)."""

    k: int
    t: float
    k_from: int
    satellites: tuple[Satellite, ...]
    truth: F64
    executed: tuple[tuple[Satellite, Manoeuvre, Manoeuvre], ...]
    outputs: Mapping[Satellite, FlightSoftwareOutput]


@dataclass(frozen=True)
class Score:
    """Per satellite: ``rewards``, ``terminations`` (the episode has ended for it, e.g. a collision) and
    ``truncations`` (stopped from outside, e.g. at ``t_max``). A referee may leave satellites out; the mission's score
    has every satellite."""

    rewards: Mapping[Satellite, float] = field(default=_EMPTY)
    terminations: Mapping[Satellite, bool] = field(default=_EMPTY)
    truncations: Mapping[Satellite, bool] = field(default=_EMPTY)


class Referee(Protocol):
    """Scores a mission from truth. :meth:`reset` once per episode, then :meth:`score` after every tick."""

    def reset(self, clock: Clock, satellites: tuple[Satellite, ...], truth: F64) -> None:
        """Start an episode: the clock, the satellites in world order and their truth (S, 6) at tick 0."""
        ...

    def score(self, inputs: RefereeInput) -> Score:
        """Score one tick."""
        ...
