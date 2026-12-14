"""The referee: scores and ends episodes from truth, outside every flight software (ADR 0005).

The mission calls :meth:`Referee.score` in phase 4 of every tick of the referee's :attr:`~Referee.scoring_period`
(every base tick when None) and of the last tick, after the commit, with a :class:`RefereeInput`: the truth snapshot
and what the loop added since the previous score (the manoeuvres carried out, the flight software reports). Scoring
ticks are never skipped, so the scores are the same with idle-tick skipping on or off; a coarse period keeps the
skipping's speed (e.g. an RL referee scoring once per decision). The referee gets these rather than the mission log
because the log can be thinned or switched off without changing the run (ADR 0005). It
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
from tag.mission.world import CarriedOutManoeuvre
from tag.propagation import Satellite

__all__ = ["Referee", "RefereeInput", "Score"]

_EMPTY: Mapping = MappingProxyType({})


@dataclass(frozen=True, eq=False)
class RefereeInput:
    """What the referee sees at scoring tick ``k`` (time ``t``), covering (k_from, k] since the previous score at
    ``k_from`` (more than one tick back with a coarse scoring period, so a referee scoring a rate weights it by the
    ticks covered): the ``satellites`` in world order, their ``truth`` (S, 6) ECI at t_k (read-only), the
    manoeuvres carried out in (k_from, k] (:class:`~tag.mission.world.CarriedOutManoeuvre`) in time order, and the reports of
    every flight software wake in (k_from, k] (by satellite, in time order)."""

    k: int
    t: float
    k_from: int
    satellites: tuple[Satellite, ...]
    truth: F64
    executed: tuple[CarriedOutManoeuvre, ...]
    outputs: Mapping[Satellite, tuple[FlightSoftwareOutput, ...]]


@dataclass(frozen=True)
class Score:
    """Per satellite: ``rewards``, ``terminations`` (the episode has ended for it, e.g. a collision) and
    ``truncations`` (stopped from outside, e.g. at ``t_max``). A referee may leave satellites out; the mission's score
    has every satellite."""

    rewards: Mapping[Satellite, float] = field(default=_EMPTY)
    terminations: Mapping[Satellite, bool] = field(default=_EMPTY)
    truncations: Mapping[Satellite, bool] = field(default=_EMPTY)


class Referee(Protocol):
    """Scores a mission from truth. :meth:`reset` once per episode, then :meth:`score` on every scoring tick."""

    @property
    def scoring_period(self) -> float | None:
        """Seconds between scores, a whole multiple of the base tick; None scores every base tick."""
        ...

    def reset(self, clock: Clock, satellites: tuple[Satellite, ...], truth: F64) -> None:
        """Start an episode: the clock, the satellites in world order and their truth (S, 6) at tick 0."""
        ...

    def score(self, inputs: RefereeInput) -> Score:
        """Score the ticks (k_from, k]."""
        ...
