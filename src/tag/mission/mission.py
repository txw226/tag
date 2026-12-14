"""The mission: a synchronous fixed-tick loop over one world and one flight software per satellite (ADR 0005).

One tick, k -> k + 1, in fixed phases:

1. execute: the world carries out the commanded manoeuvres in (t_k, t_{k+1}] at their exact times (with execution
   errors, if modelled) and steps every satellite's truth to t_{k+1};
2. measure: the sensors due at k + 1 measure the truth snapshot, and each measurement is buffered for its observer;
3. flight software: each one due at k + 1 steps on its buffered measurements; outputs are held back;
4. commit, score and record: the command lists go to the world, the referee (if any) scores from truth on its
   scoring ticks (:mod:`~tag.mission.referee`), and the recorder logs truth and reports.

Read-then-write: every flight software reads the same snapshot and nothing it returns is applied before phase 4,
so results don't depend on the order they run in. :meth:`Mission.run` is repeated :meth:`Mission.step`.

Idle-tick skipping: a tick where nothing happens (no sample, wake, burn, decision, score or log row) runs phase 1 only, so by
default :meth:`Mission.step` jumps straight to the next tick where something does, found by integer arithmetic on
the periods, and the world steps the truth through the skipped ticks with every tick's own noise kick, drawn
together. The results equal visiting every tick (``skip_idle=False``) bit for bit.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike

from tag.mission._frozen import read_only
from tag.mission.boundary import FlightSoftware, FlightSoftwareInput, FlightSoftwareOutput, Measurement
from tag.mission.clock import Clock
from tag.mission.recorder import MissionLog, Recorder, Recording
from tag.mission.referee import Referee, RefereeInput, Score
from tag.mission.sensors import TrueSensor
from tag.mission.world import World
from tag.propagation import EARTH_MU, ExecutionErrorModel, Manoeuvre, Satellite

__all__ = ["Mission", "Scenario"]

_NONE: Mapping[tuple[Satellite, Satellite], ArrayLike] = MappingProxyType({})


@dataclass(frozen=True)
class Scenario:
    """Everything the world needs to start: the calendar ``epoch`` (t = 0), the ``base_tick`` and ``t_max`` (s, a
    whole multiple of it), each satellite's ECI state at t = 0 (order kept), the truth's white-noise acceleration
    ``accel_psd`` (km^2/s^3 per axis), the true ``sensors``, and ``initial_knowledge``: the covariance (6, 6) of
    each (owner, target) initial knowledge the world draws at reset. ``execution_error`` is the true scatter of every
    executed manoeuvre about its command (None, the default: executed exactly as commanded)."""

    epoch: datetime
    base_tick: float
    t_max: float
    initial_states: Mapping[Satellite, ArrayLike]
    accel_psd: float
    sensors: Sequence[TrueSensor] = ()
    initial_knowledge: Mapping[tuple[Satellite, Satellite], ArrayLike] = field(default=_NONE)
    mu: float = EARTH_MU
    execution_error: ExecutionErrorModel | None = None


class Mission:
    """``scenario`` flown by ``flight_software`` (at most one per satellite; a satellite without one just coasts),
    with every random stream rooted in a child of ``rng``. The log grid is every ``log_period`` seconds (default:
    the greatest common period of the flight software wakes, else the base tick). With ``skip_idle`` (the
    default) each :meth:`step` jumps to the next tick where something happens; without, it advances one tick.
    ``decision_period`` (s) marks the ticks where a decision is taken from outside between steps (the RL adapter's),
    which are never skipped. ``referee`` scores every tick of its scoring period (every base tick by
    default) and the last, whether or not idle ticks are skipped (scoring ticks are never skipped); :meth:`step`
    returns its :class:`~tag.mission.referee.Score` there and an empty one on the other ticks it lands on. ``recording`` is
    ``"full"``, ``"thin"`` (truth and manoeuvres only) or ``"off"`` (an empty log), for training; neither changes the
    run.

    Construction resets the episode: the world draws each initial knowledge and hands it to its owner's flight
    software. Raises ``ValueError`` for a period that isn't a whole multiple of the base tick (naming it), two
    flight software for one satellite, or one for (or knowledge about) a satellite not in the scenario.
    """

    def __init__(
        self,
        scenario: Scenario,
        flight_software: Sequence[FlightSoftware],
        rng: np.random.Generator,
        *,
        log_period: float | None = None,
        skip_idle: bool = True,
        decision_period: float | None = None,
        referee: Referee | None = None,
        recording: Recording = "full",
    ) -> None:
        self.clock = clock = Clock(scenario.epoch, scenario.base_tick, scenario.t_max)
        seed = rng.spawn(1)[0].bit_generator.seed_seq
        assert isinstance(seed, np.random.SeedSequence)
        self.world = world = World(
            clock,
            scenario.initial_states,
            scenario.accel_psd,
            scenario.sensors,
            seed,
            scenario.mu,
            scenario.execution_error,
        )
        self.flight_software = tuple(flight_software)
        owners = [fsw.satellite for fsw in self.flight_software]
        for fsw in self.flight_software:
            if fsw.satellite not in world.satellites:
                raise ValueError(f"flight software for {fsw.satellite!r}, which is not in the scenario")
            if owners.count(fsw.satellite) > 1:
                raise ValueError(f"more than one flight software for {fsw.satellite!r}")
        self._wake_ticks = [
            clock.ticks(fsw.wake_period, f"wake period of {fsw.satellite.name}'s flight software")
            for fsw in self.flight_software
        ]
        if log_period is None:
            log_ticks = math.gcd(*self._wake_ticks) if self._wake_ticks else 1
        else:
            log_ticks = clock.ticks(log_period, "log_period")
        self.recorder = Recorder(clock, world.satellites, log_ticks, recording)
        self.referee = referee
        self._skip_idle = skip_idle
        # Every loop period in ticks; the next event is the first multiple of one, or the world's next sample/burn.
        self._event_ticks = [*self._wake_ticks, log_ticks]
        if decision_period is not None:
            self._event_ticks.append(clock.ticks(decision_period, "decision_period"))
        self._scoring_ticks = 1
        if referee is not None and referee.scoring_period is not None:
            self._scoring_ticks = clock.ticks(referee.scoring_period, "scoring period of the referee")
        if referee is not None:
            self._event_ticks.append(self._scoring_ticks)
        # What the loop added since the referee last scored (at tick self._k_scored).
        self._k_scored = 0
        self._executed: list[tuple[Satellite, Manoeuvre, Manoeuvre]] = []
        self._outputs: dict[Satellite, list[FlightSoftwareOutput]] = {}
        self._buffers: dict[Satellite, list[Measurement]] = {sat: [] for sat in owners}

        knowledge: dict[Satellite, dict] = {sat: {} for sat in owners}
        for (owner, target), covariance in scenario.initial_knowledge.items():
            drawn = world.initial_knowledge(owner, target, covariance)
            if owner in knowledge:
                knowledge[owner][target] = drawn
        for fsw in self.flight_software:
            fsw.reset(clock, MappingProxyType(knowledge[fsw.satellite]))
        self.recorder.record_truth(0, world.states)
        if referee is not None:
            referee.reset(clock, world.satellites, read_only(world.states))

    @property
    def done(self) -> bool:
        """Whether the last tick has been reached."""
        return self.world.k >= self.clock.n_ticks

    def _next_event_tick(self) -> int:
        """The first tick after the current one where something happens (at the latest the last tick)."""
        k = self.world.k
        ticks = [(k // every + 1) * every for every in self._event_ticks]
        world_tick = self.world.next_event_tick()
        if world_tick is not None:
            ticks.append(world_tick)
        return min(self.clock.n_ticks, *ticks)

    def step(self) -> Score | None:
        """Advance to the next tick where something happens, through the idle ticks before it (one tick, k -> k + 1,
        without ``skip_idle``); the referee's score there (empty off its scoring ticks), with every satellite
        (reward 0 and not ended unless the referee says so, every one truncated on the last tick), or None without a
        referee. Raises ``RuntimeError``
        past the last tick."""
        if self.done:
            raise RuntimeError(f"the mission ended at t = {self.clock.time(self.clock.n_ticks)} s")
        world = self.world
        # 1. execute (through the idle ticks)
        ticks = self._next_event_tick() - world.k if self._skip_idle else 1
        carried_out = world.advance(ticks)
        for satellite, commanded, executed in carried_out:
            self.recorder.record_manoeuvre(satellite, commanded, executed)
        k, t = world.k, self.clock.time(world.k)
        # 2. measure
        for measurement in world.measure():
            if measurement.observer in self._buffers:
                self._buffers[measurement.observer].append(measurement)
        # 3. flight software, reading only; outputs held back
        outputs: list[tuple[FlightSoftware, FlightSoftwareOutput]] = []
        for fsw, every in zip(self.flight_software, self._wake_ticks, strict=True):
            if k % every == 0:
                buffer = self._buffers[fsw.satellite]
                outputs.append((fsw, fsw.step(FlightSoftwareInput(k=k, t=t, measurements=tuple(buffer)))))
                buffer.clear()
        # 4. commit, score and record
        for fsw, output in outputs:
            world.set_commands(fsw.satellite, output.commands)
        score = None if self.referee is None else self._score(k, t, carried_out, outputs)
        self.recorder.record_truth(k, world.states)
        for fsw, output in outputs:
            self.recorder.record_output(fsw.satellite, output)
        return score

    def _score(
        self,
        k: int,
        t: float,
        carried_out: tuple[tuple[Satellite, Manoeuvre, Manoeuvre], ...],
        outputs: list[tuple[FlightSoftware, FlightSoftwareOutput]],
    ) -> Score:
        """The referee's score at a scoring tick (or the last), else an empty one; what this step added is kept for
        the next scoring tick either way, so scores don't depend on which ticks the mission lands on."""
        assert self.referee is not None
        self._executed += carried_out
        for fsw, output in outputs:
            self._outputs.setdefault(fsw.satellite, []).append(output)
        last = self.done
        satellites = self.world.satellites
        score = Score()
        if last or k % self._scoring_ticks == 0:
            inputs = RefereeInput(
                k=k,
                t=t,
                k_from=self._k_scored,
                satellites=satellites,
                truth=read_only(self.world.states),  # a snapshot: the world's view moves on
                executed=tuple(self._executed),
                outputs=MappingProxyType({sat: tuple(outs) for sat, outs in self._outputs.items()}),
            )
            score = self.referee.score(inputs)
            self._k_scored, self._executed, self._outputs = k, [], {}
        return Score(
            rewards={sat: float(score.rewards.get(sat, 0.0)) for sat in satellites},
            terminations={sat: bool(score.terminations.get(sat, False)) for sat in satellites},
            truncations={sat: last or bool(score.truncations.get(sat, False)) for sat in satellites},
        )

    def commit(self, satellite: Satellite, commands: Sequence[Manoeuvre]) -> None:
        """Hand ``satellite``'s full pending command list to the world between ticks, as phase 4 does (same rules,
        ``ValueError``): for a decision taken at the current tick after it, e.g. an action from the RL adapter. Read
        every decision of the tick before committing any, to keep results independent of order."""
        self.world.set_commands(satellite, commands)

    def run(self) -> MissionLog:
        """Step to the last tick; the mission log."""
        while not self.done:
            self.step()
        return self.recorder.log()
