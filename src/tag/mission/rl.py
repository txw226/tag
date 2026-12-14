"""The RL adapter: a PettingZoo Parallel environment over the mission (ADR 0005). Needs the ``rl`` extra
(``tag[rl]``, PettingZoo); the rest of :mod:`tag.mission` imports without it.

The agents are the policy-driven flight software (:class:`PolicyFlightSoftware`), named by satellite; any other
flight software in the mission (open-loop, scripted) flies along as part of the environment. Every policy-driven
flight software shares one decision period, a whole multiple of its wake period, so a decision always sees an
estimate made at that wake. :meth:`MissionEnv.reset` builds a new mission and returns each agent's observation at
tick 0 (from its initial knowledge); :meth:`MissionEnv.step` hands each action to its flight software, which turns
it into its full list of commanded manoeuvres (committed to the world before the mission moves on, all actions read
before any is committed), then runs the mission's ticks to the next decision wake. Observations and infos come from
the flight software only; truth reaches a policy only through its reward, the referee's
(:mod:`~tag.mission.referee`) rewards summed over the step's scoring ticks (declare a scoring period of the
decision period to score once per step and keep idle-tick skipping fast). A termination from the referee at any tick of
the step ends that agent's episode (its flight software flies on without actions); reaching ``t_max`` truncates every
agent.

The action space of :class:`DeltaVFlightSoftware`, the one policy-driven flight software here: a RIC Δv (3,) in
km/s, each component in [-``max_dv``, ``max_dv``] (clipped), burned at the next base tick after the decision and
pointed with the flight software's own estimate; zero is no burn. Its observation is its own estimated ECI state
(6,) at the decision wake.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Protocol, runtime_checkable

import numpy as np

try:
    import gymnasium
    from pettingzoo import ParallelEnv
except ImportError as error:  # pragma: no cover - exercised in a subprocess
    raise ImportError("tag.mission.rl needs PettingZoo: install tag[rl] (uv sync --extra rl)") from error

from tag.filtering.kalman.extended import MeasurementModel
from tag.filtering.models import OrbitModel
from tag.mission._frozen import F64, read_only
from tag.mission.boundary import FlightSoftware
from tag.mission.clock import Clock
from tag.mission.flight_software import OpenLoopFlightSoftware
from tag.mission.mission import Mission, Scenario
from tag.mission.recorder import Recording
from tag.mission.referee import Referee, RefereeInput, Score
from tag.propagation import Manoeuvre, Satellite

__all__ = ["DeltaVFlightSoftware", "MissionEnv", "PolicyFlightSoftware"]


@runtime_checkable
class PolicyFlightSoftware(FlightSoftware, Protocol):
    """A flight software driven by a policy: on top of :class:`~tag.mission.boundary.FlightSoftware`, its decision
    period, its observation and action spaces (the same objects every call), :meth:`observe` and :meth:`act`."""

    @property
    def decision_period(self) -> float:
        """Seconds between decisions, a whole multiple of the wake period."""
        ...

    @property
    def observation_space(self) -> gymnasium.Space: ...

    @property
    def action_space(self) -> gymnasium.Space: ...

    def observe(self) -> Any:
        """The observation at the current decision wake, from what the flight software knows (never truth)."""
        ...

    def act(self, k: int, action: Any) -> tuple[Manoeuvre, ...]:
        """Take ``action`` at decision tick ``k``: the full list of pending commanded manoeuvres after it (ECI,
        after tick k, as :class:`~tag.mission.boundary.FlightSoftwareOutput`'s ``commands``). Raises
        ``ValueError`` for a malformed action."""
        ...


class DeltaVFlightSoftware(OpenLoopFlightSoftware):
    """An :class:`~tag.mission.flight_software.OpenLoopFlightSoftware` (its own orbit EKF on itself, a command
    schedule) whose guidance is a policy: every ``decision_period`` seconds an action, a RIC Δv (3,) in km/s with
    each component clipped to [-``max_dv``, ``max_dv``], is queued at the next base tick (zero: nothing queued).
    Observation: its estimated ECI state (6,). Starts from initial knowledge (no cold start)."""

    def __init__(
        self,
        satellite: Satellite,
        wake_period: float,
        model: OrbitModel,
        sensors: Mapping[str, MeasurementModel],
        *,
        decision_period: float,
        max_dv: float,
        max_consecutive_unabsorbed: int | None = None,
    ) -> None:
        if not (np.isfinite(max_dv) and max_dv > 0):
            raise ValueError(f"max_dv must be finite and > 0, got {max_dv}")
        super().__init__(satellite, wake_period, model, sensors, max_consecutive_unabsorbed=max_consecutive_unabsorbed)
        self._decision_period = float(decision_period)
        self.max_dv = float(max_dv)
        self._observation_space = gymnasium.spaces.Box(-np.inf, np.inf, shape=(6,), dtype=np.float64)
        self._action_space = gymnasium.spaces.Box(-self.max_dv, self.max_dv, shape=(3,), dtype=np.float64)

    @property
    def decision_period(self) -> float:
        return self._decision_period

    @property
    def observation_space(self) -> gymnasium.spaces.Box:
        return self._observation_space

    @property
    def action_space(self) -> gymnasium.spaces.Box:
        return self._action_space

    def observe(self) -> F64:
        ekf = self.tracker.filter
        assert ekf is not None, "reset before observing"
        return read_only(ekf.x)

    def act(self, k: int, action: Any) -> tuple[Manoeuvre, ...]:
        dv = np.asarray(action, dtype=float)
        if dv.shape != (3,) or not np.all(np.isfinite(dv)):
            raise ValueError(f"{self.satellite.name}'s action must be a finite RIC Δv (3,) in km/s, got {action!r}")
        dv = np.clip(dv, -self.max_dv, self.max_dv)
        ekf = self.tracker.filter
        assert ekf is not None, "reset before acting"
        schedule = self.schedule
        schedule.advance(k)
        if np.any(dv != 0.0):
            schedule.queue(Manoeuvre(schedule.clock.time(k + 1), dv, frame="ric"))
        # The decision tick is a wake (or tick 0), so the filter's estimate is valid at k.
        self._commanded = schedule.commands(ekf.x)
        return self._commanded


class _NoReferee:
    """Rewards 0 and no terminations: the mission still truncates at t_max. Scores only at ``t_max``, so it adds no
    ticks to the ones the mission lands on."""

    def __init__(self, t_max: float) -> None:
        self.scoring_period = t_max

    def reset(self, clock: Clock, satellites: tuple[Satellite, ...], truth: F64) -> None:
        pass

    def score(self, inputs: RefereeInput) -> Score:
        return Score()


class MissionEnv(ParallelEnv):
    """``scenario`` flown by ``flight_software``, the policy-driven ones being the agents (their satellites'
    names), scored by ``referee`` (none: every reward 0). ``seed`` seeds the episodes' random streams (each
    :meth:`reset` without a seed draws a new episode from it); ``recording`` and ``log_period`` go to the
    :class:`~tag.mission.mission.Mission` (off by default, for training; :attr:`mission` holds the current one).

    Raises ``ValueError`` without a policy-driven flight software, for decision periods that differ, or for one
    that isn't a whole multiple of the base tick and of its flight software's wake period (naming it).
    """

    metadata: ClassVar[dict[str, Any]] = {"name": "tag_mission_v0", "render_modes": []}

    def __init__(
        self,
        scenario: Scenario,
        flight_software: Sequence[FlightSoftware],
        referee: Referee | None = None,
        *,
        seed: int | None = None,
        recording: Recording = "off",
        log_period: float | None = None,
    ) -> None:
        self.scenario = scenario
        self.flight_software = tuple(flight_software)
        self.referee: Referee = _NoReferee(scenario.t_max) if referee is None else referee
        self.recording: Recording = recording
        self.log_period = log_period
        policies = [fsw for fsw in self.flight_software if isinstance(fsw, PolicyFlightSoftware)]
        if not policies:
            raise ValueError("no policy-driven flight software: the environment has no agents")
        periods = {fsw.satellite.name: fsw.decision_period for fsw in policies}
        if len(set(periods.values())) > 1:
            listed = ", ".join(f"{name} {period} s" for name, period in periods.items())
            raise ValueError(f"every policy-driven flight software must share one decision period, got {listed}")
        clock = Clock(scenario.epoch, scenario.base_tick, scenario.t_max)
        for fsw in policies:
            name = fsw.satellite.name
            decision = clock.ticks(fsw.decision_period, f"decision period of {name}")
            wake = clock.ticks(fsw.wake_period, f"wake period of {name}'s flight software")
            if decision % wake:
                raise ValueError(
                    f"decision period of {name} = {fsw.decision_period} s is not a whole multiple of its wake "
                    f"period {fsw.wake_period} s"
                )
        self._decision_ticks = decision
        self._decision_period = policies[0].decision_period
        self._policies = {fsw.satellite.name: fsw for fsw in policies}
        self.possible_agents = list(self._policies)
        self.agents: list[str] = []
        self._rng = np.random.default_rng(seed)
        self.mission: Mission | None = None

    def observation_space(self, agent: str) -> gymnasium.Space:
        """``agent``'s observation space: its flight software's, the same object every call (as PettingZoo needs)."""
        return self._policies[agent].observation_space

    def action_space(self, agent: str) -> gymnasium.Space:
        """``agent``'s action space: its flight software's, the same object every call."""
        return self._policies[agent].action_space

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        """A new episode (from ``seed`` if given); each agent's observation at tick 0 and an empty info."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.mission = Mission(
            self.scenario,
            self.flight_software,
            self._rng,
            log_period=self.log_period,
            decision_period=self._decision_period,
            referee=self.referee,
            recording=self.recording,
        )
        self.agents = list(self.possible_agents)
        return {a: self._policies[a].observe() for a in self.agents}, {a: {} for a in self.agents}

    def step(
        self, actions: Mapping[str, Any]
    ) -> tuple[dict[str, Any], dict[str, float], dict[str, bool], dict[str, bool], dict[str, dict[str, Any]]]:
        """Deliver ``actions`` (by live agent; a live agent left out decides nothing new) and run to the next
        decision wake or ``t_max``; observations, summed rewards, terminations, truncations and infos of the agents
        live before the step. Raises ``ValueError`` for an action of an agent that isn't live."""
        mission = self.mission
        if mission is None:
            raise RuntimeError("reset the environment before stepping")
        for agent in actions:
            if agent not in self.agents:
                raise ValueError(f"action for {agent!r}, which is not a live agent")
        k = mission.world.k
        # Read every decision, then commit them all (order independence).
        commands = {agent: self._policies[agent].act(k, action) for agent, action in actions.items()}
        for agent, listed in commands.items():
            mission.commit(self._policies[agent].satellite, listed)

        agents = self.agents
        satellites = {agent: self._policies[agent].satellite for agent in agents}
        rewards = dict.fromkeys(agents, 0.0)
        terminations = dict.fromkeys(agents, False)
        truncations = dict.fromkeys(agents, False)
        stop = min(k + self._decision_ticks, mission.clock.n_ticks)
        while mission.world.k < stop:
            score = mission.step()
            assert score is not None
            for agent, sat in satellites.items():
                rewards[agent] += score.rewards[sat]
                terminations[agent] |= score.terminations[sat]
                truncations[agent] |= score.truncations[sat]
        observations = {agent: self._policies[agent].observe() for agent in agents}
        infos: dict[str, dict[str, Any]] = {agent: {} for agent in agents}
        self.agents = [agent for agent in agents if not (terminations[agent] or truncations[agent])]
        return observations, rewards, terminations, truncations, infos
