"""The PettingZoo Parallel RL adapter (#84): one env step runs the mission to the next decision wake, each action goes
to one flight software, rewards come from the referee, and a policy never receives truth."""

import subprocess
import sys
from datetime import UTC, datetime

import numpy as np
import pytest

pytest.importorskip("pettingzoo")

from pettingzoo.test import parallel_api_test

from tag.filtering.models import make_orbit_model
from tag.mission import (
    Clock,
    GnssSensor,
    OpenLoopFlightSoftware,
    RefereeInput,
    Scenario,
    Score,
)
from tag.mission.rl import DeltaVFlightSoftware, MissionEnv
from tag.propagation import Satellite, TwoBodyOrbit, keplerian_to_cartesian, vector_from_ric

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
CHIEF, DEPUTY, THIRD = Satellite("chief"), Satellite("deputy"), Satellite("third")
STATES = {
    CHIEF: keplerian_to_cartesian([6878.0, 0.01, np.radians(51.6), 0.3, 1.0, 0.5]),
    DEPUTY: keplerian_to_cartesian([6878.5, 0.0101, np.radians(51.6), 0.3, 1.0, 0.4995]),
    THIRD: keplerian_to_cartesian([7000.0, 0.001, np.radians(97.8), 1.2, 0.0, 2.0]),
}
ACCEL_PSD = 1e-11  # km^2/s^3
P0 = np.diag([0.1**2] * 3 + [1e-4**2] * 3)


def _gnss(sat: Satellite) -> GnssSensor:
    return GnssSensor(f"gnss {sat.name}", sat, period=5.0, std=0.01)


def _scenario(states=STATES, t_max: float = 300.0) -> Scenario:
    return Scenario(
        epoch=EPOCH,
        base_tick=1.0,
        t_max=t_max,
        initial_states=states,
        accel_psd=ACCEL_PSD,
        sensors=tuple(_gnss(sat) for sat in states),
        initial_knowledge={(sat, sat): P0 for sat in states},
    )


def _policy(sat: Satellite, decision_period: float = 30.0, wake_period: float = 10.0) -> DeltaVFlightSoftware:
    model = make_orbit_model(10.0, ACCEL_PSD, 0.01)
    sensors = {_gnss(sat).name: _gnss(sat).assumed_model()}
    return DeltaVFlightSoftware(sat, wake_period, model, sensors, decision_period=decision_period, max_dv=1e-3)


def _coasting(sat: Satellite) -> OpenLoopFlightSoftware:
    model = make_orbit_model(10.0, ACCEL_PSD, 0.01)
    return OpenLoopFlightSoftware(sat, 10.0, model, {_gnss(sat).name: _gnss(sat).assumed_model()})


class RangeReferee:
    """Rewards each policy with minus the true chief-deputy range (km), every base tick."""

    scoring_period = None

    def reset(self, clock: Clock, satellites: tuple[Satellite, ...], truth: np.ndarray) -> None:
        pass

    def score(self, inputs: RefereeInput) -> Score:
        i, j = inputs.satellites.index(CHIEF), inputs.satellites.index(DEPUTY)
        distance = float(np.linalg.norm(inputs.truth[i, :3] - inputs.truth[j, :3]))
        return Score(rewards={CHIEF: -distance, DEPUTY: -distance})


def test_parallel_api_test_passes():
    env = MissionEnv(_scenario(), [_policy(CHIEF), _policy(DEPUTY), _coasting(THIRD)], referee=RangeReferee(), seed=0)
    parallel_api_test(env, num_cycles=20)


def test_agents_are_the_policy_driven_flight_software_named_by_satellite():
    env = MissionEnv(_scenario(), [_coasting(THIRD), _policy(DEPUTY), _policy(CHIEF)])
    assert env.possible_agents == ["deputy", "chief"]
    observations, infos = env.reset(seed=1)
    assert env.agents == ["deputy", "chief"]
    assert set(observations) == set(infos) == {"deputy", "chief"}
    for agent in env.agents:
        assert env.observation_space(agent).contains(observations[agent])


def test_a_step_runs_the_mission_to_the_next_decision_wake_and_t_max_truncates():
    env = MissionEnv(_scenario(t_max=100.0), [_policy(CHIEF)], seed=2)
    env.reset()
    ticks = []
    while env.agents:
        _, rewards, terminations, truncations, _ = env.step({"chief": np.zeros(3)})
        ticks.append(env.mission.world.k)
        assert rewards == {"chief": 0.0} and terminations == {"chief": False}
    assert ticks == [30, 60, 90, 100]  # the last step stops at t_max, a truncation
    assert truncations == {"chief": True}


def test_rewards_are_the_referees_summed_over_the_ticks_of_a_step():
    class Constant:
        scoring_period = 30.0  # once per decision

        def reset(self, clock, satellites, truth) -> None:
            pass

        def score(self, inputs: RefereeInput) -> Score:
            return Score(rewards={CHIEF: 0.5 * (inputs.k - inputs.k_from)})  # 0.5 per tick covered

    env = MissionEnv(_scenario(), [_policy(CHIEF)], referee=Constant(), seed=3)
    env.reset()
    _, rewards, *_ = env.step({"chief": np.zeros(3)})
    assert rewards == {"chief": 15.0}


def test_a_terminated_agent_is_removed_and_gets_no_more_actions():
    class EndDeputy:
        scoring_period = None

        def reset(self, clock, satellites, truth) -> None:
            pass

        def score(self, inputs: RefereeInput) -> Score:
            return Score(terminations={DEPUTY: inputs.k >= 40})

    env = MissionEnv(_scenario(), [_policy(CHIEF), _policy(DEPUTY)], referee=EndDeputy(), seed=4)
    env.reset()
    _, _, terminations, _, _ = env.step({"chief": np.zeros(3), "deputy": np.zeros(3)})
    assert terminations == {"chief": False, "deputy": False}
    _, _, terminations, _, _ = env.step({"chief": np.zeros(3), "deputy": np.zeros(3)})
    assert terminations == {"chief": False, "deputy": True}
    assert env.agents == ["chief"]
    observations, *_ = env.step({"chief": np.zeros(3)})
    assert set(observations) == {"chief"}


def test_an_action_is_a_ric_delta_v_burned_at_the_next_base_tick_pointed_with_the_estimate():
    env = MissionEnv(_scenario(), [_policy(CHIEF)], seed=5, recording="full")
    env.reset()
    env.step({"chief": np.zeros(3)})  # no burn
    env.step({"chief": np.array([0.0, 5e-4, 0.0])})
    env.step({"chief": np.array([0.0, 0.0, 2e-3])})  # clipped to max_dv
    log = env.mission.recorder.log()
    first, second = log.commanded[CHIEF]
    assert first.t == 31.0 and second.t == 61.0
    np.testing.assert_allclose(np.linalg.norm(first.dv), 5e-4, rtol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(second.dv), 1e-3, rtol=1e-12)
    # Pointed with the flight software's own estimate at the decision wake (t = 30 s), not the truth.
    estimate = log.estimates[(CHIEF, CHIEF)]
    row = int(np.flatnonzero(log.t == 30.0)[0])
    pre_burn = TwoBodyOrbit(estimate.eci_states[row]).propagate(1.0)
    np.testing.assert_allclose(first.dv, vector_from_ric(pre_burn, [0.0, 5e-4, 0.0]), rtol=1e-12, atol=1e-18)


@pytest.mark.parametrize("action", [np.zeros(2), np.array([np.nan, 0.0, 0.0])])
def test_a_malformed_action_is_a_value_error(action):
    env = MissionEnv(_scenario(), [_policy(CHIEF)], seed=6)
    env.reset()
    with pytest.raises(ValueError, match="chief's action"):
        env.step({"chief": action})


def test_different_decision_periods_are_a_value_error():
    with pytest.raises(ValueError, match=r"one decision period.*chief.*30\.0 s.*deputy.*60\.0 s"):
        MissionEnv(_scenario(), [_policy(CHIEF, 30.0), _policy(DEPUTY, 60.0)])


@pytest.mark.parametrize(
    ("decision_period", "wake_period", "message"),
    [(25.0, 10.0, r"decision period of chief = 25\.0 s .* wake period 10\.0 s"), (2.5, 2.5, r"base tick")],
)
def test_a_decision_period_off_the_wakes_is_a_value_error(decision_period, wake_period, message):
    with pytest.raises(ValueError, match=message):
        MissionEnv(_scenario(), [_policy(CHIEF, decision_period, wake_period)])


def test_no_policy_driven_flight_software_is_a_value_error():
    with pytest.raises(ValueError, match="no policy-driven flight software"):
        MissionEnv(_scenario(), [_coasting(CHIEF)])


def test_a_policy_never_receives_truth_only_its_reward():
    """Moving the other satellite's truth changes the chief's reward but nothing else the chief's policy gets."""

    def episode(deputy_state):
        states = dict(STATES) | {DEPUTY: deputy_state}
        env = MissionEnv(_scenario(states), [_policy(CHIEF)], referee=RangeReferee(), seed=7, recording="full")
        observations, infos = env.reset()
        got = [(observations, infos)]
        rewards = []
        rng = np.random.default_rng(0)
        while env.agents:
            observations, reward, terminations, truncations, infos = env.step({"chief": rng.uniform(-1e-3, 1e-3, 3)})
            got.append((observations, infos, terminations, truncations))
            rewards.append(reward["chief"])
        return env, got, rewards

    env, got, rewards = episode(STATES[DEPUTY])
    _, got_moved, rewards_moved = episode(STATES[DEPUTY] + np.array([5.0, -3.0, 1.0, 1e-3, 0.0, -2e-3]))
    assert not np.allclose(rewards, rewards_moved, atol=1.0)
    for a, b in zip(got, got_moved, strict=True):
        np.testing.assert_equal(a, b)
    # The observation is the flight software's estimate at the decision wake, never the truth.
    log = env.mission.recorder.log()
    row = int(np.flatnonzero(log.t == 300.0)[0])
    np.testing.assert_array_equal(got[-1][0]["chief"], log.estimates[(CHIEF, CHIEF)].eci_states[row])
    assert not np.allclose(got[-1][0]["chief"], log.truth[CHIEF].eci_states[row], rtol=0, atol=1e-6)
    assert got[0][1] == {"chief": {}}


def test_reset_with_a_seed_repeats_an_episode_and_without_one_draws_a_new_one():
    env = MissionEnv(_scenario(), [_policy(CHIEF)], seed=8)
    first, _ = env.reset(seed=11)
    again, _ = env.reset(seed=11)
    other, _ = env.reset()
    np.testing.assert_array_equal(first["chief"], again["chief"])
    assert not np.array_equal(first["chief"], other["chief"])


def test_the_mission_core_imports_without_pettingzoo():
    code = (
        "import sys; sys.modules['pettingzoo'] = None; sys.modules['gymnasium'] = None\n"
        "import tag.mission\n"
        "try:\n    import tag.mission.rl\nexcept ImportError as e:\n    print(e)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert "tag[rl]" in out
