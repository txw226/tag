"""The referee and recording switches (#84): scoring from truth outside every flight software, t_max as a truncation,
and recording turned thin or off without changing the run."""

from datetime import UTC, datetime

import numpy as np
import pytest

from tag.filtering.models import make_orbit_model
from tag.mission import (
    Clock,
    GnssSensor,
    Mission,
    OpenLoopFlightSoftware,
    RefereeInput,
    Scenario,
    Score,
)
from tag.propagation import Manoeuvre, Satellite, keplerian_to_cartesian

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
CHIEF, DEPUTY = Satellite("chief"), Satellite("deputy")
STATES = {
    CHIEF: keplerian_to_cartesian([6878.0, 0.01, np.radians(51.6), 0.3, 1.0, 0.5]),
    DEPUTY: keplerian_to_cartesian([6878.5, 0.0101, np.radians(51.6), 0.3, 1.0, 0.4995]),
}
ACCEL_PSD = 1e-11  # km^2/s^3
P0 = np.diag([0.1**2] * 3 + [1e-4**2] * 3)


def _scenario(t_max: float = 60.0) -> Scenario:
    return Scenario(
        epoch=EPOCH,
        base_tick=1.0,
        t_max=t_max,
        initial_states=STATES,
        accel_psd=ACCEL_PSD,
        sensors=tuple(GnssSensor(f"gnss {s.name}", s, period=5.0, std=0.01) for s in STATES),
        initial_knowledge={(s, s): P0 for s in STATES},
    )


def _flight_software(sat: Satellite, manoeuvres=()) -> OpenLoopFlightSoftware:
    model = make_orbit_model(10.0, ACCEL_PSD, 0.01)
    sensors = {f"gnss {sat.name}": GnssSensor(f"gnss {sat.name}", sat, 5.0, 0.01).assumed_model()}
    return OpenLoopFlightSoftware(sat, 10.0, model, sensors, manoeuvres=manoeuvres)


class RangeReferee:
    """Rewards each satellite with minus the true chief-deputy range (km); terminates the deputy within ``within``."""

    def __init__(self, within: float = 0.0, scoring_period: float | None = None) -> None:
        self.within = within
        self.scoring_period = scoring_period
        self.inputs: list[RefereeInput] = []
        self.reset_truth: np.ndarray | None = None

    def reset(self, clock: Clock, satellites: tuple[Satellite, ...], truth: np.ndarray) -> None:
        self.inputs = []
        self.reset_truth = np.array(truth)

    def score(self, inputs: RefereeInput) -> Score:
        self.inputs.append(inputs)
        i, j = inputs.satellites.index(CHIEF), inputs.satellites.index(DEPUTY)
        distance = float(np.linalg.norm(inputs.truth[i, :3] - inputs.truth[j, :3]))
        return Score(
            rewards={CHIEF: -distance, DEPUTY: -distance},
            terminations={DEPUTY: distance < self.within},
        )


def test_the_referee_scores_every_tick_from_truth_and_t_max_is_a_truncation():
    referee = RangeReferee()
    mission = Mission(
        _scenario(), [_flight_software(CHIEF)], np.random.default_rng(1), referee=referee, skip_idle=False
    )
    np.testing.assert_array_equal(referee.reset_truth, mission.world.states)
    scores = []
    while not mission.done:
        scores.append(mission.step())
    assert len(scores) == len(referee.inputs) == 60
    for k, (score, inputs) in enumerate(zip(scores, referee.inputs, strict=True), start=1):
        assert (inputs.k, inputs.t) == (k, float(k))
        assert score is not None
        # Every satellite gets a reward, termination and truncation; missing ones default to 0 / False.
        truth = inputs.truth
        expected = -np.linalg.norm(truth[0, :3] - truth[1, :3])
        assert score.rewards == {CHIEF: expected, DEPUTY: expected}
        assert score.terminations == {CHIEF: False, DEPUTY: False}
        assert score.truncations == {CHIEF: k == 60, DEPUTY: k == 60}
    # The truth it saw is the world's (the log's) truth, read-only.
    log = mission.recorder.log()
    np.testing.assert_array_equal(referee.inputs[-1].truth[0], log.truth[CHIEF].eci_states[-1])
    assert not referee.inputs[-1].truth.flags.writeable


def _scored(skip_idle: bool, scoring_period: float | None, seed: int = 1):
    referee = RangeReferee(scoring_period=scoring_period)
    manoeuvres = [Manoeuvre(23.5, [0.0, 1e-3, 0.0])]
    fsw = [_flight_software(CHIEF, manoeuvres=manoeuvres), _flight_software(DEPUTY)]
    mission = Mission(_scenario(), fsw, np.random.default_rng(seed), referee=referee, skip_idle=skip_idle)
    scores = []
    while not mission.done:
        score = mission.step()
        scores.append((mission.world.k, score))
    return referee, scores


def _summary(referee: RangeReferee) -> list:
    return [
        (
            i.k,
            i.k_from,
            i.truth.tolist(),
            [(sat, c.t, e.dv.tolist()) for sat, c, e in i.executed],
            {sat: [o.estimates[0].k for o in outs] for sat, outs in i.outputs.items()},
        )
        for i in referee.inputs
    ]


@pytest.mark.parametrize("scoring_period", [None, 1.0, 7.0, 30.0])
def test_the_referee_scores_identically_with_idle_tick_skipping_on_and_off(scoring_period):
    on, on_scores = _scored(True, scoring_period)
    off, off_scores = _scored(False, scoring_period)
    assert _summary(on) == _summary(off)
    scored = [i.k for i in on.inputs]
    for scores in (on_scores, off_scores):
        # Only the scored ticks carry rewards, so rewards summed over any run of steps agree too.
        assert [k for k, s in scores if s is not None and any(s.rewards.values())] == scored


def test_by_default_the_referee_scores_every_base_tick_even_when_idle_ticks_are_skipped():
    referee, _ = _scored(True, None)
    assert [i.k for i in referee.inputs] == list(range(1, 61))
    assert [i.k_from for i in referee.inputs] == list(range(60))


def test_a_coarse_scoring_period_scores_its_ticks_and_the_last_covering_the_ticks_since_the_previous_score():
    referee, scores = _scored(True, 7.0)
    assert [i.k for i in referee.inputs] == [7, 14, 21, 28, 35, 42, 49, 56, 60]
    assert [i.k_from for i in referee.inputs] == [0, 7, 14, 21, 28, 35, 42, 49, 56]
    # What the loop added in (k_from, k]: the burn at 23.5 s, and the reports of every wake in the period.
    assert [[c.t for _, c, _ in i.executed] for i in referee.inputs] == [[], [], [], [23.5], [], [], [], [], []]
    assert [[o.estimates[0].k for o in i.outputs.get(CHIEF, ())] for i in referee.inputs] == [
        [],
        [10],
        [20],
        [],
        [30],
        [40],
        [],
        [50],
        [60],
    ]
    # A tick the mission lands on without scoring (a GNSS sample, a wake) has an empty score: reward 0.
    landed = {k: s for k, s in scores}
    assert landed[5] == Score(
        rewards={CHIEF: 0.0, DEPUTY: 0.0},
        terminations={CHIEF: False, DEPUTY: False},
        truncations={CHIEF: False, DEPUTY: False},
    )
    assert landed[60].truncations == {CHIEF: True, DEPUTY: True}


def test_a_bad_scoring_period_is_a_value_error():
    with pytest.raises(ValueError, match="scoring period"):
        Mission(_scenario(), [], np.random.default_rng(0), referee=RangeReferee(scoring_period=1.5))


def test_a_decision_period_is_never_skipped():
    referee = RangeReferee(scoring_period=60.0)
    mission = Mission(_scenario(), [], np.random.default_rng(1), referee=referee, decision_period=7.0, log_period=30.0)
    landed = []
    while not mission.done:
        mission.step()
        landed.append(mission.world.k)
    assert landed == [5, 7, 10, 14, 15, 20, 21, 25, 28, 30, 35, 40, 42, 45, 49, 50, 55, 56, 60]


def test_the_referee_sees_this_ticks_executed_manoeuvres_and_flight_software_reports():
    burn = Manoeuvre(25.0, [0.0, 1e-3, 0.0])
    referee = RangeReferee()
    fsw = _flight_software(CHIEF, manoeuvres=[burn])
    Mission(_scenario(), [fsw], np.random.default_rng(2), referee=referee).run()
    executed = {i.k: i.executed for i in referee.inputs if i.executed}
    assert list(executed) == [25]
    ((sat, commanded, done),) = executed[25]
    assert sat == CHIEF and commanded.t == done.t == 25.0
    woke = [i.k for i in referee.inputs if CHIEF in i.outputs]
    assert woke == list(range(10, 61, 10))
    assert all([o.estimates[0].k for o in i.outputs[CHIEF]] == [i.k] for i in referee.inputs if CHIEF in i.outputs)


def test_terminations_come_from_the_referee():
    referee = RangeReferee(within=1e9)  # always within: the deputy terminates at once
    mission = Mission(_scenario(), [], np.random.default_rng(3), referee=referee)
    score = mission.step()
    assert score is not None
    assert score.terminations == {CHIEF: False, DEPUTY: True}


def test_without_a_referee_step_returns_none():
    mission = Mission(_scenario(), [], np.random.default_rng(3))
    assert mission.step() is None


def _run(recording, referee=None):
    fsw = [_flight_software(CHIEF, manoeuvres=[Manoeuvre(25.0, [0.0, 1e-3, 0.0])]), _flight_software(DEPUTY)]
    mission = Mission(_scenario(), fsw, np.random.default_rng(4), referee=referee, recording=recording)
    log = mission.run()
    return mission, log


def test_recording_thin_keeps_truth_and_manoeuvres_only_and_doesnt_change_the_run():
    full_referee, thin_referee = RangeReferee(), RangeReferee()
    full_mission, full = _run("full", full_referee)
    thin_mission, thin = _run("thin", thin_referee)
    np.testing.assert_array_equal(thin.t, full.t)
    for sat in STATES:
        np.testing.assert_array_equal(thin.truth[sat].eci_states, full.truth[sat].eci_states)
    for log in (thin, full):
        assert [(m.t, m.dv.tolist()) for m in log.commanded[CHIEF]] == [(25.0, [0.0, 1e-3, 0.0])]
        assert [(m.t, m.dv.tolist()) for m in log.executed[CHIEF]] == [(25.0, [0.0, 1e-3, 0.0])]
    assert full.estimates and full.filters
    assert thin.estimates == {} and thin.filters == {}
    np.testing.assert_array_equal(thin_mission.world.states, full_mission.world.states)
    assert [i.truth.tolist() for i in thin_referee.inputs] == [i.truth.tolist() for i in full_referee.inputs]


def test_recording_off_keeps_nothing_and_doesnt_change_the_run():
    full_mission, _ = _run("full")
    off_mission, off = _run("off")
    assert off.t.shape == (0,)
    assert all(e.eci_states.shape == (0, 6) for e in off.truth.values())
    assert off.estimates == {} and off.filters == {}
    assert off.commanded == off.executed == {CHIEF: (), DEPUTY: ()}
    np.testing.assert_array_equal(off_mission.world.states, full_mission.world.states)


def test_an_unknown_recording_is_a_value_error():
    with pytest.raises(ValueError, match="recording must be"):
        Mission(_scenario(), [], np.random.default_rng(0), recording="sparse")
