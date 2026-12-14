"""Idle-tick skipping (#83): the loop jumps to the next tick where something happens (a sample, a wake, a burn, a
log row, the end), and the results equal visiting every tick bit for bit."""

from dataclasses import replace
from datetime import UTC, datetime

import numpy as np
import pytest

from tag.filtering.models import make_orbit_model
from tag.mission import Clock, GnssSensor, Mission, MissionLog, OpenLoopFlightSoftware, Scenario
from tag.mission._random import stream
from tag.mission.world import World
from tag.propagation import (
    Manoeuvre,
    Satellite,
    WhiteNoiseAcceleration,
    keplerian_to_cartesian,
    propagate_burn_step,
)

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
CHIEF, DEPUTY = Satellite("chief"), Satellite("deputy")
STATES = {
    CHIEF: keplerian_to_cartesian([6878.0, 0.01, np.radians(51.6), 0.3, 1.0, 0.5]),
    DEPUTY: keplerian_to_cartesian([6878.5, 0.0101, np.radians(51.6), 0.3, 1.0, 0.4995]),
}
ACCEL_PSD = 1e-11  # km^2/s^3
P0 = np.diag([0.1**2] * 3 + [1e-4**2] * 3)


def _scenario(**overrides) -> Scenario:
    scenario = Scenario(
        epoch=EPOCH,
        base_tick=1.0,
        t_max=301.0,  # not on the log grid: the last tick is still reached
        initial_states=STATES,
        accel_psd=ACCEL_PSD,
        sensors=(
            GnssSensor("gnss chief", CHIEF, period=7.0, std=0.01),
            GnssSensor("gnss deputy", DEPUTY, period=11.0, std=0.01),
        ),
        initial_knowledge={(sat, sat): P0 for sat in STATES},
    )
    return replace(scenario, **overrides)


def _flight_software() -> list[OpenLoopFlightSoftware]:
    model = make_orbit_model(10.0, ACCEL_PSD, 0.01)
    chief_gnss = {"gnss chief": GnssSensor("gnss chief", CHIEF, period=1.0, std=0.01).assumed_model()}
    deputy_gnss = {"gnss deputy": GnssSensor("gnss deputy", DEPUTY, period=1.0, std=0.01).assumed_model()}
    # Burns on a tick, mid-tick, and mid-tick at an idle tick (t = 123.4 is in step 124, neither a sample nor a wake).
    burns = (Manoeuvre(60.0, [1e-3, 0, 0]), Manoeuvre(123.4, [0, 1e-3, 0], "ric"), Manoeuvre(200.5, [0, 0, 1e-3]))
    return [
        OpenLoopFlightSoftware(CHIEF, 20.0, model, chief_gnss, manoeuvres=burns),
        OpenLoopFlightSoftware(DEPUTY, 30.0, model, deputy_gnss),
    ]


def _assert_logs_equal(a: MissionLog, b: MissionLog) -> None:
    """Every channel bit for bit (manoeuvres by time and Δv, since they compare by identity)."""
    np.testing.assert_array_equal(a.t, b.t)
    assert list(a.truth) == list(b.truth) and list(a.estimates) == list(b.estimates)
    for sat in a.truth:
        np.testing.assert_array_equal(a.truth[sat].eci_states, b.truth[sat].eci_states)
        for ma, mb in zip(a.commanded[sat] + a.executed[sat], b.commanded[sat] + b.executed[sat], strict=True):
            assert ma.t == mb.t
            np.testing.assert_array_equal(ma.dv, mb.dv)
    for pair in a.estimates:
        np.testing.assert_array_equal(a.estimates[pair].eci_states, b.estimates[pair].eci_states)
        np.testing.assert_array_equal(a.estimates[pair].covariances, b.estimates[pair].covariances)
        fa, fb = a.filters[pair], b.filters[pair]
        np.testing.assert_array_equal(fa.unabsorbed_run, fb.unabsorbed_run)
        np.testing.assert_array_equal(fa.t, fb.t)
        np.testing.assert_array_equal(fa.nis, fb.nis)
        assert (fa.sensor, fa.outcome) == (fb.sensor, fb.outcome)


def _mission(skip_idle: bool, **overrides) -> Mission:
    return Mission(_scenario(**overrides), _flight_software(), np.random.default_rng(3), skip_idle=skip_idle)


@pytest.mark.parametrize("base_tick", [1.0, 0.1])
def test_skipping_idle_ticks_gives_identical_results(base_tick):
    skipped, every = _mission(True, base_tick=base_tick).run(), _mission(False, base_tick=base_tick).run()
    _assert_logs_equal(skipped, every)
    assert len(skipped.t) == 31
    assert [m.t for m in skipped.executed[CHIEF]] == [60.0, 123.4, 200.5]


def test_each_step_lands_on_the_next_sample_wake_burn_or_log_row():
    mission = _mission(True)
    visited = []
    while not mission.done:
        mission.step()
        visited.append(mission.world.k)
    samples_wakes_and_log = {k for k in range(1, 302) if any(k % p == 0 for p in (7, 11, 20, 30, 10))}
    burns = {60, 124, 201}  # the steps holding t = 60, 123.4 and 200.5
    assert visited == sorted(samples_wakes_and_log | burns | {301})


def test_without_skipping_each_step_is_one_tick():
    mission = _mission(False, t_max=5.0)
    for k in range(1, 6):
        mission.step()
        assert mission.world.k == k
    assert mission.done


@pytest.mark.parametrize("base_tick", [1.0, 0.1])
def test_world_truth_is_a_burn_step_and_one_kick_per_tick_however_the_ticks_are_grouped(base_tick):
    # The reference steps each satellite on its own, one tick at a time, with its own truth stream.
    clock = Clock(EPOCH, base_tick, 400 * base_tick)
    seed = np.random.SeedSequence(11)
    world = World(clock, STATES, ACCEL_PSD, (), seed)
    # ECI burns: chief on a tick and mid-tick, deputy mid-tick in the same step as the chief's second one.
    burns = {
        CHIEF: [Manoeuvre(40 * base_tick, [1e-3, 0, 0]), Manoeuvre(201.5 * base_tick, [0, 1e-3, 0])],
        DEPUTY: [Manoeuvre(201.25 * base_tick, [0, 0, -1e-3])],
    }
    for sat, ms in burns.items():
        world.set_commands(sat, ms)
    executed = []
    for ticks in (1, 7, 32, 100, 1, 59, 200):
        executed += world.advance(ticks)
    assert world.k == 400
    assert [(sat, m) for sat, m, _ in executed] == [
        (CHIEF, burns[CHIEF][0]),
        (CHIEF, burns[CHIEF][1]),
        (DEPUTY, burns[DEPUTY][0]),
    ]

    noise = WhiteNoiseAcceleration(ACCEL_PSD, base_tick)
    for sat, x in STATES.items():
        rng = stream(seed, "truth", sat.name)
        pending = {clock.tick_of(m.t)[0]: m for m in burns[sat]}
        for k in range(1, 401):
            m = pending.get(k)
            burn = () if m is None else (m.dv, clock.tick_of(m.t)[1])
            x = propagate_burn_step(x, base_tick, *burn) + noise.draw(rng)
        np.testing.assert_array_equal(world.state(sat), x)
