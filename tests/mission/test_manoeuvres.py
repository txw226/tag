"""Manoeuvres in the mission (#76): command schedule, commanded and executed manoeuvres."""

from collections.abc import Callable, Sequence
from datetime import UTC, datetime

import numpy as np
import pytest

from tag.filtering.models import make_orbit_model
from tag.mission import (
    FlightSoftware,
    FlightSoftwareInput,
    FlightSoftwareOutput,
    GnssSensor,
    Mission,
    MissionLog,
    OpenLoopFlightSoftware,
    Scenario,
)
from tag.mission.boundary import Estimate
from tag.propagation import (
    Ephemeris,
    Manoeuvre,
    ManoeuvrePlan,
    Satellite,
    TwoBodyOrbit,
    keplerian_to_cartesian,
    vector_from_ric,
)

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
SAT = Satellite("sat")
LEO = keplerian_to_cartesian([6878.0, 0.01, np.radians(51.6), 0.3, 1.0, 0.5])
ACCEL_PSD = 1e-11  # km^2/s^3
POS_STD = 0.01  # km


def _scenario(
    *,
    base_tick: float = 1.0,
    t_max: float = 600.0,
    accel_psd: float = 0.0,
    gnss_std: float | None = None,
    P0: np.ndarray | None = None,
) -> Scenario:
    sensors = () if gnss_std is None else (GnssSensor("gnss", SAT, period=10.0, std=gnss_std),)
    return Scenario(
        epoch=EPOCH,
        base_tick=base_tick,
        t_max=t_max,
        initial_states={SAT: LEO},
        accel_psd=accel_psd,
        sensors=sensors,
        initial_knowledge={(SAT, SAT): np.zeros((6, 6)) if P0 is None else P0},
    )


def _fsw(manoeuvres: Sequence[Manoeuvre] = (), wake_period: float = 10.0) -> OpenLoopFlightSoftware:
    model = make_orbit_model(10.0, ACCEL_PSD, POS_STD)
    sensors = {"gnss": GnssSensor("gnss", SAT, period=10.0, std=POS_STD).assumed_model()}
    return OpenLoopFlightSoftware(SAT, wake_period, model, sensors, manoeuvres=manoeuvres)


class Scripted(OpenLoopFlightSoftware):
    """An open-loop flight software whose guidance runs a script: tick -> action on its command schedule."""

    def __init__(self, script: dict[int, Callable[[OpenLoopFlightSoftware], None]], **kwargs) -> None:
        model = make_orbit_model(10.0, ACCEL_PSD, POS_STD)
        super().__init__(SAT, 10.0, model, {}, **kwargs)
        self.script = script

    def guidance(self, inputs: FlightSoftwareInput, estimate: Estimate | None) -> None:
        if inputs.k in self.script:
            self.script[inputs.k](self)


class Raw:
    """A flight software emitting fixed command lists at given ticks, bypassing any schedule."""

    def __init__(self, commands: dict[int, tuple[Manoeuvre, ...]]) -> None:
        self.commands = commands
        self.satellite = SAT
        self.wake_period = 10.0

    def reset(self, clock, knowledge) -> None:
        pass

    def step(self, inputs: FlightSoftwareInput) -> FlightSoftwareOutput:
        return FlightSoftwareOutput(commands=self.commands.get(inputs.k, ()))


def _times(manoeuvres: Sequence[Manoeuvre]) -> list[float]:
    return [m.t for m in manoeuvres]


@pytest.mark.parametrize("base_tick", [1.0, 0.1])
def test_noise_free_truth_through_manoeuvres_matches_the_manoeuvre_aware_ephemeris(base_tick):
    # On a tick, mid-tick, and in RIC (pointed with exact knowledge here, so it matches the true pointing).
    manoeuvres = [
        Manoeuvre(200.0, [1e-3, -2e-3, 0.5e-3]),
        Manoeuvre(305.55, [0.0, 1.5e-3, 0.0], "ric"),
        Manoeuvre(400.3, [-0.5e-3, 0.0, 1e-3], "ric"),
    ]
    log = Mission(_scenario(base_tick=base_tick), [_fsw(manoeuvres)], np.random.default_rng(0), log_period=10.0).run()
    expected = Ephemeris.from_two_body_orbit(TwoBodyOrbit(LEO), EPOCH, log.t, manoeuvres)
    np.testing.assert_allclose(log.truth[SAT].eci_states, expected.eci_states, rtol=0, atol=1e-8)
    assert _times(log.executed[SAT]) == [200.0, 305.55, 400.3]
    assert all(m.frame == "eci" for m in log.commanded[SAT] + log.executed[SAT])


def _run(fsw: FlightSoftware) -> MissionLog:
    return Mission(_scenario(t_max=300.0), [fsw], np.random.default_rng(0), log_period=10.0).run()


@pytest.mark.parametrize(
    ("commands", "match"),
    [
        ((Manoeuvre(0.0, [1e-3, 0, 0]),), r"t = 0.0 s is not after now \(t = 10.0 s\)"),
        ((Manoeuvre(10.0, [1e-3, 0, 0]),), r"t = 10.0 s is not after now \(t = 10.0 s\)"),
        ((Manoeuvre(5.0, [1e-3, 0, 0]),), "not after now"),
        ((Manoeuvre(20.2, [1e-3, 0, 0]), Manoeuvre(20.7, [1e-3, 0, 0])), "one base tick"),
        ((Manoeuvre(20.0, [1e-3, 0, 0], "ric"),), "ECI"),
    ],
)
def test_the_world_refuses_commands_in_the_past_two_in_one_tick_or_unpointed(commands, match):
    mission = Mission(_scenario(), [Raw({10: commands})], np.random.default_rng(0))
    with pytest.raises(ValueError, match=match):
        mission.run()
    assert mission.world.k == 10  # raised at the wake that emitted them


def test_two_burns_on_adjacent_ticks_are_fine_but_not_in_one_tick_including_its_end():
    later = Manoeuvre(20.5, [1e-3, 0, 0])
    # The full pending list each wake: at t = 20 only `later` is still pending.
    run = _run(Raw({10: (Manoeuvre(20.0, [1e-3, 0, 0]), later), 20: (later,)}))
    assert _times(run.executed[SAT]) == [20.0, 20.5]
    # A wake emitting nothing cancels what the world held.
    assert _times(_run(Raw({10: (Manoeuvre(20.0, [1e-3, 0, 0]), later)})).executed[SAT]) == [20.0]
    with pytest.raises(ValueError, match="one base tick"):
        _run(Raw({10: (Manoeuvre(19.5, [1e-3, 0, 0]), Manoeuvre(20.0, [1e-3, 0, 0]))}))


@pytest.mark.parametrize(
    ("manoeuvres", "match"),
    [
        ([Manoeuvre(0.0, [1e-3, 0, 0])], r"of sat at t = 0.0 s is not after now"),
        ([Manoeuvre(10.0, [1e-3, 0, 0])], "not after now"),  # the first wake: too late to command
        ([Manoeuvre(49.5, [1e-3, 0, 0]), Manoeuvre(50.0, [1e-3, 0, 0])], "one base tick"),
        ([Manoeuvre(50.0, [1e-3, 0, 0]), Manoeuvre(50.0, [2e-3, 0, 0])], "strictly increasing"),
    ],
)
def test_the_command_schedule_refuses_the_same_at_queue_time(manoeuvres, match):
    with pytest.raises(ValueError, match=match):
        Mission(_scenario(), [_fsw(manoeuvres)], np.random.default_rng(0))


def test_queued_manoeuvres_fire_once_each_and_a_plan_is_queued_through_its_time_shift():
    plan = ManoeuvrePlan(
        (Manoeuvre(15.0, [1e-3, 0, 0]), Manoeuvre(95.5, [0, 1e-3, 0])), revs=0, branch=None, arrival_state=LEO
    )
    fsw = Scripted({30: lambda f: f.schedule.queue_plan(plan, t0=30.0)}, manoeuvres=[Manoeuvre(25.0, [0, 0, 1e-3])])
    log = _run(fsw)
    assert _times(log.executed[SAT]) == [25.0, 45.0, 125.5]
    assert _times(log.commanded[SAT]) == [25.0, 45.0, 125.5]
    np.testing.assert_array_equal(log.executed[SAT][2].dv, [0, 1e-3, 0])


def test_cancelling_and_replanning_replace_what_the_world_holds():
    first, second = Manoeuvre(150.0, [1e-3, 0, 0]), Manoeuvre(250.0, [0, 1e-3, 0])

    def replan(f):
        f.schedule.replan([Manoeuvre(205.0, [0, 0, 1e-3])])

    fsw = Scripted(
        {
            20: lambda f: f.schedule.queue([first, second]),
            100: lambda f: f.schedule.cancel(first),
            180: replan,  # drops `second` too
        },
        manoeuvres=[Manoeuvre(55.0, [1e-3, 0, 0])],
    )
    log = _run(fsw)
    assert _times(log.executed[SAT]) == [55.0, 205.0]

    cancel_all = Scripted({20: lambda f: f.schedule.cancel()}, manoeuvres=[Manoeuvre(55.0, [1e-3, 0, 0])])
    assert _run(cancel_all).executed[SAT] == ()


def test_a_cancelled_command_must_be_pending():
    fsw = Scripted({20: lambda f: f.schedule.cancel(Manoeuvre(55.0, [1e-3, 0, 0]))})
    with pytest.raises(ValueError, match="not pending"):
        _run(fsw)


def test_queueing_into_the_past_at_a_wake_names_now():
    fsw = Scripted({30: lambda f: f.schedule.queue(Manoeuvre(29.5, [1e-3, 0, 0]))})
    with pytest.raises(ValueError, match=r"not after now \(t = 30.0 s\)"):
        _run(fsw)


def test_a_ric_burn_is_pointed_with_the_estimate_not_the_truth():
    # No sensors and a 20 km initial error: the estimate is the initial knowledge coasted, well off the truth.
    P0 = np.diag([20.0**2] * 3 + [0.0] * 3)
    dv_ric = np.array([0.0, 1e-3, 0.0])
    burn = Manoeuvre(105.5, dv_ric, "ric")
    log = Mission(_scenario(t_max=200.0, P0=P0), [_fsw([burn])], np.random.default_rng(7), log_period=10.0).run()
    (commanded,) = log.commanded[SAT]
    (executed,) = log.executed[SAT]
    assert commanded.t == executed.t == 105.5
    np.testing.assert_array_equal(executed.dv, commanded.dv)

    estimate_at_100 = log.estimates[(SAT, SAT)].eci_states[10]
    truth_at_100 = log.truth[SAT].eci_states[10]
    assert np.linalg.norm(estimate_at_100[:3] - truth_at_100[:3]) > 5.0
    by_estimate = vector_from_ric(TwoBodyOrbit(estimate_at_100).propagate(5.5), dv_ric)
    by_truth = vector_from_ric(TwoBodyOrbit(truth_at_100).propagate(5.5), dv_ric)
    np.testing.assert_allclose(commanded.dv, by_estimate, rtol=0, atol=1e-15)
    assert np.linalg.norm(commanded.dv - by_truth) > 1e-7  # ~20 km / 6900 km of 1 m/s


def test_the_filter_predicts_through_its_commanded_burns_at_their_exact_times():
    # No sensors: the estimate is the initial knowledge propagated through the commanded manoeuvres, mid-tick and
    # on a wake's tick alike, while the truth flies the same burns.
    P0 = np.diag([1.0] * 3 + [1e-6] * 3)
    manoeuvres = [Manoeuvre(33.3, [1e-3, 0, 0]), Manoeuvre(60.0, [0, -2e-3, 0], "ric"), Manoeuvre(61.0, [0, 0, 1e-3])]
    fsw = _fsw(manoeuvres)
    log = Mission(_scenario(t_max=120.0, P0=P0), [fsw], np.random.default_rng(8), log_period=10.0).run()
    knowledge = log.estimates[(SAT, SAT)].eci_states[1]  # the estimate at t = 10, before any burn
    expected = Ephemeris.from_two_body_orbit(
        TwoBodyOrbit(TwoBodyOrbit(knowledge).propagate(-10.0)), EPOCH, log.t[1:], log.commanded[SAT]
    )
    np.testing.assert_allclose(log.estimates[(SAT, SAT)].eci_states[1:], expected.eci_states, rtol=0, atol=1e-8)
    assert _times(log.commanded[SAT]) == [33.3, 60.0, 61.0]


def _known_burn_nees(seed: int, runs: int = 30) -> tuple[float, float]:
    """Pooled NEES of a flight software's own EKF over 30 runs (LEO, 10 m fixes every 10 s, q = 1e-11 km^2/s^3,
    1 s base tick, 10 s wakes, 20 min) with a ~1.1 m/s RIC burn mid-tick at 605 s: over every wake, and after it."""
    P0 = np.diag([0.1**2] * 3 + [1e-4**2] * 3)
    burn = Manoeuvre(605.5, [0.3e-3, 1.0e-3, -0.3e-3], "ric")
    whole, after = [], []
    for rng in np.random.default_rng(seed).spawn(runs):
        scenario = _scenario(t_max=1200.0, accel_psd=ACCEL_PSD, gnss_std=POS_STD, P0=P0)
        log = Mission(scenario, [_fsw([burn])], rng).run()
        estimate = log.estimates[(SAT, SAT)]
        error = estimate.eci_states[1:] - log.truth[SAT].eci_states[1:]
        assert estimate.covariances is not None
        P_inv = np.linalg.inv(estimate.covariances[1:])
        nees = np.einsum("ni,nij,nj->n", error, P_inv, error)
        whole.append(nees)
        after.append(nees[log.t[1:] > burn.t])
    return float(np.mean(whole)), float(np.mean(after))


def test_a_known_manoeuvre_filter_stays_consistent_across_a_burn():
    # Bounds from a 20-seed sweep (whole run 5.52-6.46, after the burn 5.33-6.73), with margin; re-derive them if
    # these parameters change. The same filter not told about the burn gives ~100 and ~200.
    whole, after = _known_burn_nees(seed=0)
    assert 5.2 < whole < 6.8
    assert 5.0 < after < 7.1
