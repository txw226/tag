"""Several satellites and rate groups in one mission (#77): each satellite has its own flight software, sensors and
filter wakes run at their own periods on one base tick, and results don't depend on flight software order."""

from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime

import numpy as np
import pytest

from tag.filtering.kalman import UpdateOutcome
from tag.filtering.models import make_orbit_filter_from, make_orbit_model
from tag.mission import (
    Clock,
    FlightSoftwareInput,
    FlightSoftwareOutput,
    GnssSensor,
    InitialKnowledge,
    Mission,
    MissionLog,
    OpenLoopFlightSoftware,
    Scenario,
)
from tag.propagation import Satellite, keplerian_to_cartesian

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
CHIEF, DEPUTY, THIRD = Satellite("chief"), Satellite("deputy"), Satellite("third")
SATS = (CHIEF, DEPUTY, THIRD)
STATES = {
    CHIEF: keplerian_to_cartesian([6878.0, 0.01, np.radians(51.6), 0.3, 1.0, 0.5]),
    DEPUTY: keplerian_to_cartesian([6878.5, 0.0101, np.radians(51.6), 0.3, 1.0, 0.4995]),
    THIRD: keplerian_to_cartesian([7000.0, 0.001, np.radians(97.8), 1.2, 0.0, 2.0]),
}
ACCEL_PSD = 1e-11  # km^2/s^3
P0 = np.diag([0.1**2] * 3 + [1e-4**2] * 3)  # 100 m, 0.1 m/s


def _sensors(sats=SATS):
    return tuple(GnssSensor(f"gnss {sat.name}", sat, period=5.0, std=0.01) for sat in sats)


def _scenario(initial_states=STATES, **overrides) -> Scenario:
    scenario = Scenario(
        epoch=EPOCH,
        base_tick=1.0,
        t_max=300.0,
        initial_states=initial_states,
        accel_psd=ACCEL_PSD,
        sensors=_sensors(tuple(initial_states)),
        initial_knowledge={(sat, sat): P0 for sat in initial_states},
    )
    return replace(scenario, **overrides)


def _flight_software(sat: Satellite, wake_period: float = 10.0, sensors=None) -> OpenLoopFlightSoftware:
    model = make_orbit_model(10.0, ACCEL_PSD, 0.01)
    sensors = _sensors((sat,)) if sensors is None else sensors
    return OpenLoopFlightSoftware(sat, wake_period, model, {s.name: s.assumed_model() for s in sensors})


def _assert_logs_equal(a: MissionLog, b: MissionLog) -> None:
    np.testing.assert_array_equal(a.t, b.t)
    assert list(a.truth) == list(b.truth)
    for sat in a.truth:
        np.testing.assert_array_equal(a.truth[sat].eci_states, b.truth[sat].eci_states)
    assert list(a.estimates) == list(b.estimates)
    for pair in a.estimates:
        np.testing.assert_array_equal(a.estimates[pair].eci_states, b.estimates[pair].eci_states)
        np.testing.assert_array_equal(a.estimates[pair].covariances, b.estimates[pair].covariances)
    assert list(a.filters) == list(b.filters)
    for pair, fa in a.filters.items():
        fb = b.filters[pair]
        np.testing.assert_array_equal(fa.unabsorbed_run, fb.unabsorbed_run)
        np.testing.assert_array_equal(fa.t, fb.t)
        np.testing.assert_array_equal(fa.nis, fb.nis)
        assert (fa.sensor, fa.outcome) == (fb.sensor, fb.outcome)


def test_shuffling_flight_software_order_gives_identical_logs():
    periods = {CHIEF: 10.0, DEPUTY: 10.0, THIRD: 15.0}

    def run(order):
        fsw = [_flight_software(sat, periods[sat]) for sat in order]
        return Mission(_scenario(), fsw, np.random.default_rng(7)).run()

    reference = run(SATS)
    assert set(reference.estimates) == {(sat, sat) for sat in SATS}
    for order in [(THIRD, CHIEF, DEPUTY), (DEPUTY, THIRD, CHIEF)]:
        _assert_logs_equal(run(order), reference)


class Recording:
    """Test double around a flight software: records every input and output."""

    def __init__(self, inner: OpenLoopFlightSoftware) -> None:
        self.inner = inner
        self.knowledge: Mapping[Satellite, InitialKnowledge] = {}
        self.inputs: list[FlightSoftwareInput] = []
        self.outputs: list[FlightSoftwareOutput] = []

    @property
    def satellite(self) -> Satellite:
        return self.inner.satellite

    @property
    def wake_period(self) -> float:
        return self.inner.wake_period

    def reset(self, clock: Clock, knowledge: Mapping[Satellite, InitialKnowledge]) -> None:
        self.knowledge = knowledge
        self.inner.reset(clock, knowledge)

    def step(self, inputs: FlightSoftwareInput) -> FlightSoftwareOutput:
        self.inputs.append(inputs)
        self.outputs.append(output := self.inner.step(inputs))
        return output


def test_perturbing_another_satellites_truth_leaves_a_flight_softwares_outputs_unchanged():
    def run(deputy_state):
        states = dict(STATES) | {DEPUTY: deputy_state}
        probes = [Recording(_flight_software(sat)) for sat in SATS]
        log = Mission(_scenario(initial_states=states), probes, np.random.default_rng(8)).run()
        return log, probes

    log, probes = run(STATES[DEPUTY])
    moved = STATES[DEPUTY] + np.array([5.0, -3.0, 1.0, 1e-3, 0.0, -2e-3])
    log_moved, probes_moved = run(moved)
    assert not np.allclose(log.truth[DEPUTY].eci_states, log_moved.truth[DEPUTY].eci_states, atol=1.0)
    for i, sat in enumerate(SATS):
        if sat is DEPUTY:
            continue
        # Its measurements are held fixed (its own truth and sensor streams), so its outputs are too.
        before, after = probes[i], probes_moved[i]
        assert len(before.inputs) == len(after.inputs) == 30
        for a, b in zip(before.inputs, after.inputs, strict=True):
            assert (a.k, a.t) == (b.k, b.t)
            np.testing.assert_array_equal([m.z for m in a.measurements], [m.z for m in b.measurements])
        for a, b in zip(before.outputs, after.outputs, strict=True):
            assert a.commands == b.commands == ()
            assert a.updates == b.updates
            for ea, eb in zip(a.estimates, b.estimates, strict=True):
                assert (ea.target, ea.k, ea.t, ea.unabsorbed_run) == (eb.target, eb.k, eb.t, eb.unabsorbed_run)
                np.testing.assert_array_equal(ea.x, eb.x)
                np.testing.assert_array_equal(ea.P, eb.P)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"sensor_period": 2.5}, r"period of sensor 'gnss chief' = 2\.5 s"),
        ({"wake_period": 7.5}, r"wake period of deputy's flight software = 7\.5 s"),
        ({"log_period": 0.5}, r"log_period = 0\.5 s"),
        ({"t_max": 300.5}, r"t_max = 300\.5 s"),
        ({"base_tick": 0.3, "sensor_period": 1.0}, r"period of sensor 'gnss chief' = 1\.0 s .* base tick 0\.3 s"),
    ],
)
def test_a_period_that_isnt_a_whole_multiple_of_the_base_tick_is_a_value_error_naming_it(change, message):
    sensors = (GnssSensor("gnss chief", CHIEF, period=change.get("sensor_period", 3.0), std=0.01),)
    scenario = _scenario(base_tick=change.get("base_tick", 1.0), t_max=change.get("t_max", 300.0), sensors=sensors)
    fsw = [_flight_software(CHIEF, 3.0, sensors), _flight_software(DEPUTY, change.get("wake_period", 3.0), ())]
    with pytest.raises(ValueError, match=message):
        Mission(scenario, fsw, np.random.default_rng(0), log_period=change.get("log_period"))


def test_periods_within_a_relative_1e_9_of_a_whole_multiple_are_accepted():
    sensors = (GnssSensor("gnss chief", CHIEF, period=0.3, std=0.01),)
    scenario = _scenario(base_tick=0.1, t_max=3.0, sensors=sensors)
    probe = Recording(_flight_software(CHIEF, 0.9, sensors))
    log = Mission(scenario, [probe], np.random.default_rng(0)).run()
    assert [inputs.k for inputs in probe.inputs] == [9, 18, 27]
    assert [len(inputs.measurements) for inputs in probe.inputs] == [3, 3, 3]
    np.testing.assert_array_equal(log.t, [0.0, 0.9, 1.8, 2.7])  # k * base_tick, computed one way only


def _two_rate_sensors(order=("fine", "coarse")):
    by_name = {
        "fine": GnssSensor("fine", CHIEF, period=3.0, std=0.01),
        "coarse": GnssSensor("coarse", CHIEF, period=5.0, std=0.02),
    }
    return tuple(by_name[name] for name in order)


def test_multi_rate_filtering_matches_processing_the_measurements_one_by_one():
    sensors = _two_rate_sensors()
    probe = Recording(_flight_software(CHIEF, 10.0, sensors))
    log = Mission(_scenario(sensors=sensors), [probe], np.random.default_rng(9)).run()

    # Every sample reaches the filter, buffered between wakes, in time order.
    measurements = [m for inputs in probe.inputs for m in inputs.measurements]
    assert [(m.t, m.sensor) for m in measurements[:6]] == [
        (3.0, "fine"),
        (5.0, "coarse"),
        (6.0, "fine"),
        (9.0, "fine"),
        (10.0, "coarse"),
        (12.0, "fine"),
    ]
    assert len(measurements) == 100 + 60
    # Reference: one EKF fed each measurement in turn, predicting over each interval's own dt, and on to each wake.
    model = make_orbit_model(10.0, ACCEL_PSD, 0.01)
    assumed = {s.name: s.assumed_model() for s in sensors}
    knowledge = probe.knowledge[CHIEF]
    ekf = make_orbit_filter_from(model, knowledge.x, knowledge.P)
    t_now, expected = 0.0, {}
    wakes = [inputs.t for inputs in probe.inputs]
    events = sorted([(m.t, 0, m) for m in measurements] + [(t, 1, None) for t in wakes], key=lambda e: e[:2])
    for t, is_wake, m in events:
        if t > t_now:
            ekf.predict(dt=t - t_now)
            t_now = t
        if m is not None:
            assert ekf.update(m.z, assumed[m.sensor]) is UpdateOutcome.ABSORBED
        if is_wake:
            expected[t] = (ekf.x.copy(), ekf.P.copy())

    estimate = log.estimates[(CHIEF, CHIEF)]
    np.testing.assert_array_equal(log.t, 10.0 * np.arange(31))
    np.testing.assert_array_equal(estimate.eci_states[1:], [expected[t][0] for t in log.t[1:]])
    np.testing.assert_array_equal(estimate.covariances[1:], [expected[t][1] for t in log.t[1:]])
    stats = log.filters[(CHIEF, CHIEF)]
    np.testing.assert_array_equal(stats.t, [m.t for m in measurements])
    assert stats.sensor == tuple(m.sensor for m in measurements)


@pytest.mark.parametrize("order", [("fine", "coarse"), ("coarse", "fine")])
def test_same_tick_samples_follow_the_declared_sensor_order(order):
    sensors = _two_rate_sensors(order)
    probe = Recording(_flight_software(CHIEF, 10.0, sensors))
    log = Mission(_scenario(sensors=sensors), [probe], np.random.default_rng(9)).run()
    stats = log.filters[(CHIEF, CHIEF)]
    same_tick = [i for i in range(len(stats.t)) if np.count_nonzero(stats.t == stats.t[i]) == 2]
    assert stats.t[same_tick[0]] == 15.0
    assert stats.sensor[same_tick[0] : same_tick[0] + 2] == order
    assert all(stats.sensor[i : i + 2] == order for i in same_tick[::2])


def test_adding_a_sensor_leaves_the_truth_path_and_the_other_sensors_noise_unchanged():
    def run(sensors):
        probe = Recording(_flight_software(CHIEF, 10.0, sensors))
        log = Mission(_scenario(sensors=sensors), [probe], np.random.default_rng(10)).run()
        return log, {(m.t, m.sensor): m.z for inputs in probe.inputs for m in inputs.measurements}

    log, zs = run(_two_rate_sensors()[:1])
    extra = (*_two_rate_sensors(), GnssSensor("gnss deputy", DEPUTY, period=2.0, std=0.05))
    log_more, zs_more = run(extra)
    for sat in SATS:
        np.testing.assert_array_equal(log_more.truth[sat].eci_states, log.truth[sat].eci_states)
    assert len(zs_more) > len(zs)
    for key, z in zs.items():
        np.testing.assert_array_equal(zs_more[key], z)


class ScriptedSensor:
    """A true sensor replaying fixed measurements in order, whatever the truth."""

    def __init__(self, name: str, satellite: Satellite, period: float, zs: np.ndarray) -> None:
        self.name, self.observer, self.target, self.period = name, satellite, satellite, period
        self._zs = iter(zs)

    def measure(self, observer_state, target_state, rng):
        return next(self._zs)


def test_identical_measurements_give_identical_filter_output_when_the_base_tick_changes():
    sensors = _two_rate_sensors()
    probe = Recording(_flight_software(CHIEF, 10.0, sensors))
    Mission(_scenario(sensors=sensors), [probe], np.random.default_rng(11)).run()
    zs = {
        s.name: np.array([m.z for inputs in probe.inputs for m in inputs.measurements if m.sensor == s.name])
        for s in sensors
    }

    logs = []
    for base_tick in (1.0, 0.5, 0.25, 0.1):
        # Same initial knowledge too: drawn from the truth at t = 0 on its own stream, whatever the tick.
        scripted = tuple(ScriptedSensor(s.name, CHIEF, s.period, zs[s.name]) for s in sensors)
        fsw = _flight_software(CHIEF, 10.0, sensors)
        scenario = _scenario(base_tick=base_tick, sensors=scripted)
        logs.append(Mission(scenario, [fsw], np.random.default_rng(12), log_period=10.0).run())
    reference = logs[0]
    pair = (CHIEF, CHIEF)
    assert np.isfinite(reference.estimates[pair].eci_states[1:]).all()
    for log in logs[1:]:
        np.testing.assert_array_equal(log.t, reference.t)
        np.testing.assert_array_equal(log.estimates[pair].eci_states, reference.estimates[pair].eci_states)
        np.testing.assert_array_equal(log.estimates[pair].covariances, reference.estimates[pair].covariances)
        np.testing.assert_array_equal(log.filters[pair].t, reference.filters[pair].t)
        np.testing.assert_array_equal(log.filters[pair].nis, reference.filters[pair].nis)


# Pooled NEES of three satellites' 10 s filters on 1 s truth (3 s and 5 s GNSS each, 20 min, 10 runs). A 20-seed
# sweep gave 5.49 to 6.12 with the true process noise, at least 12.1 with Q / 4 and at most 4.03 with Q x 4; re-derive
# the bounds if these parameters change.
NEES_BOUNDS = (5.3, 6.4)


def _pooled_nees(seed: int, q_scale: float, runs: int = 10) -> float:
    values = []
    for rng in np.random.default_rng(seed).spawn(runs):
        sensors = tuple(
            sensor
            for sat in SATS
            for sensor in (
                GnssSensor(f"fine {sat.name}", sat, period=3.0, std=0.01),
                GnssSensor(f"coarse {sat.name}", sat, period=5.0, std=0.02),
            )
        )
        fsw = []
        for sat in SATS:
            model = make_orbit_model(10.0, ACCEL_PSD * q_scale, 0.01)
            own = {s.name: s.assumed_model() for s in sensors if s.observer == sat}
            fsw.append(OpenLoopFlightSoftware(sat, 10.0, model, own))
        log = Mission(_scenario(t_max=1200.0, sensors=sensors), fsw, rng).run()
        for sat in SATS:
            estimate = log.estimates[(sat, sat)]
            error = estimate.eci_states[1:] - log.truth[sat].eci_states[1:]
            P = estimate.covariances
            assert P is not None
            values.append(np.einsum("ni,nij,nj->n", error, np.linalg.inv(P[1:]), error))
    return float(np.mean(values))


def test_nees_of_a_10_s_filter_on_1_s_truth_is_consistent():
    lo, hi = NEES_BOUNDS
    assert lo < _pooled_nees(0, 1.0) < hi


@pytest.mark.parametrize("q_scale", [0.25, 4.0])
def test_nees_rejects_process_noise_scaled_by_4_either_way(q_scale):
    lo, hi = NEES_BOUNDS
    assert not lo < _pooled_nees(0, q_scale) < hi
