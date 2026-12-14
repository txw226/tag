"""Tracer-bullet mission (#75): one satellite, a GNSS sensor, an open-loop flight software running its own EKF."""

from collections.abc import Mapping
from datetime import UTC, datetime

import numpy as np
import pytest

from tag.filtering.kalman import ExtendedKalmanFilter, UpdateOutcome
from tag.filtering.models import make_orbit_filter, make_orbit_model
from tag.mission import (
    Clock,
    ColdStart,
    FlightSoftwareInput,
    FlightSoftwareOutput,
    GnssSensor,
    InitialKnowledge,
    Mission,
    OpenLoopFlightSoftware,
    Scenario,
)
from tag.propagation import Satellite, TwoBodyOrbit, keplerian_to_cartesian

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
SAT = Satellite("sat")
# LEO, slightly eccentric and inclined: [a, e, i, raan, argp, M] (km, rad).
LEO = keplerian_to_cartesian([6878.0, 0.01, np.radians(51.6), 0.3, 1.0, 0.5])
ACCEL_PSD = 1e-11  # km^2/s^3
POS_STD = 0.01  # km
P0 = np.diag([0.1**2] * 3 + [1e-4**2] * 3)  # 100 m, 0.1 m/s


def _scenario(
    *, accel_psd: float = 0.0, gnss_std: float = 0.0, gnss_period: float = 10.0, t_max: float = 600.0
) -> Scenario:
    return Scenario(
        epoch=EPOCH,
        base_tick=1.0,
        t_max=t_max,
        initial_states={SAT: LEO},
        accel_psd=accel_psd,
        sensors=(GnssSensor("gnss", SAT, period=gnss_period, std=gnss_std),),
        initial_knowledge={(SAT, SAT): P0},
    )


class Probe:
    """Test double around a flight software: records its reset knowledge and every input."""

    def __init__(self, inner: OpenLoopFlightSoftware) -> None:
        self.inner = inner
        self.knowledge: Mapping[Satellite, InitialKnowledge] = {}
        self.inputs: list[FlightSoftwareInput] = []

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
        return self.inner.step(inputs)

    def zs(self) -> np.ndarray:
        return np.array([m.z for inputs in self.inputs for m in inputs.measurements])


def _flight_software(wake_period: float = 10.0, cold_start: ColdStart | None = None) -> Probe:
    model = make_orbit_model(10.0, ACCEL_PSD, POS_STD)
    sensors = {"gnss": GnssSensor("gnss", SAT, period=10.0, std=POS_STD).assumed_model()}
    return Probe(OpenLoopFlightSoftware(SAT, wake_period, model, sensors, cold_start=cold_start))


def _batch_filter(x0: np.ndarray, P0: np.ndarray) -> ExtendedKalmanFilter:
    model = make_orbit_model(10.0, ACCEL_PSD, POS_STD)
    return ExtendedKalmanFilter(
        f=model.f,
        h=model.gnss.h,
        Q=model.process_noise,
        R=model.gnss.R,
        x0=x0,
        P0=P0,
        F_jac=model.F_jac,
        H_jac=model.gnss.H_jac,
        accept_posterior=model.accept_posterior,
        dt=model.dt,
    )


def test_noise_free_truth_is_two_body_propagation():
    log = Mission(_scenario(), [], np.random.default_rng(0), log_period=10.0).run()
    assert log.epoch == EPOCH
    np.testing.assert_array_equal(log.t, 10.0 * np.arange(61))
    truth = log.truth[SAT]
    np.testing.assert_array_equal(truth.ts, log.t)
    assert truth.covariances is None
    # Stepped tick by tick (600 restarts), so allow accumulated round-off.
    np.testing.assert_allclose(truth.eci_states, TwoBodyOrbit(LEO).propagate_many(log.t), rtol=0, atol=1e-8)


def test_estimates_equal_a_batch_filter_over_the_same_measurements_bit_for_bit():
    probe = _flight_software()
    log = Mission(_scenario(accel_psd=ACCEL_PSD, gnss_std=POS_STD), [probe], np.random.default_rng(1)).run()
    knowledge = probe.knowledge[SAT]
    assert knowledge.t == 0.0
    result = _batch_filter(knowledge.x, knowledge.P).filter(probe.zs())

    estimate = log.estimates[(SAT, SAT)]
    np.testing.assert_array_equal(log.t, 10.0 * np.arange(61))
    assert np.isnan(estimate.eci_states[0]).all()  # no wake at t = 0
    np.testing.assert_array_equal(estimate.eci_states[1:], result.x_post)
    np.testing.assert_array_equal(estimate.covariances[1:], result.P_post)
    stats = log.filters[(SAT, SAT)]
    np.testing.assert_array_equal(stats.unabsorbed_run[1:], result.unabsorbed_run)
    np.testing.assert_array_equal(stats.t, log.t[1:])
    assert stats.sensor == ("gnss",) * 60
    assert stats.outcome == (UpdateOutcome.ABSORBED,) * 60
    assert np.all(stats.nis > 0)
    # The filter works: its error is a few metres against 100 m of initial uncertainty.
    error = np.linalg.norm(estimate.eci_states[-1, :3] - log.truth[SAT].eci_states[-1, :3])
    assert error < 0.03


def test_estimates_are_logged_at_their_time_of_validity_and_nan_between_wakes():
    probe = _flight_software(wake_period=20.0)
    log = Mission(
        _scenario(accel_psd=ACCEL_PSD, gnss_std=POS_STD), [probe], np.random.default_rng(2), log_period=10.0
    ).run()
    assert [len(inputs.measurements) for inputs in probe.inputs] == [2] * 30  # buffered between wakes
    assert [m.t for m in probe.inputs[0].measurements] == [10.0, 20.0]
    result = _batch_filter(probe.knowledge[SAT].x, probe.knowledge[SAT].P).filter(probe.zs())

    estimate = log.estimates[(SAT, SAT)]
    assert np.isnan(estimate.eci_states[1::2]).all()  # t = 10, 30, ...: no wake, never filled in
    assert np.isnan(estimate.covariances[1::2]).all()
    np.testing.assert_array_equal(estimate.eci_states[2::2], result.x_post[1::2])
    np.testing.assert_array_equal(log.filters[(SAT, SAT)].t, log.t[1:])  # every update, at its own time


def test_a_log_period_coarser_than_the_wakes_logs_the_estimates_of_wakes_on_the_log_grid_only():
    def run(log_period: float):
        mission = Mission(
            _scenario(accel_psd=ACCEL_PSD, gnss_std=POS_STD),
            [_flight_software(wake_period=10.0)],
            np.random.default_rng(4),
            log_period=log_period,
        )
        return mission.run()

    fine, coarse = run(10.0), run(25.0)
    np.testing.assert_array_equal(coarse.t, np.arange(0.0, 601.0, 25.0))
    on_wakes = coarse.t % 10.0 == 0.0  # t = 50, 100, ...: a wake on the log grid
    estimate, wakes = coarse.estimates[(SAT, SAT)], fine.estimates[(SAT, SAT)]
    rows = np.searchsorted(fine.t, coarse.t[on_wakes][1:])
    np.testing.assert_array_equal(estimate.eci_states[on_wakes][1:], wakes.eci_states[rows])
    np.testing.assert_array_equal(estimate.covariances[on_wakes][1:], wakes.covariances[rows])
    assert np.isnan(estimate.eci_states[~on_wakes]).all()  # never filled in by propagation
    assert np.isnan(coarse.filters[(SAT, SAT)].unabsorbed_run[~on_wakes]).all()
    # Every update is kept, at its own time.
    np.testing.assert_array_equal(coarse.filters[(SAT, SAT)].t, fine.filters[(SAT, SAT)].t)


def test_a_wake_between_measurements_predicts_to_the_wake_time():
    probe = _flight_software(wake_period=10.0)
    log = Mission(
        _scenario(accel_psd=ACCEL_PSD, gnss_std=POS_STD, gnss_period=20.0), [probe], np.random.default_rng(3)
    ).run()
    assert [len(inputs.measurements) for inputs in probe.inputs[:4]] == [0, 1, 0, 1]
    zs = np.full((60, 3), np.nan)
    zs[1::2] = probe.zs()
    result = _batch_filter(probe.knowledge[SAT].x, probe.knowledge[SAT].P).filter(zs)
    np.testing.assert_array_equal(log.estimates[(SAT, SAT)].eci_states[1:], result.x_post)


def test_a_cold_start_initializes_from_the_first_fix():
    velocity_guess, velocity_std = LEO[3:] + 1e-3, 0.01
    probe = _flight_software(cold_start=ColdStart(velocity_guess, velocity_std))
    log = Mission(_scenario(accel_psd=ACCEL_PSD, gnss_std=POS_STD), [probe], np.random.default_rng(4)).run()
    zs = probe.zs()
    model = make_orbit_model(10.0, ACCEL_PSD, POS_STD)
    result = make_orbit_filter(model, zs[0], velocity_guess, velocity_std).filter(zs[1:])

    estimate = log.estimates[(SAT, SAT)]
    assert np.isnan(estimate.eci_states[0]).all()
    np.testing.assert_array_equal(estimate.eci_states[1], np.concatenate([zs[0], velocity_guess]))
    np.testing.assert_array_equal(estimate.eci_states[2:], result.x_post)
    np.testing.assert_array_equal(estimate.covariances[2:], result.P_post)
    assert len(log.filters[(SAT, SAT)].t) == 59  # the first fix initializes, it isn't an update


def test_a_warm_start_needs_initial_knowledge():
    scenario = Scenario(epoch=EPOCH, base_tick=1.0, t_max=60.0, initial_states={SAT: LEO}, accel_psd=0.0)
    with pytest.raises(ValueError, match="no initial knowledge of sat"):
        Mission(scenario, [_flight_software()], np.random.default_rng(0))


def test_only_frozen_read_only_values_cross_the_boundary():
    probe = _flight_software()
    Mission(_scenario(accel_psd=ACCEL_PSD, gnss_std=POS_STD), [probe], np.random.default_rng(5)).run()
    measurement = probe.inputs[0].measurements[0]
    knowledge = probe.knowledge[SAT]
    for array in (measurement.z, knowledge.x, knowledge.P):
        assert not array.flags.writeable
    with pytest.raises(AttributeError):
        measurement.z = np.zeros(3)
    with pytest.raises(TypeError):
        probe.knowledge[SAT] = knowledge
