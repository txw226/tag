"""EKF predict over a variable dt, callable process noise, and the linear filter refusing a dt."""

import numpy as np
import pytest

from tag.filtering.kalman import ExtendedKalmanFilter, LinearKalmanFilter
from tag.filtering.models import make_orbit_filter, make_orbit_model
from tag.propagation import TwoBodyOrbit, keplerian_to_cartesian

DT = 10.0  # s
ACCEL_PSD = 1e-11  # km^2/s^3
POS_STD = 0.01  # km
LEO = keplerian_to_cartesian([6878.0, 0.01, np.radians(51.6), 0.3, 1.0, 0.5])


def _constant_velocity_filter(Q, dt=None):
    """1D constant velocity [p, v]; f, F_jac take the step's dt."""
    return ExtendedKalmanFilter(
        f=lambda x, u, dt: np.array([x[0] + dt * x[1], x[1]]),
        h=lambda x: x[:1],
        Q=Q,
        R=[[1.0]],
        x0=[0.0, 2.0],
        P0=np.eye(2),
        F_jac=lambda x, u, dt: np.array([[1.0, dt], [0.0, 1.0]]),
        dt=dt,
    )


def test_stepwise_predict_with_explicit_dt_equals_the_fixed_dt_batch_filter_bit_for_bit():
    model = make_orbit_model(DT, ACCEL_PSD, POS_STD)
    truth = TwoBodyOrbit(LEO).propagate_many(DT * np.arange(61))
    fixes = model.gnss.measure_series(truth, np.random.default_rng(3))
    zs = fixes[1:].copy()
    zs[5:8] = np.nan
    batch = make_orbit_filter(model, fixes[0], LEO[3:], 0.01).filter(zs)

    ekf = make_orbit_filter(model, fixes[0], LEO[3:], 0.01)
    for k, z in enumerate(zs):
        ekf.predict(dt=DT)
        np.testing.assert_array_equal(ekf.x, batch.x_prior[k])
        np.testing.assert_array_equal(ekf.P, batch.P_prior[k])
        ekf.update(None if np.isnan(z).any() else z)
        np.testing.assert_array_equal(ekf.x, batch.x_post[k])
        np.testing.assert_array_equal(ekf.P, batch.P_post[k])


def test_orbit_filter_predicts_over_any_dt_with_that_intervals_transition_and_process_noise():
    model = make_orbit_model(DT, ACCEL_PSD, POS_STD)
    ekf = make_orbit_filter(model, LEO[:3], LEO[3:], 0.01)
    x, P = ekf.x.copy(), ekf.P.copy()
    ekf.predict(dt=25.0)
    F = model.F_jac(x, None, 25.0)
    np.testing.assert_array_equal(ekf.x, model.f(x, None, 25.0))
    np.testing.assert_allclose(ekf.P, F @ P @ F.T + model.process_noise(x, None, 25.0), rtol=1e-15, atol=0)


def test_callable_process_noise_is_evaluated_at_each_predicts_previous_posterior_control_and_dt():
    calls = []

    def Q(x, u, dt):
        calls.append((x.tolist(), None if u is None else u.tolist(), dt))
        return dt * np.eye(2)

    ekf = _constant_velocity_filter(Q)
    ekf.predict(dt=2.0)
    # F = [[1, 2], [0, 1]]: F I F^T = [[5, 2], [2, 1]], plus Q(2) = 2 I.
    np.testing.assert_array_equal(ekf.P, [[7.0, 2.0], [2.0, 3.0]])
    np.testing.assert_array_equal(ekf.x, [4.0, 2.0])
    ekf.predict([7.0], dt=0.5)
    assert calls == [([0.0, 2.0], None, 2.0), ([4.0, 2.0], [7.0], 0.5)]


def test_without_a_dt_predict_uses_the_filters_fixed_dt():
    ekf = _constant_velocity_filter(lambda x, u, dt: dt * np.eye(2), dt=2.0)
    ekf.predict()
    np.testing.assert_array_equal(ekf.P, [[7.0, 2.0], [2.0, 3.0]])
    np.testing.assert_array_equal(ekf.x, [4.0, 2.0])


def test_a_constant_process_noise_matrix_is_used_for_any_dt():
    ekf = _constant_velocity_filter(np.eye(2))
    ekf.predict(dt=2.0)
    np.testing.assert_array_equal(ekf.P, [[6.0, 2.0], [2.0, 2.0]])


def test_numerical_jacobian_differentiates_the_transition_over_the_given_dt():
    ekf = ExtendedKalmanFilter(
        f=lambda x, u, dt: np.array([x[0] + dt * x[1], x[1]]),
        h=lambda x: x[:1],
        Q=np.zeros((2, 2)),
        R=[[1.0]],
        x0=[0.0, 2.0],
        P0=np.eye(2),
    )
    ekf.predict(dt=3.0)
    np.testing.assert_allclose(ekf.F, [[1.0, 3.0], [0.0, 1.0]], atol=1e-9)


def test_callable_process_noise_without_any_dt_raises():
    ekf = _constant_velocity_filter(lambda x, u, dt: dt * np.eye(2))
    with pytest.raises(ValueError, match="dt"):
        ekf.predict()


@pytest.mark.parametrize("dt", [0.0, -1.0, np.nan, np.inf])
def test_bad_dt_raises(dt):
    with pytest.raises(ValueError, match="dt"):
        _constant_velocity_filter(np.eye(2)).predict(dt=dt)
    with pytest.raises(ValueError, match="dt"):
        _constant_velocity_filter(np.eye(2), dt=dt)


def test_callable_process_noise_of_the_wrong_shape_raises():
    with pytest.raises(ValueError, match="Q"):
        _constant_velocity_filter(lambda x, u, dt: np.eye(3)).predict(dt=1.0)


def test_linear_filter_refuses_a_dt():
    kf = LinearKalmanFilter(F=np.eye(2), H=[[1.0, 0.0]], Q=np.eye(2), R=[[1.0]], x0=[0.0, 0.0], P0=np.eye(2))
    with pytest.raises(ValueError, match="dt"):
        kf.predict(dt=1.0)
    with pytest.raises(ValueError, match="dt"):
        kf.step(None, dt=1.0)
