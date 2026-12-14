"""The orbit filter model in tag.filtering.models: transition, Jacobian and process noise over any dt."""

import numpy as np
import pytest

from tag.filtering.models import OrbitModel, is_elliptic, make_orbit_filter, make_orbit_model
from tag.propagation import TwoBodyOrbit, keplerian_to_cartesian, propagate_burn_step

DT = 10.0
ACCEL_STD = 1e-6
POS_STD = 0.01
LEO = keplerian_to_cartesian([6878.0, 0.01, np.radians(51.6), 0.3, 1.0, 0.5])
DV = np.array([2e-3, -1e-3, 5e-4])


def test_transition_and_jacobian_take_a_dt_defaulting_to_the_models():
    m = make_orbit_model(DT, ACCEL_STD, POS_STD)
    assert isinstance(m, OrbitModel)
    x, stm = TwoBodyOrbit(LEO).propagate_with_stm(37.0)
    np.testing.assert_array_equal(m.f(LEO, None, 37.0), x)
    np.testing.assert_array_equal(m.F_jac(LEO, None, 37.0), stm)
    np.testing.assert_array_equal(m.f(LEO), TwoBodyOrbit(LEO).propagate(DT))
    np.testing.assert_array_equal(m.f(LEO, None, None), TwoBodyOrbit(LEO).propagate(DT))


def test_a_burn_must_fall_within_the_given_dt():
    m = make_orbit_model(DT, ACCEL_STD, POS_STD)
    u = np.append(DV, 25.0)
    np.testing.assert_array_equal(m.f(LEO, u, 30.0), propagate_burn_step(LEO, 30.0, DV, 25.0))
    with pytest.raises(ValueError, match="tau"):
        m.f(LEO, u)  # tau = 25 s is past the model's 10 s


def test_process_noise_is_that_of_an_acceleration_held_over_the_interval():
    m = make_orbit_model(DT, ACCEL_STD, POS_STD)
    Q = m.process_noise(2.0)
    # Held acceleration a: dr = a dt^2 / 2 = 2a, dv = a dt = 2a, per axis.
    np.testing.assert_allclose(Q[:3, :3], 4e-12 * np.eye(3), rtol=1e-15)
    np.testing.assert_allclose(Q[:3, 3:], 4e-12 * np.eye(3), rtol=1e-15)
    np.testing.assert_allclose(Q[3:, 3:], 4e-12 * np.eye(3), rtol=1e-15)
    np.testing.assert_array_equal(m.process_noise(), m.Q)
    np.testing.assert_array_equal(m.process_noise(DT), m.Q)


def test_orbit_filter_rejects_a_non_elliptic_posterior_and_starts_from_the_fix():
    m = make_orbit_model(DT, ACCEL_STD, POS_STD)
    ekf = make_orbit_filter(m, LEO[:3], LEO[3:], 0.01)
    np.testing.assert_array_equal(ekf.x, LEO)
    np.testing.assert_array_equal(ekf.P[:3, :3], POS_STD**2 * np.eye(3))
    assert ekf.accept_posterior is not None
    assert not ekf.accept_posterior(np.concatenate([LEO[:3], 1.5 * LEO[3:]]), ekf.P)
    assert is_elliptic(LEO)
    with pytest.raises(ValueError, match="missing"):
        make_orbit_filter(m, [np.nan, 0.0, 0.0], LEO[3:], 0.01)
