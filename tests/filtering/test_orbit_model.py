"""The orbit filter model in tag.filtering.models: transition, Jacobian and process noise over any dt, a known
manoeuvre as a control input, and the elliptic-posterior check. (Filtering on the mission: tests/mission.)"""

from datetime import UTC, datetime

import numpy as np
import pytest

from tag.filtering.kalman import numerical_jacobian
from tag.filtering.models import OrbitModel, is_elliptic, make_orbit_filter, make_orbit_model
from tag.propagation import (
    EARTH_MU,
    Ephemeris,
    HyperbolicOrbitError,
    Manoeuvre,
    TwoBodyOrbit,
    keplerian_to_cartesian,
    propagate_burn_step,
    propagate_burn_step_with_stm,
)

DT = 10.0
ACCEL_PSD = 1e-11
POS_STD = 0.01
LEO = keplerian_to_cartesian([6878.0, 0.01, np.radians(51.6), 0.3, 1.0, 0.5])
DV = np.array([2e-3, -1e-3, 5e-4])


def test_transition_and_jacobian_take_a_dt_defaulting_to_the_models():
    m = make_orbit_model(DT, ACCEL_PSD, POS_STD)
    assert isinstance(m, OrbitModel)
    x, stm = TwoBodyOrbit(LEO).propagate_with_stm(37.0)
    np.testing.assert_array_equal(m.f(LEO, None, 37.0), x)
    np.testing.assert_array_equal(m.F_jac(LEO, None, 37.0), stm)
    np.testing.assert_array_equal(m.f(LEO), TwoBodyOrbit(LEO).propagate(DT))
    np.testing.assert_array_equal(m.f(LEO, None, None), TwoBodyOrbit(LEO).propagate(DT))


def test_a_burn_must_fall_within_the_given_dt():
    m = make_orbit_model(DT, ACCEL_PSD, POS_STD)
    u = np.append(DV, 25.0)
    np.testing.assert_array_equal(m.f(LEO, u, 30.0), propagate_burn_step(LEO, 30.0, DV, 25.0))
    with pytest.raises(ValueError, match="tau"):
        m.f(LEO, u)  # tau = 25 s is past the model's 10 s


def test_orbit_filter_rejects_a_non_elliptic_posterior_and_starts_from_the_fix():
    m = make_orbit_model(DT, ACCEL_PSD, POS_STD)
    ekf = make_orbit_filter(m, LEO[:3], LEO[3:], 0.01)
    np.testing.assert_array_equal(ekf.x, LEO)
    np.testing.assert_array_equal(ekf.P[:3, :3], POS_STD**2 * np.eye(3))
    assert ekf.accept_posterior is not None
    assert not ekf.accept_posterior(np.concatenate([LEO[:3], 1.5 * LEO[3:]]), ekf.P)
    assert is_elliptic(LEO)
    with pytest.raises(ValueError, match="missing"):
        make_orbit_filter(m, [np.nan, 0.0, 0.0], LEO[3:], 0.01)


def test_transition_is_two_body_and_its_jacobian_is_the_stm():
    m = make_orbit_model(DT, ACCEL_PSD, POS_STD)
    np.testing.assert_array_equal(m.f(LEO), TwoBodyOrbit(LEO, EARTH_MU).propagate(DT))
    # Relative to each column's scale: position columns (1/km) and velocity columns (s) differ by ~1e4.
    F, F_num = m.F_jac(LEO), numerical_jacobian(m.f, LEO)
    np.testing.assert_allclose(F, F_num, rtol=0, atol=1e-6 * np.abs(F_num).max())


def test_is_elliptic():
    assert is_elliptic(LEO)
    escape = LEO.copy()
    escape[3:] *= 1.5  # 1.5x circular-ish speed is past escape (sqrt 2)
    assert not is_elliptic(escape)
    assert not is_elliptic(np.zeros(6))
    assert not is_elliptic([np.nan, 0, 0, 0, 7.5, 0])


def test_without_the_hook_a_corrupt_fix_breaks_the_next_predict():
    # A fix reported in metres instead of km leaves a hyperbolic posterior, which two-body can't propagate.
    ekf = make_orbit_filter(make_orbit_model(DT, ACCEL_PSD, POS_STD), LEO[:3], LEO[3:], 0.01)
    ekf.accept_posterior = None
    ekf.predict()
    ekf.update(1000.0 * TwoBodyOrbit(LEO).propagate(DT)[:3])
    with pytest.raises(HyperbolicOrbitError, match="not elliptic"):
        ekf.predict()


def test_model_follows_a_changed_dt_or_mu():
    m = make_orbit_model(DT, ACCEL_PSD, POS_STD)
    m.f(LEO)
    m.dt = 2 * DT
    np.testing.assert_array_equal(m.f(LEO), TwoBodyOrbit(LEO).propagate(2 * DT))
    m.mu = 0.9 * EARTH_MU
    np.testing.assert_array_equal(m.F_jac(LEO), TwoBodyOrbit(LEO, 0.9 * EARTH_MU).propagate_with_stm(2 * DT)[1])


# --- Known manoeuvre as a control input u = [dv_x, dv_y, dv_z (ECI), tau] ----------------------


@pytest.mark.parametrize("tau", [0.3 * DT, DT])
def test_manoeuvre_transition_restarts_two_body_from_the_post_manoeuvre_state(tau):
    m = make_orbit_model(DT, ACCEL_PSD, POS_STD)
    pre = TwoBodyOrbit(LEO).propagate(tau)
    post = pre + np.concatenate([np.zeros(3), DV])
    expected = TwoBodyOrbit(post).propagate(DT - tau)
    np.testing.assert_allclose(m.f(LEO, np.append(DV, tau)), expected, rtol=1e-14)


@pytest.mark.parametrize("frame", ["eci", "ric"])
@pytest.mark.parametrize("tau", [0.3 * DT, DT])
def test_manoeuvre_transition_matches_the_manoeuvre_aware_ephemeris_over_one_step(tau, frame):
    m = make_orbit_model(DT, ACCEL_PSD, POS_STD)
    manoeuvre = Manoeuvre(tau, DV, frame=frame)
    ephemeris = Ephemeris.from_two_body_orbit(
        TwoBodyOrbit(LEO), datetime(2026, 12, 11, 12, 0, tzinfo=UTC), [0.0, DT], [manoeuvre]
    )
    u = np.append(manoeuvre.dv_eci(TwoBodyOrbit(LEO).propagate(tau)), tau)
    np.testing.assert_allclose(m.f(LEO, u), ephemeris.eci_states[1], rtol=1e-14)


@pytest.mark.parametrize("tau", [0.3 * DT, DT])
def test_manoeuvre_jacobian_matches_a_central_difference_of_the_transition(tau):
    m = make_orbit_model(DT, ACCEL_PSD, POS_STD)
    u = np.append(DV, tau)
    F, F_num = m.F_jac(LEO, u), numerical_jacobian(lambda x: m.f(x, u), LEO)
    np.testing.assert_allclose(F, F_num, rtol=0, atol=1e-6 * np.abs(F_num).max())


@pytest.mark.parametrize("u", [None, np.full(4, np.nan)])
def test_no_manoeuvre_control_is_bit_identical_to_no_control(u):
    m = make_orbit_model(DT, ACCEL_PSD, POS_STD)
    x, stm = TwoBodyOrbit(LEO, EARTH_MU).propagate_with_stm(DT)
    np.testing.assert_array_equal(m.f(LEO, u), x)
    np.testing.assert_array_equal(m.F_jac(LEO, u), stm)


@pytest.mark.parametrize(
    "u, match",
    [
        (np.append(DV, 0.0), "tau"),
        (np.append(DV, -1.0), "tau"),
        (np.append(DV, DT * (1 + 1e-12)), "tau"),
        ([np.nan, 0.0, 0.0, 5.0], "finite"),
        ([0.0, 0.0, np.inf, 5.0], "finite"),
        (np.append(DV, np.nan), "finite"),
        (DV, "shape"),
        (np.zeros((1, 4)), "shape"),
    ],
)
def test_bad_control_raises(u, match):
    m = make_orbit_model(DT, ACCEL_PSD, POS_STD)
    with pytest.raises(ValueError, match=match):
        m.f(LEO, u)
    with pytest.raises(ValueError, match=match):
        m.F_jac(LEO, u)


def test_transition_and_jacobian_share_one_propagation_keyed_on_the_control(monkeypatch):
    import tag.filtering.models.orbit as orbit_module

    propagations = []

    def counting_propagate(*args, **kwargs):
        propagations.append(args)
        return propagate_burn_step_with_stm(*args, **kwargs)

    monkeypatch.setattr(orbit_module, "propagate_burn_step_with_stm", counting_propagate)
    m = make_orbit_model(DT, ACCEL_PSD, POS_STD)
    u = np.append(DV, 0.5 * DT)
    x_manoeuvre = m.f(LEO, u)
    assert len(propagations) == 1
    m.F_jac(LEO, u)
    assert len(propagations) == 1
    # A different control, or none, is a new propagation with a different result.
    u2 = np.append(DV, 0.25 * DT)
    assert not np.array_equal(m.f(LEO, u2), x_manoeuvre)
    assert len(propagations) == 2
    m.F_jac(LEO, u2)
    assert len(propagations) == 2
    assert not np.array_equal(m.f(LEO), x_manoeuvre)
    assert len(propagations) == 3
