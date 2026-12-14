from datetime import UTC, datetime

import numpy as np
import pytest

from tag.propagation import (
    EARTH_MU,
    Ephemeris,
    Manoeuvre,
    TwoBodyOrbit,
    propagate_burn_step,
    propagate_burn_step_with_stm,
)

LEO = np.array([6778.0, 0.0, 0.0, 0.0, 6.9, 3.6])  # km, km/s, slightly eccentric and inclined
DT = 10.0
DV = np.array([2e-3, -1e-3, 5e-4])  # km/s


@pytest.mark.parametrize("tau", [0.3 * DT, DT])
def test_burn_step_restarts_two_body_from_the_post_burn_state(tau):
    pre = TwoBodyOrbit(LEO).propagate(tau)
    post = pre + np.concatenate([np.zeros(3), DV])
    expected = TwoBodyOrbit(post).propagate(DT - tau) if tau < DT else post
    np.testing.assert_allclose(propagate_burn_step(LEO, DT, DV, tau), expected, rtol=1e-14)


@pytest.mark.parametrize("frame", ["eci", "ric"])
@pytest.mark.parametrize("tau", [0.3 * DT, DT])
def test_burn_step_matches_the_manoeuvre_aware_ephemeris_over_one_step(tau, frame):
    manoeuvre = Manoeuvre(tau, DV, frame=frame)
    ephemeris = Ephemeris.from_two_body_orbit(
        TwoBodyOrbit(LEO), datetime(2026, 12, 11, 12, 0, tzinfo=UTC), [0.0, DT], [manoeuvre]
    )
    dv = manoeuvre.dv_eci(TwoBodyOrbit(LEO).propagate(tau))
    np.testing.assert_allclose(propagate_burn_step(LEO, DT, dv, tau), ephemeris.eci_states[1], rtol=1e-14)


def test_no_burn_is_bit_identical_to_plain_propagation():
    mu = 0.9 * EARTH_MU
    np.testing.assert_array_equal(propagate_burn_step(LEO, DT, mu=mu), TwoBodyOrbit(LEO, mu).propagate(DT))


def _central_difference(f, x, h=1e-6):
    """Central-difference Jacobian of f at x, steps scaled to each component (km or km/s)."""
    steps = h * np.maximum(np.abs(x), 1.0)
    return np.stack([(f(x + e) - f(x - e)) / (2 * e.sum()) for e in np.diag(steps)], axis=1)


@pytest.mark.parametrize("tau", [0.3 * DT, DT, None])
def test_burn_step_stm_matches_a_central_difference(tau):
    dv = None if tau is None else DV
    rv, stm = propagate_burn_step_with_stm(LEO, DT, dv, tau)
    np.testing.assert_array_equal(rv, propagate_burn_step(LEO, DT, dv, tau))
    numerical = _central_difference(lambda x: propagate_burn_step(x, DT, dv, tau), LEO)
    np.testing.assert_allclose(stm, numerical, rtol=0, atol=1e-6 * np.abs(numerical).max())


def test_no_burn_stm_is_bit_identical_to_plain_propagation():
    mu = 0.9 * EARTH_MU
    rv, stm = propagate_burn_step_with_stm(LEO, DT, mu=mu)
    expected_rv, expected_stm = TwoBodyOrbit(LEO, mu).propagate_with_stm(DT)
    np.testing.assert_array_equal(rv, expected_rv)
    np.testing.assert_array_equal(stm, expected_stm)


@pytest.mark.parametrize(
    "dv, tau, match",
    [
        (DV, 0.0, "tau"),
        (DV, -1.0, "tau"),
        (DV, DT * (1 + 1e-12), "tau"),
        (DV, np.nan, "finite"),
        (DV, np.inf, "finite"),
        ([np.nan, 0.0, 0.0], 5.0, "finite"),
        ([0.0, 0.0, np.inf], 5.0, "finite"),
        (np.append(DV, 5.0), 5.0, "shape"),
        (DV[None], 5.0, "shape"),
        (DV, None, "both"),
        (None, 5.0, "both"),
    ],
)
@pytest.mark.parametrize("propagate", [propagate_burn_step, propagate_burn_step_with_stm])
def test_bad_burn_raises(propagate, dv, tau, match):
    with pytest.raises(ValueError, match=match):
        propagate(LEO, DT, dv, tau)
