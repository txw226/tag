from datetime import UTC, datetime

import numpy as np
import pytest

from tag.filtering.sims import formation
from tag.propagation import (
    Ephemeris,
    HyperbolicOrbitError,
    Satellite,
    TwoBodyOrbit,
    eci_to_ric,
    plan_intercept,
)

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
CHIEF = np.array([6778.0, 0.0, 0.0, 0.0, 6.9, 3.6])  # km, km/s: slightly eccentric, inclined LEO
DEPUTY = np.array([6777.0, -20.0, 5.0, 0.02, 6.9, 3.6])  # a few tens of km away
TARGET = np.array([0.5, -2.0, 0.1])  # RIC position about the chief, km


def arrival_ric(deputy: np.ndarray, chief: np.ndarray, tof: float, plan_manoeuvres: tuple) -> np.ndarray:
    """The deputy's RIC state about the two-body chief at tof, propagated with the plan's manoeuvres."""
    ts = np.array([0.0, tof / 2, tof])
    flown = Ephemeris.from_two_body_orbit(TwoBodyOrbit(deputy), EPOCH, ts, manoeuvres=plan_manoeuvres)
    chief_states = TwoBodyOrbit(chief).propagate_many(ts)
    return eci_to_ric(chief_states[-1], flown.eci_states[-1])


def test_intercept_reaches_the_target_ric_position_at_the_time_of_flight() -> None:
    plan = plan_intercept(DEPUTY, CHIEF, 1800.0, TARGET)
    ric = arrival_ric(DEPUTY, CHIEF, 1800.0, plan.manoeuvres)
    np.testing.assert_allclose(ric[:3], TARGET, rtol=0, atol=1e-6)  # 1e-10 of |r2| is ~0.7 mm


def test_intercept_total_dv_is_the_manoeuvre_magnitude_and_arrival_state_matches_the_flown_deputy() -> None:
    plan = plan_intercept(DEPUTY, CHIEF, 1800.0, TARGET)
    (manoeuvre,) = plan.manoeuvres
    assert manoeuvre.t == 0.0 and manoeuvre.frame == "eci"
    assert plan.total_dv == np.linalg.norm(manoeuvre.dv)
    assert (plan.revs, plan.branch) == (0, None)
    flown = Ephemeris.from_two_body_orbit(TwoBodyOrbit(DEPUTY), EPOCH, [0.0, 1800.0], manoeuvres=plan.manoeuvres)
    np.testing.assert_allclose(plan.arrival_state[:3], flown.eci_states[-1, :3], rtol=0, atol=1e-6)
    np.testing.assert_allclose(plan.arrival_state[3:], flown.eci_states[-1, 3:], rtol=0, atol=1e-9)


def test_shifted_offsets_the_manoeuvre_times_and_keeps_the_rest() -> None:
    plan = plan_intercept(DEPUTY, CHIEF, 1800.0, TARGET)
    moved = plan.shifted(250.0)
    assert [m.t for m in moved.manoeuvres] == [250.0]
    np.testing.assert_array_equal(moved.manoeuvres[0].dv, plan.manoeuvres[0].dv)
    assert moved.manoeuvres[0].frame == "eci"
    assert (moved.total_dv, moved.revs, moved.branch) == (plan.total_dv, plan.revs, plan.branch)
    np.testing.assert_array_equal(moved.arrival_state, plan.arrival_state)


def test_a_time_of_flight_needing_a_hyperbolic_arc_is_refused() -> None:
    far_ahead = np.array([0.0, 2000.0, 0.0])  # 2000 km ahead, in a minute: ~33 km/s, far above escape
    with pytest.raises(HyperbolicOrbitError, match="Lambert arc"):
        plan_intercept(DEPUTY, CHIEF, 60.0, far_ahead)


def test_a_polar_deputy_plans_a_prograde_intercept_along_its_own_motion() -> None:
    chief = np.array([0.0, 0.0, 6878.0, -7.6127, 0.0, 0.0])  # circular polar, over the north pole
    deputy = chief + np.array([0.0, 0.0, -0.5, 0.0, 0.0, 0.0])
    plan = plan_intercept(deputy, chief, 1500.0, TARGET)
    np.testing.assert_allclose(arrival_ric(deputy, chief, 1500.0, plan.manoeuvres)[:3], TARGET, rtol=0, atol=1e-6)
    departed = deputy[3:] + plan.manoeuvres[0].dv
    assert np.dot(np.cross(deputy[:3], departed), np.cross(deputy[:3], deputy[3:])) > 0.0
    assert plan.total_dv < 0.01  # a few m/s, not a reversal of the orbit


def test_a_shifted_plan_flies_in_the_formation_sim() -> None:
    deputy_sat, chief_sat = Satellite("deputy"), Satellite("chief")
    t0, tof = 60.0, 1200.0
    plan = plan_intercept(TwoBodyOrbit(DEPUTY).propagate(t0), TwoBodyOrbit(CHIEF).propagate(t0), tof, TARGET)
    run = formation.simulate(
        EPOCH,
        {chief_sat: CHIEF, deputy_sat: DEPUTY},
        dt=10.0,
        t_max=t0 + tof,
        accel_noise_std=0.0,
        position_noise_std=0.0,
        rng=np.random.default_rng(0),
        manoeuvres={deputy_sat: plan.shifted(t0).manoeuvres},
    )
    ric = eci_to_ric(run.truth[chief_sat].eci_states[-1], run.truth[deputy_sat].eci_states[-1])
    np.testing.assert_allclose(ric[:3], TARGET, rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    ("deputy", "chief", "tof", "target", "match"),
    [
        (DEPUTY[:5], CHIEF, 1800.0, TARGET, r"deputy state must have shape \(6,\)"),
        (DEPUTY, np.full(6, np.nan), 1800.0, TARGET, "chief state must be finite"),
        (DEPUTY, CHIEF, 0.0, TARGET, "tof"),
        (DEPUTY, CHIEF, -5.0, TARGET, "tof"),
        (DEPUTY, CHIEF, np.inf, TARGET, "tof"),
        (DEPUTY, CHIEF, 1800.0, TARGET[:2], r"target RIC position must have shape \(3,\)"),
        (DEPUTY, CHIEF, 1800.0, [0.0, np.nan, 0.0], "target RIC position must be finite"),
    ],
)
def test_intercept_input_is_validated(
    deputy: np.ndarray, chief: np.ndarray, tof: float, target: np.ndarray, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        plan_intercept(deputy, chief, tof, target)
