"""The deputy plans from its own estimates (#81): intercept, rendezvous and closing-speed intercept in the mission."""

from datetime import UTC, datetime

import numpy as np
import pytest

from tag.filtering.models import make_orbit_model
from tag.mission import Mission, MissionLog, Planner, PlanningFlightSoftware, Scenario
from tag.propagation import (
    Satellite,
    eci_to_ric,
    plan_closing_speed_intercept,
    plan_intercept,
    plan_rendezvous,
)

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
CHIEF = np.array([6778.0, 0.0, 0.0, 0.0, 6.9, 3.6])  # km, km/s: slightly eccentric, inclined LEO
DEPUTY = np.array([6777.0, -20.0, 5.0, 0.02, 6.9, 3.6])  # a few tens of km away
TARGET = np.array([0.5, -2.0, 0.1])  # RIC position about the chief, km
TARGET_STATE = np.array([0.5, -2.0, 0.1, 0.0002, -0.0005, 0.0001])  # RIC state about the chief, km, km/s
CHIEF_SAT, DEPUTY_SAT = Satellite("chief"), Satellite("deputy")
PLAN_AT, DEPART_AT, TOF = 60.0, 70.0, 1200.0


def _fly(
    planner: Planner,
    *,
    chief_P0: np.ndarray | None = None,
    seed: int = 0,
    plan_at: float = PLAN_AT,
    depart_at: float = DEPART_AT,
    base_tick: float = 10.0,
) -> tuple[PlanningFlightSoftware, MissionLog]:
    """No truth noise; the chief coasts, the deputy (no sensors; exact knowledge of itself, and of the chief unless
    ``chief_P0``) plans at ``plan_at`` to depart at ``depart_at``. The flight software and the log."""
    exact = np.zeros((6, 6))
    scenario = Scenario(
        epoch=EPOCH,
        base_tick=base_tick,
        t_max=DEPART_AT + TOF,
        initial_states={CHIEF_SAT: CHIEF, DEPUTY_SAT: DEPUTY},
        accel_psd=0.0,
        initial_knowledge={
            (DEPUTY_SAT, DEPUTY_SAT): exact,
            (DEPUTY_SAT, CHIEF_SAT): exact if chief_P0 is None else chief_P0,
        },
    )
    fsw = PlanningFlightSoftware(
        DEPUTY_SAT,
        10.0,
        make_orbit_model(10.0, 0.0, 0.01),
        {},
        target=CHIEF_SAT,
        planner=planner,
        plan_at=plan_at,
        depart_at=depart_at,
    )
    log = Mission(scenario, [fsw], np.random.default_rng(seed)).run()
    return fsw, log


def _arrival_ric(log: MissionLog) -> np.ndarray:
    return eci_to_ric(log.truth[CHIEF_SAT].eci_states[-1], log.truth[DEPUTY_SAT].eci_states[-1])


def test_with_exact_knowledge_an_intercept_reaches_the_target() -> None:
    _, log = _fly(lambda deputy, chief: plan_intercept(deputy, chief, TOF, TARGET))
    np.testing.assert_allclose(_arrival_ric(log)[:3], TARGET, rtol=0, atol=1e-6)


def test_with_exact_knowledge_a_rendezvous_reaches_the_target_ric_state() -> None:
    fsw, log = _fly(lambda deputy, chief: plan_rendezvous(deputy, chief, TOF, TARGET_STATE))
    ric = _arrival_ric(log)
    np.testing.assert_allclose(ric[:3], TARGET_STATE[:3], rtol=0, atol=1e-6)
    np.testing.assert_allclose(ric[3:], TARGET_STATE[3:], rtol=0, atol=1e-9)
    assert fsw.plan is not None
    np.testing.assert_array_equal([m.t for m in log.commanded[DEPUTY_SAT]], [DEPART_AT, DEPART_AT + TOF])


@pytest.mark.parametrize("closing_speed", [0.0, 0.002])
def test_with_exact_knowledge_a_closing_speed_intercept_arrives_at_that_speed(closing_speed: float) -> None:
    _, log = _fly(lambda deputy, chief: plan_closing_speed_intercept(deputy, chief, TOF, TARGET, closing_speed))
    ric = _arrival_ric(log)
    np.testing.assert_allclose(ric[:3], TARGET, rtol=0, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(ric[3:]), closing_speed, rtol=0, atol=1e-9)


def test_the_deputy_plans_from_its_estimate_of_the_chief_not_from_the_truth() -> None:
    # Only the chief's knowledge is wrong (and never corrected: no measurements of it), so the deputy reaches the
    # target about where it believes the chief is, and misses it about the true chief by about that error.
    chief_P0 = np.diag([0.1**2] * 3 + [1e-4**2] * 3)
    fsw, log = _fly(lambda deputy, chief: plan_intercept(deputy, chief, TOF, TARGET), chief_P0=chief_P0, seed=3)
    assert fsw.planned_from is not None
    deputy_truth = log.truth[DEPUTY_SAT].eci_states
    # The truth row at departure is post-burn, so only its position is the pre-burn one planned from.
    np.testing.assert_allclose(fsw.planned_from[0][:3], deputy_truth[round(DEPART_AT / 10.0), :3], rtol=0, atol=1e-8)
    believed_chief = log.estimates[(DEPUTY_SAT, CHIEF_SAT)].eci_states[-1]
    np.testing.assert_allclose(eci_to_ric(believed_chief, deputy_truth[-1])[:3], TARGET, rtol=0, atol=1e-6)
    miss = np.linalg.norm(_arrival_ric(log)[:3] - TARGET)
    assert 0.01 < miss < 10.0


def test_planning_needs_a_wake_and_a_later_departure() -> None:
    with pytest.raises(ValueError, match="plan_at of deputy = 5.0 s is not a wake"):
        _fly(lambda deputy, chief: plan_intercept(deputy, chief, TOF, TARGET), plan_at=5.0, base_tick=5.0)
    with pytest.raises(ValueError, match="plan_at of deputy = 65.0 s"):
        _fly(lambda deputy, chief: plan_intercept(deputy, chief, TOF, TARGET), plan_at=65.0)
    with pytest.raises(ValueError, match="depart_at of deputy = 60.0 s is not after plan_at = 60.0 s"):
        _fly(lambda deputy, chief: plan_intercept(deputy, chief, TOF, TARGET), depart_at=PLAN_AT)
