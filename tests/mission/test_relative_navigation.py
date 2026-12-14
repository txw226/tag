"""Relative navigation on the mission (#55): a deputy measures range and bearing to a coasting chief and tracks it
in one joint EKF with itself (its own GNSS fixes plus the relative measurements). The true sensor against its assumed
model, the joint filter's reports, and Monte Carlo NEES of the deputy's estimate of the chief."""

from datetime import UTC, datetime

import numpy as np
import pytest

from tag.filtering.models import make_orbit_model
from tag.mission import (
    Clock,
    ColdStart,
    GnssSensor,
    InitialKnowledge,
    Measurement,
    Mission,
    MissionLog,
    OpenLoopFlightSoftware,
    OrbitTracker,
    RangeBearingSensor,
    Scenario,
)
from tag.propagation import Satellite, keplerian_to_cartesian

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
CHIEF, DEPUTY = Satellite("chief"), Satellite("deputy")
DT = 10.0  # s: base tick, sensor periods and wake period
ACCEL_PSD = 1e-11  # km^2/s^3 (≈ 1 mm/s^2 held over 10 s)
POS_STD = 0.01  # km, GNSS (10 m)
RANGE_STD = 0.005  # km (5 m)
BEARING_STD = 1e-4  # rad (0.2 m across at 2 km)
T_MAX = 1200.0  # s
OWN_P0 = np.diag([POS_STD**2] * 3 + [1e-5**2] * 3)
# 20 m, 2 cm/s: well above the relative sensor's precision, yet small enough at 2 km for the EKF's linearization (from
# 50 m the bearing's curvature, ~(50 m)^2 / 2 km, is several times its noise and the first wakes' NEES spikes).
CHIEF_P0 = np.diag([0.02**2] * 3 + [2e-5**2] * 3)

CHIEF_STATE = keplerian_to_cartesian([6878.0, 0.001, np.radians(51.6), 0.3, 1.0, 0.5])
DEPUTY_STATE = keplerian_to_cartesian([6878.0, 0.001, np.radians(51.6), 0.3, 1.0, 0.5 - 2.0 / 6878.0])  # ~2 km behind


def _sensors() -> tuple[GnssSensor, RangeBearingSensor]:
    return (
        GnssSensor("gnss", DEPUTY, period=DT, std=POS_STD),
        RangeBearingSensor("lidar", DEPUTY, CHIEF, period=DT, range_std=RANGE_STD, bearing_std=BEARING_STD),
    )


def fly(rng: np.random.Generator, *, t_max: float = T_MAX) -> MissionLog:
    gnss, lidar = _sensors()
    scenario = Scenario(
        epoch=EPOCH,
        base_tick=DT,
        t_max=t_max,
        initial_states={CHIEF: CHIEF_STATE, DEPUTY: DEPUTY_STATE},
        accel_psd=ACCEL_PSD,
        sensors=(gnss, lidar),
        initial_knowledge={(DEPUTY, DEPUTY): OWN_P0, (DEPUTY, CHIEF): CHIEF_P0},
    )
    fsw = OpenLoopFlightSoftware(
        DEPUTY,
        DT,
        make_orbit_model(DT, ACCEL_PSD, POS_STD),
        {gnss.name: gnss.assumed_model(), lidar.name: lidar.assumed_model()},
        targets=(CHIEF,),
    )
    return Mission(scenario, [fsw], rng).run()


def test_the_true_sensor_measures_the_assumed_model_plus_its_noise():
    noiseless = RangeBearingSensor("lidar", DEPUTY, CHIEF, period=DT, range_std=0.0, bearing_std=0.0)
    z = noiseless.measure(DEPUTY_STATE, CHIEF_STATE, np.random.default_rng(0))
    np.testing.assert_array_equal(z, noiseless.assumed_model().h(np.concatenate([DEPUTY_STATE, CHIEF_STATE])))
    assert z[0] == pytest.approx(2.0, rel=1e-3)
    _, lidar = _sensors()
    model = lidar.assumed_model()
    np.testing.assert_array_equal(model.R, np.diag([RANGE_STD**2, BEARING_STD**2, BEARING_STD**2]))
    assert model.name == "lidar"
    zs = np.array([lidar.measure(DEPUTY_STATE, CHIEF_STATE, np.random.default_rng(i)) for i in range(4000)])
    np.testing.assert_allclose(zs.std(axis=0), [RANGE_STD, BEARING_STD, BEARING_STD], rtol=0.05)


def test_the_true_sensor_needs_two_satellites_and_valid_noise():
    with pytest.raises(ValueError, match="observer and target must differ"):
        RangeBearingSensor("lidar", DEPUTY, DEPUTY, period=DT, range_std=0.01, bearing_std=1e-4)
    with pytest.raises(ValueError, match="range_std"):
        RangeBearingSensor("lidar", DEPUTY, CHIEF, period=DT, range_std=-1.0, bearing_std=1e-4)
    with pytest.raises(ValueError, match="bearing_std"):
        RangeBearingSensor("lidar", DEPUTY, CHIEF, period=DT, range_std=0.01, bearing_std=float("nan"))


def test_the_deputy_locks_on_to_the_chief_and_reports_both_estimates():
    log = fly(np.random.default_rng(3))
    assert set(log.estimates) == {(DEPUTY, DEPUTY), (DEPUTY, CHIEF)}
    # GNSS updates are on the deputy's own filter channel, the relative ones on the chief's.
    assert set(log.filters[(DEPUTY, DEPUTY)].sensor) == {"gnss"}
    assert set(log.filters[(DEPUTY, CHIEF)].sensor) == {"lidar"}
    assert log.filters[(DEPUTY, CHIEF)].t.size == T_MAX / DT
    chief, deputy = log.estimates[(DEPUTY, CHIEF)], log.estimates[(DEPUTY, DEPUTY)]
    assert chief.covariances is not None and deputy.covariances is not None
    # Predicted alone over the 20 min, the chief's position would spread to ~75 m 1σ; measured, it is known about as
    # well as the deputy knows itself from GNSS.
    chief_sigma = np.sqrt(np.trace(chief.covariances[-1, :3, :3]))
    assert chief_sigma < 1.2 * np.sqrt(np.trace(deputy.covariances[-1, :3, :3]))
    # The relative position is known far better than either absolute one: the joint filter's correlations.
    relative_error = (chief.eci_states[-1, :3] - deputy.eci_states[-1, :3]) - (
        log.truth[CHIEF].eci_states[-1, :3] - log.truth[DEPUTY].eci_states[-1, :3]
    )
    assert np.linalg.norm(relative_error) < 0.003


def nees(log: MissionLog, pair: tuple[Satellite, Satellite]) -> np.ndarray:
    estimate = log.estimates[pair]
    assert estimate.covariances is not None
    err = estimate.eci_states[1:] - log.truth[pair[1]].eci_states[1:]
    return np.einsum("ki,kij,kj->k", err, np.linalg.inv(estimate.covariances[1:]), err).astype(float)


def pooled_nees(seed: int, runs: int = 30) -> tuple[float, float]:
    """Pooled NEES of the deputy's estimates of the chief and of itself over ``runs`` runs."""
    rng = np.random.default_rng(seed)
    chief, own = [], []
    for _ in range(runs):
        log = fly(rng)
        chief.append(nees(log, (DEPUTY, CHIEF)))
        own.append(nees(log, (DEPUTY, DEPUTY)))
    return float(np.concatenate(chief).mean()), float(np.concatenate(own).mean())


# Bounds from a 20-seed sweep (seeds 0-19, 30 runs each): the chief's 5.68-6.26, the deputy's own 5.51-6.38.
CHIEF_NEES_BOUNDS = (5.4, 6.6)
OWN_NEES_BOUNDS = (5.2, 6.7)


def test_nees_of_the_deputys_chief_estimate_is_consistent():
    chief, own = pooled_nees(seed=7)
    assert CHIEF_NEES_BOUNDS[0] < chief < CHIEF_NEES_BOUNDS[1]
    assert OWN_NEES_BOUNDS[0] < own < OWN_NEES_BOUNDS[1]


def test_tracking_needs_the_observer_and_distinct_targets():
    gnss, lidar = _sensors()
    model = make_orbit_model(DT, ACCEL_PSD, POS_STD)
    with pytest.raises(ValueError, match="deputy tracks itself already"):
        OpenLoopFlightSoftware(DEPUTY, DT, model, {}, targets=(DEPUTY,))
    with pytest.raises(ValueError, match="a cold start is for a single target"):
        OpenLoopFlightSoftware(DEPUTY, DT, model, {}, targets=(CHIEF,), cold_start=ColdStart(np.zeros(3), 1.0))
    # A tracker on the chief alone can't use the deputy's relative measurement of it: the deputy isn't in its state.
    tracker = OrbitTracker(CHIEF, model, {lidar.name: lidar.assumed_model()})
    clock = Clock(EPOCH, DT, T_MAX)
    tracker.reset(clock, {CHIEF: InitialKnowledge(CHIEF, 0, 0.0, CHIEF_STATE, CHIEF_P0)})
    z = Measurement(k=1, t=DT, sensor=lidar.name, observer=DEPUTY, target=CHIEF, z=np.array([2.0, 0.0, 0.0]))
    with pytest.raises(ValueError, match="doesn't estimate the observer deputy"):
        tracker.process([z], 1)
    # Without the chief among its targets, the deputy ignores measurements of it.
    alone = OrbitTracker(DEPUTY, model, {gnss.name: gnss.assumed_model()})
    alone.reset(clock, {DEPUTY: InitialKnowledge(DEPUTY, 0, 0.0, DEPUTY_STATE, OWN_P0)})
    estimates, updates = alone.process([z], 1)
    assert [e.target for e in estimates] == [DEPUTY] and updates == ()
    with pytest.raises(ValueError, match="no initial knowledge of chief"):
        OrbitTracker((DEPUTY, CHIEF), model, {}).reset(
            clock, {DEPUTY: InitialKnowledge(DEPUTY, 0, 0.0, DEPUTY_STATE, OWN_P0)}
        )
