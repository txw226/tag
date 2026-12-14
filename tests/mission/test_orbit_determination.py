"""Orbit determination on the mission (ported from the orbit sim's tests): one LEO satellite, GNSS fixes every 10 s,
its flight software's own orbit EKF. Monte Carlo NEES consistency, process noise mis-scaled ×4 either way rejected, a
planted corrupt fix being a rejected update, and golden values of a short fixed-seed run."""

from collections.abc import Iterator
from datetime import UTC, datetime

import numpy as np
import pytest

from tag.filtering.models import make_orbit_model
from tag.mission import GnssSensor, Mission, MissionLog, OpenLoopFlightSoftware, Scenario
from tag.propagation import Satellite, keplerian_to_cartesian

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
SAT = Satellite("sat")
DT = 10.0  # s: base tick, GNSS period and wake period
ACCEL_PSD = 1e-11  # km^2/s^3 (≈ 1 mm/s^2 held over 10 s)
POS_STD = 0.01  # km (10 m)
VEL_STD = 0.01  # km/s, initial velocity uncertainty
T_MAX = 1800.0  # s, a third of an orbit
P0 = np.diag([POS_STD**2] * 3 + [VEL_STD**2] * 3)

# LEO, slightly eccentric and inclined: [a, e, i, raan, argp, M] (km, rad).
LEO = keplerian_to_cartesian([6878.0, 0.01, np.radians(51.6), 0.3, 1.0, 0.5])


class UnitSlip:
    """A true GNSS sensor whose fix at tick ``at`` is reported in metres instead of km (1000× too far out), which
    would leave a hyperbolic posterior. The world calls it on every tick its period is due, so with the period one base
    tick, the n-th call is tick n."""

    def __init__(self, inner: GnssSensor, at: int) -> None:
        self.inner, self.at, self._calls = inner, at, 0
        self.name, self.observer, self.target, self.period = inner.name, inner.observer, inner.target, inner.period

    def measure(self, observer_state, target_state, rng):
        self._calls += 1
        z = self.inner.measure(observer_state, target_state, rng)
        return 1000.0 * z if self._calls == self.at else z


class Dropout:
    """A true GNSS sensor that reports no fix (NaN) on its ``at``-th call, as a receiver losing lock would."""

    def __init__(self, inner: GnssSensor, at: int) -> None:
        self.inner, self.at, self._calls = inner, at, 0
        self.name, self.observer, self.target, self.period = inner.name, inner.observer, inner.target, inner.period

    def measure(self, observer_state, target_state, rng):
        self._calls += 1
        z = self.inner.measure(observer_state, target_state, rng)
        return np.full(3, np.nan) if self._calls == self.at else z


def fly(
    rng: np.random.Generator,
    *,
    q_scale: float = 1.0,
    outlier_tick: int | None = None,
    t_max: float = T_MAX,
    dropout_tick: int | None = None,
):
    """One run: the world draws the flight software's initial knowledge from N(truth, P0) at t = 0; its EKF assumes
    process noise ``q_scale`` × the truth's; ``outlier_tick`` plants a corrupt fix, ``dropout_tick`` a missing one."""
    gnss = GnssSensor("gnss", SAT, period=DT, std=POS_STD)
    sensor: GnssSensor | UnitSlip | Dropout = gnss
    if outlier_tick is not None:
        sensor = UnitSlip(gnss, outlier_tick)
    if dropout_tick is not None:
        sensor = Dropout(gnss, dropout_tick)
    scenario = Scenario(
        epoch=EPOCH,
        base_tick=DT,
        t_max=t_max,
        initial_states={SAT: LEO},
        accel_psd=ACCEL_PSD,
        sensors=(sensor,),
        initial_knowledge={(SAT, SAT): P0},
    )
    model = make_orbit_model(DT, q_scale * ACCEL_PSD, POS_STD)
    fsw = OpenLoopFlightSoftware(SAT, DT, model, {"gnss": gnss.assumed_model()})
    return Mission(scenario, [fsw], rng).run()


def nees(log: MissionLog) -> np.ndarray:
    """NEES per wake (t > 0): eᵀ P⁻¹ e, ≈ the state dimension (6) when consistent."""
    estimate = log.estimates[(SAT, SAT)]
    assert estimate.covariances is not None
    err = estimate.eci_states[1:] - log.truth[SAT].eci_states[1:]
    return np.einsum("ki,kij,kj->k", err, np.linalg.inv(estimate.covariances[1:]), err).astype(float)


def nees_runs(q_scale: float = 1.0, runs: int = 50, seed: int = 7, outlier_tick: int | None = None) -> Iterator:
    """(NEES per wake, mission log) for a Monte Carlo set of runs."""
    rng = np.random.default_rng(seed)
    for _ in range(runs):
        log = fly(rng, q_scale=q_scale, outlier_tick=outlier_tick)
        yield nees(log), log


def pooled_nees(q_scale: float = 1.0, seed: int = 7) -> float:
    return float(np.concatenate([e for e, _ in nees_runs(q_scale, seed=seed)]).mean())


# Bounds chosen from a 20-seed sweep (seeds 0-19) on the mission: correct process noise gave 5.76-6.38, Q/4 gave
# 13.04-14.38 and 4Q gave 3.83-4.13.
NEES_BOUNDS = (5.5, 6.7)


def test_nees_is_consistent():
    lo, hi = NEES_BOUNDS
    assert lo < pooled_nees() < hi


@pytest.mark.parametrize("q_scale", [0.25, 4.0])
def test_nees_detects_mistuned_process_noise(q_scale):
    lo, hi = NEES_BOUNDS
    assert not lo < pooled_nees(q_scale) < hi


OUTLIER_TICK = 90  # t = 900 s, mid-arc, after the filter has converged
# From a 20-seed sweep (seeds 0-19) of the NEES pooled over the wakes after the outlier: 5.70-6.30.
POST_OUTLIER_NEES_BOUNDS = (5.4, 6.6)


def test_planted_outlier_is_a_rejected_update_and_the_filter_recovers():
    after = []
    model = make_orbit_model(DT, ACCEL_PSD, POS_STD)
    for e, log in nees_runs(outlier_tick=OUTLIER_TICK):
        stats = log.filters[(SAT, SAT)]
        np.testing.assert_array_equal(stats.t[stats.rejected], [OUTLIER_TICK * DT])
        # Rejected: the estimate at the outlier is the prediction from the wake before it.
        x = log.estimates[(SAT, SAT)].eci_states
        np.testing.assert_array_equal(x[OUTLIER_TICK], model.f(x[OUTLIER_TICK - 1], None, DT))
        assert stats.unabsorbed_run[OUTLIER_TICK] == 1 and stats.unabsorbed_run[-1] == 0
        after.append(e[OUTLIER_TICK:])  # e[i] is at log row i + 1
    lo, hi = POST_OUTLIER_NEES_BOUNDS
    assert lo < np.concatenate(after).mean() < hi


def test_a_fix_reported_as_nan_is_a_skipped_update_in_the_filter_log():
    log = fly(np.random.default_rng(3), t_max=100.0, dropout_tick=4)
    stats = log.filters[(SAT, SAT)]
    np.testing.assert_array_equal(stats.t[stats.skipped], [40.0])
    assert not stats.skipped.flags.writeable and not stats.rejected.any()
    assert np.isnan(stats.nis[3]) and np.isfinite(np.delete(stats.nis, 3)).all()
    # Skipped: the estimate at the dropout is the prediction from the wake before it, and the filter carries on.
    x = log.estimates[(SAT, SAT)].eci_states
    np.testing.assert_array_equal(x[4], make_orbit_model(DT, ACCEL_PSD, POS_STD).f(x[3], None, DT))
    assert np.isfinite(x[1:]).all()  # row 0 (t = 0) is before the first wake
    assert stats.unabsorbed_run[4] == 0


def test_process_noise_matches_the_truth_kicks():
    # Kicks of the truth away from a noise-free step over one base tick have the model's covariance Q.
    model = make_orbit_model(DT, ACCEL_PSD, POS_STD)
    truth = fly(np.random.default_rng(1), t_max=20_000.0).truth[SAT].eci_states
    kicks = truth[1:] - np.array([model.f(x) for x in truth[:-1]])
    sd = np.sqrt(np.diag(model.Q))
    np.testing.assert_allclose(kicks.std(axis=0), sd, rtol=0.1)
    corr = np.corrcoef(kicks[:, 0], kicks[:, 3])[0, 1]
    np.testing.assert_allclose(corr, model.Q[0, 3] / (sd[0] * sd[3]), atol=0.05)


# --- Regression ("golden") tests -------------------------------------------
# These answer "did the output change?", not "is it right?" (the tests above cover correctness): they pin a short
# fixed-seed mission run. After an *intended* change to the world, the flight software's filter or the random streams
# (or a NumPy upgrade that changes Generator streams), regenerate them with the same setup and say why in the commit.

GOLDEN_RTOL = 1e-9


def test_golden_mission():
    log = fly(np.random.default_rng(2024), t_max=100.0)
    assert len(log.t) == 11
    estimate = log.estimates[(SAT, SAT)]
    np.testing.assert_allclose(
        log.truth[SAT].eci_states[-1],
        [
            -1585.8797572653784,
            3939.054752473165,
            5339.185062367265,
            -7.260225668122497,
            -2.473816103608099,
            -0.27467898831513604,
        ],
        rtol=GOLDEN_RTOL,
    )
    np.testing.assert_allclose(
        estimate.eci_states[-1],
        [
            -1585.8756405538647,
            3939.0498400745278,
            5339.179132466894,
            -7.2602097401645125,
            -2.473866080751894,
            -0.27476326424886455,
        ],
        rtol=GOLDEN_RTOL,
    )
    np.testing.assert_allclose(
        np.diag(estimate.covariances[-1]),
        [
            3.1869153661707696e-05,
            3.189083165871129e-05,
            3.19101350353261e-05,
            9.431092782642459e-09,
            9.449702714347714e-09,
            9.467764619761735e-09,
        ],
        rtol=GOLDEN_RTOL,
    )
    np.testing.assert_allclose(estimate.covariances[-1][0, 3], 4.5795521044743186e-07, rtol=GOLDEN_RTOL)
    np.testing.assert_allclose(
        log.filters[(SAT, SAT)].nis[[0, -1]], [0.5734535581625207, 3.557096848548121], rtol=GOLDEN_RTOL
    )
