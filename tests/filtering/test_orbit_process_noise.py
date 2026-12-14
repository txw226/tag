"""White-noise acceleration in the orbit filter model: process noise over any interval, long-gap sub-stepping, and a
truth kicked every base tick whose spread doesn't depend on the tick.

The truth here is stepped the way the mission's world steps it: exact two-body propagation over each base tick plus
one :class:`WhiteNoiseAcceleration` kick, all Monte Carlo runs at once through the batched ``propagate_many``.
"""

import numpy as np
import pytest

from tag.filtering.models import make_orbit_filter, make_orbit_model
from tag.propagation import (
    EARTH_MU,
    ExecutionErrorModel,
    WhiteNoiseAcceleration,
    keplerian_to_cartesian,
    propagate_burn_step,
    propagate_burn_step_with_stm,
    propagate_many,
    white_noise_acceleration_covariance,
)

DT = 10.0  # s, the filter's fixed interval
Q_PSD = 1e-11  # km^2/s^3: velocity variance grows 1e-11 km^2/s^2 a second (≈ 1 mm/s^2 held over 10 s)
POS_STD = 0.01  # km
LEO = keplerian_to_cartesian([6878.0, 0.01, np.radians(51.6), 0.3, 1.0, 0.5])
DV = np.array([2e-3, -1e-3, 5e-4])  # km/s


def truth_spread(tick: float, duration: float, runs: int, seed: int) -> np.ndarray:
    """Deviations (runs, 6) from the noise-free state after ``duration`` of truth kicked every ``tick``."""
    rng = np.random.default_rng(seed)
    noise = WhiteNoiseAcceleration(Q_PSD, tick)
    states = np.tile(LEO, (runs, 1))
    for _ in range(round(duration / tick)):
        states = propagate_many(states, [tick], EARTH_MU)[:, 0] + noise.draw(rng, runs)
    return states - propagate_many(LEO[None], [duration], EARTH_MU)[0, 0]


def mean_nees(deviations: np.ndarray, P: np.ndarray) -> float:
    """Mean of eᵀ P⁻¹ e over the runs: ≈ 6 when P is the deviations' covariance."""
    return float(np.einsum("ki,ij,kj->k", deviations, np.linalg.inv(P), deviations).mean())


def test_process_noise_within_a_sub_step_is_the_white_noise_covariance():
    m = make_orbit_model(DT, Q_PSD, POS_STD)
    Q = m.process_noise(LEO, None, 2.0)
    # q dt^3 / 3, q dt^2 / 2 and q dt per axis.
    np.testing.assert_allclose(Q[:3, :3], 8e-11 / 3 * np.eye(3), rtol=1e-15)
    np.testing.assert_allclose(Q[:3, 3:], 2e-11 * np.eye(3), rtol=1e-15)
    np.testing.assert_allclose(Q[3:, 3:], 2e-11 * np.eye(3), rtol=1e-15)
    np.testing.assert_array_equal(m.process_noise(LEO), m.Q)
    np.testing.assert_array_equal(m.Q, white_noise_acceleration_covariance(Q_PSD, DT))


def test_a_long_interval_is_split_into_equal_sub_steps_each_noise_propagated_through_its_stm():
    m = make_orbit_model(DT, Q_PSD, POS_STD, max_substep=10.0)
    # 25 s -> 3 sub-steps of 25/3 s; noise added at each sub-step's end, carried to the interval's end.
    h = 25.0 / 3
    x1, phi1 = propagate_burn_step_with_stm(LEO, h)
    x2, phi2 = propagate_burn_step_with_stm(x1, h)
    Qh = white_noise_acceleration_covariance(Q_PSD, h)
    expected = phi2 @ (phi1 @ np.zeros((6, 6)) @ phi1.T + Qh) @ phi2.T + Qh
    _, phi3 = propagate_burn_step_with_stm(x2, h)
    expected = phi3 @ expected @ phi3.T + Qh
    np.testing.assert_allclose(m.process_noise(LEO, None, 25.0), expected, rtol=1e-6)


def test_a_known_burn_is_carried_into_the_sub_step_holding_it():
    m = make_orbit_model(DT, Q_PSD, POS_STD)
    with_burn = m.process_noise(LEO, np.append(DV, 17.0), 300.0)
    without = m.process_noise(LEO, None, 300.0)
    assert not np.allclose(with_burn, without, rtol=1e-6, atol=0)
    with pytest.raises(ValueError, match="tau"):
        m.process_noise(LEO, np.append(DV, 301.0), 300.0)


def test_sub_stepped_predict_has_the_single_step_mean():
    split = make_orbit_model(DT, Q_PSD, POS_STD)
    whole = make_orbit_model(DT, Q_PSD, POS_STD, max_substep=np.inf)
    for u in (None, np.append(DV, 123.0)):
        a, b = make_orbit_filter(split, LEO[:3], LEO[3:], 0.01), make_orbit_filter(whole, LEO[:3], LEO[3:], 0.01)
        a.P = b.P = np.zeros((6, 6))
        a.predict(u, dt=300.0)
        b.predict(u, dt=300.0)
        np.testing.assert_array_equal(a.x, b.x)
        assert not np.allclose(a.P, b.P, rtol=1e-3, atol=0)  # only the process noise differs
        np.testing.assert_array_equal(a.F, b.F)


@pytest.mark.parametrize("max_substep", [0.0, -1.0, np.nan])
def test_bad_max_substep_raises(max_substep):
    with pytest.raises(ValueError, match="max_substep"):
        make_orbit_model(DT, Q_PSD, POS_STD, max_substep=max_substep)


def whitened_spread(deviations: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Eigenvalues of the deviations' sample covariance whitened by P (sorted): all ≈ 1 when P is their covariance.
    Unlike the mean NEES (their mean), this also sees an error that is too large in some directions and too small in
    others."""
    L_inv = np.linalg.inv(np.linalg.cholesky(P))
    return np.linalg.eigvalsh(L_inv @ np.cov(deviations.T) @ L_inv.T)


# Monte Carlo over RUNS runs: the mean NEES of a consistent covariance is 6 with a standard error of ≈ 0.08, and
# the whitened eigenvalues spread a few per cent about 1. Bounds from a 20-seed sweep (seeds 0-19), recorded with
# each test.
RUNS = 2000
NEES_BOUNDS = (5.7, 6.3)
EIGEN_BOUNDS = (0.8, 1.2)


def assert_consistent(deviations: np.ndarray, P: np.ndarray) -> None:
    lo, hi = NEES_BOUNDS
    assert lo < mean_nees(deviations, P) < hi
    eig = whitened_spread(deviations, P)
    lo, hi = EIGEN_BOUNDS
    assert lo < eig[0] and eig[-1] < hi


def test_covariance_after_a_300_s_gap_matches_the_monte_carlo_spread_of_the_truth():
    # Sweep: mean NEES 5.89-6.14, whitened eigenvalues 0.875-1.144.
    m = make_orbit_model(DT, Q_PSD, POS_STD)
    ekf = make_orbit_filter(m, LEO[:3], LEO[3:], 0.01)
    ekf.x, ekf.P = LEO.copy(), np.zeros((6, 6))  # known start: only the gap's process noise remains
    ekf.predict(dt=300.0)
    assert_consistent(truth_spread(1.0, 300.0, RUNS, seed=11), ekf.P)


@pytest.mark.parametrize("tick", [1.0, 5.0, 10.0])
def test_truth_spread_over_30_min_matches_the_analytic_process_noise_at_any_tick(tick):
    # Sweep: mean NEES 5.86-6.13 (tick 1 s), 5.86-6.17 (5 s), 5.88-6.15 (10 s); whitened eigenvalues 0.872-1.127,
    # 0.882-1.151, 0.874-1.132. One free-particle step over the 30 min (max_substep = inf) gave a mean NEES of 14.4-16.3.
    P = make_orbit_model(DT, Q_PSD, POS_STD).process_noise(LEO, None, 1800.0)
    deviations = truth_spread(tick, 1800.0, RUNS, seed=5)
    assert_consistent(deviations, P)
    single = make_orbit_model(DT, Q_PSD, POS_STD, max_substep=np.inf).process_noise(LEO, None, 1800.0)
    assert mean_nees(deviations, single) > NEES_BOUNDS[1]


EXECUTION = ExecutionErrorModel(magnitude_std=0.05, pointing_std=np.radians(3.0))


@pytest.mark.parametrize(
    "dt, tau",
    [(10.0, 4.0), (10.0, 10.0), (60.0, 25.0), (60.0, 60.0)],
    ids=["mid-step", "at-end", "sub-stepped", "sub-stepped-at-end"],
)
def test_a_known_burns_execution_error_adds_the_spread_of_the_executed_burn(dt, tau):
    # No acceleration noise: the process noise is the spread of the end state over executions of the burn alone.
    m = make_orbit_model(DT, 0.0, POS_STD, execution_error=EXECUTION)
    u = np.append(DV, tau)
    P = m.process_noise(LEO, u, dt)
    rng = np.random.default_rng(3)
    ends = np.array([propagate_burn_step(LEO, dt, EXECUTION.execute(DV, rng), tau, mu=EARTH_MU) for _ in range(20_000)])
    deviations = ends - propagate_burn_step(LEO, dt, DV, tau, mu=EARTH_MU)
    # Rank 3 (one velocity kick), so compare entries: 20k runs give variances to ~1 % and correlations to ~0.007.
    cov = np.cov(deviations.T)
    np.testing.assert_allclose(np.diag(cov), np.diag(P), rtol=0.04)
    sd = np.sqrt(np.diag(P))
    sd[sd == 0] = 1.0  # a burn at the interval's end leaves the position alone
    np.testing.assert_allclose(cov / np.outer(sd, sd), P / np.outer(sd, sd), rtol=0, atol=0.03)


def test_execution_error_adds_to_the_acceleration_noise_and_needs_a_burn():
    plain = make_orbit_model(DT, Q_PSD, POS_STD)
    noisy = make_orbit_model(DT, Q_PSD, POS_STD, execution_error=EXECUTION)
    burn_only = make_orbit_model(DT, 0.0, POS_STD, execution_error=EXECUTION)
    for dt, tau in ((10.0, 4.0), (60.0, 25.0)):
        u = np.append(DV, tau)
        np.testing.assert_allclose(
            noisy.process_noise(LEO, u, dt),
            plain.process_noise(LEO, u, dt) + burn_only.process_noise(LEO, u, dt),
            rtol=1e-12,
            atol=0,
        )
    # No burn: exactly the model without execution errors.
    for dt in (10.0, 60.0):
        np.testing.assert_array_equal(noisy.process_noise(LEO, None, dt), plain.process_noise(LEO, None, dt))
        np.testing.assert_array_equal(
            noisy.process_noise(LEO, np.full(4, np.nan), dt), plain.process_noise(LEO, None, dt)
        )
