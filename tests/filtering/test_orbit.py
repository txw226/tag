import numpy as np
import pytest

from tag.filtering.kalman import numerical_jacobian
from tag.filtering.sims.orbit import is_elliptic, make_filter, make_model, simulate
from tag.propagation import EARTH_MU, HyperbolicOrbitError, TwoBodyOrbit, keplerian_to_cartesian

DT = 10.0  # s
ACCEL_STD = 1e-6  # km/s^2 (1 mm/s^2)
POS_STD = 0.01  # km (10 m)
VEL_STD = 0.01  # km/s, initial velocity uncertainty
T_MAX = 1800.0  # s, a third of an orbit

# LEO, slightly eccentric and inclined: [a, e, i, raan, argp, M] (km, rad).
LEO = keplerian_to_cartesian([6878.0, 0.01, np.radians(51.6), 0.3, 1.0, 0.5])


def test_model_transition_is_two_body_and_its_jacobian_is_the_stm():
    m = make_model(DT, ACCEL_STD, POS_STD)
    np.testing.assert_array_equal(m.f(LEO), TwoBodyOrbit(LEO, EARTH_MU).propagate(DT))
    # Relative to each column's scale: position columns (1/km) and velocity columns (s) differ by ~1e4.
    F, F_num = m.F_jac(LEO), numerical_jacobian(m.f, LEO)
    np.testing.assert_allclose(F, F_num, rtol=0, atol=1e-6 * np.abs(F_num).max())


def test_noise_free_simulation_is_pure_two_body_and_measures_position():
    run = simulate(LEO, DT, 0.0, 0.0, np.random.default_rng(0), t_max=3000.0)
    assert len(run.t) == 301
    np.testing.assert_allclose(run.t[-1], 3000.0)
    # Propagated step by step, so allow round-off accumulated over 300 restarts.
    np.testing.assert_allclose(run.truth, TwoBodyOrbit(LEO).propagate_many(run.t), rtol=0, atol=1e-8)
    np.testing.assert_array_equal(run.measurements, run.truth[:, :3])


def test_process_noise_matches_q():
    # Per-step kicks of the truth away from a noise-free step have covariance Q.
    m = make_model(DT, ACCEL_STD, POS_STD)
    run = simulate(LEO, DT, ACCEL_STD, POS_STD, np.random.default_rng(1), t_max=20_000.0)
    kicks = run.truth[1:] - np.array([m.f(x) for x in run.truth[:-1]])
    sd = np.sqrt(np.diag(m.Q))
    np.testing.assert_allclose(kicks.std(axis=0), sd, rtol=0.1)
    corr = np.corrcoef(kicks[:, 0], kicks[:, 3])[0, 1]
    np.testing.assert_allclose(corr, m.Q[0, 3] / (sd[0] * sd[3]), atol=0.05)


def test_is_elliptic():
    assert is_elliptic(LEO)
    escape = LEO.copy()
    escape[3:] *= 1.5  # 1.5x circular-ish speed is past escape (sqrt 2)
    assert not is_elliptic(escape)
    assert not is_elliptic(np.zeros(6))
    assert not is_elliptic([np.nan, 0, 0, 0, 7.5, 0])


def nees_runs(q_scale: float = 1.0, runs: int = 50, seed: int = 7, outlier_step: int | None = None):
    """Yield (NEES per step, FilterResult) for a Monte Carlo set; NEES ≈ state dimension (6) when consistent.

    The true initial velocity is the nominal LEO's plus VEL_STD noise; the filter starts at the nominal.
    ``outlier_step`` plants a corrupt fix at that filter step: reported in metres instead of km
    (1000x too far out), which would leave a hyperbolic posterior.
    """
    rng = np.random.default_rng(seed)
    for _ in range(runs):
        x0 = LEO.copy()
        x0[3:] += VEL_STD * rng.standard_normal(3)
        run = simulate(x0, DT, ACCEL_STD, POS_STD, rng, t_max=T_MAX)
        zs = run.measurements[1:].copy()
        if outlier_step is not None:
            zs[outlier_step] *= 1000.0
        ekf = make_filter(run, velocity_guess=LEO[3:], velocity_std=VEL_STD)
        ekf.Q = q_scale * ekf.Q
        res = ekf.filter(zs)
        err = res.x_post - run.truth[1:]
        # NEES per step k: e_kᵀ P_k⁻¹ e_k ("ki,kij,kj->k" = row vector · matrix · column vector, for every k).
        yield np.einsum("ki,kij,kj->k", err, np.linalg.inv(res.P_post), err), res


def pooled_nees(q_scale: float = 1.0, seed: int = 7) -> float:
    return float(np.concatenate([nees for nees, _ in nees_runs(q_scale, seed=seed)]).mean())


# Bounds chosen from a 20-seed sweep (seeds 0-19): correct Q gave 5.76-6.25, Q/4 gave
# 12.86-13.94 and 4Q gave 3.81-4.14.
NEES_BOUNDS = (5.45, 6.6)


def test_nees_is_consistent():
    lo, hi = NEES_BOUNDS
    assert lo < pooled_nees() < hi


@pytest.mark.parametrize("q_scale", [0.25, 4.0])
def test_nees_detects_mistuned_q(q_scale):
    lo, hi = NEES_BOUNDS
    assert not lo < pooled_nees(q_scale) < hi


OUTLIER_STEP = 89  # mid-arc, after the filter has converged
# From a 20-seed sweep (seeds 0-19) of the NEES pooled over the steps after the outlier: 5.68-6.33.
POST_OUTLIER_NEES_BOUNDS = (5.35, 6.7)


def test_planted_outlier_is_a_rejected_update_and_the_filter_recovers():
    after = []
    for nees, res in nees_runs(outlier_step=OUTLIER_STEP):
        np.testing.assert_array_equal(np.flatnonzero(res.rejected), [OUTLIER_STEP])
        np.testing.assert_array_equal(res.x_post[OUTLIER_STEP], res.x_prior[OUTLIER_STEP])
        assert res.unabsorbed_run[OUTLIER_STEP] == 1 and res.unabsorbed_run[-1] == 0
        after.append(nees[OUTLIER_STEP + 1 :])
    lo, hi = POST_OUTLIER_NEES_BOUNDS
    assert lo < np.concatenate(after).mean() < hi


def test_without_the_hook_the_outlier_breaks_the_next_predict():
    run = simulate(LEO, DT, ACCEL_STD, POS_STD, np.random.default_rng(3), t_max=T_MAX)
    zs = run.measurements[1:].copy()
    zs[OUTLIER_STEP] *= 1000.0
    ekf = make_filter(run, velocity_guess=LEO[3:], velocity_std=VEL_STD)
    ekf.accept_posterior = None
    with pytest.raises(HyperbolicOrbitError, match="not elliptic"):
        ekf.filter(zs)


# --- Regression ("golden") tests -------------------------------------------
# These answer "did the output change?", not "is it right?" (the tests above cover
# correctness), as in test_drag_projectile.py: they pin a short fixed-seed run, sim and
# filter separately. After an *intended* change to the sim or filter numerics (or a NumPy
# upgrade that changes Generator streams), regenerate them with the same setup and say why
# in the commit.

GOLDEN_RTOL = 1e-9


def golden_run():
    return simulate(LEO, DT, ACCEL_STD, POS_STD, np.random.default_rng(2024), t_max=100.0)


def test_golden_simulation():
    run = golden_run()
    assert len(run.t) == 11
    np.testing.assert_allclose(
        run.truth[-1],
        [
            -1585.8835638691837,
            3939.0561533826644,
            5339.184677554722,
            -7.260274754629287,
            -2.4737919387095184,
            -0.274696940499886,
        ],
        rtol=GOLDEN_RTOL,
    )
    np.testing.assert_allclose(
        run.measurements[-1], [-1585.8896640484736, 3939.0484994954622, 5339.178357466529], rtol=GOLDEN_RTOL
    )


def test_golden_ekf():
    run = golden_run()
    ekf = make_filter(run, velocity_guess=LEO[3:] + [0.005, -0.005, 0.0], velocity_std=VEL_STD)
    res = ekf.filter(run.measurements[1:])
    np.testing.assert_allclose(
        res.x_post[-1],
        [
            -1585.8860839431431,
            3939.0600948258507,
            5339.180885032146,
            -7.260288592677586,
            -2.4737350925342136,
            -0.2747841116223364,
        ],
        rtol=GOLDEN_RTOL,
    )
    np.testing.assert_allclose(
        np.diag(res.P_post[-1]),
        [
            3.1868360828786406e-05,
            3.189003954363962e-05,
            3.190934326027729e-05,
            9.430169531214218e-09,
            9.448779021143815e-09,
            9.466840243416571e-09,
        ],
        rtol=GOLDEN_RTOL,
    )
    np.testing.assert_allclose(res.P_post[-1][0, 3], 4.5795075996164434e-07, rtol=GOLDEN_RTOL)


def test_model_follows_a_changed_dt_or_mu():
    m = make_model(DT, ACCEL_STD, POS_STD)
    m.f(LEO)
    m.dt = 2 * DT
    np.testing.assert_array_equal(m.f(LEO), TwoBodyOrbit(LEO).propagate(2 * DT))
    m.mu = 0.9 * EARTH_MU
    np.testing.assert_array_equal(m.F_jac(LEO), TwoBodyOrbit(LEO, 0.9 * EARTH_MU).propagate_with_stm(2 * DT)[1])
