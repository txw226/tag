from datetime import UTC, datetime

import numpy as np
import pytest

from tag.filtering.kalman import numerical_jacobian
from tag.filtering.sims.orbit import is_elliptic, make_filter, make_model, simulate
from tag.propagation import (
    EARTH_MU,
    Ephemeris,
    HyperbolicOrbitError,
    Manoeuvre,
    TwoBodyOrbit,
    keplerian_to_cartesian,
    propagate_burn_step_with_stm,
)

DT = 10.0  # s
ACCEL_PSD = 1e-11  # km^2/s^3 (≈ 1 mm/s^2 held over 10 s)
POS_STD = 0.01  # km (10 m)
VEL_STD = 0.01  # km/s, initial velocity uncertainty
T_MAX = 1800.0  # s, a third of an orbit

# LEO, slightly eccentric and inclined: [a, e, i, raan, argp, M] (km, rad).
LEO = keplerian_to_cartesian([6878.0, 0.01, np.radians(51.6), 0.3, 1.0, 0.5])


def test_model_transition_is_two_body_and_its_jacobian_is_the_stm():
    m = make_model(DT, ACCEL_PSD, POS_STD)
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
    m = make_model(DT, ACCEL_PSD, POS_STD)
    run = simulate(LEO, DT, ACCEL_PSD, POS_STD, np.random.default_rng(1), t_max=20_000.0)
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
        run = simulate(x0, DT, ACCEL_PSD, POS_STD, rng, t_max=T_MAX)
        zs = run.measurements[1:].copy()
        if outlier_step is not None:
            zs[outlier_step] *= 1000.0
        ekf = make_filter(run, velocity_guess=LEO[3:], velocity_std=VEL_STD)
        ekf.Q = q_scale * run.model.Q
        res = ekf.filter(zs)
        err = res.x_post - run.truth[1:]
        # NEES per step k: e_kᵀ P_k⁻¹ e_k ("ki,kij,kj->k" = row vector · matrix · column vector, for every k).
        yield np.einsum("ki,kij,kj->k", err, np.linalg.inv(res.P_post), err), res


def pooled_nees(q_scale: float = 1.0, seed: int = 7) -> float:
    return float(np.concatenate([nees for nees, _ in nees_runs(q_scale, seed=seed)]).mean())


# Bounds chosen from a 20-seed sweep (seeds 0-19), white-noise acceleration truth: correct Q gave 5.73-6.18, Q/4
# gave 12.93-14.27 and 4Q gave 3.80-4.15.
NEES_BOUNDS = (5.45, 6.6)


def test_nees_is_consistent():
    lo, hi = NEES_BOUNDS
    assert lo < pooled_nees() < hi


@pytest.mark.parametrize("q_scale", [0.25, 4.0])
def test_nees_detects_mistuned_q(q_scale):
    lo, hi = NEES_BOUNDS
    assert not lo < pooled_nees(q_scale) < hi


OUTLIER_STEP = 89  # mid-arc, after the filter has converged
# From a 20-seed sweep (seeds 0-19) of the NEES pooled over the steps after the outlier: 5.76-6.39.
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
    run = simulate(LEO, DT, ACCEL_PSD, POS_STD, np.random.default_rng(3), t_max=T_MAX)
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
    return simulate(LEO, DT, ACCEL_PSD, POS_STD, np.random.default_rng(2024), t_max=100.0)


def test_golden_simulation():
    run = golden_run()
    assert len(run.t) == 11
    np.testing.assert_allclose(
        run.truth[-1],
        [
            -1585.8845454326056,
            3939.056405130498,
            5339.1853014770595,
            -7.260282350123539,
            -2.4737623769509782,
            -0.2746929673967491,
        ],
        rtol=GOLDEN_RTOL,
    )
    np.testing.assert_allclose(
        run.measurements[-1], [-1585.880936651752, 3939.0491152471905, 5339.185534788135], rtol=GOLDEN_RTOL
    )


def test_golden_ekf():
    run = golden_run()
    ekf = make_filter(run, velocity_guess=LEO[3:] + [0.005, -0.005, 0.0], velocity_std=VEL_STD)
    res = ekf.filter(run.measurements[1:])
    np.testing.assert_allclose(
        res.x_post[-1],
        [
            -1585.8800910515472,
            3939.061561233903,
            5339.183428073398,
            -7.260201490864083,
            -2.47370078646773,
            -0.27473413206237374,
        ],
        rtol=GOLDEN_RTOL,
    )
    np.testing.assert_allclose(
        np.diag(res.P_post[-1]),
        [
            3.186915371683242e-05,
            3.189083174762951e-05,
            3.1910134891305195e-05,
            9.431092846715141e-09,
            9.449702821008405e-09,
            9.4677644473109e-09,
        ],
        rtol=GOLDEN_RTOL,
    )
    np.testing.assert_allclose(res.P_post[-1][0, 3], 4.5795521356534214e-07, rtol=GOLDEN_RTOL)


def test_model_follows_a_changed_dt_or_mu():
    m = make_model(DT, ACCEL_PSD, POS_STD)
    m.f(LEO)
    m.dt = 2 * DT
    np.testing.assert_array_equal(m.f(LEO), TwoBodyOrbit(LEO).propagate(2 * DT))
    m.mu = 0.9 * EARTH_MU
    np.testing.assert_array_equal(m.F_jac(LEO), TwoBodyOrbit(LEO, 0.9 * EARTH_MU).propagate_with_stm(2 * DT)[1])


# --- Known manoeuvre as a control input u = [dv_x, dv_y, dv_z (ECI), tau] ----------------------

DV = np.array([2e-3, -1e-3, 5e-4])  # km/s


@pytest.mark.parametrize("tau", [0.3 * DT, DT])
def test_manoeuvre_transition_restarts_two_body_from_the_post_manoeuvre_state(tau):
    m = make_model(DT, ACCEL_PSD, POS_STD)
    pre = TwoBodyOrbit(LEO).propagate(tau)
    post = pre + np.concatenate([np.zeros(3), DV])
    expected = TwoBodyOrbit(post).propagate(DT - tau)
    np.testing.assert_allclose(m.f(LEO, np.append(DV, tau)), expected, rtol=1e-14)


@pytest.mark.parametrize("frame", ["eci", "ric"])
@pytest.mark.parametrize("tau", [0.3 * DT, DT])
def test_manoeuvre_transition_matches_the_manoeuvre_aware_ephemeris_over_one_step(tau, frame):
    m = make_model(DT, ACCEL_PSD, POS_STD)
    manoeuvre = Manoeuvre(tau, DV, frame=frame)
    ephemeris = Ephemeris.from_two_body_orbit(
        TwoBodyOrbit(LEO), datetime(2026, 12, 11, 12, 0, tzinfo=UTC), [0.0, DT], [manoeuvre]
    )
    u = np.append(manoeuvre.dv_eci(TwoBodyOrbit(LEO).propagate(tau)), tau)
    np.testing.assert_allclose(m.f(LEO, u), ephemeris.eci_states[1], rtol=1e-14)


@pytest.mark.parametrize("tau", [0.3 * DT, DT])
def test_manoeuvre_jacobian_matches_a_central_difference_of_the_transition(tau):
    m = make_model(DT, ACCEL_PSD, POS_STD)
    u = np.append(DV, tau)
    F, F_num = m.F_jac(LEO, u), numerical_jacobian(lambda x: m.f(x, u), LEO)
    np.testing.assert_allclose(F, F_num, rtol=0, atol=1e-6 * np.abs(F_num).max())


@pytest.mark.parametrize("u", [None, np.full(4, np.nan)])
def test_no_manoeuvre_control_is_bit_identical_to_no_control(u):
    m = make_model(DT, ACCEL_PSD, POS_STD)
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
    m = make_model(DT, ACCEL_PSD, POS_STD)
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
    m = make_model(DT, ACCEL_PSD, POS_STD)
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
