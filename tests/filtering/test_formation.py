from datetime import UTC, datetime

import numpy as np
import pytest
from numpy.typing import NDArray

from tag.filtering.sims.formation import make_filter, simulate
from tag.propagation import (
    EARTH_MU,
    Ephemeris,
    Manoeuvre,
    Satellite,
    TwoBodyOrbit,
    keplerian_to_cartesian,
)

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
DT = 10.0  # s
ACCEL_PSD = 1e-11  # km^2/s^3 (≈ 1 mm/s^2 held over 10 s)
POS_STD = 0.01  # km (10 m)
VEL_STD = 0.01  # km/s, initial velocity uncertainty

CHIEF, DEPUTY = Satellite("chief"), Satellite("deputy")
# LEO, slightly eccentric and inclined: [a, e, i, raan, argp, M] (km, rad).
LEO = keplerian_to_cartesian([6878.0, 0.01, np.radians(51.6), 0.3, 1.0, 0.5])
LEO_2 = keplerian_to_cartesian([6878.0, 0.011, np.radians(51.6), 0.30005, 1.0, 0.4999])


def test_noise_free_run_without_manoeuvres_is_two_body_propagation():
    run = simulate(EPOCH, {CHIEF: LEO, DEPUTY: LEO_2}, DT, 3000.0, 0.0, 0.0, np.random.default_rng(0))
    assert run.epoch == EPOCH
    assert run.satellites == (CHIEF, DEPUTY)
    assert len(run.t) == 301
    for sat, x0 in ((CHIEF, LEO), (DEPUTY, LEO_2)):
        truth = run.truth[sat]
        assert isinstance(truth, Ephemeris)
        assert truth.epoch == EPOCH
        np.testing.assert_array_equal(truth.ts, run.t)
        # Propagated step by step, so allow round-off accumulated over 300 restarts.
        np.testing.assert_allclose(truth.eci_states, TwoBodyOrbit(x0).propagate_many(run.t), rtol=0, atol=1e-8)
        np.testing.assert_array_equal(run.measurements[sat], truth.eci_states[:, :3])
        assert run.manoeuvres[sat] == ()


def energy(states):
    r, v = np.linalg.norm(states[:, :3], axis=1), np.linalg.norm(states[:, 3:], axis=1)
    return 0.5 * v**2 - EARTH_MU / r


def test_noise_free_truth_equals_the_manoeuvre_aware_ephemeris():
    manoeuvres = [
        Manoeuvre(0.0, [0.0, 2e-4, 0.0], frame="ric"),  # at time zero: row 0 is post-burn
        Manoeuvre(1234.5, [1e-4, -2e-4, 3e-4]),  # between grid points
        Manoeuvre(2000.0, [5e-4, 0.0, -1e-4], frame="ric"),  # on a grid time
        Manoeuvre(2003.0, [0.0, 1e-4, 0.0], frame="ric"),  # just after it, in the next step
    ]
    run = simulate(EPOCH, {CHIEF: LEO}, DT, 3000.0, 0.0, 0.0, np.random.default_rng(0), manoeuvres={CHIEF: manoeuvres})
    expected = Ephemeris.from_two_body_orbit(TwoBodyOrbit(LEO), EPOCH, run.t, manoeuvres)
    np.testing.assert_allclose(run.truth[CHIEF].eci_states, expected.eci_states, rtol=0, atol=1e-8)
    assert run.manoeuvres[CHIEF] == tuple(manoeuvres)


def test_a_manoeuvre_leaves_position_continuous_and_adds_exactly_dv_and_energy_is_conserved_between_manoeuvres():
    dv = np.array([1e-3, -2e-3, 5e-4])  # km/s
    k = 120  # the burn is on grid time k, so row k is post-burn
    run = simulate(
        EPOCH, {CHIEF: LEO}, DT, 3000.0, 0.0, 0.0, np.random.default_rng(0), manoeuvres={CHIEF: [Manoeuvre(k * DT, dv)]}
    )
    states = run.truth[CHIEF].eci_states
    pre = TwoBodyOrbit(states[k - 1]).propagate(DT)  # the pre-burn state at the burn
    np.testing.assert_allclose(states[k, :3], pre[:3], rtol=0, atol=1e-9)
    np.testing.assert_allclose(states[k, 3:] - pre[3:], dv, rtol=0, atol=1e-12)
    before, after = energy(states[:k]), energy(states[k:])
    np.testing.assert_allclose(before, before[0], rtol=1e-12)
    np.testing.assert_allclose(after, after[0], rtol=1e-12)
    assert abs(after[0] - before[0]) > 1e-3  # km^2/s^2: the burn did change the orbit


def test_the_same_manoeuvre_on_two_grids_gives_the_same_later_state():
    manoeuvre = Manoeuvre(1234.5, [0.0, 1e-3, 2e-4], frame="ric")
    fine = simulate(
        EPOCH, {CHIEF: LEO}, 5.0, 3000.0, 0.0, 0.0, np.random.default_rng(0), manoeuvres={CHIEF: [manoeuvre]}
    )
    coarse = simulate(
        EPOCH, {CHIEF: LEO}, 30.0, 3000.0, 0.0, 0.0, np.random.default_rng(0), manoeuvres={CHIEF: [manoeuvre]}
    )
    x_fine, x_coarse = fine.truth[CHIEF].eci_states[-1], coarse.truth[CHIEF].eci_states[-1]
    np.testing.assert_allclose(x_fine[:3], x_coarse[:3], rtol=1e-9 * 6878.0 / np.linalg.norm(x_fine[:3]))
    np.testing.assert_allclose(x_fine, x_coarse, rtol=0, atol=1e-9 * np.abs(x_fine).max())


def test_virtual_chief_is_two_body_propagation_of_the_given_state_even_with_a_manoeuvre_at_time_zero():
    manoeuvres = {CHIEF: [Manoeuvre(0.0, [0.0, 1e-3, 0.0], frame="ric"), Manoeuvre(500.0, [1e-3, 0.0, 0.0])]}
    run = simulate(EPOCH, {CHIEF: LEO}, DT, 1000.0, ACCEL_PSD, POS_STD, np.random.default_rng(3), manoeuvres=manoeuvres)
    virtual = run.virtual_chief(CHIEF)
    assert virtual.epoch == EPOCH
    assert virtual.covariances is None
    np.testing.assert_array_equal(virtual.ts, run.t)
    np.testing.assert_array_equal(virtual.eci_states, TwoBodyOrbit(LEO).propagate_many(run.t))
    assert np.linalg.norm(run.truth[CHIEF].eci_states[0, 3:] - LEO[3:]) > 9e-4  # the truth did burn at zero


def test_adding_a_satellite_does_not_change_the_first_ones_truth_or_fixes():
    manoeuvres = {CHIEF: [Manoeuvre(400.0, [1e-3, 0.0, 0.0])]}
    alone = simulate(
        EPOCH, {CHIEF: LEO}, DT, 1000.0, ACCEL_PSD, POS_STD, np.random.default_rng(5), manoeuvres=manoeuvres
    )
    both = simulate(
        EPOCH,
        {CHIEF: LEO, DEPUTY: LEO_2},
        DT,
        1000.0,
        ACCEL_PSD,
        POS_STD,
        np.random.default_rng(5),
        manoeuvres=manoeuvres,
    )
    np.testing.assert_array_equal(both.truth[CHIEF].eci_states, alone.truth[CHIEF].eci_states)
    np.testing.assert_array_equal(both.measurements[CHIEF], alone.measurements[CHIEF])
    assert not np.allclose(both.truth[DEPUTY].eci_states, both.truth[CHIEF].eci_states)


@pytest.mark.parametrize("t", [-1.0, 1000.5])
def test_a_manoeuvre_outside_the_run_is_rejected(t):
    with pytest.raises(ValueError, match="outside"):
        simulate(
            EPOCH, {CHIEF: LEO}, DT, 1000.0, 0.0, 0.0, np.random.default_rng(0), {CHIEF: [Manoeuvre(t, [0, 0, 0])]}
        )


def test_a_manoeuvre_for_an_unknown_satellite_is_rejected():
    with pytest.raises(ValueError, match="deputy"):
        simulate(
            EPOCH, {CHIEF: LEO}, DT, 1000.0, 0.0, 0.0, np.random.default_rng(0), {DEPUTY: [Manoeuvre(10.0, [0, 0, 0])]}
        )


@pytest.mark.parametrize("times", [(200.0, 100.0), (100.0, 100.0)])
def test_manoeuvres_out_of_order_or_tied_are_rejected(times):
    manoeuvres = {CHIEF: [Manoeuvre(t, [1e-4, 0, 0]) for t in times]}
    with pytest.raises(ValueError, match="strictly increasing"):
        simulate(EPOCH, {CHIEF: LEO}, DT, 1000.0, 0.0, 0.0, np.random.default_rng(0), manoeuvres)


def test_fixes_are_nan_off_rate_and_masking_does_not_shift_the_rng_stream():
    every = {
        n: simulate(EPOCH, {CHIEF: LEO}, DT, 600.0, ACCEL_PSD, POS_STD, np.random.default_rng(2), gnss_every=n)
        for n in (1, 6)
    }
    np.testing.assert_array_equal(every[6].truth[CHIEF].eci_states, every[1].truth[CHIEF].eci_states)
    on = np.arange(len(every[1].t)) % 6 == 0
    np.testing.assert_array_equal(every[6].measurements[CHIEF][on], every[1].measurements[CHIEF][on])
    assert np.isnan(every[6].measurements[CHIEF][~on]).all()
    err = every[1].measurements[CHIEF] - every[1].truth[CHIEF].eci_states[:, :3]
    assert 0.5 * POS_STD < err.std() < 1.5 * POS_STD


def golden_run():
    manoeuvres = {CHIEF: [Manoeuvre(25.0, [0.0, 1e-3, 0.0], frame="ric")]}
    return simulate(
        EPOCH,
        {CHIEF: LEO, DEPUTY: LEO_2},
        DT,
        60.0,
        ACCEL_PSD,
        POS_STD,
        np.random.default_rng(42),
        manoeuvres=manoeuvres,
    )


# Golden values answer "did the output change?", not "is it right?": after an intended change to the sim or filter
# numerics (or a NumPy upgrade that changes Generator streams), regenerate them and say why in the commit.
def test_golden_values_pin_a_short_fixed_seed_run():
    run = golden_run()
    golden = {
        CHIEF: (
            [
                -1294.0118066162443,
                4034.0080430802464,
                5344.805562345765,
                -7.333600840068366,
                -2.2737073824159735,
                -0.006273908421014407,
            ],
            [-1293.9945633098394, 4034.0049252233384, 5344.806195529468],
        ),
        DEPUTY: (
            [
                -1299.55561399964,
                4028.5092223589813,
                5340.247996694349,
                -7.337984324355206,
                -2.277797945181548,
                -0.009044429107972776,
            ],
            [-1299.5649498472471, 4028.515266867418, 5340.241409381244],
        ),
    }
    for sat, (state, fix) in golden.items():
        np.testing.assert_allclose(run.truth[sat].eci_states[-1], state, rtol=1e-12)
        np.testing.assert_allclose(run.measurements[sat][-1], fix, rtol=1e-12)
    controls = run.controls[CHIEF]
    assert np.isnan(np.delete(controls, 2, axis=0)).all()
    np.testing.assert_allclose(
        controls[2], [-9.608644714089374e-04, -2.7581344927899695e-04, 2.581489455421293e-05, 5.0], rtol=1e-12
    )


def test_golden_ekf_with_the_manoeuvre_known():
    run = golden_run()
    ekf = make_filter(run, CHIEF, velocity_guess=LEO[3:] + [0.005, -0.005, 0.0], velocity_std=VEL_STD)
    res = ekf.filter(run.measurements[CHIEF][1:], us=run.controls[CHIEF])
    np.testing.assert_allclose(
        res.x_post[-1],
        [
            -1294.005777698682,
            4034.0055345592755,
            5344.797132473699,
            -7.333482103373598,
            -2.273938252959371,
            -0.006439339733722107,
        ],
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        np.diag(res.P_post[-1]),
        [
            4.641996869465818e-05,
            4.643140514057902e-05,
            4.6440419310244406e-05,
            3.5886879452328134e-08,
            3.591526192538795e-08,
            3.593886427481948e-08,
        ],
        rtol=1e-9,
    )
    np.testing.assert_allclose(res.P_post[-1][0, 3], 1.0715596592073112e-06, rtol=1e-9)


def test_controls_line_up_with_the_manoeuvres_and_are_nan_elsewhere():
    mid, on_grid = Manoeuvre(1234.5, [1e-4, -2e-4, 3e-4]), Manoeuvre(2000.0, [5e-4, 0.0, -1e-4], frame="ric")
    manoeuvres = {CHIEF: [Manoeuvre(0.0, [0.0, 2e-4, 0.0], frame="ric"), mid, on_grid]}
    run = simulate(
        EPOCH,
        {CHIEF: LEO, DEPUTY: LEO_2},
        DT,
        3000.0,
        ACCEL_PSD,
        POS_STD,
        np.random.default_rng(4),
        manoeuvres=manoeuvres,
    )
    controls = run.controls[CHIEF]
    assert controls.shape == (len(run.t) - 1, 4)
    assert np.isnan(run.controls[DEPUTY]).all() and run.controls[DEPUTY].shape == controls.shape
    # Row k - 1 is the step k-1 -> k; the burn at time zero is in truth row 0, not in the controls.
    rows = {123: (mid, 4.5), 199: (on_grid, DT)}
    assert np.flatnonzero(~np.isnan(controls).all(axis=1)).tolist() == sorted(rows)
    assert not np.isnan(controls[sorted(rows)]).any()
    states = run.truth[CHIEF].eci_states
    for row, (manoeuvre, tau) in rows.items():
        assert controls[row, 3] == tau
        pre = TwoBodyOrbit(states[row]).propagate(tau)  # the true pre-burn state
        np.testing.assert_allclose(controls[row, :3], manoeuvre.dv_eci(pre), rtol=0, atol=1e-15)


def test_two_manoeuvres_of_one_satellite_in_one_step_are_rejected():
    manoeuvres = {CHIEF: [Manoeuvre(2001.0, [1e-4, 0, 0]), Manoeuvre(2003.0, [1e-4, 0, 0])]}
    with pytest.raises(ValueError, match="same filter step"):
        simulate(EPOCH, {CHIEF: LEO}, DT, 3000.0, 0.0, 0.0, np.random.default_rng(0), manoeuvres)


def test_make_filter_starts_at_the_satellites_first_fix_and_rejects_non_elliptic_posteriors():
    run = simulate(EPOCH, {CHIEF: LEO, DEPUTY: LEO_2}, DT, 100.0, ACCEL_PSD, POS_STD, np.random.default_rng(6))
    ekf = make_filter(run, DEPUTY, velocity_guess=LEO_2[3:], velocity_std=0.01, max_consecutive_unabsorbed=3)
    np.testing.assert_array_equal(ekf.x, np.concatenate([run.measurements[DEPUTY][0], LEO_2[3:]]))
    np.testing.assert_array_equal(np.diag(ekf.P), [POS_STD**2] * 3 + [0.01**2] * 3)
    assert ekf.max_consecutive_unabsorbed == 3
    zs = run.measurements[DEPUTY][1:].copy()
    zs[4] *= 1000.0  # metres instead of km: would leave a hyperbolic posterior
    res = ekf.filter(zs)
    np.testing.assert_array_equal(np.flatnonzero(res.rejected), [4])


# --- NEES with the manoeuvre known or unmodelled -----------------------------------------------

NEES_T_MAX = 1200.0  # s
NEES_MANOEUVRE = Manoeuvre(605.0, [2e-4, 1e-3, -5e-4], frame="ric")  # ~1.1 m/s, mid-step
NEES_MANOEUVRE_STEP = 60  # the filter step (row of measurements[1:]) holding the burn: 600 s -> 610 s


def nees_runs(known: bool, runs: int = 30, seed: int = 7) -> NDArray:
    """NEES (runs, steps) of the chief's EKF with its burn known (``us=run.controls``) or unmodelled; ≈ 6 when
    consistent. The true initial velocity is the nominal LEO's plus VEL_STD noise; the filter starts at the nominal."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(runs):
        x0 = LEO.copy()
        x0[3:] += VEL_STD * rng.standard_normal(3)
        run = simulate(
            EPOCH, {CHIEF: x0}, DT, NEES_T_MAX, ACCEL_PSD, POS_STD, rng, manoeuvres={CHIEF: [NEES_MANOEUVRE]}
        )
        ekf = make_filter(run, CHIEF, velocity_guess=LEO[3:], velocity_std=VEL_STD)
        res = ekf.filter(run.measurements[CHIEF][1:], us=run.controls[CHIEF] if known else None)
        err = res.x_post - run.truth[CHIEF].eci_states[1:]
        out.append(np.einsum("ki,kij,kj->k", err, np.linalg.inv(res.P_post), err))
    return np.array(out)


# Bounds from a 20-seed sweep (seeds 0-19), white-noise acceleration truth: with the burn known, NEES pooled over the
# whole run gave 5.65-6.25 and over the steps from the burn on 5.40-6.48; unmodelled, before the burn 5.27-6.31 and
# from the burn on 213-221.
NEES_BOUNDS = (5.1, 6.8)


def test_nees_is_consistent_through_a_known_manoeuvre():
    nees = nees_runs(known=True)
    lo, hi = NEES_BOUNDS
    assert lo < nees.mean() < hi
    assert lo < nees[:, NEES_MANOEUVRE_STEP:].mean() < hi


def test_nees_after_an_unmodelled_manoeuvre_is_above_the_upper_bound():
    nees = nees_runs(known=False)
    lo, hi = NEES_BOUNDS
    assert lo < nees[:, :NEES_MANOEUVRE_STEP].mean() < hi  # the same filter, consistent until the burn
    assert nees[:, NEES_MANOEUVRE_STEP:].mean() > hi


@pytest.mark.parametrize("k", [3, 7, 10])
def test_a_manoeuvre_on_an_inexact_grid_time_has_tau_dt(k):
    # dt = 0.1 isn't representable, so k * dt - t[k - 1] rounds to just above dt for some k.
    dt = 0.1
    manoeuvre = Manoeuvre(dt * k, [1e-3, 0.0, 0.0])
    run = simulate(EPOCH, {CHIEF: LEO}, dt, 1.0, 0.0, 0.0, np.random.default_rng(0), {CHIEF: [manoeuvre]})
    controls = run.controls[CHIEF]
    assert np.flatnonzero(~np.isnan(controls).all(axis=1)).tolist() == [k - 1]
    assert controls[k - 1, 3] == dt
    expected = Ephemeris.from_two_body_orbit(TwoBodyOrbit(LEO), EPOCH, run.t, [manoeuvre])
    np.testing.assert_allclose(run.truth[CHIEF].eci_states, expected.eci_states, rtol=0, atol=1e-10)


@pytest.mark.parametrize("t_manoeuvre", [0.1 * 3, 0.3])  # 0.30000000000000004 (= t[-1]) and 0.3, one ulp apart
def test_a_manoeuvre_on_the_last_inexact_grid_time_is_in_the_last_step(t_manoeuvre):
    run = simulate(
        EPOCH,
        {CHIEF: LEO},
        0.1,
        0.3,
        0.0,
        0.0,
        np.random.default_rng(0),
        {CHIEF: [Manoeuvre(t_manoeuvre, [1e-3, 0, 0])]},
    )
    assert len(run.t) == 4
    assert np.flatnonzero(~np.isnan(run.controls[CHIEF]).all(axis=1)).tolist() == [2]
