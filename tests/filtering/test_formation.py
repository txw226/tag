from datetime import UTC, datetime

import numpy as np
import pytest

from tag.filtering.sims.formation import simulate
from tag.propagation import EARTH_MU, Ephemeris, Manoeuvre, Satellite, TwoBodyOrbit, keplerian_to_cartesian

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
DT = 10.0  # s
ACCEL_STD = 1e-6  # km/s^2 (1 mm/s^2)
POS_STD = 0.01  # km (10 m)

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
    burns = [
        Manoeuvre(0.0, [0.0, 2e-4, 0.0], frame="ric"),  # at time zero: row 0 is post-burn
        Manoeuvre(1234.5, [1e-4, -2e-4, 3e-4]),  # between grid points
        Manoeuvre(2000.0, [5e-4, 0.0, -1e-4], frame="ric"),  # on a grid time
        Manoeuvre(2003.0, [0.0, 1e-4, 0.0], frame="ric"),  # a second burn in the same step
    ]
    run = simulate(EPOCH, {CHIEF: LEO}, DT, 3000.0, 0.0, 0.0, np.random.default_rng(0), manoeuvres={CHIEF: burns})
    expected = Ephemeris.from_two_body_orbit(TwoBodyOrbit(LEO), EPOCH, run.t, burns)
    np.testing.assert_allclose(run.truth[CHIEF].eci_states, expected.eci_states, rtol=0, atol=1e-8)
    assert run.manoeuvres[CHIEF] == tuple(burns)


def test_a_burn_leaves_position_continuous_and_adds_exactly_dv_and_energy_is_conserved_between_burns():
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


def test_the_same_burn_on_two_grids_gives_the_same_later_state():
    burn = Manoeuvre(1234.5, [0.0, 1e-3, 2e-4], frame="ric")
    fine = simulate(EPOCH, {CHIEF: LEO}, 5.0, 3000.0, 0.0, 0.0, np.random.default_rng(0), manoeuvres={CHIEF: [burn]})
    coarse = simulate(EPOCH, {CHIEF: LEO}, 30.0, 3000.0, 0.0, 0.0, np.random.default_rng(0), manoeuvres={CHIEF: [burn]})
    x_fine, x_coarse = fine.truth[CHIEF].eci_states[-1], coarse.truth[CHIEF].eci_states[-1]
    np.testing.assert_allclose(x_fine[:3], x_coarse[:3], rtol=1e-9 * 6878.0 / np.linalg.norm(x_fine[:3]))
    np.testing.assert_allclose(x_fine, x_coarse, rtol=0, atol=1e-9 * np.abs(x_fine).max())


def test_virtual_chief_is_two_body_propagation_of_the_given_state_even_with_a_burn_at_time_zero():
    burns = {CHIEF: [Manoeuvre(0.0, [0.0, 1e-3, 0.0], frame="ric"), Manoeuvre(500.0, [1e-3, 0.0, 0.0])]}
    run = simulate(EPOCH, {CHIEF: LEO}, DT, 1000.0, ACCEL_STD, POS_STD, np.random.default_rng(3), manoeuvres=burns)
    virtual = run.virtual_chief(CHIEF)
    assert virtual.epoch == EPOCH
    assert virtual.covariances is None
    np.testing.assert_array_equal(virtual.ts, run.t)
    np.testing.assert_array_equal(virtual.eci_states, TwoBodyOrbit(LEO).propagate_many(run.t))
    assert np.linalg.norm(run.truth[CHIEF].eci_states[0, 3:] - LEO[3:]) > 9e-4  # the truth did burn at zero


def test_adding_a_satellite_does_not_change_the_first_ones_truth_or_fixes():
    burns = {CHIEF: [Manoeuvre(400.0, [1e-3, 0.0, 0.0])]}
    alone = simulate(EPOCH, {CHIEF: LEO}, DT, 1000.0, ACCEL_STD, POS_STD, np.random.default_rng(5), manoeuvres=burns)
    both = simulate(
        EPOCH, {CHIEF: LEO, DEPUTY: LEO_2}, DT, 1000.0, ACCEL_STD, POS_STD, np.random.default_rng(5), manoeuvres=burns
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
    burns = {CHIEF: [Manoeuvre(t, [1e-4, 0, 0]) for t in times]}
    with pytest.raises(ValueError, match="strictly increasing"):
        simulate(EPOCH, {CHIEF: LEO}, DT, 1000.0, 0.0, 0.0, np.random.default_rng(0), burns)


def test_fixes_are_nan_off_rate_and_masking_does_not_shift_the_rng_stream():
    every = {
        n: simulate(EPOCH, {CHIEF: LEO}, DT, 600.0, ACCEL_STD, POS_STD, np.random.default_rng(2), gnss_every=n)
        for n in (1, 6)
    }
    np.testing.assert_array_equal(every[6].truth[CHIEF].eci_states, every[1].truth[CHIEF].eci_states)
    on = np.arange(len(every[1].t)) % 6 == 0
    np.testing.assert_array_equal(every[6].measurements[CHIEF][on], every[1].measurements[CHIEF][on])
    assert np.isnan(every[6].measurements[CHIEF][~on]).all()
    err = every[1].measurements[CHIEF] - every[1].truth[CHIEF].eci_states[:, :3]
    assert 0.5 * POS_STD < err.std() < 1.5 * POS_STD


def test_golden_values_pin_a_short_fixed_seed_run():
    burns = {CHIEF: [Manoeuvre(25.0, [0.0, 1e-3, 0.0], frame="ric")]}
    run = simulate(
        EPOCH, {CHIEF: LEO, DEPUTY: LEO_2}, DT, 60.0, ACCEL_STD, POS_STD, np.random.default_rng(42), manoeuvres=burns
    )
    golden = {
        CHIEF: (
            [
                -1294.0117605191990,
                4034.0077844185898,
                5344.8060727434204,
                -7.3335797745710636,
                -2.2737203450841315,
                -6.2603331860738099e-03,
            ],
            [-1293.9981476363512, 4034.0152131922664, 5344.815441265183],
        ),
        DEPUTY: (
            [
                -1299.5557349564529,
                4028.5098980694333,
                5340.2476919093751,
                -7.3379738964430397,
                -2.2777873031403790,
                -9.0402188645288904e-03,
            ],
            [-1299.5697596622172, 4028.524743070366, 5340.261395083917],
        ),
    }
    for sat, (state, fix) in golden.items():
        np.testing.assert_allclose(run.truth[sat].eci_states[-1], state, rtol=1e-12)
        np.testing.assert_allclose(run.measurements[sat][-1], fix, rtol=1e-12)
