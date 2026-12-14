"""The formation sim's edge cases on the mission (#80): burns on a tick and just after it, the exact Δv and energy
across a burn, tick independence, inexact base ticks (0.1 s), satellites independent of each other, and golden
values of a short two-satellite run with a burn."""

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime

import numpy as np
import pytest

from tag.filtering.models import make_orbit_model
from tag.mission import Clock, GnssSensor, Mission, MissionLog, OpenLoopFlightSoftware, Scenario
from tag.propagation import EARTH_MU, Ephemeris, Manoeuvre, Satellite, TwoBodyOrbit, keplerian_to_cartesian

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
CHIEF, DEPUTY = Satellite("chief"), Satellite("deputy")
LEO = keplerian_to_cartesian([6878.0, 0.01, np.radians(51.6), 0.3, 1.0, 0.5])
LEO_2 = keplerian_to_cartesian([6878.0, 0.011, np.radians(51.6), 0.30005, 1.0, 0.4999])
ACCEL_PSD = 1e-11  # km^2/s^3
POS_STD = 0.01  # km
EXACT = np.zeros((6, 6))  # exact initial knowledge: RIC burns are pointed with the truth's own state
P0 = np.diag([0.1**2] * 3 + [1e-4**2] * 3)


def _fly(
    manoeuvres: Mapping[Satellite, Sequence[Manoeuvre]],
    *,
    base_tick: float = 10.0,
    wake_period: float = 10.0,
    t_max: float = 3000.0,
    initial_states: Mapping[Satellite, np.ndarray] | None = None,
    accel_psd: float = 0.0,
    gnss_std: float | None = None,
    P: np.ndarray = EXACT,
    seed: int = 0,
) -> MissionLog:
    """Each satellite's open-loop flight software flies its ``manoeuvres``, with GNSS every wake if ``gnss_std``."""
    states = {CHIEF: LEO} if initial_states is None else initial_states
    sensors = {
        sat: () if gnss_std is None else (GnssSensor(f"gnss {sat.name}", sat, period=wake_period, std=gnss_std),)
        for sat in states
    }
    scenario = Scenario(
        epoch=EPOCH,
        base_tick=base_tick,
        t_max=t_max,
        initial_states=states,
        accel_psd=accel_psd,
        sensors=tuple(s for group in sensors.values() for s in group),
        initial_knowledge={(sat, sat): P for sat in states},
    )
    model = make_orbit_model(wake_period, ACCEL_PSD, POS_STD)
    fsw = [
        OpenLoopFlightSoftware(
            sat,
            wake_period,
            model,
            {s.name: s.assumed_model() for s in sensors[sat]},
            manoeuvres=manoeuvres.get(sat, ()),
        )
        for sat in states
    ]
    return Mission(scenario, fsw, np.random.default_rng(seed)).run()


def test_burns_between_ticks_on_a_tick_and_just_after_it_match_the_manoeuvre_aware_ephemeris():
    manoeuvres = [
        Manoeuvre(1234.5, [1e-4, -2e-4, 3e-4]),  # between ticks
        Manoeuvre(2000.0, [5e-4, 0.0, -1e-4], frame="ric"),  # on a tick: the logged state there is post-burn
        Manoeuvre(2003.0, [0.0, 1e-4, 0.0], frame="ric"),  # just after it, in the next tick
    ]
    log = _fly({CHIEF: manoeuvres})
    expected = Ephemeris.from_two_body_orbit(TwoBodyOrbit(LEO), EPOCH, log.t, manoeuvres)
    np.testing.assert_allclose(log.truth[CHIEF].eci_states, expected.eci_states, rtol=0, atol=1e-8)
    assert [m.t for m in log.executed[CHIEF]] == [1234.5, 2000.0, 2003.0]


def _energy(states: np.ndarray) -> np.ndarray:
    r, v = np.linalg.norm(states[:, :3], axis=1), np.linalg.norm(states[:, 3:], axis=1)
    return 0.5 * v**2 - EARTH_MU / r


def test_a_burn_leaves_position_continuous_adds_exactly_dv_and_energy_is_conserved_between_burns():
    dv = np.array([1e-3, -2e-3, 5e-4])  # km/s
    k = 120  # the burn is on tick k, so the logged state there is post-burn
    states = _fly({CHIEF: [Manoeuvre(k * 10.0, dv)]}).truth[CHIEF].eci_states
    pre = TwoBodyOrbit(states[k - 1]).propagate(10.0)  # the pre-burn state at the burn
    np.testing.assert_allclose(states[k, :3], pre[:3], rtol=0, atol=1e-9)
    np.testing.assert_allclose(states[k, 3:] - pre[3:], dv, rtol=0, atol=1e-12)
    before, after = _energy(states[:k]), _energy(states[k:])
    np.testing.assert_allclose(before, before[0], rtol=1e-12)
    np.testing.assert_allclose(after, after[0], rtol=1e-12)
    assert abs(after[0] - before[0]) > 1e-3  # km^2/s^2: the burn did change the orbit


def test_the_same_burn_at_two_base_ticks_gives_the_same_later_state():
    burn = Manoeuvre(1234.5, [0.0, 1e-3, 2e-4], frame="ric")
    fine, coarse = (
        _fly({CHIEF: [burn]}, base_tick=base_tick, wake_period=30.0).truth[CHIEF].eci_states[-1]
        for base_tick in (5.0, 30.0)
    )
    np.testing.assert_allclose(fine, coarse, rtol=0, atol=1e-9 * np.abs(fine).max())


@pytest.mark.parametrize("k", [3, 7, 10])
def test_a_burn_on_an_inexact_tick_time_is_at_the_end_of_its_tick(k):
    # A base tick of 0.1 isn't representable, so t_k - t_{k-1} rounds away from 0.1 for some k.
    burn = Manoeuvre(0.1 * k, [1e-3, 0.0, 0.0])
    assert Clock(EPOCH, 0.1, 1.0).tick_of(burn.t) == (k, 0.1)
    log = _fly({CHIEF: [burn]}, base_tick=0.1, wake_period=0.1, t_max=1.0)
    assert [m.t for m in log.executed[CHIEF]] == [burn.t]
    expected = Ephemeris.from_two_body_orbit(TwoBodyOrbit(LEO), EPOCH, log.t, [burn])
    np.testing.assert_allclose(log.truth[CHIEF].eci_states, expected.eci_states, rtol=0, atol=1e-10)


@pytest.mark.parametrize("t_burn", [0.1 * 3, 0.3])  # 0.30000000000000004 (= t_max's tick time) and 0.3, one ulp apart
def test_a_burn_on_the_last_inexact_tick_time_is_in_the_last_tick(t_burn):
    assert Clock(EPOCH, 0.1, 0.3).tick_of(t_burn)[0] == 3
    log = _fly({CHIEF: [Manoeuvre(t_burn, [1e-3, 0, 0])]}, base_tick=0.1, wake_period=0.1, t_max=0.3)
    assert len(log.t) == 4
    assert [m.t for m in log.executed[CHIEF]] == [t_burn]
    expected = Ephemeris.from_two_body_orbit(TwoBodyOrbit(LEO), EPOCH, log.t, log.executed[CHIEF])
    np.testing.assert_allclose(log.truth[CHIEF].eci_states, expected.eci_states, rtol=0, atol=1e-10)


def test_adding_a_satellite_leaves_the_first_ones_truth_fixes_and_filter_unchanged():
    burns = {CHIEF: [Manoeuvre(405.0, [1e-3, 0.0, 0.0])]}
    options = {"t_max": 1000.0, "accel_psd": ACCEL_PSD, "gnss_std": POS_STD, "P": P0, "seed": 5}
    alone = _fly(burns, **options)
    both = _fly(burns, initial_states={CHIEF: LEO, DEPUTY: LEO_2}, **options)
    np.testing.assert_array_equal(both.truth[CHIEF].eci_states, alone.truth[CHIEF].eci_states)
    # The chief's filter takes only its own fixes, so equal estimates and NIS mean equal fixes.
    np.testing.assert_array_equal(both.estimates[(CHIEF, CHIEF)].eci_states, alone.estimates[(CHIEF, CHIEF)].eci_states)
    np.testing.assert_array_equal(both.filters[(CHIEF, CHIEF)].nis, alone.filters[(CHIEF, CHIEF)].nis)
    assert not np.allclose(both.truth[DEPUTY].eci_states, both.truth[CHIEF].eci_states)


# Golden values answer "did the output change?", not "is it right?": after an intended change to the world, the
# flight software's filter or the random streams (or a NumPy upgrade that changes Generator streams), regenerate them
# and say why in the commit.
def test_golden_values_pin_a_short_two_satellite_run_with_a_burn():
    log = _fly(
        {CHIEF: [Manoeuvre(25.0, [0.0, 1e-3, 0.0], frame="ric")]},
        base_tick=5.0,
        t_max=60.0,
        initial_states={CHIEF: LEO, DEPUTY: LEO_2},
        accel_psd=ACCEL_PSD,
        gnss_std=POS_STD,
        P=P0,
        seed=42,
    )
    golden = {
        "chief truth": (
            log.truth[CHIEF].eci_states[-1],
            [
                -1294.0111303901388,
                4034.006795145883,
                5344.8063865968315,
                -7.333570386843512,
                -2.2737380438843298,
                -0.006245955660921264,
            ],
        ),
        "deputy truth": (
            log.truth[DEPUTY].eci_states[-1],
            [
                -1299.5563380436563,
                4028.5097000225455,
                5340.24931512362,
                -7.337984390214536,
                -2.2777786872395747,
                -0.009017725798769421,
            ],
        ),
        "chief estimate": (
            log.estimates[(CHIEF, CHIEF)].eci_states[-1],
            [
                -1294.0102669674957,
                4034.00489473803,
                5344.812107562469,
                -7.333582496562781,
                -2.2735864823137573,
                -0.0061146563935083435,
            ],
        ),
        "chief commanded": (
            log.commanded[CHIEF][0].dv,
            [-0.0009608643112200541, -0.0002758140498794524, 2.581444000372013e-05],
        ),
    }
    for name, (actual, expected) in golden.items():
        np.testing.assert_allclose(actual, expected, rtol=1e-9, err_msg=name)
