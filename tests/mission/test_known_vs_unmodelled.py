"""A manoeuvre known to the filter or unmodelled, on the mission (#80, ported from the formation sim's tests).

The flight software commands the burn and the world executes it either way; with ``manoeuvres_known=False`` its own
filter isn't told about it (an unmodelled burn, as an undetected thruster firing would be). Paired runs: one seed
gives the same truth and fixes to both filters.
"""

from datetime import UTC, datetime

import numpy as np
from numpy.typing import NDArray

from tag.filtering.models import make_orbit_model
from tag.mission import GnssSensor, Mission, MissionLog, OpenLoopFlightSoftware, Scenario
from tag.propagation import Manoeuvre, Satellite, TwoBodyOrbit, keplerian_to_cartesian

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
SAT = Satellite("sat")
LEO = keplerian_to_cartesian([6878.0, 0.01, np.radians(51.6), 0.3, 1.0, 0.5])
ACCEL_PSD = 1e-11  # km^2/s^3 (≈ 1 mm/s^2 held over 10 s)
POS_STD = 0.01  # km (10 m)
P0 = np.diag([0.1**2] * 3 + [1e-4**2] * 3)  # 100 m, 0.1 m/s
T_MAX = 1200.0  # s
BURN = Manoeuvre(605.5, [0.3e-3, 1.0e-3, -0.3e-3], "ric")  # ~1.1 m/s, mid-tick and between wakes


def fly(seed: list[int], known: bool) -> MissionLog:
    """1 s base tick, 10 m GNSS fixes every 10 s, a 10 s wake; initial knowledge drawn from N(truth, P0)."""
    gnss = GnssSensor("gnss", SAT, period=10.0, std=POS_STD)
    scenario = Scenario(
        epoch=EPOCH,
        base_tick=1.0,
        t_max=T_MAX,
        initial_states={SAT: LEO},
        accel_psd=ACCEL_PSD,
        sensors=(gnss,),
        initial_knowledge={(SAT, SAT): P0},
    )
    model = make_orbit_model(10.0, ACCEL_PSD, POS_STD)
    fsw = OpenLoopFlightSoftware(
        SAT, 10.0, model, {"gnss": gnss.assumed_model()}, manoeuvres=[BURN], manoeuvres_known=known
    )
    return Mission(scenario, [fsw], np.random.default_rng(seed)).run()


def nees(log: MissionLog) -> NDArray[np.float64]:
    """NEES per wake (t > 0), ≈ 6 when consistent."""
    estimate = log.estimates[(SAT, SAT)]
    assert estimate.covariances is not None
    err = estimate.eci_states[1:] - log.truth[SAT].eci_states[1:]
    return np.einsum("ni,nij,nj->n", err, np.linalg.inv(estimate.covariances[1:]), err)


def nees_runs(seed: int, runs: int = 30) -> dict[bool, NDArray[np.float64]]:
    """NEES (runs, wakes) of the known-burn and unmodelled filters, paired on the same truth and fixes."""
    out: dict[bool, list[NDArray[np.float64]]] = {True: [], False: []}
    for run in range(runs):
        logs = {known: fly([seed, run], known) for known in (True, False)}
        np.testing.assert_array_equal(logs[True].truth[SAT].eci_states, logs[False].truth[SAT].eci_states)
        for known, log in logs.items():
            out[known].append(nees(log))
    return {known: np.array(values) for known, values in out.items()}


AFTER = int(BURN.t // 10.0)  # first wake (column of nees) after the burn: t = 610 s is row 61 of the log, column 60

# Bounds from a 20-seed sweep (seeds 0-19) of 30 runs each, with margin; re-derive them if these parameters change.
# Known: whole run 5.37-6.25, from the burn on 5.31-6.53. Unmodelled: before the burn 5.23-6.38, from it on
# 195-204.
NEES_BOUNDS = (5.0, 6.9)


def test_nees_is_consistent_through_a_known_burn_and_far_above_the_bound_after_an_unmodelled_one():
    nees_by = nees_runs(seed=0)
    lo, hi = NEES_BOUNDS
    known, unmodelled = nees_by[True], nees_by[False]
    assert lo < known.mean() < hi
    assert lo < known[:, AFTER:].mean() < hi
    np.testing.assert_array_equal(unmodelled[:, :AFTER], known[:, :AFTER])  # the same filter until the burn
    assert lo < unmodelled[:, :AFTER].mean() < hi
    assert unmodelled[:, AFTER:].mean() > 10 * hi


def test_an_unmodelled_burn_is_flown_but_the_filter_coasts_through_it():
    # No sensors, exact knowledge, no noise: the estimate is pure prediction, through the burn or past it.
    scenario = Scenario(
        epoch=EPOCH,
        base_tick=1.0,
        t_max=T_MAX,
        initial_states={SAT: LEO},
        accel_psd=0.0,
        initial_knowledge={(SAT, SAT): np.zeros((6, 6))},
    )
    model = make_orbit_model(10.0, ACCEL_PSD, POS_STD)
    logs = {
        known: Mission(
            scenario,
            [OpenLoopFlightSoftware(SAT, 10.0, model, {}, manoeuvres=[BURN], manoeuvres_known=known)],
            np.random.default_rng(0),
        ).run()
        for known in (True, False)
    }
    np.testing.assert_array_equal(logs[True].truth[SAT].eci_states, logs[False].truth[SAT].eci_states)
    assert logs[False].executed[SAT] == logs[False].commanded[SAT] and len(logs[False].executed[SAT]) == 1
    truth = logs[True].truth[SAT].eci_states
    coast = TwoBodyOrbit(LEO).propagate_many(logs[False].t)
    np.testing.assert_allclose(logs[True].estimates[(SAT, SAT)].eci_states[1:], truth[1:], rtol=0, atol=1e-8)
    np.testing.assert_allclose(logs[False].estimates[(SAT, SAT)].eci_states[1:], coast[1:], rtol=0, atol=1e-8)
    assert np.linalg.norm(coast[-1, :3] - truth[-1, :3]) > 0.1  # km: the burn did move the truth away
