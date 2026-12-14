"""Manoeuvre execution errors in the mission (#56): the world executes each commanded manoeuvre with magnitude and
pointing scatter; the flight software's filter predicts with the commanded one and adds the matching process noise.
"""

from datetime import UTC, datetime

import numpy as np
from numpy.typing import NDArray

from tag.filtering.models import make_orbit_model
from tag.mission import GnssSensor, Mission, MissionLog, OpenLoopFlightSoftware, Scenario
from tag.propagation import ExecutionErrorModel, Manoeuvre, Satellite, keplerian_to_cartesian

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
SAT = Satellite("sat")
LEO = keplerian_to_cartesian([6878.0, 0.01, np.radians(51.6), 0.3, 1.0, 0.5])
ACCEL_PSD = 1e-11  # km^2/s^3
POS_STD = 0.01  # km
P0 = np.diag([0.1**2] * 3 + [1e-4**2] * 3)  # 100 m, 0.1 m/s
EXECUTION = ExecutionErrorModel(magnitude_std=0.05, pointing_std=np.radians(3.0))
T_MAX = 1200.0  # s
# Three ~1.1 m/s RIC burns, mid-tick and between wakes: with 5 % and 3°, each scatters by ~5 cm/s per axis.
BURNS = tuple(Manoeuvre(t, [0.3e-3, 1.0e-3, -0.3e-3], "ric") for t in (305.5, 605.5, 905.5))


def fly(
    seed: list[int] | int,
    *,
    true_error: ExecutionErrorModel | None = EXECUTION,
    assumed_error: ExecutionErrorModel | None = EXECUTION,
    burns: tuple[Manoeuvre, ...] = BURNS,
) -> MissionLog:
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
        execution_error=true_error,
    )
    model = make_orbit_model(10.0, ACCEL_PSD, POS_STD, execution_error=assumed_error)
    fsw = OpenLoopFlightSoftware(SAT, 10.0, model, {"gnss": gnss.assumed_model()}, manoeuvres=burns)
    return Mission(scenario, [fsw], np.random.default_rng(seed)).run()


def test_executed_manoeuvres_differ_from_the_commanded_ones_by_the_modelled_scatter():
    burns = tuple(Manoeuvre(t, [0.3e-3, 1.0e-3, -0.3e-3], "ric") for t in np.arange(15.5, T_MAX, 10.0))
    d2 = []
    for seed in range(5):
        log = fly(seed, burns=burns)
        commanded, executed = log.commanded[SAT], log.executed[SAT]
        assert len(executed) == len(commanded) == len(burns)
        for c, e in zip(commanded, executed, strict=True):
            assert e.t == c.t and e.frame == c.frame == "eci"
            d = e.dv - c.dv
            d2.append(d @ np.linalg.solve(EXECUTION.covariance(c.dv), d))
    # 595 burns: the mean of a chi^2(3) is 3 to ~0.1 (sd sqrt(6 / 595)).
    assert 2.7 < np.mean(d2) < 3.3


def test_no_execution_error_by_default_executes_the_commands_exactly():
    log = fly(0, true_error=None)
    assert len(log.executed[SAT]) == len(BURNS)
    assert log.executed[SAT] == log.commanded[SAT]  # the very same objects
    zero = fly(0, true_error=ExecutionErrorModel(0.0, 0.0))
    np.testing.assert_array_equal(zero.truth[SAT].eci_states, log.truth[SAT].eci_states)
    for a, b in zip(zero.executed[SAT], log.executed[SAT], strict=True):
        np.testing.assert_array_equal(a.dv, b.dv)


def test_execution_errors_draw_from_their_own_stream():
    # Until the first burn the truth, fixes and estimates are those of a run without execution errors.
    with_errors, without = fly(1), fly(1, true_error=None, assumed_error=None)
    before = with_errors.t < BURNS[0].t
    np.testing.assert_array_equal(with_errors.truth[SAT].eci_states[before], without.truth[SAT].eci_states[before])
    est_a, est_b = with_errors.estimates[(SAT, SAT)], without.estimates[(SAT, SAT)]
    np.testing.assert_array_equal(est_a.eci_states[before], est_b.eci_states[before])
    assert not np.array_equal(with_errors.truth[SAT].eci_states[-1], without.truth[SAT].eci_states[-1])


def nees(log: MissionLog) -> NDArray[np.float64]:
    """NEES per wake (t > 0), ≈ 6 when consistent."""
    estimate = log.estimates[(SAT, SAT)]
    assert estimate.covariances is not None
    err = estimate.eci_states[1:] - log.truth[SAT].eci_states[1:]
    return np.einsum("ni,nij,nj->n", err, np.linalg.inv(estimate.covariances[1:]), err)


def nees_runs(seed: int, runs: int = 30) -> dict[bool, NDArray[np.float64]]:
    """NEES (runs, wakes) with the execution error modelled in the filter or not, paired on the same truth and
    fixes (a fresh seed per pair: ``Mission`` spawns from the generator it's given)."""
    out: dict[bool, list[NDArray[np.float64]]] = {True: [], False: []}
    for run in range(runs):
        for modelled in (True, False):
            log = fly([seed, run], assumed_error=EXECUTION if modelled else None)
            out[modelled].append(nees(log))
    return {modelled: np.array(values) for modelled, values in out.items()}


# Wakes (columns of nees) right after each burn: t = 310, 610, 910 s, then the next 5 (50 s while the error shows).
AFTER_BURNS = np.concatenate([np.arange(int(b.t // 10.0), int(b.t // 10.0) + 5) for b in BURNS])

# Bounds from a 20-seed sweep (seeds 0-19) of 30 runs each, with margin; re-derive them if these parameters change.
# Modelled: whole run 5.47-6.29, after the burns 5.34-6.70. Ignored: whole run 7.68-8.98, after the burns 13.3-18.4.
NEES_BOUNDS = (5.0, 7.0)


def test_nees_stays_consistent_across_burns_with_execution_errors():
    nees_by = nees_runs(seed=0)
    lo, hi = NEES_BOUNDS
    modelled, ignored = nees_by[True], nees_by[False]
    first = int(BURNS[0].t // 10.0)
    np.testing.assert_array_equal(ignored[:, :first], modelled[:, :first])  # the same filter until the first burn
    assert lo < modelled.mean() < hi
    assert lo < modelled[:, AFTER_BURNS].mean() < hi
    # Ignoring the scatter (predicting with the commanded burn and no extra noise) is overconfident after the burns.
    assert ignored[:, AFTER_BURNS].mean() > 1.5 * hi
