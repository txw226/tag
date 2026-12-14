"""The world's truth noise through the mission (seam 1): truth kicked by white-noise acceleration every base tick has
the same spread whatever the base tick, the filter model's process noise over the whole interval.

Monte Carlo over RUNS satellites flown in one mission: each has its own truth stream, so they are independent runs
of one LEO orbit, stepped together by the world's batched truth step.
"""

from datetime import UTC, datetime

import numpy as np
import pytest

from tag.filtering.models import make_orbit_model
from tag.mission import Mission, Scenario
from tag.propagation import EARTH_MU, Satellite, keplerian_to_cartesian, propagate_many

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
LEO = keplerian_to_cartesian([6878.0, 0.01, np.radians(51.6), 0.3, 1.0, 0.5])
ACCEL_PSD = 1e-11  # km^2/s^3 (≈ 1 mm/s^2 held over 10 s)
DURATION = 1800.0  # s, 30 min

# The mean NEES of a consistent covariance is 6 with a standard error of ≈ 0.08 over RUNS runs, and the whitened
# eigenvalues spread a few per cent about 1. Bounds from a 20-seed sweep (seeds 0-19) at each tick, recorded with the
# test (the same bounds as tests/filtering/test_orbit_process_noise.py's).
RUNS = 2000
NEES_BOUNDS = (5.7, 6.3)
EIGEN_BOUNDS = (0.8, 1.2)


def truth_deviations(base_tick: float, seed: int) -> np.ndarray:
    """Deviations (RUNS, 6) of the mission's truth from the noise-free orbit after DURATION."""
    satellites = {Satellite(f"run {i}"): LEO for i in range(RUNS)}
    scenario = Scenario(EPOCH, base_tick, DURATION, satellites, ACCEL_PSD)
    # A log row every 180 s only bounds how many ticks of kicks the world draws at once; recording is off.
    mission = Mission(scenario, [], np.random.default_rng(seed), log_period=180.0, recording="off")
    mission.run()
    return np.array(mission.world.states) - propagate_many(LEO[None], [DURATION], EARTH_MU)[0, 0]


@pytest.mark.parametrize("base_tick", [1.0, 5.0, 10.0])
def test_truth_spread_over_30_min_is_the_process_noise_at_any_base_tick(base_tick):
    # Sweep: mean NEES 5.88-6.13 (base tick 1 s), 5.88-6.15 (5 s), 5.83-6.12 (10 s); whitened eigenvalues
    # 0.880-1.129, 0.884-1.122, 0.883-1.182.
    P = make_orbit_model(10.0, ACCEL_PSD, 0.01).process_noise(LEO, None, DURATION)
    deviations = truth_deviations(base_tick, seed=5)
    nees = np.einsum("ki,ij,kj->k", deviations, np.linalg.inv(P), deviations).mean()
    assert NEES_BOUNDS[0] < nees < NEES_BOUNDS[1]
    L_inv = np.linalg.inv(np.linalg.cholesky(P))
    eigenvalues = np.linalg.eigvalsh(L_inv @ np.cov(deviations.T) @ L_inv.T)
    assert EIGEN_BOUNDS[0] < eigenvalues[0] and eigenvalues[-1] < EIGEN_BOUNDS[1]
