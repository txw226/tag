"""Manoeuvre execution errors: magnitude and pointing scatter of an executed Δv about the commanded one."""

import numpy as np
import pytest

from tag.propagation import ExecutionErrorModel

DV = np.array([0.3e-3, 1.0e-3, -0.3e-3])  # km/s, ~1.1 m/s


def test_executed_dv_scatters_by_the_modelled_magnitude_and_pointing():
    model = ExecutionErrorModel(magnitude_std=0.02, pointing_std=np.radians(1.0))
    rng = np.random.default_rng(0)
    executed = np.array([model.execute(DV, rng) for _ in range(40_000)])
    norm = np.linalg.norm(DV)
    magnitude = np.linalg.norm(executed, axis=1) / norm - 1.0
    angle = np.arccos(np.clip(executed @ DV / (np.linalg.norm(executed, axis=1) * norm), -1.0, 1.0))
    # 40k samples: means to ~1e-4 and standard deviations to ~0.4 %.
    assert abs(magnitude.mean()) < 5e-4
    assert magnitude.std() == pytest.approx(0.02, rel=0.02)
    # The pointing error is isotropic about the commanded direction: its angle is Rayleigh, E[angle^2] = 2 sigma^2.
    assert np.sqrt(np.mean(angle**2) / 2) == pytest.approx(np.radians(1.0), rel=0.02)
    # The scatter's covariance is the model's (first order in the small angle).
    np.testing.assert_allclose(np.cov((executed - DV).T), model.covariance(DV), rtol=0, atol=0.03 * norm**2 * 0.02**2)


def test_covariance_is_magnitude_along_the_burn_and_pointing_across_it():
    model = ExecutionErrorModel(magnitude_std=0.1, pointing_std=0.01)
    dv = np.array([0.0, 2.0, 0.0])
    # Along y: (0.1 * 2)^2 = 0.04; across: (0.01 * 2)^2 = 4e-4.
    np.testing.assert_allclose(model.covariance(dv), np.diag([4e-4, 0.04, 4e-4]), rtol=1e-15)


def test_no_scatter_executes_the_command_exactly_and_a_zero_burn_stays_zero():
    rng = np.random.default_rng(1)
    np.testing.assert_array_equal(ExecutionErrorModel(0.0, 0.0).execute(DV, rng), DV)
    model = ExecutionErrorModel(0.05, 0.02)
    np.testing.assert_array_equal(model.execute(np.zeros(3), rng), np.zeros(3))
    np.testing.assert_array_equal(model.covariance(np.zeros(3)), np.zeros((3, 3)))


def test_every_execution_draws_three_normals():
    # A fixed count, so how many burns came before (not their size) sets the stream's position.
    model = ExecutionErrorModel(0.05, 0.02)
    a, b = np.random.default_rng(2), np.random.default_rng(2)
    model.execute(np.zeros(3), a)
    model.execute(DV, a)
    b.standard_normal(3)
    b.standard_normal(3)
    assert a.standard_normal() == b.standard_normal()


@pytest.mark.parametrize(
    "magnitude, pointing, match",
    [(-0.1, 0.0, "magnitude"), (np.nan, 0.0, "magnitude"), (0.0, -0.1, "pointing"), (0.0, np.inf, "pointing")],
)
def test_bad_scatter_raises(magnitude, pointing, match):
    with pytest.raises(ValueError, match=match):
        ExecutionErrorModel(magnitude, pointing)


def test_bad_dv_raises():
    model = ExecutionErrorModel(0.01, 0.01)
    with pytest.raises(ValueError, match="shape"):
        model.execute([1.0, 2.0], np.random.default_rng(0))
    with pytest.raises(ValueError, match="finite"):
        model.covariance([np.nan, 0.0, 0.0])
