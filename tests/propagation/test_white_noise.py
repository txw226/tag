"""White-noise acceleration: the per-interval covariance and the truth's exact correlated kicks."""

import numpy as np
import pytest

from tag.propagation import WhiteNoiseAcceleration, white_noise_acceleration_covariance


def test_covariance_over_an_interval_is_the_integrated_white_noise():
    # q = 2 km^2/s^3, dt = 3 s: position q dt^3 / 3 = 18, cross q dt^2 / 2 = 9, velocity q dt = 6, per axis.
    Q = white_noise_acceleration_covariance(2.0, 3.0)
    eye = np.eye(3)
    np.testing.assert_allclose(Q, np.block([[18.0 * eye, 9.0 * eye], [9.0 * eye, 6.0 * eye]]), rtol=1e-15)


def test_covariances_of_consecutive_intervals_add_up_for_a_free_particle():
    # Free particle: Q(a + b) = Phi(b) Q(a) Phi(b)^T + Q(b), Phi(b) = [[I, b I], [0, I]], since white noise has
    # independent increments. This is what makes the truth's statistics independent of the tick.
    q, a, b = 1e-11, 4.0, 6.0
    phi = np.block([[np.eye(3), b * np.eye(3)], [np.zeros((3, 3)), np.eye(3)]])
    Qa, Qb = white_noise_acceleration_covariance(q, a), white_noise_acceleration_covariance(q, b)
    np.testing.assert_allclose(phi @ Qa @ phi.T + Qb, white_noise_acceleration_covariance(q, a + b), rtol=1e-14)


def test_kicks_have_the_intervals_covariance():
    noise = WhiteNoiseAcceleration(1e-11, 10.0)
    np.testing.assert_array_equal(noise.covariance, white_noise_acceleration_covariance(1e-11, 10.0))
    kicks = noise.draw(np.random.default_rng(0), 200_000)
    assert kicks.shape == (200_000, 6)
    cov = np.cov(kicks.T)
    sd = np.sqrt(np.diag(noise.covariance))
    # 200k samples: variances to ~0.3 %, correlations to ~0.002.
    np.testing.assert_allclose(np.diag(cov), sd**2, rtol=0.02)
    np.testing.assert_allclose(cov / np.outer(sd, sd), noise.covariance / np.outer(sd, sd), atol=0.01)


def test_a_single_kick_is_a_state_vector_and_zero_noise_draws_zeros():
    rng = np.random.default_rng(1)
    assert WhiteNoiseAcceleration(1e-11, 1.0).draw(rng).shape == (6,)
    np.testing.assert_array_equal(WhiteNoiseAcceleration(0.0, 1.0).draw(rng, 3), np.zeros((3, 6)))


@pytest.mark.parametrize(
    "q, dt, match",
    [(-1e-11, 1.0, "q"), (np.nan, 1.0, "q"), (np.inf, 1.0, "q"), (1e-11, 0.0, "dt"), (1e-11, -1.0, "dt")],
)
def test_bad_density_or_interval_raises(q, dt, match):
    with pytest.raises(ValueError, match=match):
        white_noise_acceleration_covariance(q, dt)
    with pytest.raises(ValueError, match=match):
        WhiteNoiseAcceleration(q, dt)


def test_n_kicks_at_once_equal_n_single_kicks_bit_for_bit():
    noise = WhiteNoiseAcceleration(1e-11, 1.0)
    rng = np.random.default_rng(1)
    singles = np.array([noise.draw(rng) for _ in range(500)])
    np.testing.assert_array_equal(noise.draw(np.random.default_rng(1), 500), singles)


def test_kicks_from_given_normals_equal_draws_bit_for_bit():
    # Several streams' normals scaled in one call, as a truth stepping many satellites does, equal each one's draws.
    noise = WhiteNoiseAcceleration(1e-11, 1.0)
    z = np.empty((3, 5, 6))
    for i in range(3):
        np.random.default_rng(i).standard_normal(out=z[i])
    kicks = noise.kicks(z)
    assert kicks.shape == (3, 5, 6)
    for i in range(3):
        np.testing.assert_array_equal(kicks[i], noise.draw(np.random.default_rng(i), 5))
