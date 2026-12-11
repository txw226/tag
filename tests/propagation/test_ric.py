from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import ArrayLike

from tag.propagation import (
    EARTH_MU,
    TwoBodyOrbit,
    covariance_to_ric,
    ric_basis,
    ric_relative_position,
    state_from_ric,
    state_to_ric,
    vector_from_ric,
    vector_to_ric,
)

# A Molniya-like eccentric, inclined chief state (km, km/s), away from perigee.
CHIEF = np.array([-1500.0, 7200.0, 3100.0, -6.1, -1.9, 3.4])


def test_basis_is_orthonormal_and_right_handed() -> None:
    b = ric_basis(CHIEF)
    assert b.shape == (3, 3)
    np.testing.assert_allclose(b @ b.T, np.eye(3), atol=1e-15)
    assert np.linalg.det(b) == pytest.approx(1.0, abs=1e-15)
    r, v = CHIEF[:3], CHIEF[3:]
    h = np.cross(r, v)
    np.testing.assert_allclose(b[0], r / np.linalg.norm(r), atol=1e-15)
    np.testing.assert_allclose(b[2], h / np.linalg.norm(h), atol=1e-15)
    assert b[1] @ v > 0  # in-track points along the motion


def test_chief_relative_position_is_zero() -> None:
    np.testing.assert_array_equal(ric_relative_position(CHIEF, CHIEF[:3]), np.zeros(3))


def test_radial_offset_is_pure_r_and_normal_offset_is_pure_c() -> None:
    r, v = CHIEF[:3], CHIEF[3:]
    radial = r / np.linalg.norm(r)
    normal = np.cross(r, v) / np.linalg.norm(np.cross(r, v))
    np.testing.assert_allclose(ric_relative_position(CHIEF, r + 2.5 * radial), [2.5, 0, 0], atol=1e-11)
    np.testing.assert_allclose(ric_relative_position(CHIEF, r - 0.7 * normal), [0, 0, -0.7], atol=1e-11)


def test_offset_along_velocity_of_a_circular_chief_is_pure_i() -> None:
    chief = [7000.0, 0.0, 0.0, 0.0, 5.0, 5.0]  # circular: v is perpendicular to r
    np.testing.assert_allclose(ric_relative_position(chief, [7000.0, 3.0, 3.0]), [0, np.sqrt(18), 0], atol=1e-12)


def test_vector_to_ric_and_back_round_trips() -> None:
    sun = np.array([0.3, -0.8, 0.52])
    in_ric = vector_to_ric(CHIEF, sun)
    assert np.linalg.norm(in_ric) == pytest.approx(np.linalg.norm(sun), rel=1e-15)
    np.testing.assert_allclose(vector_from_ric(CHIEF, in_ric), sun, atol=1e-15)


def test_vector_to_ric_has_no_offset() -> None:
    r = CHIEF[:3]
    np.testing.assert_allclose(vector_to_ric(CHIEF, r), [np.linalg.norm(r), 0, 0], atol=1e-11)


def _random_covariance(n: int, seed: int) -> np.ndarray:
    a = np.random.default_rng(seed).normal(size=(n, n))
    return a @ a.T + n * np.eye(n)


@pytest.mark.parametrize("n", [3, 6])
def test_covariance_rotation_preserves_trace_and_eigenvalues(n: int) -> None:
    p = _random_covariance(n, seed=n)
    p_ric = covariance_to_ric(CHIEF, p)
    assert p_ric.shape == (n, n)
    np.testing.assert_allclose(p_ric, p_ric.T, atol=1e-13)
    assert np.trace(p_ric) == pytest.approx(np.trace(p), rel=1e-14)
    np.testing.assert_allclose(np.linalg.eigvalsh(p_ric), np.linalg.eigvalsh(p), rtol=1e-13)


@pytest.mark.parametrize("n", [3, 6])
def test_covariance_diagonal_is_variance_along_each_basis_vector(n: int) -> None:
    p = _random_covariance(n, seed=10 + n)
    b = ric_basis(CHIEF)
    diag = np.diag(covariance_to_ric(CHIEF, p))
    for block in range(n // 3):
        sub = p[3 * block : 3 * block + 3, 3 * block : 3 * block + 3]
        for axis in range(3):
            assert diag[3 * block + axis] == pytest.approx(b[axis] @ sub @ b[axis], rel=1e-14)


def test_position_velocity_cross_covariance_is_rotated_on_both_sides() -> None:
    # A velocity error perfectly correlated with an in-track position error stays in the I-I cross term.
    chief = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0])
    s = np.zeros(6)
    s[1], s[4] = 1.0, 0.01  # ECI y is in-track for this chief
    p_ric = covariance_to_ric(chief, np.outer(s, s))
    expected = np.zeros((6, 6))
    expected[1, 1], expected[1, 4], expected[4, 1], expected[4, 4] = 1.0, 0.01, 0.01, 1e-4
    np.testing.assert_allclose(p_ric, expected, atol=1e-15)


def _chief_ephemeris() -> np.ndarray:
    return TwoBodyOrbit(CHIEF).propagate_many(np.linspace(0.0, 20000.0, 7))


def test_batched_results_equal_per_row_results() -> None:
    chiefs = _chief_ephemeris()
    rng = np.random.default_rng(1)
    positions = chiefs[:, :3] + rng.normal(size=(7, 3))
    vectors = rng.normal(size=(7, 3))
    covs = np.stack([_random_covariance(6, seed=k) for k in range(7)])
    bases = ric_basis(chiefs)
    rel = ric_relative_position(chiefs, positions)
    to = vector_to_ric(chiefs, vectors)
    back = vector_from_ric(chiefs, vectors)
    rotated = covariance_to_ric(chiefs, covs)
    rotated3 = covariance_to_ric(chiefs, covs[:, :3, :3])
    for k in range(7):
        np.testing.assert_array_equal(bases[k], ric_basis(chiefs[k]))
        np.testing.assert_array_equal(rel[k], ric_relative_position(chiefs[k], positions[k]))
        np.testing.assert_array_equal(to[k], vector_to_ric(chiefs[k], vectors[k]))
        np.testing.assert_array_equal(back[k], vector_from_ric(chiefs[k], vectors[k]))
        np.testing.assert_allclose(rotated[k], covariance_to_ric(chiefs[k], covs[k]), rtol=1e-15, atol=0)
        np.testing.assert_allclose(rotated3[k], covariance_to_ric(chiefs[k], covs[k, :3, :3]), rtol=1e-15, atol=0)


def test_one_chief_broadcasts_over_many_positions() -> None:
    positions = CHIEF[:3] + np.random.default_rng(2).normal(size=(5, 3))
    rel = ric_relative_position(CHIEF, positions)
    assert rel.shape == (5, 3)
    for k in range(5):
        np.testing.assert_array_equal(rel[k], ric_relative_position(CHIEF, positions[k]))


def test_nan_chief_row_gives_nan_not_an_error() -> None:
    chiefs = _chief_ephemeris()
    chiefs[2] = np.nan  # "no state at this time" in an ephemeris
    rel = ric_relative_position(chiefs, chiefs[:, :3])
    assert np.isnan(rel[2]).all()
    assert np.isfinite(np.delete(rel, 2, axis=0)).all()


@pytest.mark.parametrize("chief", [CHIEF[:3], np.zeros((2, 5))])
def test_chief_must_be_a_state(chief: np.ndarray) -> None:
    with pytest.raises(ValueError, match="chief"):
        ric_basis(chief)


@pytest.mark.parametrize("chief", [[0.0, 0, 0, 1, 0, 0], [7000.0, 0, 0, 7.5, 0, 0]])
def test_degenerate_chief_is_rejected(chief: list[float]) -> None:
    with pytest.raises(ValueError, match="r x v"):
        ric_basis(chief)


@pytest.mark.parametrize("shape", [(3,), (4, 4), (3, 6)])
def test_covariance_must_be_3x3_or_6x6(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="covariances"):
        covariance_to_ric(CHIEF, np.eye(*shape) if len(shape) == 2 else np.ones(shape))


def test_chief_own_ric_state_is_zero() -> None:
    np.testing.assert_array_equal(state_to_ric(CHIEF, CHIEF), np.zeros(6))


def _deputies(chiefs: np.ndarray, seed: int) -> np.ndarray:
    """ECI states a few km and m/s from each chief row."""
    rng = np.random.default_rng(seed)
    return chiefs + np.concatenate(
        [rng.normal(scale=3.0, size=(*chiefs.shape[:-1], 3)), rng.normal(scale=3e-3, size=(*chiefs.shape[:-1], 3))],
        axis=-1,
    )


def test_eci_to_ric_and_back_round_trips() -> None:
    deputy = _deputies(CHIEF, seed=3)
    np.testing.assert_allclose(state_from_ric(CHIEF, state_to_ric(CHIEF, deputy)), deputy, rtol=1e-15, atol=1e-11)
    chiefs = _chief_ephemeris()
    deputies = _deputies(chiefs, seed=4)
    np.testing.assert_allclose(state_from_ric(chiefs, state_to_ric(chiefs, deputies)), deputies, rtol=1e-15, atol=1e-11)


def _circular_chief() -> np.ndarray:
    """An inclined circular LEO state: r = 7000 km, speed sqrt(mu / r) perpendicular to r."""
    r = 7000.0
    speed = np.sqrt(EARTH_MU / r)
    return np.array([r, 0.0, 0.0, 0.0, speed * np.cos(0.9), speed * np.sin(0.9)])


def test_phase_offset_deputy_on_a_circular_orbit_is_stationary_in_ric() -> None:
    # The deputy flies the chief's own orbit 60 s ahead; propagating both shows it fixed in the rotating frame.
    chief = TwoBodyOrbit(_circular_chief())
    deputy = TwoBodyOrbit(chief.propagate(60.0))
    ts = np.linspace(0.0, 6000.0, 11)
    rel = state_to_ric(chief.propagate_many(ts), deputy.propagate_many(ts))
    np.testing.assert_allclose(rel[:, 3:], 0.0, atol=1e-12)  # km/s
    np.testing.assert_allclose(rel[:, :3], np.broadcast_to(rel[0, :3], (11, 3)), atol=1e-8)  # km
    assert rel[0, 1] > 400.0  # ahead in-track, about 60 s x 7.5 km/s
    assert rel[0, 0] < 0.0  # and a little below, on the curved orbit


def test_radial_offset_with_the_chief_angular_rate_has_zero_ric_velocity() -> None:
    chief = _circular_chief()
    scale = (7000.0 + 2.0) / 7000.0  # 2 km higher, moving at the chief's angular rate
    deputy = np.concatenate([chief[:3] * scale, chief[3:] * scale])
    np.testing.assert_allclose(state_to_ric(chief, deputy), [2.0, 0, 0, 0, 0, 0], atol=1e-12)


def test_ric_velocity_is_the_time_derivative_of_ric_position() -> None:
    # Independent of the formula for omega: differentiate rho(t) of two propagated eccentric orbits numerically.
    chief = TwoBodyOrbit(CHIEF)
    deputy = TwoBodyOrbit(_deputies(CHIEF, seed=5))
    h = 0.5
    for t in [0.0, 3000.0, 17000.0]:
        rho = [state_to_ric(chief.propagate(t + d), deputy.propagate(t + d))[:3] for d in (-h, h)]
        rate = (rho[1] - rho[0]) / (2 * h)
        np.testing.assert_allclose(state_to_ric(chief.propagate(t), deputy.propagate(t))[3:], rate, atol=1e-9)


def test_ric_velocity_differs_from_rotated_eci_velocity_by_minus_omega_cross_rho() -> None:
    # Chief at 7000 km moving at 7.5 km/s along y: omega = 7.5 / 7000 rad/s about C. A deputy 1 km ahead in-track
    # with the same ECI velocity has omega x rho = -omega R, so its RIC velocity is +omega along R.
    chief = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0])
    deputy = chief + [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    np.testing.assert_allclose(state_to_ric(chief, deputy), [0, 1, 0, 7.5 / 7000.0, 0, 0], atol=1e-15)
    # The general eccentric case: omega = (r x v) / |r|^2 taken from ECI and rotated into RIC.
    deputy = _deputies(CHIEF, seed=6)
    rel = state_to_ric(CHIEF, deputy)
    omega = vector_to_ric(CHIEF, np.cross(CHIEF[:3], CHIEF[3:]) / (CHIEF[:3] @ CHIEF[:3]))
    np.testing.assert_allclose(
        rel[3:] - vector_to_ric(CHIEF, deputy[3:] - CHIEF[3:]), -np.cross(omega, rel[:3]), rtol=1e-12, atol=1e-18
    )


def test_batched_full_state_results_equal_per_row_results() -> None:
    chiefs = _chief_ephemeris()
    deputies = _deputies(chiefs, seed=7)
    rel = state_to_ric(chiefs, deputies)
    back = state_from_ric(chiefs, rel)
    one_chief = state_to_ric(CHIEF, deputies)
    for k in range(7):
        np.testing.assert_array_equal(rel[k], state_to_ric(chiefs[k], deputies[k]))
        np.testing.assert_array_equal(back[k], state_from_ric(chiefs[k], rel[k]))
        np.testing.assert_array_equal(one_chief[k], state_to_ric(CHIEF, deputies[k]))


def test_nan_chief_row_gives_nan_full_state_rows() -> None:
    chiefs = _chief_ephemeris()
    chiefs[2] = np.nan
    deputies = _deputies(_chief_ephemeris(), seed=8)
    for out in (state_to_ric(chiefs, deputies), state_from_ric(chiefs, deputies)):
        assert np.isnan(out[2]).all()
        assert np.isfinite(np.delete(out, 2, axis=0)).all()


@pytest.mark.parametrize("convert", [state_to_ric, state_from_ric])
def test_full_states_must_have_six_components(convert: Callable[[ArrayLike, ArrayLike], np.ndarray]) -> None:
    with pytest.raises(ValueError, match=r"\(6,\)"):
        convert(CHIEF, CHIEF[:3])
