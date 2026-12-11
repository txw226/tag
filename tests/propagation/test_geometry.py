from datetime import UTC, datetime

import numpy as np
import pytest

from tag.propagation import inter_satellite_range, sun_angle, sun_direction

R_A = np.array([7000.0, -1200.0, 300.0])
R_B = np.array([6990.0, -1180.0, 305.0])


def test_range_is_the_distance_and_symmetric() -> None:
    assert inter_satellite_range(R_A, R_B) == np.sqrt(10.0**2 + 20.0**2 + 5.0**2)
    assert inter_satellite_range(R_B, R_A) == inter_satellite_range(R_A, R_B)


def test_range_is_zero_for_coincident_positions() -> None:
    assert inter_satellite_range(R_A, R_A) == 0.0


def test_batched_range_equals_per_row_range() -> None:
    r_a = np.array([R_A, R_B, [0.0, 42164.0, 0.0]])
    r_b = np.array([R_B, R_B, [42164.0, 0.0, 0.0]])
    d = inter_satellite_range(r_a, r_b)
    assert d.shape == (3,)
    np.testing.assert_array_equal(d, [inter_satellite_range(a, b) for a, b in zip(r_a, r_b, strict=True)])
    assert d[2] == np.hypot(42164.0, 42164.0)


SUN = np.array([0.6, 0.8, 0.0])


def test_sun_angle_is_zero_for_a_sunward_target_and_pi_for_an_anti_sunward_one() -> None:
    assert sun_angle(R_A, R_A + 25.0 * SUN, SUN) == pytest.approx(0.0, abs=1e-7)
    assert sun_angle(R_A, R_A - 25.0 * SUN, SUN) == pytest.approx(np.pi, abs=1e-7)


def test_sun_angle_is_a_right_angle_for_a_target_across_the_sun_line() -> None:
    # Forming the target position rounds at ~1e-12 km against a few-km line of sight.
    across = np.array([-0.8, 0.6, 0.0])
    assert sun_angle(R_A, R_A + 3.0 * across, SUN) == pytest.approx(np.pi / 2, abs=1e-12)
    assert sun_angle(R_A, R_A + [0.0, 0.0, -4.0], SUN) == pytest.approx(np.pi / 2, abs=1e-12)


def test_swapping_observer_and_target_gives_pi_minus_the_angle() -> None:
    a = sun_angle(R_A, R_B, SUN)
    assert 0.0 < a < np.pi
    assert sun_angle(R_B, R_A, SUN) == pytest.approx(np.pi - a, abs=1e-15)


def test_sun_direction_need_not_be_unit() -> None:
    assert sun_angle(R_A, R_B, 1.5e8 * SUN) == pytest.approx(sun_angle(R_A, R_B, SUN), abs=1e-15)


def test_batched_sun_angle_equals_per_row_angle() -> None:
    observers = np.array([R_A, R_B, R_A])
    targets = np.array([R_B, R_A, R_A + SUN])
    suns = np.array([SUN, [0.0, 0.0, 1.0], SUN])
    angles = sun_angle(observers, targets, suns)
    assert angles.shape == (3,)
    expected = [sun_angle(o, t, s) for o, t, s in zip(observers, targets, suns, strict=True)]
    np.testing.assert_array_equal(angles, expected)
    # One Sun direction broadcasts over every row.
    np.testing.assert_array_equal(sun_angle(observers, targets, SUN)[[0, 2]], angles[[0, 2]])


def test_coincident_observer_and_target_have_no_sun_angle() -> None:
    assert np.isnan(sun_angle(R_A, R_A, SUN))


def test_zero_sun_direction_has_no_sun_angle() -> None:
    assert np.isnan(sun_angle(R_A, R_B, np.zeros(3)))
    angles = sun_angle(np.array([R_A, R_A]), np.array([R_B, R_B]), np.array([SUN, [0.0, 0.0, 0.0]]))
    assert not np.isnan(angles[0])
    assert np.isnan(angles[1])
    np.testing.assert_array_equal(np.isnan(sun_angle([R_A, R_A], [R_A, R_B], SUN)), [True, False])


def test_sun_angle_follows_the_sun_from_a_calendar_epoch() -> None:
    # Published 2024 equinox instants (UTC, to the minute): the Sun is at right ascension 180° in September and
    # 0° in March. An observer looking along -x from GEO has the Sun in its face in September and at its back
    # in March, to within the Sun model's ~0.01° plus a minute of rounding (~0.0007°).
    september = datetime(2024, 9, 22, 12, 44, tzinfo=UTC)
    march = datetime(2024, 3, 20, 3, 6, tzinfo=UTC)
    ts = np.array([0.0, (march - september).total_seconds()])
    observer = np.array([0.0, 42164.0, 0.0])
    target = observer + [-80.0, 0.0, 0.0]
    angles = sun_angle(observer, target, sun_direction(september, ts))
    np.testing.assert_allclose(angles, [0.0, np.pi], atol=np.radians(0.02))
