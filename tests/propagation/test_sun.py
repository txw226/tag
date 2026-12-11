from datetime import UTC, datetime, timedelta, timezone

import numpy as np
import pytest

from tag.propagation import sun_direction

# Published 2024 equinox and solstice instants (UTC, to the minute). The Sun moves about 0.04° per hour in
# right ascension, so a minute of rounding is far below the model's ~0.01°.
MARCH_EQUINOX = datetime(2024, 3, 20, 3, 6, tzinfo=UTC)
JUNE_SOLSTICE = datetime(2024, 6, 20, 20, 51, tzinfo=UTC)
SEPTEMBER_EQUINOX = datetime(2024, 9, 22, 12, 44, tzinfo=UTC)
DECEMBER_SOLSTICE = datetime(2024, 12, 21, 9, 20, tzinfo=UTC)
OBLIQUITY_2024 = 23.436  # deg, mean obliquity of the ecliptic


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0))))


def declination_deg(s: np.ndarray) -> float:
    return float(np.degrees(np.arcsin(s[2])))


def right_ascension_deg(s: np.ndarray) -> float:
    return float(np.degrees(np.arctan2(s[1], s[0])) % 360.0)


def test_matches_vallado_example_5_1() -> None:
    # Vallado, Fundamentals of Astrodynamics and Applications, 2nd ed., Example 5-1: 1994-04-02 00:00 UTC, ecliptic
    # longitude 12.022110°, r_sun = (0.9775636, 0.1910020, 0.0828125) AU. The vector is quoted to 7 digits (~3e-6° in
    # direction); the model, using that edition's coefficients, lands 3.9e-6° away.
    expected = np.array([0.9775636, 0.1910020, 0.0828125])
    s = sun_direction(datetime(1994, 4, 2, tzinfo=UTC), 0.0)
    assert angle_deg(s, expected / np.linalg.norm(expected)) < 1e-5


def test_scalar_time_gives_a_unit_3_vector() -> None:
    s = sun_direction(MARCH_EQUINOX, 0.0)
    assert s.shape == (3,)
    assert np.linalg.norm(s) == pytest.approx(1.0, abs=1e-15)


def test_array_of_times_gives_unit_rows_matching_scalar_calls() -> None:
    ts = np.linspace(0.0, 400 * 86400.0, 37)
    s = sun_direction(MARCH_EQUINOX, ts)
    assert s.shape == (37, 3)
    np.testing.assert_allclose(np.linalg.norm(s, axis=1), 1.0, atol=1e-15)
    for t, row in zip(ts, s, strict=True):
        np.testing.assert_array_equal(row, sun_direction(MARCH_EQUINOX, float(t)))


def test_multidimensional_times_are_rejected() -> None:
    with pytest.raises(ValueError, match="ts"):
        sun_direction(MARCH_EQUINOX, np.zeros((2, 3)))


@pytest.mark.parametrize(("instant", "right_ascension"), [(MARCH_EQUINOX, 0.0), (SEPTEMBER_EQUINOX, 180.0)])
def test_equinox_puts_the_sun_on_the_equator_at_the_equinox_line(instant: datetime, right_ascension: float) -> None:
    s = sun_direction(instant, 0.0)
    assert declination_deg(s) == pytest.approx(0.0, abs=0.02)
    assert (right_ascension_deg(s) - right_ascension + 180.0) % 360.0 - 180.0 == pytest.approx(0.0, abs=0.02)


@pytest.mark.parametrize(
    ("instant", "sign", "right_ascension"), [(JUNE_SOLSTICE, 1, 90.0), (DECEMBER_SOLSTICE, -1, 270.0)]
)
def test_solstice_puts_the_sun_at_the_obliquity(instant: datetime, sign: int, right_ascension: float) -> None:
    s = sun_direction(instant, 0.0)
    assert declination_deg(s) == pytest.approx(sign * OBLIQUITY_2024, abs=0.01)
    assert right_ascension_deg(s) == pytest.approx(right_ascension, abs=0.02)


def test_offset_times_follow_the_epoch() -> None:
    # Offsets from an earlier epoch reach the same instants as the instants themselves.
    epoch = datetime(2024, 1, 1, tzinfo=UTC)
    for instant in (MARCH_EQUINOX, JUNE_SOLSTICE, DECEMBER_SOLSTICE):
        offset = (instant - epoch).total_seconds()
        np.testing.assert_allclose(sun_direction(epoch, offset), sun_direction(instant, 0.0), atol=1e-12)


def test_sun_returns_to_within_a_degree_a_year_later() -> None:
    year = 365.25 * 86400.0
    epoch = datetime(2026, 12, 11, 12, tzinfo=UTC)
    for t in np.linspace(0.0, year, 13):
        assert angle_deg(sun_direction(epoch, t), sun_direction(epoch, t + year)) < 1.0
    # ...and has gone half way round in between.
    assert angle_deg(sun_direction(epoch, 0.0), sun_direction(epoch, year / 2)) > 170.0


def test_naive_epoch_raises() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        sun_direction(datetime(2026, 12, 11, 12), 0.0)


def test_aware_non_utc_epoch_matches_its_utc_equivalent() -> None:
    utc = datetime(2026, 12, 11, 12, tzinfo=UTC)
    tokyo = utc.astimezone(timezone(timedelta(hours=9)))
    new_york = datetime(2026, 12, 11, 7, tzinfo=timezone(timedelta(hours=-5)))
    ts = np.array([0.0, 3600.0, 86400.0])
    np.testing.assert_array_equal(sun_direction(tokyo, ts), sun_direction(utc, ts))
    np.testing.assert_array_equal(sun_direction(new_york, ts), sun_direction(utc, ts))
