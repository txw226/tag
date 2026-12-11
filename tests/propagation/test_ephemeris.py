import dataclasses
from datetime import UTC, datetime, timedelta, timezone

import numpy as np
import pytest

from tag.propagation import Ephemeris, Satellite, TwoBodyOrbit

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
LEO = np.array([6778.0, 0.0, 0.0, 0.0, 6.9, 3.6])  # km, km/s, slightly eccentric and inclined


def test_satellite_is_an_immutable_dict_key() -> None:
    sat = Satellite("chaser")
    with pytest.raises(dataclasses.FrozenInstanceError):
        sat.name = "other"  # type: ignore[misc]
    mapping = {sat: 1}
    assert mapping[Satellite("chaser")] == 1
    assert Satellite("chaser") != Satellite("inspector")


def test_satellite_rejects_an_empty_name() -> None:
    with pytest.raises(ValueError, match="name"):
        Satellite("")


def test_satellite_rejects_a_non_str_name() -> None:
    with pytest.raises(TypeError, match="name"):
        Satellite(123)  # type: ignore[arg-type]


def test_ephemeris_from_two_body_orbit_equals_propagate_many_bit_for_bit() -> None:
    orbit = TwoBodyOrbit(LEO)
    ts = np.linspace(0.0, 86400.0, 97)
    eph = Ephemeris.from_two_body_orbit(orbit, EPOCH, ts)
    np.testing.assert_array_equal(eph.eci_states, orbit.propagate_many(ts))
    np.testing.assert_array_equal(eph.ts, ts)
    assert eph.epoch == EPOCH
    assert eph.covariances is None


def ephemeris(n: int = 4, *, covariances: bool = False) -> Ephemeris:
    """A valid ephemeris of n rows, for tests that break one thing about it."""
    ts = np.arange(n) * 60.0
    states = TwoBodyOrbit(LEO).propagate_many(ts)
    covs = np.broadcast_to(np.eye(6), (n, 6, 6)).copy() if covariances else None
    return Ephemeris(EPOCH, ts, states, covs)


def test_ephemeris_rejects_a_naive_epoch() -> None:
    eph = ephemeris()
    with pytest.raises(ValueError, match="timezone-aware"):
        Ephemeris(datetime(2026, 12, 11, 12, 0), eph.ts, eph.eci_states)


def test_ephemeris_epoch_in_another_timezone_is_stored_as_the_same_instant_in_utc() -> None:
    eph = ephemeris()
    tokyo = EPOCH.astimezone(timezone(timedelta(hours=9)))
    moved = Ephemeris(tokyo, eph.ts, eph.eci_states)
    assert moved.epoch == EPOCH
    assert moved.epoch.utcoffset() == timedelta(0)


def test_ephemeris_arrays_are_read_only_float64_copies() -> None:
    ts = [0, 60, 120]  # ints in a list: converted
    states = TwoBodyOrbit(LEO).propagate_many(np.asarray(ts, dtype=np.float64))
    covs = np.broadcast_to(np.eye(6), (3, 6, 6)).copy()
    eph = Ephemeris(EPOCH, ts, states, covs)
    original = states.copy()
    states[0, 0] = 0.0
    covs[0, 0, 0] = 9.0
    np.testing.assert_array_equal(eph.eci_states, original)
    assert eph.covariances is not None
    assert eph.covariances[0, 0, 0] == 1.0
    for array in (eph.ts, eph.eci_states, eph.covariances):
        assert array.dtype == np.float64
        assert not array.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 1.0


def test_ephemeris_rejects_ts_that_is_not_one_dimensional() -> None:
    eph = ephemeris()
    with pytest.raises(ValueError, match="ts"):
        Ephemeris(EPOCH, eph.ts.reshape(2, 2), eph.eci_states)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_ephemeris_rejects_non_finite_ts(bad: float) -> None:
    eph = ephemeris()
    ts = eph.ts.copy()
    ts[2] = bad
    with pytest.raises(ValueError, match="finite"):
        Ephemeris(EPOCH, ts, eph.eci_states)


@pytest.mark.parametrize("bad", [60.0, 30.0], ids=["repeated", "decreasing"])
def test_ephemeris_rejects_ts_that_does_not_strictly_increase(bad: float) -> None:
    eph = ephemeris()
    ts = eph.ts.copy()
    ts[2] = bad  # ts[1] is 60
    with pytest.raises(ValueError, match="strictly increasing"):
        Ephemeris(EPOCH, ts, eph.eci_states)


def test_ephemeris_rejects_states_with_a_row_count_other_than_len_ts() -> None:
    eph = ephemeris()
    with pytest.raises(ValueError, match="states"):
        Ephemeris(EPOCH, eph.ts, eph.eci_states[:-1])


def test_ephemeris_rejects_states_that_are_not_six_wide() -> None:
    eph = ephemeris()
    with pytest.raises(ValueError, match="states"):
        Ephemeris(EPOCH, eph.ts, eph.eci_states[:, :3])


def test_ephemeris_rejects_covariances_of_the_wrong_shape() -> None:
    eph = ephemeris(covariances=True)
    assert eph.covariances is not None
    with pytest.raises(ValueError, match="covariances"):
        Ephemeris(EPOCH, eph.ts, eph.eci_states, eph.covariances[:, :3, :3])


def test_ephemeris_accepts_nan_rows_meaning_no_state_at_that_time() -> None:
    # An estimate that starts after the truth: no state, and no covariance, for the first two times.
    eph = ephemeris(covariances=True)
    assert eph.covariances is not None
    states, covs = eph.eci_states.copy(), eph.covariances.copy()
    states[:2] = np.nan
    covs[:2] = np.nan
    estimate = Ephemeris(EPOCH, eph.ts, states, covs)
    assert estimate.covariances is not None
    assert np.isnan(estimate.eci_states[:2]).all() and np.isnan(estimate.covariances[:2]).all()
    np.testing.assert_array_equal(estimate.eci_states[2:], eph.eci_states[2:])


def test_ephemeris_rejects_a_state_row_that_is_only_partly_nan() -> None:
    eph = ephemeris()
    states = eph.eci_states.copy()
    states[1, 3] = np.nan
    with pytest.raises(ValueError, match="row 1"):
        Ephemeris(EPOCH, eph.ts, states)


def test_ephemeris_rejects_an_infinite_state() -> None:
    eph = ephemeris()
    states = eph.eci_states.copy()
    states[1, 0] = np.inf
    with pytest.raises(ValueError, match="row 1"):
        Ephemeris(EPOCH, eph.ts, states)


def test_ephemeris_rejects_a_covariance_that_is_not_nan_where_the_state_is_nan() -> None:
    eph = ephemeris(covariances=True)
    states = eph.eci_states.copy()
    states[1] = np.nan
    with pytest.raises(ValueError, match="covariance row 1"):
        Ephemeris(EPOCH, eph.ts, states, eph.covariances)


def test_ephemeris_rejects_a_non_finite_covariance_where_the_state_is_finite() -> None:
    eph = ephemeris(covariances=True)
    assert eph.covariances is not None
    covs = eph.covariances.copy()
    covs[1, 2, 2] = np.nan
    with pytest.raises(ValueError, match="covariance row 1"):
        Ephemeris(EPOCH, eph.ts, eph.eci_states, covs)
