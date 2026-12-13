import dataclasses
from datetime import UTC, datetime, timedelta, timezone

import numpy as np
import pytest

from tag.propagation import Ephemeris, Manoeuvre, Satellite, TwoBodyOrbit, vector_from_ric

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


def test_manoeuvre_holds_its_time_dv_and_frame() -> None:
    manoeuvre = Manoeuvre(t=120, dv=[0.001, 0, 0], frame="ric")
    assert manoeuvre.t == 120.0
    np.testing.assert_array_equal(manoeuvre.dv, [0.001, 0.0, 0.0])
    assert manoeuvre.dv.dtype == np.float64
    assert not manoeuvre.dv.flags.writeable
    assert manoeuvre.frame == "ric"
    assert Manoeuvre(0.0, [0.0, 0.0, 0.0]).frame == "eci"  # the default
    with pytest.raises(dataclasses.FrozenInstanceError):
        manoeuvre.t = 0.0  # type: ignore[misc]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_manoeuvre_rejects_a_non_finite_time(bad: float) -> None:
    with pytest.raises(ValueError, match="t must be finite"):
        Manoeuvre(bad, [0.0, 0.0, 0.001])


@pytest.mark.parametrize("dv", [[0.0, 0.0], [[0.0, 0.0, 0.0]], [0.0, 0.0, 0.0, 0.0]])
def test_manoeuvre_rejects_a_dv_not_of_shape_3(dv: list[float]) -> None:
    with pytest.raises(ValueError, match=r"dv must have shape \(3,\)"):
        Manoeuvre(0.0, dv)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_manoeuvre_rejects_a_non_finite_dv(bad: float) -> None:
    with pytest.raises(ValueError, match="dv must be finite"):
        Manoeuvre(0.0, [0.0, bad, 0.0])


def test_manoeuvre_rejects_an_unknown_frame() -> None:
    with pytest.raises(ValueError, match="frame"):
        Manoeuvre(0.0, [0.0, 0.0, 0.001], frame="lvlh")  # type: ignore[arg-type]


def test_manoeuvre_dv_eci_is_dv_for_eci_and_along_the_pre_state_ric_axes_for_ric() -> None:
    dv = np.array([0.001, -0.002, 0.003])
    np.testing.assert_array_equal(Manoeuvre(0.0, dv).dv_eci(LEO), dv)
    radial, cross = LEO[:3] / np.linalg.norm(LEO[:3]), np.cross(LEO[:3], LEO[3:])
    cross /= np.linalg.norm(cross)
    np.testing.assert_allclose(Manoeuvre(0.0, [0.002, 0.0, 0.0], frame="ric").dv_eci(LEO), 0.002 * radial, atol=1e-18)
    np.testing.assert_allclose(Manoeuvre(0.0, [0.0, 0.0, 0.002], frame="ric").dv_eci(LEO), 0.002 * cross, atol=1e-18)


def test_ephemeris_with_no_manoeuvres_equals_propagate_many_bit_for_bit() -> None:
    orbit = TwoBodyOrbit(LEO)
    ts = np.linspace(0.0, 86400.0, 97)
    eph = Ephemeris.from_two_body_orbit(orbit, EPOCH, ts, manoeuvres=[])
    np.testing.assert_array_equal(eph.eci_states, orbit.propagate_many(ts))


def test_a_manoeuvre_on_a_grid_time_gives_the_post_manoeuvre_state_in_that_row() -> None:
    orbit = TwoBodyOrbit(LEO)
    ts = np.arange(0.0, 3001.0, 60.0)
    dv = np.array([0.002, -0.001, 0.0005])
    eph = Ephemeris.from_two_body_orbit(orbit, EPOCH, ts, manoeuvres=[Manoeuvre(1200.0, dv)])
    pre = orbit.propagate(1200.0)
    k = 20  # ts[20] == 1200
    np.testing.assert_array_equal(eph.eci_states[k, :3], pre[:3])  # position continuous
    np.testing.assert_allclose(eph.eci_states[k, 3:] - pre[3:], dv, rtol=0.0, atol=1e-15)  # velocity jumps by dv
    np.testing.assert_array_equal(eph.eci_states[:k], orbit.propagate_many(ts[:k]))  # untouched before it


def test_a_manoeuvre_between_grid_points_equals_restarting_the_orbit_from_the_post_manoeuvre_state() -> None:
    orbit = TwoBodyOrbit(LEO)
    ts = np.arange(0.0, 6001.0, 60.0)
    t_manoeuvre, dv = 1234.5, np.array([0.0, 0.003, -0.002])
    eph = Ephemeris.from_two_body_orbit(orbit, EPOCH, ts, manoeuvres=[Manoeuvre(t_manoeuvre, dv)])
    after = TwoBodyOrbit(orbit.propagate(t_manoeuvre) + np.concatenate([np.zeros(3), dv]))
    later = ts > t_manoeuvre
    np.testing.assert_array_equal(eph.eci_states[~later], orbit.propagate_many(ts[~later]))
    np.testing.assert_allclose(
        eph.eci_states[later], after.propagate_many(ts[later] - t_manoeuvre), rtol=1e-12, atol=0.0
    )


def test_a_ric_dv_equals_the_eci_dv_rotated_through_the_pre_manoeuvre_state() -> None:
    orbit = TwoBodyOrbit(LEO)
    ts = np.arange(0.0, 4001.0, 100.0)
    t_manoeuvre, dv_ric = 1550.0, np.array([0.001, 0.004, -0.002])
    ric = Ephemeris.from_two_body_orbit(orbit, EPOCH, ts, manoeuvres=[Manoeuvre(t_manoeuvre, dv_ric, frame="ric")])
    dv_eci = vector_from_ric(orbit.propagate(t_manoeuvre), dv_ric)
    eci = Ephemeris.from_two_body_orbit(orbit, EPOCH, ts, manoeuvres=[Manoeuvre(t_manoeuvre, dv_eci)])
    np.testing.assert_array_equal(ric.eci_states, eci.eci_states)
    # Not vacuous: the RIC axes at the burn aren't the ECI axes.
    assert not np.allclose(dv_eci, dv_ric)


def test_the_same_manoeuvre_on_two_grids_gives_the_same_state_at_a_shared_later_time() -> None:
    orbit = TwoBodyOrbit(LEO)
    manoeuvre = Manoeuvre(1000.0 + np.pi, [0.002, 0.003, -0.001], frame="ric")
    coarse = Ephemeris.from_two_body_orbit(orbit, EPOCH, np.arange(0.0, 7201.0, 600.0), manoeuvres=[manoeuvre])
    fine = Ephemeris.from_two_body_orbit(orbit, EPOCH, np.arange(0.0, 7201.0, 7.0), manoeuvres=[manoeuvre])
    t_shared = 4200.0  # on both grids
    a = coarse.eci_states[np.flatnonzero(coarse.ts == t_shared)[0]]
    b = fine.eci_states[np.flatnonzero(fine.ts == t_shared)[0]]
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=0.0)


def test_several_manoeuvres_are_applied_in_order() -> None:
    orbit = TwoBodyOrbit(LEO)
    ts = np.arange(0.0, 6001.0, 60.0)
    first, second = Manoeuvre(900.5, [0.002, 0.0, 0.0], "ric"), Manoeuvre(3000.0, [0.0, 0.0, 0.003])
    eph = Ephemeris.from_two_body_orbit(orbit, EPOCH, ts, manoeuvres=[first, second])
    once = Ephemeris.from_two_body_orbit(orbit, EPOCH, ts, manoeuvres=[first])
    before_second = ts < second.t
    np.testing.assert_array_equal(eph.eci_states[before_second], once.eci_states[before_second])
    k = np.flatnonzero(ts == second.t)[0]
    np.testing.assert_array_equal(eph.eci_states[k, :3], once.eci_states[k, :3])
    np.testing.assert_allclose(eph.eci_states[k, 3:] - once.eci_states[k, 3:], second.dv, rtol=0.0, atol=1e-15)
    rest = TwoBodyOrbit(eph.eci_states[k])
    np.testing.assert_allclose(eph.eci_states[k + 1 :], rest.propagate_many(ts[k + 1 :] - second.t), rtol=1e-12)


@pytest.mark.parametrize(
    ("times", "message"),
    [
        ([-1.0], "must be >= 0"),
        ([100.0, 50.0], "strictly increasing"),
        ([100.0, 100.0], "strictly increasing"),
    ],
)
def test_ephemeris_rejects_manoeuvres_before_zero_out_of_order_or_tied(times: list[float], message: str) -> None:
    manoeuvres = [Manoeuvre(t, [0.0, 0.0, 0.001]) for t in times]
    with pytest.raises(ValueError, match=message):
        Ephemeris.from_two_body_orbit(TwoBodyOrbit(LEO), EPOCH, np.arange(0.0, 601.0, 60.0), manoeuvres=manoeuvres)
