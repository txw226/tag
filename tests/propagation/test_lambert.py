import numpy as np
import pytest

from tag.propagation import LambertError, TwoBodyOrbit, keplerian_to_cartesian, solve_lambert
from tag.propagation._propagation import _solve_lambert_capped

Z = np.array([0.0, 0.0, 1.0])


def assert_lands_on(r1: np.ndarray, v1: np.ndarray, r2: np.ndarray, v2: np.ndarray, tof: float) -> None:
    """The oracle: two-body propagation of (r1, v1) for tof reaches r2 with velocity v2."""
    arrival = TwoBodyOrbit(np.concatenate([r1, v1])).propagate(tof)
    np.testing.assert_allclose(arrival[:3], r2, rtol=0, atol=1e-10 * np.linalg.norm(r2))
    np.testing.assert_allclose(arrival[3:], v2, rtol=0, atol=1e-10 * np.linalg.norm(v2))


# Elliptic arcs [a, e, i, raan, argp, mean anomaly at departure] (km, rad) and the fraction of a period
# flown, under one revolution, so the zero-revolution arc is the orbit itself.
ARCS = {
    "proximity": ([6778.0, 1e-4, 0.9, 0.3, 0.0, 0.0], 0.002),
    "leo": ([6878.0, 0.01, 0.9, 0.3, 1.0, 0.5], 0.3),
    "meo": ([26560.0, 0.01, 0.96, 1.0, 0.5, 2.0], 0.6),
    "geo": ([42164.17, 0.0, 0.0, 0.0, 0.0, 0.0], 0.45),
    "gto": ([24400.0, 0.73, 0.5, 2.0, 3.0, 0.1], 0.5),
    "molniya": ([26600.0, 0.74, 1.107, 4.0, 4.71, 3.0], 0.8),
    "e0.9_through_perigee": ([50000.0, 0.9, 0.3, 0.0, 0.0, -0.2], 0.1),
    "e0.99_through_perigee": ([500000.0, 0.99, 0.3, 0.0, 0.0, -0.01], 0.02),
}


@pytest.mark.parametrize(("elements", "fraction"), ARCS.values(), ids=ARCS.keys())
def test_recovers_the_orbit_through_both_ends(elements: list[float], fraction: float) -> None:
    rv1 = keplerian_to_cartesian(elements)
    orbit = TwoBodyOrbit(rv1)
    tof = fraction * orbit.period
    rv2 = orbit.propagate(tof)
    normal = np.cross(rv1[:3], rv1[3:])
    v1, v2 = solve_lambert(rv1[:3], rv2[:3], tof, normal)
    assert_lands_on(rv1[:3], v1, rv2[:3], v2, tof)
    np.testing.assert_allclose(v1, rv1[3:], rtol=0, atol=1e-9 * np.linalg.norm(rv1[3:]))
    assert v1.dtype == np.float64
    assert v1.shape == v2.shape == (3,)


def test_matches_vallado_example_7_5() -> None:
    # Vallado, Fundamentals of Astrodynamics and Applications, Example 7-5 (Lambert, short way, 76 min).
    r1 = np.array([15945.34, 0.0, 0.0])
    r2 = np.array([12214.83899, 10249.46731, 0.0])
    v1, v2 = solve_lambert(r1, r2, 76 * 60.0, Z)
    np.testing.assert_allclose(v1, [2.058913, 2.915965, 0.0], atol=1e-6)
    np.testing.assert_allclose(v2, [-3.451565, 0.910315, 0.0], atol=1e-6)


# Golden values from pykep 3.1.0's lambert_problem (Izzo's own implementation), generated once with
#   echo heyoka==7.11.1 > ov.txt
#   uvx --python 3.13 --overrides ov.txt --with pykep==3.1.0 python goldens.py
# (pykep 3.1.0 pins heyoka 7.10.1, which is gone from PyPI; goldens.py stubs out sys.modules
# "pykep.trajopt" and "pykep.test", which don't import against 7.11.1 and lambert_problem doesn't use),
# where goldens.py prints lp.v0[0], lp.v1[0] of pk.lambert_problem(r0=r1, r1=r2, tof=tof,
# mu=398600.4418, cw=retrograde) for each case below. pykep's cw=False is prograde about +z, so the
# normal is (0, 0, 1). pykep is not a dependency.
PYKEP_GOLDENS = {
    "leo_90deg": (
        [7000.0, 0.0, 0.0], [0.0, 7100.0, 500.0], 1500.0, False,
        [0.17974317414039367, 7.499761063257128, 0.5281521875533189],
        [-7.394130625746465, -0.0554016210347261, -0.0039015226080793028],
    ),
    "leo_250deg": (
        [7000.0, 0.0, 0.0], [-2428.3430176122465, -6671.81760757995, -300.0], 4000.0, False,
        [-0.12952261482284644, 7.53513844683883, 0.3388194442670936],
        [6.965388771274893, -2.5837229891062075, -0.11617777078486684],
    ),
    "leo_retrograde": (
        [7000.0, 0.0, 0.0], [0.0, 7100.0, 500.0], 3500.0, True,
        [-0.8954055396922873, -7.149841896743879, -0.5035099927284421],
        [7.04913989819819, 0.7750766881033979, 0.054582865359394224],
    ),
    "gto_175deg": (
        [6678.0, 0.0, 0.0], [-42003.55325034036, 3674.834737212259, 100.0], 18000.0, False,
        [0.20998590961310537, 10.146971284121332, 0.27612047914347454],
        [-0.30269803434311093, -1.5867493063418927, -0.04317879360054177],
    ),
    "meo_hyperbolic": (
        [5000.0, 10000.0, 21000.0], [-14600.0, 2500.0, 7000.0], 3600.0, False,
        [-5.802185670854049, -1.3622608410914452, -2.2953315714630405],
        [-4.083310410304165, -2.808375101186498, -5.601785504006212],
    ),
    "leo_hyperbolic_300s": (
        [7000.0, 0.0, 0.0], [0.0, 7000.0, 0.0], 300.0, False,
        [-21.865190854885192, 24.21659192839371, 0.0],
        [-24.21659192839371, 21.865190854885192, 0.0],
    ),
    "proximity": (
        [7000.0, 0.0, 0.0], [6999.9, 1.0, 0.2], 100.0, False,
        [0.40495440174780983, 0.010019327660147508, 0.0020038655320295017],
        [-0.40695826297159793, 0.009961333070195427, 0.0019922666140390856],
    ),
}  # fmt: skip


@pytest.mark.parametrize(
    ("r1", "r2", "tof", "retrograde", "v1_golden", "v2_golden"), PYKEP_GOLDENS.values(), ids=PYKEP_GOLDENS.keys()
)
def test_matches_pykep(
    r1: list[float], r2: list[float], tof: float, retrograde: bool, v1_golden: list[float], v2_golden: list[float]
) -> None:
    v1, v2 = solve_lambert(r1, r2, tof, Z, retrograde=retrograde)
    np.testing.assert_allclose(v1, v1_golden, rtol=0, atol=1e-11 * np.linalg.norm(v1_golden))
    np.testing.assert_allclose(v2, v2_golden, rtol=0, atol=1e-11 * np.linalg.norm(v2_golden))


MU = 398600.4418
# A tilted reference plane: normal 30 deg from +z, with r1 along x in it.
TILTED = np.array([0.0, -np.sin(np.radians(30.0)), np.cos(np.radians(30.0))])
IN_PLANE = np.cross(TILTED, [1.0, 0.0, 0.0])


def in_tilted_plane(radius: float, angle_deg: float) -> np.ndarray:
    angle = np.radians(angle_deg)
    return radius * (np.cos(angle) * np.array([1.0, 0.0, 0.0]) + np.sin(angle) * IN_PLANE)


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


@pytest.mark.parametrize("angle", [0.01, 90.0, 179.9, 180.0, 180.1, 270.0, 359.9])
def test_lands_on_target_across_transfer_angles(angle: float) -> None:
    # Near-circular arcs, 10 m of climb, flown in about the circular time for the angle.
    r1, r2 = in_tilted_plane(7000.0, 0.0), in_tilted_plane(7000.01, angle)
    tof = angle / 360.0 * 2 * np.pi * np.sqrt(7000.0**3 / MU)
    v1, v2 = solve_lambert(r1, r2, tof, TILTED)
    assert_lands_on(r1, v1, r2, v2, tof)
    np.testing.assert_allclose(unit(np.cross(r1, v1)), TILTED, rtol=0, atol=1e-9)


def test_plane_follows_normal_at_exactly_180_deg() -> None:
    r1 = np.array([7000.0, 0.0, 0.0])
    r2 = -1.05 * r1
    for normal in (TILTED, [0.0, 1.0, 0.0], [5.0, 0.0, -1.0]):  # any normal not along r1, any length
        expected = unit(np.cross(r1, np.cross(normal, r1)))
        v1, v2 = solve_lambert(r1, r2, 3000.0, normal)
        assert_lands_on(r1, v1, r2, v2, 3000.0)
        np.testing.assert_allclose(unit(np.cross(r1, v1)), expected, rtol=0, atol=1e-12)


def test_collinear_points_the_same_way_give_a_radial_arc() -> None:
    r1 = np.array([7000.0, 0.0, 0.0])
    v1, v2 = solve_lambert(r1, 1.01 * r1, 300.0, TILTED)
    for v in (v1, v2):
        np.testing.assert_allclose(np.cross(r1, v), 0.0, atol=1e-12 * 7000.0 * np.linalg.norm(v))


def test_one_period_proximity_transfer() -> None:
    # 100 m behind along-track after one circular period: a 359.999 deg arc, slightly faster than circular.
    r1 = np.array([7000.0, 0.0, 0.0])
    r2 = in_tilted_plane(7000.0, -np.degrees(0.1 / 7000.0))
    tof = 2 * np.pi * np.sqrt(7000.0**3 / MU)
    v1, v2 = solve_lambert(r1, r2, tof, TILTED)
    assert_lands_on(r1, v1, r2, v2, tof)
    np.testing.assert_allclose(unit(np.cross(r1, v1)), TILTED, rtol=0, atol=1e-12)
    assert np.linalg.norm(v1) == pytest.approx(np.sqrt(MU / 7000.0), rel=1e-4)


def test_time_reversal_swaps_and_negates_the_velocities() -> None:
    r1, r2 = np.array([7000.0, 0.0, 0.0]), np.array([-2000.0, 6500.0, 3000.0])
    v1, v2 = solve_lambert(r1, r2, 2500.0, Z)
    # Flown backwards the arc turns the other way about the normal.
    back1, back2 = solve_lambert(r2, r1, 2500.0, -Z)
    np.testing.assert_allclose(back1, -v2, rtol=0, atol=1e-13 * np.linalg.norm(v2))
    np.testing.assert_allclose(back2, -v1, rtol=0, atol=1e-13 * np.linalg.norm(v1))


PLANES = {"tilted": TILTED, "polar": np.array([0.0, -1.0, 0.0])}


@pytest.mark.parametrize("retrograde", [False, True])
@pytest.mark.parametrize("normal", PLANES.values(), ids=PLANES.keys())
def test_direction_is_measured_against_the_normal(normal: np.ndarray, retrograde: bool) -> None:
    # r2 120 deg ahead about the normal, so prograde is the short way round and retrograde the long way.
    r1 = 7000.0 * unit(np.cross(normal, [1.0, 1.0, 1.0]))
    r2 = 7500.0 * (np.cos(np.radians(120.0)) * unit(r1) + np.sin(np.radians(120.0)) * unit(np.cross(normal, r1)))
    v1, v2 = solve_lambert(r1, r2, 3000.0, normal, retrograde=retrograde)
    assert_lands_on(r1, v1, r2, v2, 3000.0)
    sense = -1.0 if retrograde else 1.0
    np.testing.assert_allclose(unit(np.cross(r1, v1)), sense * normal, rtol=0, atol=1e-12)


def test_a_very_short_time_of_flight_gives_a_hyperbolic_arc() -> None:
    r1, r2 = np.array([7000.0, 0.0, 0.0]), np.array([0.0, 7000.0, 1000.0])
    v1, v2 = solve_lambert(r1, r2, 60.0, Z)
    assert 0.5 * v1 @ v1 - MU / np.linalg.norm(r1) > 0
    assert 0.5 * v2 @ v2 - MU / np.linalg.norm(r2) == pytest.approx(0.5 * v1 @ v1 - MU / np.linalg.norm(r1))


def test_hitting_the_iteration_cap_raises_lambert_error() -> None:
    r1, r2 = [7000.0, 0.0, 0.0], [0.0, 7100.0, 500.0]
    np.testing.assert_array_equal(_solve_lambert_capped(r1, r2, 1500.0, Z, 20), solve_lambert(r1, r2, 1500.0, Z))
    with pytest.raises(LambertError, match="did not converge"):  # no starter is within 1e-13 after one step
        _solve_lambert_capped(r1, r2, 1500.0, Z, max_iterations=1)
    assert issubclass(LambertError, ValueError)


def test_an_arc_whose_iteration_overflows_raises_lambert_error() -> None:
    with pytest.raises(LambertError, match="did not converge"):
        solve_lambert([7000.0, 0.0, 0.0], [0.0, 7100.0, 500.0], 1e-300, Z)


R1, R2 = [7000.0, 0.0, 0.0], [0.0, 7100.0, 500.0]
INVALID = {
    "non-finite r1": ({"r1": [np.nan, 0.0, 0.0]}, "r1 must be finite"),
    "infinite r2": ({"r2": [np.inf, 0.0, 0.0]}, "r2 must be finite"),
    "non-finite normal": ({"normal": [0.0, 0.0, np.nan]}, "normal must be finite"),
    "zero r1": ({"r1": [0.0, 0.0, 0.0]}, "r1 must be nonzero"),
    "zero r2": ({"r2": [0.0, 0.0, 0.0]}, "r2 must be nonzero"),
    "zero normal": ({"normal": [0.0, 0.0, 0.0]}, "normal must be nonzero"),
    "zero tof": ({"tof": 0.0}, "tof must be finite and positive"),
    "negative tof": ({"tof": -100.0}, "tof must be finite and positive"),
    "nan tof": ({"tof": np.nan}, "tof must be finite and positive"),
    "zero mu": ({"mu": 0.0}, "mu must be finite and positive"),
    "same points": ({"r2": R1}, "r1 and r2 must differ"),
    "normal along collinear r1": (
        {"r2": [-7100.0, 0.0, 0.0], "normal": [1.0, 0.0, 0.0]},
        "normal must not be parallel",
    ),
    "negative revs": ({"revs": -1}, "revs must be >= 0"),
    "revs above 0": ({"revs": 1, "branch": "short_period"}, "revs = 1 is not supported"),
    "branch with revs 0": ({"branch": "long_period"}, "branch must be None when revs = 0"),
}


@pytest.mark.parametrize(("change", "message"), INVALID.values(), ids=INVALID.keys())
def test_invalid_input_raises_value_error_naming_it(change: dict[str, object], message: str) -> None:
    arguments: dict[str, object] = {"r1": R1, "r2": R2, "tof": 1500.0, "normal": Z} | change
    with pytest.raises(ValueError, match=message) as raised:
        solve_lambert(**arguments)  # type: ignore[arg-type]
    assert raised.type is ValueError
