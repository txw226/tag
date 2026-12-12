from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
import pytest

from tag.propagation import TwoBodyOrbit, ric_basis, ric_relative_position
from tag.viz import Scene

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
LEO = np.array([6778.0, 0.0, 0.0, 0.0, 6.9, 3.6])  # km, km/s
NEAR = LEO + np.array([0.0, 2.0, 1.0, 0.001, 0.0, 0.0])  # a deputy a few km away
TS = np.linspace(0.0, 5400.0, 31)


def _orbit(rv: np.ndarray) -> np.ndarray:
    return TwoBodyOrbit(rv).propagate_many(TS)


def _covariances(n: int = TS.size) -> np.ndarray:
    """Correlated, well-conditioned 6 x 6 covariances that change with time (km², km²/s, km²/s²)."""
    rng = np.random.default_rng(7)
    a = rng.normal(size=(n, 6, 6)) * np.array([0.3, 0.2, 0.1, 1e-4, 1e-4, 1e-4])[:, None]
    return a @ np.swapaxes(a, -1, -2) + np.diag([0.01, 0.01, 0.01, 1e-8, 1e-8, 1e-8])


def test_add_requires_a_truth_or_an_estimate() -> None:
    with pytest.raises(ValueError, match="truth or estimate"):
        Scene(EPOCH, TS).add("a")


def test_add_rejects_a_covariance_without_an_estimate() -> None:
    with pytest.raises(ValueError, match="covariance.*estimate"):
        Scene(EPOCH, TS).add("a", truth=_orbit(LEO), covariance=_covariances())


@pytest.mark.parametrize("shape", [(30, 6, 6), (31, 3, 3), (31, 6)])
def test_add_rejects_a_covariance_of_the_wrong_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"covariance.*\(31, 6, 6\)"):
        Scene(EPOCH, TS).add("a", estimate=_orbit(LEO), covariance=np.zeros(shape))


@pytest.mark.parametrize("shape", [(30, 6), (31, 3)])
def test_add_rejects_an_estimate_of_the_wrong_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"estimate.*\(31, 6\)"):
        Scene(EPOCH, TS).add("a", estimate=np.zeros(shape))


def test_add_rejects_partly_nan_or_infinite_estimate_rows_but_takes_all_nan_rows() -> None:
    est = _orbit(LEO)
    est[0] = np.nan
    Scene(EPOCH, TS).add("ok", estimate=est)
    bad = est.copy()
    bad[3, 2] = np.nan
    with pytest.raises(ValueError, match="estimate"):
        Scene(EPOCH, TS).add("a", estimate=bad)
    bad = est.copy()
    bad[3, 2] = np.inf
    with pytest.raises(ValueError, match="estimate"):
        Scene(EPOCH, TS).add("a", estimate=bad)


def test_add_rejects_a_covariance_whose_nan_rows_differ_from_the_estimates() -> None:
    est, cov = _orbit(LEO), _covariances()
    est[0] = np.nan
    with pytest.raises(ValueError, match="covariance"):
        Scene(EPOCH, TS).add("a", estimate=est, covariance=cov)
    cov[0] = np.nan
    Scene(EPOCH, TS).add("a", estimate=est, covariance=cov)


def test_show_covariance_requires_a_covariance() -> None:
    with pytest.raises(ValueError, match="show_covariance"):
        Scene(EPOCH, TS).add("a", estimate=_orbit(LEO), show_covariance=True)


RIC = "scene2"


def _xyz(trace: Any) -> np.ndarray:
    return np.column_stack([np.asarray(trace.x, float), np.asarray(trace.y, float), np.asarray(trace.z, float)])


def _frames(fig: go.Figure, index: int) -> list[np.ndarray]:
    """The trace's coordinates in every frame, (points, 3) each (points may differ from frame to frame)."""
    return [_xyz(f.data[list(f.traces).index(index)]) for f in fig.frames]


def _estimate_markers(fig: go.Figure, name: str) -> dict[str, int]:
    """Trace index of the satellite's open (estimate) marker per scene: {"scene": i, "scene2": j}."""
    return {
        t.scene or "scene": i
        for i, t in enumerate(fig.data)
        if t.name == name and t.type == "scatter3d" and t.mode == "markers" and t.marker.symbol == "circle-open"
    }


def _tracked(n_missing: int = 1) -> tuple[Scene, np.ndarray, np.ndarray, np.ndarray]:
    """A chief "a" (truth only) and a deputy "b" whose estimate is 50 m off its truth, missing for ``n_missing`` steps."""
    scene = Scene(EPOCH, TS)
    a, b = _orbit(LEO), _orbit(NEAR)
    est = b + np.array([0.03, -0.02, 0.04, 0.0, 0.0, 0.0])
    est[:n_missing] = np.nan
    cov = _covariances()
    cov[:n_missing] = np.nan
    scene.add("a", truth=a)
    scene.add("b", truth=b, estimate=est, covariance=cov, show_covariance=True)
    return scene, a, est, cov


def test_the_estimate_is_an_open_marker_in_its_satellites_colour_in_both_views() -> None:
    scene, a, est, _ = _tracked()
    fig = scene.render("a")
    markers = _estimate_markers(fig, "b")
    assert set(markers) == {"scene", RIC}
    for index in markers.values():
        assert fig.data[index].marker.color == "#D55E00"
    filled = [
        t
        for t in fig.data
        if t.name == "b" and t.type == "scatter3d" and t.mode == "markers" and t.marker.symbol != "circle-open"
    ]
    assert len(filled) == 2  # the truth markers stay filled
    inertial = _frames(fig, markers["scene"])
    np.testing.assert_allclose(np.vstack(inertial[1:]), est[1:, :3], rtol=0, atol=1e-9)
    ric = _frames(fig, markers[RIC])
    expected = ric_relative_position(a[1:], est[1:, :3])[:, [1, 2, 0]]
    np.testing.assert_allclose(np.vstack(ric[1:]), expected, rtol=0, atol=1e-9)


def test_nan_estimate_rows_draw_no_marker() -> None:
    scene, _, _, _ = _tracked(n_missing=3)
    fig = scene.render("a")
    markers = _estimate_markers(fig, "b")
    assert len(markers) == 2
    for index in markers.values():
        counts = [len(xyz) for xyz in _frames(fig, index)]
        assert counts == [0, 0, 0] + [1] * (TS.size - 3)
        assert len(fig.data[index].x) == 0  # the first frame's state is what the page shows before playing


def test_a_satellite_with_only_an_estimate_is_drawn_from_it_without_a_filled_marker() -> None:
    scene = Scene(EPOCH, TS)
    est = _orbit(NEAR)
    est[0] = np.nan
    scene.add("a", truth=_orbit(LEO))
    scene.add("b", estimate=est)
    fig = scene.render("a")
    assert set(_estimate_markers(fig, "b")) == {"scene", RIC}
    assert not [
        t
        for t in fig.data
        if t.name == "b" and t.type == "scatter3d" and t.mode == "markers" and t.marker.symbol != "circle-open"
    ]
    (line,) = [t for t in fig.data if t.name == "b" and t.mode == "lines" and t.scene in (None, "scene")]
    np.testing.assert_allclose(_xyz(line)[1:], est[1:, :3])


def test_a_chief_with_only_an_estimate_defines_the_ric_axes_by_it() -> None:
    scene = Scene(EPOCH, TS)
    chief_est, b = _orbit(LEO), _orbit(NEAR)
    chief_est[0] = np.nan
    scene.add("a", estimate=chief_est)
    scene.add("b", truth=b)
    fig = scene.render("a")
    (index,) = [i for i, t in enumerate(fig.data) if t.name == "b" and t.scene == RIC and t.mode == "markers"]
    path = _frames(fig, index)
    assert len(path[0]) == 0  # no chief estimate yet: no frame to draw in
    expected = ric_relative_position(chief_est[1:], b[1:, :3])[:, [1, 2, 0]]
    np.testing.assert_allclose(np.vstack(path[1:]), expected, rtol=0, atol=1e-9)


def test_a_chief_with_truth_and_estimate_shows_its_estimate_error_about_the_origin() -> None:
    scene, _, est, _ = _tracked()
    fig = scene.render("b")
    ric = _frames(fig, _estimate_markers(fig, "b")[RIC])
    truth_b = _orbit(NEAR)
    expected = ric_relative_position(truth_b[1:], est[1:, :3])[:, [1, 2, 0]]
    np.testing.assert_allclose(np.vstack(ric[1:]), expected, rtol=0, atol=1e-9)


def _bubble_index(fig: go.Figure, name: str) -> int:
    (index,) = [i for i, t in enumerate(fig.data) if t.name == name and t.type == "mesh3d"]
    return index


def _ric_position_covariances(chief: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Position covariances in plot axes (I, C, R), rotated by the chief's RIC basis directly."""
    basis = ric_basis(chief)  # rows R, I, C in ECI axes
    p = basis @ cov[:, :3, :3] @ np.swapaxes(basis, -1, -2)
    return p[:, [1, 2, 0]][:, :, [1, 2, 0]]


@pytest.mark.parametrize("sigma", [1.0, 3.0])
def test_bubble_semi_axes_are_sigma_root_eigenvalues_of_the_ric_position_covariance(sigma: float) -> None:
    scene, a, est, cov = _tracked()
    fig = scene.render("a", sigma=sigma)
    p = _ric_position_covariances(a, cov)
    centres = ric_relative_position(a[1:], est[1:, :3])[:, [1, 2, 0]]
    bubbles = _frames(fig, _bubble_index(fig, "b"))
    for k in (1, 10, 20, 30):
        offsets = bubbles[k] - centres[k - 1]
        semi = sigma * np.sqrt(np.linalg.eigvalsh(p[k]))
        # every vertex is on the ellipsoid x' P⁻¹ x = sigma², and the extreme vertices are the semi-axes
        quad = np.einsum("vi,ij,vj->v", offsets, np.linalg.inv(p[k]), offsets)
        np.testing.assert_allclose(quad, sigma**2, rtol=1e-9)
        distances = np.linalg.norm(offsets, axis=1)
        np.testing.assert_allclose([distances.min(), distances.max()], [semi[0], semi[-1]], rtol=1e-9)


def test_sigma_3_triples_the_bubble() -> None:
    scene, _, _, _ = _tracked()
    one, three = (scene.render("a", sigma=s) for s in (1.0, 3.0))
    a, b = _frames(one, _bubble_index(one, "b")), _frames(three, _bubble_index(three, "b"))
    for k in (1, 15, 30):
        np.testing.assert_allclose(b[k] - b[k].mean(axis=0), 3 * (a[k] - a[k].mean(axis=0)), rtol=1e-9, atol=1e-12)


def test_the_bubble_is_translucent_in_its_satellites_colour_in_the_ric_view_only() -> None:
    scene, _, _, _ = _tracked()
    fig = scene.render("a")
    bubble = fig.data[_bubble_index(fig, "b")]
    assert bubble.scene == RIC
    assert bubble.color == "#D55E00"
    assert 0.1 <= bubble.opacity <= 0.3
    assert not [t for t in scene.render().data if t.type == "mesh3d"]  # no RIC view, no bubble


def test_the_bubble_is_only_drawn_for_satellites_that_show_their_covariance() -> None:
    scene, _, est, cov = _tracked()
    scene.add("c", estimate=est + 1.0, covariance=cov)
    fig = scene.render("a")
    assert [t.name for t in fig.data if t.type == "mesh3d"] == ["b"]


def test_frames_move_the_bubbles_vertices_but_not_its_triangles() -> None:
    scene, _, _, _ = _tracked()
    fig = scene.render("a", max_frames=7)
    index = _bubble_index(fig, "b")
    bubble = fig.data[index]
    n_vertices = len(bubble.i) and max(max(bubble.i), max(bubble.j), max(bubble.k)) + 1
    assert n_vertices >= 100
    for frame in fig.frames:
        update = frame.data[list(frame.traces).index(index)]
        assert update.i is None and update.j is None and update.k is None
        assert len(update.x) in (0, n_vertices)
    counts = [len(xyz) for xyz in _frames(fig, index)]
    assert counts[0] == 0 and all(c == n_vertices for c in counts[1:])  # NaN rows draw no bubble


def test_the_fixed_ric_ranges_contain_every_bubble_over_the_run() -> None:
    scene, _, _, _ = _tracked()
    fig = scene.render("a", sigma=3.0, max_frames=1000)
    vertices = np.vstack(_frames(fig, _bubble_index(fig, "b")))
    axes = fig.layout[RIC]
    for k, axis in enumerate((axes.xaxis, axes.yaxis, axes.zaxis)):
        lo, hi = axis.range
        assert lo <= vertices[:, k].min() and hi >= vertices[:, k].max()
    # the bubble reaches beyond the relative positions here, so it is what sets the range
    assert np.ptp(vertices, axis=0).max() > 1.5


@pytest.mark.parametrize("sigma", [0.0, -1.0, np.nan, np.inf])
def test_render_rejects_a_sigma_that_is_not_positive_and_finite(sigma: float) -> None:
    scene, _, _, _ = _tracked()
    with pytest.raises(ValueError, match="sigma"):
        scene.render("a", sigma=sigma)


def test_write_html_takes_sigma(tmp_path: Path) -> None:
    scene, _, _, _ = _tracked()
    with pytest.raises(ValueError, match="sigma"):
        scene.write_html(tmp_path / "x.html", "a", sigma=0.0, include_plotlyjs="cdn")
    scene.write_html(tmp_path / "y.html", "a", sigma=2.0, include_plotlyjs="cdn")
    assert "mesh3d" in (tmp_path / "y.html").read_text()


def test_bad_estimate_and_covariance_rows_are_reported_by_index() -> None:
    est, cov = _orbit(LEO), _covariances()
    est[4, 1] = np.nan
    with pytest.raises(ValueError, match=r"'a' estimate.*row 4"):
        Scene(EPOCH, TS).add("a", estimate=est)
    est[4] = np.nan
    with pytest.raises(ValueError, match=r"'a' estimate.*covariance row 4"):
        Scene(EPOCH, TS).add("a", estimate=est, covariance=cov)
