from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
import pytest

from tag.propagation import TwoBodyOrbit, ric_basis, ric_relative_position
from tag.viz import Scene
from tag.viz.scene import MARKER_3D_SCALE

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


PLOT = [1, 2, 0]  # RIC components (R, I, C) in 3D plot order x = I, y = C, z = R
# The RIC page's 2D panels by the plot components (x, y) they show: C vs R, C vs I, R vs I.
PLANES = [(2, 1), (0, 1), (0, 2)]


def _xyz(trace: Any) -> np.ndarray:
    return np.column_stack([np.asarray(trace.x, float), np.asarray(trace.y, float), np.asarray(trace.z, float)])


def _xy(trace: Any) -> np.ndarray:
    return np.column_stack([np.asarray(trace.x, float), np.asarray(trace.y, float)])


def _coords(trace: Any) -> np.ndarray:
    return _xy(trace) if trace.type == "scatter" else _xyz(trace)


def _frames(fig: go.Figure, index: int) -> list[np.ndarray]:
    """The trace's coordinates in every frame, (points, 3) or (points, 2) each (points may differ per frame)."""
    return [_coords(f.data[list(f.traces).index(index)]) for f in fig.frames]


def _where(trace: Any) -> Any:
    """Which panel a trace is in: "3d", or its 2D (xaxis, yaxis)."""
    return "3d" if trace.type in ("scatter3d", "mesh3d") else (trace.xaxis, trace.yaxis)


def _markers(fig: go.Figure, name: str) -> dict[Any, list[int]]:
    """The satellite's marker trace indices per panel, largest marker first."""
    found: dict[Any, list[int]] = {}
    for i, t in enumerate(fig.data):
        if t.name == name and getattr(t, "mode", None) == "markers":
            found.setdefault(_where(t), []).append(i)
    return {where: sorted(ix, key=lambda i: -fig.data[i].marker.size) for where, ix in found.items()}


def _apparent_size(trace: Any) -> float:
    """A marker trace's size as it looks on the page: 3D markers are drawn at MARKER_3D_SCALE of the 2D size."""
    return float(trace.marker.size) / (MARKER_3D_SCALE if isinstance(trace, go.Scatter3d) else 1.0)


def _estimate_markers(fig: go.Figure, name: str) -> dict[Any, int]:
    """The estimate dot's trace index per panel, for a satellite with truth and estimate (the smaller marker)."""
    return {where: ix[-1] for where, ix in _markers(fig, name).items() if len(ix) == 2}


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


def test_the_estimate_is_a_small_filled_dot_in_its_satellites_colour_in_every_panel_on_both_pages() -> None:
    scene, a, est, _ = _tracked()
    eci, ric = scene.render_eci(), scene.render_ric("a")
    for fig, n_panels in ((eci, 1), (ric, 4)):
        markers = _markers(fig, "b")
        assert len(markers) == n_panels
        for truth, estimate in markers.values():
            dot, big = fig.data[estimate].marker, fig.data[truth].marker
            assert dot.color == big.color == "#D55E00"
            assert dot.symbol == big.symbol == "circle"  # filled, not open
            assert 0.25 <= dot.size / big.size <= 0.4  # about a third of the truth marker
    (eci_dot,) = _estimate_markers(eci, "b").values()
    np.testing.assert_allclose(np.vstack(_frames(eci, eci_dot)[1:]), est[1:, :3], rtol=0, atol=1e-9)
    expected = ric_relative_position(a[1:], est[1:, :3])
    for where, index in _estimate_markers(ric, "b").items():
        plane = PLOT if where == "3d" else [PLOT[c] for c in _plane(ric, where)]
        np.testing.assert_allclose(np.vstack(_frames(ric, index)[1:]), expected[:, plane], rtol=0, atol=1e-9)


def _plane(fig: go.Figure, axes: tuple[str, str]) -> tuple[int, int]:
    """The plot components (x, y) a 2D panel shows, from its axis titles' RIC letters."""
    x_title = fig.layout["xaxis" + axes[0].removeprefix("x")].title.text
    y_title = fig.layout["yaxis" + axes[1].removeprefix("y")].title.text
    return "ICR".index(x_title[0]), "ICR".index(y_title[0])


def test_nan_estimate_rows_draw_no_marker() -> None:
    scene, _, _, _ = _tracked(n_missing=3)
    for fig in (scene.render_eci(), scene.render_ric("a")):
        for index in _estimate_markers(fig, "b").values():
            counts = [len(xyz) for xyz in _frames(fig, index)]
            assert counts == [0, 0, 0] + [1] * (TS.size - 3)
            assert len(fig.data[index].x) == 0  # the first frame's state is what the page shows before playing


def test_a_satellite_with_only_an_estimate_is_drawn_from_it_as_dots_only() -> None:
    scene = Scene(EPOCH, TS)
    est = _orbit(NEAR)
    est[0] = np.nan
    scene.add("a", truth=_orbit(LEO))
    scene.add("b", estimate=est)
    eci, ric = scene.render_eci(), scene.render_ric("a")
    sizes = {_apparent_size(fig.data[i]) for fig in (eci, ric) for ix in _markers(fig, "b").values() for i in ix}
    (dot,) = sizes
    assert dot < min(_apparent_size(ric.data[i]) for ix in _markers(ric, "a").values() for i in ix)
    (line,) = [t for t in eci.data if t.name == "b" and t.mode == "lines"]
    np.testing.assert_allclose(_xyz(line)[1:], est[1:, :3])


def test_a_chief_with_only_an_estimate_defines_the_ric_axes_by_it() -> None:
    scene = Scene(EPOCH, TS)
    chief_est, b = _orbit(LEO), _orbit(NEAR)
    chief_est[0] = np.nan
    scene.add("a", estimate=chief_est)
    scene.add("b", truth=b)
    fig = scene.render_ric("a")
    (index,) = _markers(fig, "b")["3d"]
    path = _frames(fig, index)
    assert len(path[0]) == 0  # no chief estimate yet: no frame to draw in
    expected = ric_relative_position(chief_est[1:], b[1:, :3])[:, PLOT]
    np.testing.assert_allclose(np.vstack(path[1:]), expected, rtol=0, atol=1e-9)


def test_a_chief_with_truth_and_estimate_shows_its_estimate_error_about_the_origin() -> None:
    scene, _, est, _ = _tracked()
    fig = scene.render_ric("b")
    ric = _frames(fig, _estimate_markers(fig, "b")["3d"])
    truth_b = _orbit(NEAR)
    expected = ric_relative_position(truth_b[1:], est[1:, :3])[:, PLOT]
    np.testing.assert_allclose(np.vstack(ric[1:]), expected, rtol=0, atol=1e-9)


def _bubble_index(fig: go.Figure, name: str) -> int:
    (index,) = [i for i, t in enumerate(fig.data) if t.name == name and t.type == "mesh3d"]
    return index


def _ellipse_indices(fig: go.Figure, name: str) -> dict[tuple[int, int], int]:
    """The satellite's covariance ellipse per 2D panel, by the plot components it shows."""
    return {
        _plane(fig, (t.xaxis, t.yaxis)): i
        for i, t in enumerate(fig.data)
        if t.name == name and t.type == "scatter" and t.fill == "toself"
    }


def _ric_position_covariances(chief: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Position covariances in plot axes (I, C, R), rotated by the chief's RIC basis directly."""
    basis = ric_basis(chief)  # rows R, I, C in ECI axes
    p = basis @ cov[:, :3, :3] @ np.swapaxes(basis, -1, -2)
    return p[:, PLOT][:, :, PLOT]


@pytest.mark.parametrize("sigma", [1.0, 3.0])
def test_bubble_semi_axes_are_sigma_root_eigenvalues_of_the_ric_position_covariance(sigma: float) -> None:
    scene, a, est, cov = _tracked()
    fig = scene.render_ric("a", sigma=sigma)
    p = _ric_position_covariances(a, cov)
    centres = ric_relative_position(a[1:], est[1:, :3])[:, PLOT]
    bubbles = _frames(fig, _bubble_index(fig, "b"))
    for k in (1, 10, 20, 30):
        offsets = bubbles[k] - centres[k - 1]
        semi = sigma * np.sqrt(np.linalg.eigvalsh(p[k]))
        # every vertex is on the ellipsoid x' P⁻¹ x = sigma², and the extreme vertices are the semi-axes
        quad = np.einsum("vi,ij,vj->v", offsets, np.linalg.inv(p[k]), offsets)
        np.testing.assert_allclose(quad, sigma**2, rtol=1e-9)
        distances = np.linalg.norm(offsets, axis=1)
        np.testing.assert_allclose([distances.min(), distances.max()], [semi[0], semi[-1]], rtol=1e-9)


@pytest.mark.parametrize("sigma", [1.0, 3.0])
def test_each_panels_ellipse_has_semi_axes_sigma_root_eigenvalues_of_the_2x2_marginal(sigma: float) -> None:
    scene, a, est, cov = _tracked()
    fig = scene.render_ric("a", sigma=sigma)
    p = _ric_position_covariances(a, cov)
    centres = ric_relative_position(a[1:], est[1:, :3])[:, PLOT]
    ellipses = _ellipse_indices(fig, "b")
    assert sorted(ellipses) == sorted(PLANES)
    for plane, index in ellipses.items():
        outline = _frames(fig, index)
        assert len(outline[0]) == 0  # no estimate at the first time: no ellipse
        marginal = p[:, plane][:, :, plane]
        for k in (1, 10, 20, 30):
            offsets = outline[k] - centres[k - 1, plane]
            quad = np.einsum("vi,ij,vj->v", offsets, np.linalg.inv(marginal[k]), offsets)
            np.testing.assert_allclose(quad, sigma**2, rtol=1e-9)
            semi = sigma * np.sqrt(np.linalg.eigvalsh(marginal[k]))
            distances = np.linalg.norm(offsets, axis=1)
            np.testing.assert_allclose([distances.min(), distances.max()], semi, rtol=1e-9)


def test_sigma_3_triples_the_bubble() -> None:
    scene, _, _, _ = _tracked()
    one, three = (scene.render_ric("a", sigma=s) for s in (1.0, 3.0))
    a, b = _frames(one, _bubble_index(one, "b")), _frames(three, _bubble_index(three, "b"))
    for k in (1, 15, 30):
        np.testing.assert_allclose(b[k] - b[k].mean(axis=0), 3 * (a[k] - a[k].mean(axis=0)), rtol=1e-9, atol=1e-12)


def test_the_bubble_and_ellipses_are_translucent_in_the_satellites_colour_on_the_ric_page_only() -> None:
    scene, _, _, _ = _tracked()
    fig = scene.render_ric("a")
    bubble = fig.data[_bubble_index(fig, "b")]
    assert bubble.color == "#D55E00"
    assert 0.1 <= bubble.opacity <= 0.3
    for index in _ellipse_indices(fig, "b").values():
        ellipse = fig.data[index]
        assert ellipse.line.color == ellipse.fillcolor == "#D55E00"
        assert 0.1 <= ellipse.opacity <= 0.5
    eci = scene.render_eci()
    assert not [t for t in eci.data if t.type == "mesh3d" or getattr(t, "fill", None)]


def test_the_bubble_is_only_drawn_for_satellites_that_show_their_covariance() -> None:
    scene, _, est, cov = _tracked()
    scene.add("c", estimate=est + 1.0, covariance=cov)
    fig = scene.render_ric("a")
    assert [t.name for t in fig.data if t.type == "mesh3d"] == ["b"]
    assert {t.name for t in fig.data if getattr(t, "fill", None) == "toself"} == {"b"}


def test_frames_move_the_bubbles_vertices_but_not_its_triangles() -> None:
    scene, _, _, _ = _tracked()
    fig = scene.render_ric("a", max_frames=7)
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
    fig = scene.render_ric("a", sigma=3.0, max_frames=1000)
    vertices = np.vstack(_frames(fig, _bubble_index(fig, "b")))
    axes = fig.layout.scene
    for k, axis in enumerate((axes.xaxis, axes.yaxis, axes.zaxis)):
        lo, hi = sorted(axis.range)
        assert lo <= vertices[:, k].min() and hi >= vertices[:, k].max()
    # the bubble reaches beyond the relative positions here, so it is what sets the range
    assert np.ptp(vertices, axis=0).max() > 1.5


@pytest.mark.parametrize("sigma", [0.0, -1.0, np.nan, np.inf])
def test_render_ric_rejects_a_sigma_that_is_not_positive_and_finite(sigma: float) -> None:
    scene, _, _, _ = _tracked()
    with pytest.raises(ValueError, match="sigma"):
        scene.render_ric("a", sigma=sigma)


def test_write_ric_html_takes_sigma(tmp_path: Path) -> None:
    scene, _, _, _ = _tracked()
    with pytest.raises(ValueError, match="sigma"):
        scene.write_ric_html(tmp_path / "x.html", "a", sigma=0.0, include_plotlyjs="cdn")
    scene.write_ric_html(tmp_path / "y.html", "a", sigma=2.0, include_plotlyjs="cdn")
    assert "mesh3d" in (tmp_path / "y.html").read_text()


def test_bad_estimate_and_covariance_rows_are_reported_by_index() -> None:
    est, cov = _orbit(LEO), _covariances()
    est[4, 1] = np.nan
    with pytest.raises(ValueError, match=r"'a' estimate.*row 4"):
        Scene(EPOCH, TS).add("a", estimate=est)
    est[4] = np.nan
    with pytest.raises(ValueError, match=r"'a' estimate.*covariance row 4"):
        Scene(EPOCH, TS).add("a", estimate=est, covariance=cov)
