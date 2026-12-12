from datetime import UTC, datetime
from typing import Any

import numpy as np
import plotly.graph_objects as go
import pytest

from tag.propagation import EARTH_RE, TwoBodyOrbit
from tag.viz import Scene

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
LEO = np.array([6778.0, 0.0, 0.0, 0.0, 6.9, 3.6])  # km, km/s
MEO = np.array([0.0, -20000.0, 5000.0, 4.4, 0.0, 0.5])
GTO = np.array([6678.0, 0.0, 0.0, 0.0, 9.8, 1.5])


def _scene(n: int = 50, *initial: np.ndarray) -> tuple[Scene, dict[str, np.ndarray]]:
    ts = np.linspace(0.0, 6 * 3600.0, n)
    scene = Scene(EPOCH, ts)
    truths = {}
    for k, rv in enumerate(initial or (LEO,)):
        name = f"sat{k}"
        truths[name] = TwoBodyOrbit(rv).propagate_many(ts)
        scene.add(name, truth=truths[name])
    return scene, truths


def _traces(fig: go.Figure, name: str) -> list[Any]:
    return [t for t in fig.data if t.name == name]


def _line(fig: go.Figure, name: str) -> Any:
    (line,) = [t for t in _traces(fig, name) if t.mode == "lines"]
    return line


def _marker_index(fig: go.Figure, name: str) -> int:
    (index,) = [i for i, t in enumerate(fig.data) if t.name == name and t.mode == "markers"]
    return index


def _xyz(trace: Any) -> np.ndarray:
    return np.column_stack([np.asarray(trace.x, float), np.asarray(trace.y, float), np.asarray(trace.z, float)])


def test_render_draws_a_pale_earth_sphere_and_an_equator_ring() -> None:
    scene, _ = _scene()
    fig = scene.render_eci()
    (earth,) = _traces(fig, "Earth")
    radius = np.sqrt(np.asarray(earth.x) ** 2 + np.asarray(earth.y) ** 2 + np.asarray(earth.z) ** 2)
    np.testing.assert_allclose(radius, EARTH_RE, rtol=1e-12)
    (equator,) = _traces(fig, "Equator")
    ring = _xyz(equator)
    np.testing.assert_allclose(np.linalg.norm(ring, axis=1), EARTH_RE, rtol=1e-12)
    np.testing.assert_allclose(ring[:, 2], 0.0, atol=1e-9)


def test_render_draws_each_orbit_line_at_full_resolution() -> None:
    scene, truths = _scene(400, LEO, MEO)
    fig = scene.render_eci(max_frames=20)
    for name, truth in truths.items():
        np.testing.assert_array_equal(_xyz(_line(fig, name)), truth[:, :3])


def test_frames_are_thinned_to_max_frames_keeping_the_first_and_last_time() -> None:
    scene, truths = _scene(1001)
    fig = scene.render_eci(max_frames=97)
    assert 2 <= len(fig.frames) <= 97
    marker = _marker_index(fig, "sat0")
    first = fig.frames[0].data[list(fig.frames[0].traces).index(marker)]
    last = fig.frames[-1].data[list(fig.frames[-1].traces).index(marker)]
    np.testing.assert_array_equal(_xyz(first)[0], truths["sat0"][0, :3])
    np.testing.assert_array_equal(_xyz(last)[0], truths["sat0"][-1, :3])


def test_a_short_run_gets_one_frame_per_time() -> None:
    scene, truths = _scene(30)
    fig = scene.render_eci(max_frames=1000)
    assert len(fig.frames) == 30
    marker = _marker_index(fig, "sat0")
    for k, frame in enumerate(fig.frames):
        (data,) = [d for i, d in zip(frame.traces, frame.data, strict=True) if i == marker]
        np.testing.assert_array_equal(_xyz(data)[0], truths["sat0"][k, :3])


def test_render_rejects_fewer_than_two_max_frames() -> None:
    scene, _ = _scene()
    with pytest.raises(ValueError, match="max_frames"):
        scene.render_eci(max_frames=1)


def test_each_eci_frame_updates_only_the_satellite_markers() -> None:
    scene, _ = _scene(200, LEO, MEO, GTO)
    fig = scene.render_eci(max_frames=50)
    markers = sorted(_marker_index(fig, name) for name in ("sat0", "sat1", "sat2"))
    for frame in fig.frames:
        assert sorted(frame.traces) == markers
        assert all(len(d.x) == 1 for d in frame.data)  # one point per marker, no line resent


def test_the_initial_figure_shows_the_markers_at_the_first_time() -> None:
    scene, truths = _scene(100, LEO, MEO)
    fig = scene.render_eci(max_frames=10)
    for name, truth in truths.items():
        np.testing.assert_array_equal(_xyz(fig.data[_marker_index(fig, name)])[0], truth[0, :3])


def test_fixed_axis_ranges_contain_every_satellite_and_the_earth_over_the_whole_run() -> None:
    scene, truths = _scene(300, LEO, MEO, GTO)
    fig = scene.render_eci(max_frames=10)
    axes = fig.layout.scene
    everything = np.vstack([t[:, :3] for t in truths.values()])
    for k, axis in enumerate((axes.xaxis, axes.yaxis, axes.zaxis)):
        assert axis.autorange is False
        lo, hi = axis.range
        assert lo <= min(everything[:, k].min(), -EARTH_RE)
        assert hi >= max(everything[:, k].max(), EARTH_RE)
    assert axes.aspectmode == "cube"


def test_default_colours_follow_the_okabe_ito_palette_in_the_order_added_and_cycle() -> None:
    ts = np.linspace(0.0, 600.0, 5)
    scene = Scene(EPOCH, ts)
    truth = TwoBodyOrbit(LEO).propagate_many(ts)
    for k in range(8):
        scene.add(f"s{k}", truth=truth)
    fig = scene.render_eci()
    expected = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#0072B2", "#D55E00"]
    for k, colour in enumerate(expected):
        assert _line(fig, f"s{k}").line.color == colour
        assert fig.data[_marker_index(fig, f"s{k}")].marker.color == colour


def test_a_colour_override_wins_and_the_next_default_continues_the_palette() -> None:
    ts = np.linspace(0.0, 600.0, 5)
    scene = Scene(EPOCH, ts)
    truth = TwoBodyOrbit(LEO).propagate_many(ts)
    scene.add("a", truth=truth)
    scene.add("b", truth=truth, color="black")
    scene.add("c", truth=truth)
    fig = scene.render_eci()
    assert [_line(fig, n).line.color for n in "abc"] == ["#0072B2", "black", "#009E73"]
    assert fig.data[_marker_index(fig, "b")].marker.color == "black"


def test_the_eci_figure_is_only_the_eci_scene_without_axes_sun_or_readout() -> None:
    scene, _ = _scene(50, LEO, MEO)
    fig = scene.render_eci()
    layout = fig.layout.to_plotly_json()
    assert [key for key in layout if key.startswith("scene")] == ["scene"]
    assert not [key for key in layout if key.startswith(("xaxis", "yaxis"))]
    assert {t.type for t in fig.data} == {"surface", "scatter3d"}
    assert not [t for t in fig.data if t.name == "Sun"]
    meta = fig.layout.meta["tag_viz"]
    assert meta["readout"] == []
    assert "sun_trace" not in meta


def test_render_and_write_html_are_gone() -> None:
    assert not hasattr(Scene, "render")
    assert not hasattr(Scene, "write_html")
