from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
import pytest

from tag.propagation import TwoBodyOrbit, ric_relative_position, sun_direction, vector_to_ric
from tag.viz import Scene

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
LEO = np.array([6778.0, 0.0, 0.0, 0.0, 6.9, 3.6])  # km, km/s
NEAR = LEO + np.array([0.0, 2.0, 1.0, 0.001, 0.0, 0.0])  # a deputy a few km away
PLOT = [1, 2, 0]  # RIC components (R, I, C) in 3D plot order x = I, y = C, z = R
# The 2D panels by the RIC letters on their (x, y) axes, with each letter's RIC component.
PANELS = {("R", "C"): (0, 2), ("I", "C"): (1, 2), ("I", "R"): (1, 0)}


def _two_sats(n: int = 60) -> tuple[Scene, np.ndarray, np.ndarray]:
    ts = np.linspace(0.0, 5400.0, n)
    scene = Scene(EPOCH, ts)
    a, b = TwoBodyOrbit(LEO).propagate_many(ts), TwoBodyOrbit(NEAR).propagate_many(ts)
    scene.add("a", truth=a)
    scene.add("b", truth=b)
    return scene, a, b


def _ric_traces(fig: go.Figure, name: str) -> list[Any]:
    """The 3D RIC scene's traces named ``name``."""
    return [t for t in fig.data if t.name == name and t.type == "scatter3d"]


def _ric_index(fig: go.Figure, name: str, mode: str) -> int:
    (index,) = [i for i, t in enumerate(fig.data) if t.name == name and t.type == "scatter3d" and t.mode == mode]
    return index


def _panel(fig: go.Figure, x: str, y: str) -> tuple[str, str]:
    """The trace-side (xaxis, yaxis) ids of the 2D panel with RIC letter ``x`` across and ``y`` up."""
    layout = fig.layout.to_plotly_json()
    for key, axis in layout.items():
        if key.startswith("xaxis") and axis.get("title", {}).get("text", "").startswith(x + " "):
            y_axis = layout["yaxis" + axis["anchor"].removeprefix("y")]
            if y_axis["title"]["text"].startswith(y + " "):
                return "x" + key.removeprefix("xaxis"), axis["anchor"]
    raise AssertionError(f"no {y} vs {x} panel")


def _axis(fig: go.Figure, axis_id: str) -> Any:
    return fig.layout[axis_id[0] + "axis" + axis_id[1:]]


def _panel_index(fig: go.Figure, panel: tuple[str, str], name: str, mode: str) -> int:
    (index,) = [
        i
        for i, t in enumerate(fig.data)
        if t.name == name and t.type == "scatter" and (t.xaxis, t.yaxis) == panel and t.mode == mode
    ]
    return index


def _xyz(trace: Any) -> np.ndarray:
    return np.column_stack([np.asarray(trace.x, float), np.asarray(trace.y, float), np.asarray(trace.z, float)])


def _xy(trace: Any) -> np.ndarray:
    return np.column_stack([np.asarray(trace.x, float), np.asarray(trace.y, float)])


def _frame_xyz(fig: go.Figure, index: int) -> np.ndarray:
    """The 3D trace's coordinates in every frame, stacked: (frames, points, 3)."""
    return np.stack([_xyz(f.data[list(f.traces).index(index)]) for f in fig.frames])


def _frame_xy(fig: go.Figure, index: int) -> list[np.ndarray]:
    """The 2D trace's coordinates in every frame, (points, 2) each."""
    return [_xy(f.data[list(f.traces).index(index)]) for f in fig.frames]


def test_render_ric_needs_a_known_chief() -> None:
    scene, _, _ = _two_sats()
    with pytest.raises(ValueError, match="'nope'"):
        scene.render_ric("nope")
    with pytest.raises(TypeError):
        scene.render_ric()  # type: ignore[call-arg]


def test_the_ric_view_draws_every_other_satellites_relative_path_and_marker_by_the_ric_transform() -> None:
    scene, a, b = _two_sats()
    fig = scene.render_ric("a", max_frames=1000)
    expected = ric_relative_position(a, b[:, :3])
    np.testing.assert_allclose(_xyz(_ric_traces(fig, "b")[0]), expected[:, PLOT], rtol=0, atol=1e-12)
    marker = _ric_index(fig, "b", "markers")
    np.testing.assert_allclose(_frame_xyz(fig, marker)[:, 0], expected[:, PLOT], rtol=0, atol=1e-12)


def test_each_2d_panel_projects_the_paths_and_markers_onto_its_plane() -> None:
    scene, a, b = _two_sats()
    fig = scene.render_ric("a", max_frames=1000)
    expected = ric_relative_position(a, b[:, :3])
    for (x, y), components in PANELS.items():
        panel = _panel(fig, x, y)
        line = fig.data[_panel_index(fig, panel, "b", "lines")]
        np.testing.assert_allclose(_xy(line), expected[:, components], rtol=0, atol=1e-12)
        marker = _frame_xy(fig, _panel_index(fig, panel, "b", "markers"))
        np.testing.assert_allclose(np.vstack(marker), expected[:, components], rtol=0, atol=1e-12)
        (chief,) = [fig.data[i] for i in (_panel_index(fig, panel, "a", "markers"),)]
        np.testing.assert_array_equal(_xy(chief), [[0.0, 0.0]])  # static: the chief sits at the origin


def test_the_chief_sits_at_the_ric_origin_in_its_own_colour() -> None:
    scene, _, _ = _two_sats()
    fig = scene.render_ric("a")
    (chief,) = _ric_traces(fig, "a")
    assert chief.mode == "markers"
    np.testing.assert_array_equal(_xyz(chief), [[0.0, 0.0, 0.0]])
    assert chief.marker.color == "#0072B2"


def test_the_3d_ric_axes_are_labelled_i_c_r_with_one_span_and_i_reversed() -> None:
    scene, _, _ = _two_sats()
    axes = scene.render_ric("a").layout.scene
    titles = [axes.xaxis.title.text, axes.yaxis.title.text, axes.zaxis.title.text]
    assert [t.split()[0] for t in titles] == ["I", "C", "R"]
    spans = [abs(np.diff(axes[f"{axis}axis"].range)[0]) for axis in "xyz"]
    np.testing.assert_allclose(spans, spans[0])
    assert axes.xaxis.range[0] > axes.xaxis.range[1]
    assert axes.yaxis.range[0] < axes.yaxis.range[1] and axes.zaxis.range[0] < axes.zaxis.range[1]
    assert axes.aspectmode == "cube"


def _centre(domain: Any) -> float:
    return 0.5 * (domain[0] + domain[1])


def test_the_four_panels_sit_in_the_stated_grid_positions() -> None:
    scene, _, _ = _two_sats()
    fig = scene.render_ric("a")
    layout = fig.layout.to_plotly_json()
    assert [key for key in layout if key.startswith("scene")] == ["scene"]
    positions = {"3D": (_centre(fig.layout.scene.domain.x), _centre(fig.layout.scene.domain.y))}
    for x, y in PANELS:
        x_id, y_id = _panel(fig, x, y)
        positions[x + y] = (_centre(_axis(fig, x_id).domain), _centre(_axis(fig, y_id).domain))
    left, right = positions["RC"][0], positions["IC"][0]
    top, bottom = positions["RC"][1], positions["3D"][1]
    assert left < right and bottom < top
    expected = {"RC": (left, top), "IC": (right, top), "3D": (left, bottom), "IR": (right, bottom)}
    for key, centre in expected.items():
        assert positions[key] == pytest.approx(centre)


def test_the_2d_panels_have_equal_aspect_and_unlinked_zoom() -> None:
    scene, _, _ = _two_sats()
    fig = scene.render_ric("a")
    for x, y in PANELS:
        x_id, y_id = _panel(fig, x, y)
        x_axis, y_axis = _axis(fig, x_id), _axis(fig, y_id)
        assert y_axis.scaleanchor == x_id and y_axis.scaleratio == 1
        assert x_axis.matches is None and y_axis.matches is None
        assert x_axis.autorange is False and y_axis.autorange is False


def test_initial_ranges_agree_along_shared_axes_with_i_reversed() -> None:
    scene, _, _ = _two_sats()
    fig = scene.render_ric("a")
    s = fig.layout.scene
    i_range, c_range, r_range = list(s.xaxis.range), list(s.yaxis.range), list(s.zaxis.range)
    rc, ic, ir = (_panel(fig, x, y) for x, y in PANELS)
    assert list(_axis(fig, rc[0]).range) == r_range  # R across, top-left ...
    assert list(_axis(fig, ir[1]).range) == r_range  # ... R up, bottom-right
    assert list(_axis(fig, rc[1]).range) == c_range  # the top row shares C
    assert list(_axis(fig, ic[1]).range) == c_range
    assert list(_axis(fig, ic[0]).range) == i_range  # the right column shares I, reversed
    assert list(_axis(fig, ir[0]).range) == i_range
    assert i_range[0] > i_range[1]


GREY = "#555555"


def _manoeuvre(n: int = 61, burn: int = 20, dv: float = 0.002) -> tuple[Scene, np.ndarray, np.ndarray]:
    """A satellite that burns dv km/s along-track at grid index ``burn``; its virtual chief keeps the old orbit."""
    ts = np.linspace(0.0, 5400.0, n)
    before = TwoBodyOrbit(LEO).propagate_many(ts)
    kick = before[burn].copy()
    kick[3:] += dv * kick[3:] / np.linalg.norm(kick[3:])
    sat = before.copy()
    sat[burn:] = TwoBodyOrbit(kick).propagate_many(ts[burn:] - ts[burn])
    scene = Scene(EPOCH, ts)
    scene.add("sat", truth=sat)
    scene.add_virtual_chief("vc", before)
    return scene, before, sat


def test_a_satellite_that_manoeuvres_leaves_its_virtual_chiefs_ric_origin() -> None:
    scene, _, _ = _manoeuvre()
    fig = scene.render_ric("vc")
    path = _frame_xyz(fig, _ric_index(fig, "sat", "markers"))[:, 0]
    distance = np.linalg.norm(path, axis=1)
    np.testing.assert_allclose(distance[:21], 0.0, atol=1e-9)  # together up to and including the burn
    assert np.all(np.diff(distance[25:]) > 0)  # then drifting away, steadily
    assert distance[-1] > 10.0  # km, after two thirds of an orbit at 2 m/s


def test_the_virtual_chief_is_grey_and_dashed_on_the_eci_page_and_takes_no_palette_colour() -> None:
    scene, _, _ = _manoeuvre()
    scene.add("next", truth=TwoBodyOrbit(NEAR).propagate_many(scene.ts))
    fig = scene.render_eci()
    (line,) = [t for t in fig.data if t.name == "vc" and t.mode == "lines"]
    assert line.line.color == GREY
    assert line.line.dash == "dash"
    assert all(t.marker.color == GREY for t in fig.data if t.name == "vc" and t.mode == "markers")
    assert {t.line.color for t in fig.data if t.name == "next" and t.mode == "lines"} == {"#D55E00"}


def test_the_virtual_chief_is_grey_on_the_ric_page_whether_or_not_it_is_the_chief() -> None:
    scene, _, _ = _manoeuvre()
    as_chief = scene.render_ric("vc")
    assert {t.marker.color for t in as_chief.data if t.name == "vc"} == {GREY}
    about_sat = scene.render_ric("sat")
    vc = [t for t in about_sat.data if t.name == "vc"]
    assert len(vc) == 8  # path and marker in each of the four panels
    assert all(t.marker.color == GREY for t in vc if t.mode == "markers")
    assert all(t.line.color == GREY and t.line.dash == "dash" for t in vc if t.mode == "lines")


def test_add_virtual_chief_rejects_a_name_already_in_the_scene_and_bad_states() -> None:
    scene, before, _ = _manoeuvre()
    with pytest.raises(ValueError, match="'sat'"):
        scene.add_virtual_chief("sat", before)
    with pytest.raises(ValueError, match="'vc'"):
        scene.add("vc", truth=before)
    with pytest.raises(ValueError, match=r"states.*\(61, 6\)"):
        scene.add_virtual_chief("other", before[:5])


def _suns(fig: go.Figure) -> list[int]:
    return [i for i, t in enumerate(fig.data) if t.name == "Sun"]


def _sun_3d(fig: go.Figure) -> int:
    (index,) = [i for i in _suns(fig) if fig.data[i].type == "scatter3d"]
    return index


def test_the_sun_vector_follows_the_chiefs_ric_axes_every_frame() -> None:
    scene, _, sat = _manoeuvre()
    fig = scene.render_ric("sat", max_frames=1000)
    vectors = _frame_xyz(fig, _sun_3d(fig))
    np.testing.assert_array_equal(vectors[:, 0], 0.0)  # drawn from the RIC origin
    tips = vectors[:, 1]
    expected = vector_to_ric(sat, sun_direction(EPOCH, scene.ts))[:, PLOT]
    np.testing.assert_allclose(tips / np.linalg.norm(tips, axis=1, keepdims=True), expected, atol=1e-12)
    lengths = np.linalg.norm(tips, axis=1)
    np.testing.assert_allclose(lengths, lengths[0], rtol=1e-14)  # one length, scaled to the view


def test_the_sun_vector_is_projected_into_every_2d_panel() -> None:
    scene, _, _ = _manoeuvre()
    fig = scene.render_ric("vc", max_frames=1000)
    assert len(_suns(fig)) == 4
    tips = _frame_xyz(fig, _sun_3d(fig))[:, 1]
    plot_of = {0: 2, 1: 0, 2: 1}  # RIC component → 3D plot component
    for (x, y), (cx, cy) in PANELS.items():
        panel = _panel(fig, x, y)
        (index,) = [
            i for i in _suns(fig) if fig.data[i].type == "scatter" and (fig.data[i].xaxis, fig.data[i].yaxis) == panel
        ]
        frames = np.stack(_frame_xy(fig, index))
        np.testing.assert_array_equal(frames[:, 0], 0.0)
        np.testing.assert_allclose(frames[:, 1], tips[:, [plot_of[cx], plot_of[cy]]], rtol=0, atol=1e-12)


def test_show_sun_sets_whether_every_sun_line_starts_visible() -> None:
    scene, _, _ = _manoeuvre()
    for options, visible in (({}, True), ({"show_sun": True}, True), ({"show_sun": False}, False)):
        fig = scene.render_ric("vc", **options)  # type: ignore[arg-type]
        assert [fig.data[i].visible is not False for i in _suns(fig)] == [visible] * 4


def test_the_fixed_ric_ranges_contain_every_relative_path_and_the_sun_vector() -> None:
    scene, _, _ = _manoeuvre()
    scene.add("far", truth=TwoBodyOrbit(NEAR).propagate_many(scene.ts))
    fig = scene.render_ric("vc", max_frames=7)
    lines = [_xyz(t) for t in fig.data if t.type == "scatter3d" and t.mode == "lines" and t.name != "Sun"]
    assert len(lines) == 2
    sun = _frame_xyz(fig, _sun_3d(fig)).reshape(-1, 3)
    everything = np.vstack([*lines, sun])
    axes = fig.layout.scene
    for k, axis in enumerate((axes.xaxis, axes.yaxis, axes.zaxis)):
        assert axis.autorange is False
        lo, hi = sorted(axis.range)
        assert lo <= everything[:, k].min() and hi >= everything[:, k].max()
    # the Sun vector reaches as far as the farthest relative position, so it is neither lost nor dominant
    np.testing.assert_allclose(np.linalg.norm(sun, axis=1).max(), np.linalg.norm(np.vstack(lines), axis=1).max())


def test_write_ric_html_takes_the_chief_and_sun_options_and_embeds_the_sun_toggle(tmp_path: Path) -> None:
    scene, _, _ = _manoeuvre()
    path = tmp_path / "ric.html"
    scene.write_ric_html(path, "vc", show_sun=False, include_plotlyjs="cdn")
    html = path.read_text()
    assert "RIC about vc" in html
    assert '"tag-viz-sun-' in html


def test_the_figure_names_the_sun_traces_tag_for_the_page_toggle_which_does_not_hard_code_it() -> None:
    scene, _, _ = _manoeuvre()
    fig = scene.render_ric("vc")
    assert {fig.data[i].meta for i in _suns(fig)} == {fig.layout.meta["tag_viz"]["sun_trace"]}
    assert "sun_trace" not in scene.render_eci().layout.meta["tag_viz"]
    assert f'"{fig.layout.meta["tag_viz"]["sun_trace"]}"' not in files("tag.viz").joinpath("control_bar.js").read_text()
