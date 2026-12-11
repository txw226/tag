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
RIC = "scene2"


def _two_sats(n: int = 60) -> tuple[Scene, np.ndarray, np.ndarray]:
    ts = np.linspace(0.0, 5400.0, n)
    scene = Scene(EPOCH, ts)
    a, b = TwoBodyOrbit(LEO).propagate_many(ts), TwoBodyOrbit(NEAR).propagate_many(ts)
    scene.add("a", truth=a)
    scene.add("b", truth=b)
    return scene, a, b


def _ric_traces(fig: go.Figure, name: str) -> list[Any]:
    return [t for t in fig.data if t.name == name and getattr(t, "scene", None) == RIC]


def _ric_index(fig: go.Figure, name: str, mode: str) -> int:
    (index,) = [
        i for i, t in enumerate(fig.data) if t.name == name and getattr(t, "scene", None) == RIC and t.mode == mode
    ]
    return index


def _xyz(trace: Any) -> np.ndarray:
    return np.column_stack([np.asarray(trace.x, float), np.asarray(trace.y, float), np.asarray(trace.z, float)])


def _frame_xyz(fig: go.Figure, index: int) -> np.ndarray:
    """The trace's coordinates in every frame, stacked: (frames, points, 3)."""
    return np.stack([_xyz(f.data[list(f.traces).index(index)]) for f in fig.frames])


def test_render_rejects_an_unknown_chief() -> None:
    scene, _, _ = _two_sats()
    with pytest.raises(ValueError, match="'nope'"):
        scene.render(chief="nope")


def test_the_ric_view_draws_every_other_satellites_relative_path_and_marker_by_the_ric_transform() -> None:
    scene, a, b = _two_sats()
    fig = scene.render("a", max_frames=1000)
    expected = ric_relative_position(a, b[:, :3])
    np.testing.assert_allclose(_xyz(_ric_traces(fig, "b")[0]), expected[:, [1, 2, 0]], rtol=0, atol=1e-12)
    marker = _ric_index(fig, "b", "markers")
    np.testing.assert_allclose(_frame_xyz(fig, marker)[:, 0], expected[:, [1, 2, 0]], rtol=0, atol=1e-12)


def test_the_chief_sits_at_the_ric_origin_in_its_own_colour() -> None:
    scene, _, _ = _two_sats()
    fig = scene.render("a")
    (chief,) = _ric_traces(fig, "a")
    assert chief.mode == "markers"
    np.testing.assert_array_equal(_xyz(chief), [[0.0, 0.0, 0.0]])
    assert chief.marker.color == "#0072B2"


def test_the_ric_axes_are_labelled_i_c_r_with_one_span() -> None:
    scene, _, _ = _two_sats()
    axes = scene.render("a").layout[RIC]
    titles = [axes.xaxis.title.text, axes.yaxis.title.text, axes.zaxis.title.text]
    assert [t.split()[0] for t in titles] == ["I", "C", "R"]
    spans = [np.diff(axes[f"{axis}axis"].range)[0] for axis in "xyz"]
    np.testing.assert_allclose(spans, spans[0])
    assert axes.aspectmode == "cube"


def test_without_a_chief_there_is_no_ric_view() -> None:
    scene, _, _ = _two_sats()
    fig = scene.render()
    assert RIC not in fig.layout.to_plotly_json()
    assert not any(getattr(t, "scene", None) == RIC for t in fig.data)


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
    fig = scene.render("vc")
    path = _frame_xyz(fig, _ric_index(fig, "sat", "markers"))[:, 0]
    distance = np.linalg.norm(path, axis=1)
    np.testing.assert_allclose(distance[:21], 0.0, atol=1e-9)  # together up to and including the burn
    assert np.all(np.diff(distance[25:]) > 0)  # then drifting away, steadily
    assert distance[-1] > 10.0  # km, after two thirds of an orbit at 2 m/s


def test_the_virtual_chief_is_grey_and_dashed_in_the_inertial_view_and_takes_no_palette_colour() -> None:
    scene, _, _ = _manoeuvre()
    scene.add("next", truth=TwoBodyOrbit(NEAR).propagate_many(scene.ts))
    fig = scene.render("sat")
    (line,) = [t for t in fig.data if t.name == "vc" and t.scene in (None, "scene") and t.mode == "lines"]
    assert line.line.color == GREY
    assert line.line.dash == "dash"
    assert all(t.marker.color == GREY for t in fig.data if t.name == "vc" and t.mode == "markers")
    assert {t.line.color for t in fig.data if t.name == "next" and t.mode == "lines"} == {"#D55E00"}


def test_the_virtual_chief_is_a_grey_marker_in_the_ric_view_whether_or_not_it_is_the_chief() -> None:
    scene, _, _ = _manoeuvre()
    as_chief = _ric_traces(scene.render("vc"), "vc")
    assert [t.marker.color for t in as_chief] == [GREY]
    about_sat = scene.render("sat")
    marker = about_sat.data[_ric_index(about_sat, "vc", "markers")]
    assert marker.marker.color == GREY
    assert all(t.line.color == GREY for t in _ric_traces(about_sat, "vc") if t.mode == "lines")


def test_add_virtual_chief_rejects_a_name_already_in_the_scene_and_bad_states() -> None:
    scene, before, _ = _manoeuvre()
    with pytest.raises(ValueError, match="'sat'"):
        scene.add_virtual_chief("sat", before)
    with pytest.raises(ValueError, match="'vc'"):
        scene.add("vc", truth=before)
    with pytest.raises(ValueError, match=r"states.*\(61, 6\)"):
        scene.add_virtual_chief("other", before[:5])


def _sun(fig: go.Figure) -> Any:
    (sun,) = [t for t in fig.data if t.name == "Sun"]
    return sun


def test_the_sun_vector_is_only_in_the_ric_view_and_follows_the_chiefs_ric_axes_every_frame() -> None:
    scene, _, sat = _manoeuvre()
    fig = scene.render("sat", max_frames=1000)
    sun = _sun(fig)
    assert sun.scene == RIC
    vectors = _frame_xyz(fig, fig.data.index(sun))
    np.testing.assert_array_equal(vectors[:, 0], 0.0)  # drawn from the RIC origin
    tips = vectors[:, 1]
    expected = vector_to_ric(sat, sun_direction(EPOCH, scene.ts))[:, [1, 2, 0]]
    np.testing.assert_allclose(tips / np.linalg.norm(tips, axis=1, keepdims=True), expected, atol=1e-12)
    lengths = np.linalg.norm(tips, axis=1)
    np.testing.assert_allclose(lengths, lengths[0], rtol=1e-14)  # one length, scaled to the view


def test_there_is_no_sun_vector_without_a_chief() -> None:
    scene, _, _ = _manoeuvre()
    assert not [t for t in scene.render().data if t.name == "Sun"]


def test_show_sun_sets_whether_the_sun_vector_starts_visible() -> None:
    scene, _, _ = _manoeuvre()
    assert _sun(scene.render("vc")).visible in (None, True)
    assert _sun(scene.render("vc", show_sun=True)).visible in (None, True)
    assert _sun(scene.render("vc", show_sun=False)).visible is False


def test_the_fixed_ric_ranges_contain_every_relative_path_and_the_sun_vector() -> None:
    scene, _, _ = _manoeuvre()
    scene.add("far", truth=TwoBodyOrbit(NEAR).propagate_many(scene.ts))
    fig = scene.render("vc", max_frames=7)
    lines = [_xyz(t) for t in fig.data if getattr(t, "scene", None) == RIC and t.mode == "lines" and t.name != "Sun"]
    assert len(lines) == 2
    sun = _frame_xyz(fig, fig.data.index(_sun(fig))).reshape(-1, 3)
    everything = np.vstack([*lines, sun])
    axes = fig.layout[RIC]
    for k, axis in enumerate((axes.xaxis, axes.yaxis, axes.zaxis)):
        assert axis.autorange is False
        lo, hi = axis.range
        assert lo <= everything[:, k].min() and hi >= everything[:, k].max()
    # the Sun vector reaches as far as the farthest relative position, so it is neither lost nor dominant
    np.testing.assert_allclose(np.linalg.norm(sun, axis=1).max(), np.linalg.norm(np.vstack(lines), axis=1).max())


def test_write_html_takes_the_chief_and_sun_options_and_embeds_the_sun_toggle(tmp_path: Path) -> None:
    scene, _, _ = _manoeuvre()
    path = tmp_path / "ric.html"
    scene.write_html(path, "vc", show_sun=False, include_plotlyjs="cdn")
    html = path.read_text()
    assert "RIC about vc" in html
    assert '"tag-viz-sun-' in html


def test_the_figure_names_the_sun_traces_tag_for_the_page_toggle_which_does_not_hard_code_it() -> None:
    scene, _, _ = _manoeuvre()
    fig = scene.render("vc")
    assert fig.layout.meta["tag_viz"]["sun_trace"] == _sun(fig).meta
    assert "sun_trace" not in scene.render().layout.meta["tag_viz"]
    assert f'"{_sun(fig).meta}"' not in files("tag.viz").joinpath("control_bar.js").read_text()
