from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
import pytest

from tag.propagation import TwoBodyOrbit, inter_satellite_range, sun_angle, sun_direction
from tag.viz import Scene

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
LEO = np.array([6778.0, 0.0, 0.0, 0.0, 6.9, 3.6])  # km, km/s
MEO = np.array([0.0, -20000.0, 5000.0, 4.4, 0.0, 0.5])
GTO = np.array([6678.0, 0.0, 0.0, 0.0, 9.8, 1.5])
RANGE = "range [km]"
SUN_ANGLE = "sun angle [deg]"
BOTH_WAYS = [("A", "B"), ("B", "A")]


def _scene(n: int, *initial: np.ndarray) -> tuple[Scene, dict[str, np.ndarray]]:
    ts = np.linspace(0.0, 6 * 3600.0, n)
    scene = Scene(EPOCH, ts)
    truths = {}
    for k, rv in enumerate(initial):
        name = "ABCDEF"[k]
        truths[name] = TwoBodyOrbit(rv).propagate_many(ts)
        scene.add(name, truth=truths[name])
    return scene, truths


def _strip_axis(fig: go.Figure, title: str) -> str | None:
    """The trace-side y-axis id ("y", "y2", ...) of the 2D strip titled ``title``, or None if there's none."""
    for key in fig.layout:
        if key.startswith("yaxis") and fig.layout[key].title.text == title:
            return "y" + key.removeprefix("yaxis")
    return None


def _strip_lines(fig: go.Figure, title: str) -> dict[str, Any]:
    """The full-run stat lines of a strip, by trace name."""
    axis = _strip_axis(fig, title)
    return {t.name: t for t in fig.data if getattr(t, "yaxis", None) == axis and t.name != "cursor"}


def test_by_default_there_are_no_stats_strips_and_no_stat_readout_rows() -> None:
    scene, _ = _scene(20, LEO, MEO, GTO)
    fig = scene.render_ric("A")
    assert _strip_axis(fig, RANGE) is None
    assert _strip_axis(fig, SUN_ANGLE) is None
    assert not [t for t in fig.data if t.name == "cursor"]
    assert fig.layout.meta["tag_viz"]["readout"] == []
    assert fig.layout.meta["tag_viz"]["grid_fraction"] == 1.0  # the grid takes the whole figure


def test_observations_both_ways_give_one_range_line_and_two_solid_sun_angle_lines() -> None:
    scene, _ = _scene(20, LEO, MEO)
    fig = scene.render_ric("A", observations=BOTH_WAYS)
    assert sorted(_strip_lines(fig, RANGE)) == ["A–B"]
    angles = _strip_lines(fig, SUN_ANGLE)
    assert sorted(angles) == ["A→B", "B→A"]
    assert [angles[k].line.dash for k in ("A→B", "B→A")] == ["solid", "solid"]
    assert [angles[k].line.color for k in ("A→B", "B→A")] == ["#0072B2", "#D55E00"]  # the observer's colour


def test_one_observation_gives_one_range_line_and_one_sun_angle_line() -> None:
    scene, _ = _scene(20, LEO, MEO)
    fig = scene.render_ric("A", observations=[("A", "B")])
    assert sorted(_strip_lines(fig, RANGE)) == ["A–B"]
    assert sorted(_strip_lines(fig, SUN_ANGLE)) == ["A→B"]
    assert {row["label"] for row in fig.layout.meta["tag_viz"]["readout"]} == {"range A–B", "sun angle A→B"}


def test_plotted_values_match_tag_propagation_at_every_grid_time_with_sun_angle_in_degrees() -> None:
    scene, truths = _scene(40, LEO, MEO)
    fig = scene.render_ric("A", observations=BOTH_WAYS, max_frames=5)
    a, b = truths["A"][:, :3], truths["B"][:, :3]
    sun = sun_direction(EPOCH, scene.ts)
    (range_line,) = _strip_lines(fig, RANGE).values()
    np.testing.assert_array_equal(range_line.x, scene.ts)
    np.testing.assert_allclose(range_line.y, inter_satellite_range(a, b), rtol=1e-15)
    angles = _strip_lines(fig, SUN_ANGLE)
    np.testing.assert_allclose(angles["A→B"].y, np.degrees(sun_angle(a, b, sun)), rtol=1e-14)
    np.testing.assert_allclose(angles["B→A"].y, np.degrees(sun_angle(b, a, sun)), rtol=1e-14)
    assert np.all((angles["A→B"].y >= 0.0) & (angles["A→B"].y <= 180.0))
    assert np.ptp(angles["A→B"].y) > 10.0  # really in degrees: the geometry swings by tens of degrees over 6 h


def test_range_is_drawn_once_per_unordered_pair() -> None:
    scene, _ = _scene(20, LEO, MEO, GTO)
    fig = scene.render_ric("A", observations=[("A", "B"), ("B", "A"), ("C", "A")])
    assert sorted(_strip_lines(fig, RANGE)) == ["A–B", "C–A"]
    assert sorted(_strip_lines(fig, SUN_ANGLE)) == ["A→B", "B→A", "C→A"]


def test_every_frame_moves_each_strips_cursor_to_the_frames_time() -> None:
    scene, _ = _scene(200, LEO, MEO)
    fig = scene.render_ric("A", observations=BOTH_WAYS, max_frames=17)
    elapsed = fig.layout.meta["tag_viz"]["elapsed"]
    for title in (RANGE, SUN_ANGLE):
        axis = _strip_axis(fig, title)
        assert axis is not None
        (cursor,) = [i for i, t in enumerate(fig.data) if t.name == "cursor" and t.yaxis == axis]
        y_range = fig.layout["yaxis" + axis.removeprefix("y")].range
        for frame, t in zip(fig.frames, elapsed, strict=True):
            (data,) = [d for i, d in zip(frame.traces, frame.data, strict=True) if i == cursor]
            assert list(data.x) == [t, t]
            assert list(data.y) == list(y_range)


def test_the_readout_embedded_per_frame_matches_the_plotted_values_at_that_frame() -> None:
    scene, _ = _scene(200, LEO, MEO)
    fig = scene.render_ric("A", observations=BOTH_WAYS, max_frames=17)
    meta = fig.layout.meta["tag_viz"]
    rows = {row["label"]: row["values"] for row in meta["readout"]}
    assert set(rows) == {"range A–B", "sun angle A→B", "sun angle B→A"}
    lines = {f"range {k}": v for k, v in _strip_lines(fig, RANGE).items()}
    lines |= {f"sun angle {k}": v for k, v in _strip_lines(fig, SUN_ANGLE).items()}
    for label, values in rows.items():
        line = lines[label]
        assert len(values) == len(fig.frames)
        for text, t in zip(values, meta["elapsed"], strict=True):
            (k,) = np.flatnonzero(np.asarray(line.x) == t)
            number, unit = text.split()[0].removesuffix("°"), "°" if text.endswith("°") else text.split()[1]
            assert unit == ("km" if label.startswith("range") else "°")
            assert float(number) == pytest.approx(line.y[k], abs=0.006)


def test_plots_false_drops_the_stats_axes_but_keeps_the_readout() -> None:
    scene, _ = _scene(50, LEO, MEO)
    with_plots = scene.render_ric("A", observations=BOTH_WAYS, max_frames=10)
    fig = scene.render_ric("A", observations=BOTH_WAYS, plots=False, max_frames=10)
    assert _strip_axis(fig, RANGE) is None
    assert _strip_axis(fig, SUN_ANGLE) is None
    assert not [t for t in fig.data if t.name == "cursor"]
    assert fig.layout.meta["tag_viz"]["readout"] == with_plots.layout.meta["tag_viz"]["readout"]
    assert fig.layout.scene.domain.y[0] < with_plots.layout.scene.domain.y[0]  # the grid takes the strips' room
    assert fig.layout.meta["tag_viz"]["grid_fraction"] == 1.0
    assert with_plots.layout.meta["tag_viz"]["grid_fraction"] < 1.0


@pytest.mark.parametrize("observations", [[("A", "Z")], [("Z", "A")], [("A", "B"), ("a", "B")]])
def test_an_unknown_name_in_observations_raises(observations: list[tuple[str, str]]) -> None:
    scene, _ = _scene(10, LEO, MEO)
    with pytest.raises(ValueError, match="no satellite named"):
        scene.render_ric("A", observations=observations)


def test_a_satellite_observing_itself_raises() -> None:
    scene, _ = _scene(10, LEO, MEO)
    with pytest.raises(ValueError, match="itself"):
        scene.render_ric("A", observations=[("A", "A")])


def test_write_ric_html_forwards_the_stats_options(tmp_path: Path) -> None:
    scene, _ = _scene(10, LEO, MEO)
    path = tmp_path / "scene.html"
    scene.write_ric_html(path, "A", observations=[("B", "A")], plots=False, include_plotlyjs="cdn")
    html = path.read_text()
    assert "sun angle B→A" in html or "sun angle B\\u2192A" in html
    assert "range [km]" not in html


def test_virtual_chiefs_are_neither_observers_nor_targets() -> None:
    scene, truths = _scene(20, LEO, MEO)
    scene.add_virtual_chief("vc", truths["A"])
    with pytest.raises(ValueError, match="no satellite named 'vc'"):
        scene.render_ric("vc", observations=[("A", "vc")])


def test_stats_use_truth_when_present_and_the_estimate_otherwise() -> None:
    ts = np.linspace(0.0, 3600.0, 30)
    a, b = TwoBodyOrbit(LEO).propagate_many(ts), TwoBodyOrbit(MEO).propagate_many(ts)
    b_est = b + np.array([50.0, -30.0, 20.0, 0.0, 0.0, 0.0])  # far enough off to tell apart
    b_est[0] = np.nan
    scene = Scene(EPOCH, ts)
    scene.add("A", truth=a, estimate=a + 100.0)  # truth wins over this badly wrong estimate
    scene.add("B", estimate=b_est)
    fig = scene.render_ric("A", observations=[("A", "B")], max_frames=1000)
    (range_line,) = _strip_lines(fig, RANGE).values()
    expected = inter_satellite_range(a[:, :3], b_est[:, :3])
    assert np.isnan(range_line.y[0])  # no estimate of B yet: a gap in the line
    np.testing.assert_allclose(range_line.y[1:], expected[1:], rtol=1e-15)
    sun = sun_direction(EPOCH, ts)
    angle = np.degrees(sun_angle(a[1:, :3], b_est[1:, :3], sun[1:]))
    np.testing.assert_allclose(_strip_lines(fig, SUN_ANGLE)["A→B"].y[1:], angle, rtol=1e-12)
    rows = {row["label"]: row["values"] for row in fig.layout.meta["tag_viz"]["readout"]}
    assert rows["range A–B"][0] == "—"  # the readout shows no value rather than "nan"
    assert rows["sun angle A→B"][0] == "—"
    assert rows["range A–B"][1] == f"{expected[1]:.3f} km"


def test_every_stat_line_is_named_in_its_strips_own_legend() -> None:
    scene, _ = _scene(20, LEO, MEO, GTO)
    every_pair = [(a, b) for a in "ABC" for b in "ABC" if a != b]
    fig = scene.render_ric("A", observations=every_pair)
    satellite_legends = {t.legend or "legend" for t in fig.data if t.name in "ABC" and t.showlegend is not False}
    assert satellite_legends
    for title in (RANGE, SUN_ANGLE):
        lines = list(_strip_lines(fig, title).values())
        assert all(t.showlegend for t in lines)
        (legend,) = {t.legend for t in lines}
        assert legend is not None and legend not in satellite_legends
        axis = _strip_axis(fig, title)
        assert axis is not None
        bottom, top = fig.layout["yaxis" + axis.removeprefix("y")].domain
        assert bottom <= fig.layout[legend].y <= top  # beside its strip
    ranges = [(t.line.color, t.line.dash) for t in _strip_lines(fig, RANGE).values()]
    assert len(set(ranges)) == len(ranges)  # range lines are told apart
    assert sorted(_strip_lines(fig, RANGE)) == ["A–B", "A–C", "B–C"]
    angles = _strip_lines(fig, SUN_ANGLE)
    assert angles["A→B"].line.color == angles["A→C"].line.color  # the observer's colour
    assert {t.line.dash for t in angles.values()} == {"solid"}
