from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from tag.propagation import TwoBodyOrbit
from tag.viz import Scene

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
LEO = np.array([6778.0, 0.0, 0.0, 0.0, 6.9, 3.6])  # km, km/s
CONTROL_BAR = '"tag-viz-controls-'
CDN_SCRIPT = 'src="https://cdn.plot.ly/'


def _scene(epoch: datetime = EPOCH) -> Scene:
    ts = np.linspace(0.0, 5400.0, 31)
    scene = Scene(epoch, ts)
    scene.add("sat", truth=TwoBodyOrbit(LEO).propagate_many(ts))
    return scene


def test_write_html_embeds_plotly_js_and_the_control_bar_by_default(tmp_path: Path) -> None:
    path = tmp_path / "scene.html"
    _scene().write_html(path)
    html = path.read_text()
    assert CONTROL_BAR in html
    assert CDN_SCRIPT not in html
    assert len(html) > 1_000_000  # the minified plotly.js bundle is several MB


def test_write_html_loads_plotly_js_from_the_cdn_on_request(tmp_path: Path) -> None:
    path = tmp_path / "scene.html"
    _scene().write_html(path, include_plotlyjs="cdn")
    html = path.read_text()
    assert CONTROL_BAR in html
    assert CDN_SCRIPT in html
    assert len(html) < 1_000_000


def test_the_page_does_not_use_plotlys_built_in_slider_or_buttons() -> None:
    fig = _scene().render()
    assert not fig.layout.sliders
    assert not fig.layout.updatemenus


def test_the_figure_carries_each_frames_utc_time_and_elapsed_seconds_for_the_readout() -> None:
    fig = _scene(datetime(2026, 12, 11, 13, 0, tzinfo=timezone(timedelta(hours=1)))).render(max_frames=4)
    meta = fig.layout.meta["tag_viz"]
    assert meta["frames"] == [frame.name for frame in fig.frames]
    assert meta["utc"] == [
        "2026-12-11 12:00:00.000 UTC",
        "2026-12-11 12:30:00.000 UTC",
        "2026-12-11 13:00:00.000 UTC",
        "2026-12-11 13:30:00.000 UTC",
    ]
    assert meta["elapsed"] == [0.0, 1800.0, 3600.0, 5400.0]
