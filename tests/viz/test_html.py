from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest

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
    scene.add_virtual_chief("vc", TwoBodyOrbit(LEO).propagate_many(ts))
    return scene


def _write(page: str, path: Path, **options: Any) -> str:
    if page == "eci":
        _scene().write_eci_html(path, **options)
    else:
        _scene().write_ric_html(path, "vc", **options)
    return path.read_text()


@pytest.mark.parametrize("page", ["eci", "ric"])
def test_each_page_embeds_plotly_js_and_the_control_bar_by_default(tmp_path: Path, page: str) -> None:
    html = _write(page, tmp_path / "scene.html")
    assert CONTROL_BAR in html
    assert CDN_SCRIPT not in html
    assert len(html) > 1_000_000  # the minified plotly.js bundle is several MB


@pytest.mark.parametrize("page", ["eci", "ric"])
def test_each_page_loads_plotly_js_from_the_cdn_on_request(tmp_path: Path, page: str) -> None:
    html = _write(page, tmp_path / "scene.html", include_plotlyjs="cdn")
    assert CONTROL_BAR in html
    assert CDN_SCRIPT in html
    assert len(html) < 1_000_000


@pytest.mark.parametrize("page", ["eci", "ric"])
def test_each_pages_control_bar_has_reverse_play_shortcut_keys_and_reset_view(tmp_path: Path, page: str) -> None:
    html = _write(page, tmp_path / "scene.html", include_plotlyjs="cdn")
    assert "◀◀" in html
    assert '"keydown"' in html
    assert "Reset view" in html


def test_write_eci_html_takes_max_frames(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="max_frames"):
        _scene().write_eci_html(tmp_path / "x.html", max_frames=1, include_plotlyjs="cdn")


def test_the_pages_do_not_use_plotlys_built_in_slider_or_buttons() -> None:
    for fig in (_scene().render_eci(), _scene().render_ric("vc")):
        assert not fig.layout.sliders
        assert not fig.layout.updatemenus


def test_the_figure_carries_each_frames_utc_time_and_elapsed_seconds_for_the_readout() -> None:
    fig = _scene(datetime(2026, 12, 11, 13, 0, tzinfo=timezone(timedelta(hours=1)))).render_eci(max_frames=4)
    meta = fig.layout.meta["tag_viz"]
    assert meta["frames"] == [frame.name for frame in fig.frames]
    assert meta["utc"] == [
        "2026-12-11 12:00:00.000 UTC",
        "2026-12-11 12:30:00.000 UTC",
        "2026-12-11 13:00:00.000 UTC",
        "2026-12-11 13:30:00.000 UTC",
    ]
    assert meta["elapsed"] == [0.0, 1800.0, 3600.0, 5400.0]
