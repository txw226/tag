"""Assembles a playable plotly figure from static and moving traces.

Views register traces here instead of building the figure themselves, so new views (RIC, stats, bubbles) only add
traces, axis extents and readout rows: a static trace is drawn once, a moving trace is drawn at the first frame and
resent in every frame with the fields its ``update`` returns for that grid index. Frames carry only moving traces.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, NamedTuple

import numpy as np
import plotly.graph_objects as go

from tag.viz._types import F64

STRIPS_HEIGHT = 0.4  # fraction of the figure's height below the 3D scenes when there are strips
STRIP_X_DOMAIN = (0.08, 0.86)  # the strips' horizontal extent; each strip's legend sits to the right of it

# Fields a moving trace resends per frame, as plotly trace properties (e.g. {"x": [...], "y": [...], "z": [...]}).
type TraceUpdate = dict[str, Any]


def frame_indices(n: int, max_frames: int) -> np.ndarray:
    """Grid indices of at most ``max_frames`` evenly spread frames, always the first and the last."""
    if max_frames < 2:
        raise ValueError(f"max_frames must be at least 2, got {max_frames}")
    return np.unique(np.round(np.linspace(0, n - 1, min(n, max_frames))).astype(np.int64))


def point_at(positions: F64) -> Callable[[int], TraceUpdate]:
    """A moving 3D marker's update: the one point ``positions[k]`` (N, 3) at grid index ``k``, none on a NaN row."""

    def update(k: int) -> TraceUpdate:
        point = positions[k : k + 1] if np.all(np.isfinite(positions[k])) else positions[:0]
        return {"x": point[:, 0], "y": point[:, 1], "z": point[:, 2]}

    return update


@dataclass
class _Moving:
    index: int
    update: Callable[[int], TraceUpdate]


@dataclass
class _Scene3D:
    title: str
    axis_titles: tuple[str, str, str]
    points: list[F64] = field(default_factory=list)  # (k, 3) arrays the fixed ranges must contain


class StripAxes(NamedTuple):
    """The trace-side ids a 2D strip's traces go on: ``xaxis``/``yaxis`` (e.g. "x2", "y2") and its own ``legend``."""

    xaxis: str
    yaxis: str
    legend: str


@dataclass
class _Strip:
    title: str
    y_range: tuple[float, float]


@dataclass
class FigureBuilder:
    """Collects traces, 3D scenes and readout rows, then builds the figure and its frames.

    ``frames`` are the grid indices animated. Readout rows are per-frame strings the control bar shows; they and the
    frame times live in ``layout.meta["tag_viz"]`` so the page script needs nothing beyond the figure.
    """

    epoch: datetime
    ts: F64
    frames: np.ndarray
    _traces: list[Any] = field(default_factory=list)
    _moving: list[_Moving] = field(default_factory=list)
    _scenes: dict[str, _Scene3D] = field(default_factory=dict)
    _readout: list[dict[str, Any]] = field(default_factory=list)
    _strips: list[_Strip] = field(default_factory=list)
    # Extra entries for layout.meta["tag_viz"], for the page script (e.g. "sun_trace": the Sun trace's meta tag).
    page_meta: dict[str, Any] = field(default_factory=dict)

    def add_scene(
        self, name: str, title: str, axis_titles: tuple[str, str, str] = ("x [km]", "y [km]", "z [km]")
    ) -> None:
        """Add a 3D scene (``"scene"``, ``"scene2"``, ...), laid out side by side in the order added."""
        self._scenes[name] = _Scene3D(title, axis_titles)

    def add_strip(self, title: str, y_range: tuple[float, float]) -> StripAxes:
        """Add a 2D time-series strip below the 3D scenes, titled ``title`` on its fixed y range ``y_range``.

        Returns the ids to put on its traces: axes, and a legend of its own beside it (the figure's first legend is
        the satellites'). Strips are stacked top to bottom in the order added; the x axis is the elapsed time in
        seconds.
        """
        self._strips.append(_Strip(title, y_range))
        n = len(self._strips)
        suffix = "" if n == 1 else str(n)
        return StripAxes("x" + suffix, "y" + suffix, f"legend{n + 1}")

    def contain(self, scene: str, points: F64) -> None:
        """Make the scene's fixed, equal-span axis ranges contain ``points`` (..., 3); NaN rows are ignored."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        self._scenes[scene].points.append(pts[np.all(np.isfinite(pts), axis=1)])

    def add_static(self, trace: Any) -> int:
        """Add a trace that never changes; returns its index."""
        self._traces.append(trace)
        return len(self._traces) - 1

    def add_moving(self, trace: Any, update: Callable[[int], TraceUpdate]) -> int:
        """Add a trace whose ``update(grid_index)`` fields change per frame; it starts at the first frame."""
        trace.update(update(int(self.frames[0])))
        self._traces.append(trace)
        self._moving.append(_Moving(len(self._traces) - 1, update))
        return len(self._traces) - 1

    def add_readout(self, label: str, values: list[str]) -> None:
        """Add a readout row: ``label`` and one display string per grid time."""
        self._readout.append({"label": label, "values": [values[k] for k in self.frames]})

    def build(self) -> go.Figure:
        fig = go.Figure(data=self._traces)
        fig.frames = [
            go.Frame(
                name=str(j),
                data=[type(self._traces[m.index])(m.update(int(k))) for m in self._moving],
                traces=[m.index for m in self._moving],
            )
            for j, k in enumerate(self.frames)
        ]
        # All domains are set here: 3D scenes side by side on top, strips stacked below them.
        scenes_bottom = STRIPS_HEIGHT if self._strips else 0.0
        width = 1.0 / max(len(self._scenes), 1)
        for j, (name, scene) in enumerate(self._scenes.items()):
            fig.layout[name] = _scene_layout(scene, (j * width, (j + 1) * width), (scenes_bottom, 1.0))
            fig.add_annotation(
                text=scene.title,
                x=(j + 0.5) * width,
                y=1.0,
                xref="paper",
                yref="paper",
                yanchor="bottom",
                showarrow=False,
            )
        self._layout_strips(fig)
        utc = [_utc(self.epoch + timedelta(seconds=float(self.ts[k]))) for k in self.frames]
        fig.update_layout(
            margin={"l": 0, "r": 0, "t": 30, "b": 0},
            uirevision="tag-viz",  # keep the user's camera while frames play
            meta={
                "tag_viz": {
                    "frames": [str(j) for j in range(len(self.frames))],
                    "utc": utc,
                    "elapsed": [float(self.ts[k] - self.ts[0]) for k in self.frames],
                    "readout": self._readout,
                    **self.page_meta,
                }
            },
        )
        return fig

    def _layout_strips(self, fig: go.Figure) -> None:
        n = len(self._strips)
        if n == 0:
            return
        span = (0.0, float(self.ts[-1] - self.ts[0]))
        # A gap below the 3D scenes, room for the time axis's labels at the bottom, and a gap between strips.
        area_top, area_bottom, gap = STRIPS_HEIGHT - 0.06, 0.08, 0.04
        pitch = (area_top - area_bottom + gap) / n
        for j, strip in enumerate(self._strips):
            suffix = "" if j == 0 else str(j + 1)
            top = area_top - j * pitch
            xaxis: dict[str, Any] = {
                "domain": list(STRIP_X_DOMAIN),
                "anchor": "y" + suffix,
                "range": list(span),
                "autorange": False,
                "showticklabels": j == n - 1,
                "title": {"text": "t [s]" if j == n - 1 else ""},
            }
            if j > 0:
                xaxis["matches"] = "x"  # zooming one strip in time zooms them all
            fig.layout["xaxis" + suffix] = xaxis
            fig.layout["yaxis" + suffix] = {
                "domain": [top - pitch + gap, top],
                "anchor": "x" + suffix,
                "range": list(strip.y_range),
                "autorange": False,
                "title": {"text": strip.title},
            }
            fig.layout[f"legend{j + 2}"] = {
                "x": STRIP_X_DOMAIN[1] + 0.01,
                "xanchor": "left",
                "y": top,
                "yanchor": "top",
                "font": {"size": 11},
            }


def _scene_layout(scene: _Scene3D, x_domain: tuple[float, float], y_domain: tuple[float, float]) -> dict[str, Any]:
    """Fixed ranges with one shared span on every axis, so ``aspectmode="cube"`` is true to scale."""
    pts = np.vstack(scene.points) if scene.points else np.zeros((1, 3))
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    center = 0.5 * (lo + hi)
    half = 0.5 * 1.05 * float(np.max(hi - lo)) or 1.0
    layout: dict[str, Any] = {
        f"{axis}axis": {"range": [c - half, c + half], "autorange": False, "title": {"text": title}}
        for axis, c, title in zip("xyz", center, scene.axis_titles, strict=True)
    }
    layout["aspectmode"] = "cube"
    layout["domain"] = {"x": list(x_domain), "y": list(y_domain)}
    return layout


def _utc(t: datetime) -> str:
    return t.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] + " UTC"
