"""Assembles a playable plotly figure from static and moving traces.

Views register traces here instead of building the figure themselves, so new views (RIC, stats, bubbles) only add
traces, axis extents and readout rows: a static trace is drawn once, a moving trace is drawn at the first frame and
resent in every frame with the fields its ``update`` returns for that grid index. Frames carry only moving traces.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import plotly.graph_objects as go

from tag.propagation._types import F64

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

    def add_scene(
        self, name: str, title: str, axis_titles: tuple[str, str, str] = ("x [km]", "y [km]", "z [km]")
    ) -> None:
        """Add a 3D scene (``"scene"``, ``"scene2"``, ...), laid out side by side in the order added."""
        self._scenes[name] = _Scene3D(title, axis_titles)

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
        width = 1.0 / max(len(self._scenes), 1)
        for j, (name, scene) in enumerate(self._scenes.items()):
            fig.layout[name] = _scene_layout(scene, (j * width, (j + 1) * width))
            fig.add_annotation(
                text=scene.title,
                x=(j + 0.5) * width,
                y=1.0,
                xref="paper",
                yref="paper",
                yanchor="bottom",
                showarrow=False,
            )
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
                }
            },
        )
        return fig


def _scene_layout(scene: _Scene3D, x_domain: tuple[float, float]) -> dict[str, Any]:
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
    layout["domain"] = {"x": list(x_domain), "y": [0.0, 1.0]}
    return layout


def _utc(t: datetime) -> str:
    return t.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] + " UTC"
