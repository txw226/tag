"""Assembles a playable plotly figure from static and moving traces.

Views register traces here instead of building the figure themselves, so new views (RIC, stats, bubbles) only add
traces, axis extents and readout rows: a static trace is drawn once, a moving trace is drawn at the first frame and
resent in every frame with the fields its ``update`` returns for that grid index. Frames carry only moving traces.

The figure is a grid of cells on top, each holding a 3D scene or a 2D panel, and time-series strips below it. A 2D
panel shows two components of a 3D scene's box, so its initial ranges are that scene's: panels and the scene they
project agree along every shared axis.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, NamedTuple

import numpy as np
import plotly.graph_objects as go

from tag.viz._types import F64

STRIPS_HEIGHT = 0.4  # fraction of the figure's height below the grid when there are strips
STRIP_X_DOMAIN = (0.08, 0.86)  # the strips' horizontal extent; each strip's legend sits to the right of it
CELL_GAP = (0.06, 0.1)  # horizontal and vertical gaps between grid cells, as fractions of the grid (titles, ticks)
_AXIS_KEY = re.compile(r"[xy]axis\d*")  # a 2D axis's layout key
GRID_PAD_BOTTOM = 0.07  # room below the bottom row for its tick labels and axis titles, as a fraction of the grid

# Fields a moving trace resends per frame, as plotly trace properties (e.g. {"x": [...], "y": [...], "z": [...]}).
type TraceUpdate = dict[str, Any]
type Cell = tuple[int, int]  # (row, column) in the grid, row 0 at the top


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
    cell: Cell
    axis_titles: tuple[str, str, str]
    reversed_axes: tuple[bool, bool, bool]
    points: list[F64] = field(default_factory=list)  # (k, 3) arrays the fixed ranges must contain


class PanelAxes(NamedTuple):
    """The trace-side axis ids a 2D panel's traces go on (e.g. "x2", "y2") and the scene components they show."""

    xaxis: str
    yaxis: str
    x: int  # component of the scene's box on the panel's x axis
    y: int


@dataclass
class _Panel:
    title: str
    cell: Cell
    scene: str
    axes: PanelAxes


class StripAxes(NamedTuple):
    """The trace-side ids a 2D strip's traces go on: ``xaxis``/``yaxis`` (e.g. "x2", "y2") and its own ``legend``."""

    xaxis: str
    yaxis: str
    legend: str


@dataclass
class _Strip:
    title: str
    y_range: tuple[float, float]
    axes: StripAxes


@dataclass
class FigureBuilder:
    """Collects traces, scenes, panels, strips and readout rows, then builds the figure and its frames.

    ``frames`` are the grid indices animated, and ``grid`` the (rows, columns) of cells. Readout rows are per-frame
    strings the control bar shows; they and the frame times live in ``layout.meta["tag_viz"]`` so the page script
    needs nothing beyond the figure.
    """

    epoch: datetime
    ts: F64
    frames: np.ndarray
    grid: tuple[int, int] = (1, 1)
    _traces: list[Any] = field(default_factory=list)
    _moving: list[_Moving] = field(default_factory=list)
    _scenes: dict[str, _Scene3D] = field(default_factory=dict)
    _panels: list[_Panel] = field(default_factory=list)
    _strips: list[_Strip] = field(default_factory=list)
    _readout: list[dict[str, Any]] = field(default_factory=list)
    _n_axes: int = 0  # 2D axis pairs handed out so far, panels and strips alike
    # Extra entries for layout.meta["tag_viz"], for the page script (e.g. "sun_trace": the Sun traces' meta tag).
    page_meta: dict[str, Any] = field(default_factory=dict)

    def add_scene(
        self,
        title: str,
        cell: Cell,
        axis_titles: tuple[str, str, str] = ("x [km]", "y [km]", "z [km]"),
        reversed_axes: tuple[bool, bool, bool] = (False, False, False),
    ) -> str:
        """Add a 3D scene in ``cell``; returns its id ("scene", "scene2", ...). ``reversed_axes`` flips an axis's range,
        here and in every panel showing that component."""
        name = "scene" if not self._scenes else f"scene{len(self._scenes) + 1}"
        self._scenes[name] = _Scene3D(title, cell, axis_titles, reversed_axes)
        return name

    def add_panel(self, title: str, cell: Cell, scene: str, x: int, y: int) -> PanelAxes:
        """Add a 2D panel in ``cell`` showing components ``x`` and ``y`` of ``scene``'s box, on equal aspect, with
        the scene's ranges (and reversals) as its initial ones; returns the ids its traces go on."""
        axes = PanelAxes(*self._next_axes(), x, y)
        self._panels.append(_Panel(title, cell, scene, axes))
        return axes

    def add_strip(self, title: str, y_range: tuple[float, float]) -> StripAxes:
        """Add a 2D time-series strip below the grid, titled ``title`` on its fixed y range ``y_range``.

        Returns the ids to put on its traces: axes, and a legend of its own beside it (the figure's first legend is
        the satellites'). Strips are stacked top to bottom in the order added; the x axis is the elapsed time in
        seconds.
        """
        axes = StripAxes(*self._next_axes(), f"legend{len(self._strips) + 2}")
        self._strips.append(_Strip(title, y_range, axes))
        return axes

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
        grid_bottom = STRIPS_HEIGHT if self._strips else 0.0
        ranges = {name: _scene_ranges(scene) for name, scene in self._scenes.items()}
        for name, scene in self._scenes.items():
            x_domain, y_domain = self._cell_domain(scene.cell, grid_bottom)
            fig.layout[name] = {
                **{
                    f"{axis}axis": {"range": r, "autorange": False, "title": {"text": title}}
                    for axis, r, title in zip("xyz", ranges[name], scene.axis_titles, strict=True)
                },
                "aspectmode": "cube",
                "domain": {"x": x_domain, "y": y_domain},
            }
            self._title(fig, scene.title, x_domain, y_domain)
        for panel in self._panels:
            x_domain, y_domain = self._cell_domain(panel.cell, grid_bottom)
            scene = self._scenes[panel.scene]
            x_id, y_id = panel.axes.xaxis, panel.axes.yaxis
            # constrain="range" keeps equal aspect by widening the range of whichever axis has room to spare, so a
            # panel fills its (rectangular) cell; the scene's spans are all equal and the cells are equal, so every
            # panel widens the same way and they still line up along their shared axes.
            fig.layout[_layout_key(x_id)] = {
                "domain": x_domain,
                "anchor": y_id,
                "range": ranges[panel.scene][panel.axes.x],
                "autorange": False,
                "constrain": "range",
                "title": {"text": scene.axis_titles[panel.axes.x]},
            }
            fig.layout[_layout_key(y_id)] = {
                "domain": y_domain,
                "anchor": x_id,
                "range": ranges[panel.scene][panel.axes.y],
                "autorange": False,
                "constrain": "range",
                "scaleanchor": x_id,
                "scaleratio": 1,
                "title": {"text": scene.axis_titles[panel.axes.y]},
            }
            self._title(fig, panel.title, x_domain, y_domain)
        self._layout_strips(fig)
        utc = [_utc(self.epoch + timedelta(seconds=float(self.ts[k]))) for k in self.frames]
        # Every 2D axis's range as built, for Reset view: plotly writes the ranges it widens to fill a panel
        # (constrain="range") back into the layout, so the page can't read the built ones from there.
        layout = fig.layout.to_plotly_json()
        ranges = {f"{key}.range": list(axis["range"]) for key, axis in layout.items() if _AXIS_KEY.fullmatch(key)}
        fig.update_layout(
            margin={"l": 0, "r": 0, "t": 30, "b": 0},
            uirevision="tag-viz",  # keep the user's camera and zoom while frames play
            meta={
                "tag_viz": {
                    "frames": [str(j) for j in range(len(self.frames))],
                    "utc": utc,
                    "elapsed": [float(self.ts[k] - self.ts[0]) for k in self.frames],
                    "readout": self._readout,
                    "grid_fraction": 1.0 - grid_bottom,  # the page sizes the figure so the grid fills the window
                    "ranges": ranges,
                    **self.page_meta,
                }
            },
        )
        return fig

    def _next_axes(self) -> tuple[str, str]:
        self._n_axes += 1
        suffix = "" if self._n_axes == 1 else str(self._n_axes)
        return "x" + suffix, "y" + suffix

    def _cell_domain(self, cell: Cell, grid_bottom: float) -> tuple[list[float], list[float]]:
        """The cell's paper x and y domains in the grid above ``grid_bottom``."""
        rows, cols = self.grid
        row, col = cell
        grid_height = 1.0 - grid_bottom
        cells_bottom = grid_bottom + GRID_PAD_BOTTOM * grid_height if rows > 1 else grid_bottom
        gap_x, gap_y = CELL_GAP[0], CELL_GAP[1] * grid_height
        width = (1.0 - gap_x * (cols - 1)) / cols
        height = (1.0 - cells_bottom - gap_y * (rows - 1)) / rows
        left = col * (width + gap_x)
        top = 1.0 - row * (height + gap_y)
        bottom = cells_bottom if row == rows - 1 else top - height  # exact, not rounded below 0
        right = 1.0 if col == cols - 1 else left + width
        return [left, right], [bottom, top]

    @staticmethod
    def _title(fig: go.Figure, text: str, x_domain: list[float], y_domain: list[float]) -> None:
        fig.add_annotation(
            text=text,
            x=0.5 * (x_domain[0] + x_domain[1]),
            y=y_domain[1],
            xref="paper",
            yref="paper",
            yanchor="bottom",
            showarrow=False,
        )

    def _layout_strips(self, fig: go.Figure) -> None:
        n = len(self._strips)
        if n == 0:
            return
        span = (0.0, float(self.ts[-1] - self.ts[0]))
        # A gap below the grid, room for the time axis's labels at the bottom, and a gap between strips.
        area_top, area_bottom, gap = STRIPS_HEIGHT - 0.06, 0.08, 0.04
        pitch = (area_top - area_bottom + gap) / n
        first_x = self._strips[0].axes.xaxis
        for j, strip in enumerate(self._strips):
            top = area_top - j * pitch
            xaxis: dict[str, Any] = {
                "domain": list(STRIP_X_DOMAIN),
                "anchor": strip.axes.yaxis,
                "range": list(span),
                "autorange": False,
                "showticklabels": j == n - 1,
                "title": {"text": "t [s]" if j == n - 1 else ""},
            }
            if j > 0:
                xaxis["matches"] = first_x  # zooming one strip in time zooms them all
            fig.layout[_layout_key(strip.axes.xaxis)] = xaxis
            fig.layout[_layout_key(strip.axes.yaxis)] = {
                "domain": [top - pitch + gap, top],
                "anchor": strip.axes.xaxis,
                "range": list(strip.y_range),
                "autorange": False,
                "title": {"text": strip.title},
            }
            fig.layout[strip.axes.legend] = {
                "x": STRIP_X_DOMAIN[1] + 0.01,
                "xanchor": "left",
                "y": top,
                "yanchor": "top",
                "font": {"size": 11},
            }


def _layout_key(axis_id: str) -> str:
    """The layout key of a trace-side axis id: "x" → "xaxis", "y3" → "yaxis3"."""
    return axis_id[0] + "axis" + axis_id[1:]


def _scene_ranges(scene: _Scene3D) -> list[list[float]]:
    """Fixed ranges with one shared span on every axis, so ``aspectmode="cube"`` (and equal-aspect panels) are true
    to scale; a reversed axis's range runs high to low."""
    pts = np.vstack(scene.points) if scene.points else np.zeros((1, 3))
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    center = 0.5 * (lo + hi)
    half = 0.5 * 1.05 * float(np.max(hi - lo)) or 1.0
    return [
        [float(c + half), float(c - half)] if rev else [float(c - half), float(c + half)]
        for c, rev in zip(center, scene.reversed_axes, strict=True)
    ]


def _utc(t: datetime) -> str:
    return t.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] + " UTC"
