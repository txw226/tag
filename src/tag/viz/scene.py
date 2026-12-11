"""The ``Scene``: a calendar epoch, one shared time grid and named satellites on it."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from importlib.resources import files
from os import PathLike
from typing import Literal

import numpy as np
import plotly.graph_objects as go
from numpy.typing import ArrayLike

from tag.propagation import EARTH_RE, inter_satellite_range, sun_angle, sun_direction
from tag.propagation._types import F64
from tag.propagation.epoch import calendar_epoch_utc
from tag.viz._figure import FigureBuilder, TraceUpdate, frame_indices, point_at

# Okabe–Ito without yellow (too pale on white), assigned in the order satellites are added, cycling.
PALETTE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")


@dataclass(frozen=True)
class _Satellite:
    name: str
    truth: F64  # (N, 6) ECI states
    color: str


class Scene:
    """Named satellites on one time grid, rendered as a playable plotly figure.

    ``epoch`` is the calendar epoch (a timezone-aware ``datetime``) and ``ts`` (N,) the offsets from it in seconds,
    finite and strictly increasing. Every array added later has one row per time in ``ts``.
    """

    def __init__(self, epoch: datetime, ts: ArrayLike) -> None:
        self.epoch = calendar_epoch_utc(epoch)
        ts_arr = np.array(ts, dtype=np.float64)
        if ts_arr.ndim != 1 or ts_arr.size == 0:
            raise ValueError(f"ts must be a non-empty 1-D array, got shape {ts_arr.shape}")
        if not np.all(np.isfinite(ts_arr)):
            raise ValueError("ts must be finite")
        if np.any(np.diff(ts_arr) <= 0.0):
            raise ValueError("ts must be strictly increasing")
        ts_arr.setflags(write=False)
        self.ts: F64 = ts_arr
        self._satellites: list[_Satellite] = []

    def add(self, name: str, *, truth: ArrayLike, color: str | None = None) -> None:
        """Add a satellite under a unique ``name`` with its truth ECI states ``truth`` (N, 6).

        ``color`` is any CSS colour; by default satellites take the palette colours in the order added.
        """
        if not isinstance(name, str) or not name:
            raise ValueError(f"satellite name must be a non-empty str, got {name!r}")
        if any(sat.name == name for sat in self._satellites):
            raise ValueError(f"a satellite named {name!r} is already in the scene")
        truth_arr = self._states("truth", truth)
        self._satellites.append(_Satellite(name, truth_arr, color or PALETTE[len(self._satellites) % len(PALETTE)]))

    def render(
        self,
        *,
        observations: Sequence[tuple[str, str]] | None = None,
        plots: bool = True,
        max_frames: int = 1000,
    ) -> go.Figure:
        """Render the scene as a plotly figure with one animation frame per shown time.

        Frames are thinned to at most ``max_frames`` (at least 2), always keeping the first and last time; lines keep
        every time in ``ts``. Each frame updates only the moving traces, and axis ranges are fixed from the whole run.

        ``observations`` are (observer, target) satellite-name pairs, by default every ordered pair of satellites. Below
        the 3D views, a range strip has one line per unordered pair and a sun-angle strip (degrees) one per
        observation, each with a time cursor; the readout always shows every stat's value at the current frame.
        ``plots=False`` drops the strips and keeps the readout.
        """
        pairs = self._observations(observations)
        builder = FigureBuilder(self.epoch, self.ts, frame_indices(self.ts.size, max_frames))
        self._add_inertial(builder)
        self._add_stats(builder, pairs, plots=plots)
        return builder.build()

    def write_html(
        self,
        path: str | PathLike[str],
        *,
        observations: Sequence[tuple[str, str]] | None = None,
        plots: bool = True,
        max_frames: int = 1000,
        include_plotlyjs: bool | Literal["cdn"] = True,
    ) -> None:
        """Write the rendered scene as one HTML page with the tag.viz control bar.

        Takes ``render``'s options. plotly.js is embedded by default, so the page works offline;
        ``include_plotlyjs="cdn"`` loads it from the CDN instead, for a much smaller file.
        """
        fig = self.render(observations=observations, plots=plots, max_frames=max_frames)
        fig.write_html(
            path,
            include_plotlyjs=include_plotlyjs,
            auto_play=False,
            default_height="85vh",  # leaves room for the control bar and readout above the plot
            post_script=files("tag.viz").joinpath("control_bar.js").read_text(),
        )

    def _add_inertial(self, builder: FigureBuilder) -> None:
        scene = "scene"
        builder.add_scene(scene, "Inertial")
        builder.add_static(_earth())
        builder.add_static(_equator())
        builder.contain(scene, np.array([[-EARTH_RE] * 3, [EARTH_RE] * 3]))
        for sat in self._satellites:
            r = sat.truth[:, :3]
            builder.contain(scene, r)
            builder.add_static(
                go.Scatter3d(
                    x=r[:, 0],
                    y=r[:, 1],
                    z=r[:, 2],
                    mode="lines",
                    name=sat.name,
                    legendgroup=sat.name,
                    line={"color": sat.color, "width": 2},
                    scene=scene,
                    hoverinfo="skip",
                )
            )
            builder.add_moving(
                go.Scatter3d(
                    mode="markers",
                    name=sat.name,
                    legendgroup=sat.name,
                    showlegend=False,
                    marker={"color": sat.color, "size": 5},
                    scene=scene,
                ),
                point_at(r),
            )

    def _observations(self, observations: Sequence[tuple[str, str]] | None) -> list[tuple[_Satellite, _Satellite]]:
        """The (observer, target) satellites; by default every ordered pair of satellites (never a virtual chief)."""
        if observations is None:
            return [(a, b) for a in self._satellites for b in self._satellites if a is not b]
        by_name = {sat.name: sat for sat in self._satellites}
        pairs = []
        for observer, target in observations:
            for name in (observer, target):
                if name not in by_name:
                    raise ValueError(f"observation ({observer!r}, {target!r}): no satellite named {name!r}")
            if observer == target:
                raise ValueError(f"observation ({observer!r}, {target!r}): a satellite can't observe itself")
            pairs.append((by_name[observer], by_name[target]))
        return pairs

    def _add_stats(self, builder: FigureBuilder, pairs: list[tuple[_Satellite, _Satellite]], *, plots: bool) -> None:
        """Range per unordered pair and sun angle per observation: strips with time cursors (if ``plots``) and readout."""
        if not pairs:
            return
        ranges: dict[frozenset[str], tuple[str, F64]] = {}
        for observer, target in pairs:
            key = frozenset((observer.name, target.name))
            if key not in ranges:
                label = f"{observer.name}–{target.name}"
                ranges[key] = label, inter_satellite_range(_stats_position(observer), _stats_position(target))
        sun = sun_direction(self.epoch, self.ts)
        angles = [
            (
                f"{observer.name}→{target.name}",
                observer.color,
                np.degrees(sun_angle(_stats_position(observer), _stats_position(target), sun)),
            )
            for observer, target in pairs
        ]
        for label, values in ranges.values():
            builder.add_readout(f"range {label}", [f"{v:.3f} km" for v in values])
        for label, _, values in angles:
            builder.add_readout(f"sun angle {label}", [f"{v:.2f}°" for v in values])
        if not plots:
            return
        elapsed = self.ts - self.ts[0]
        top = 1.05 * max(float(np.nanmax(values)) for _, values in ranges.values())
        range_axes = builder.add_strip("range [km]", (0.0, top or 1.0))
        for j, (label, values) in enumerate(ranges.values()):
            builder.add_static(_stat_line(label, elapsed, values, STAT_COLORS[j % len(STAT_COLORS)], range_axes))
        _add_cursor(builder, elapsed, range_axes, (0.0, top or 1.0))
        angle_axes = builder.add_strip("sun angle [deg]", (0.0, 180.0))
        for label, color, values in angles:
            builder.add_static(_stat_line(label, elapsed, values, color, angle_axes))
        _add_cursor(builder, elapsed, angle_axes, (0.0, 180.0))

    def _states(self, label: str, states: ArrayLike) -> F64:
        arr = np.array(states, dtype=np.float64)
        expected = (self.ts.size, 6)
        if arr.shape != expected:
            raise ValueError(f"{label} must have shape {expected}, got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{label} must be finite")
        arr.setflags(write=False)
        return arr


def _stats_position(sat: _Satellite) -> F64:
    """The positions (N, 3) a satellite's stats are computed from: its truth (#49: truth, else the estimate)."""
    return sat.truth[:, :3]


# Range lines belong to a pair, not one satellite, so they take their own (grey-to-black) colours.
STAT_COLORS = ("#222222", "#777777", "#444444", "#999999")


def _stat_line(label: str, elapsed: F64, values: F64, color: str, axes: tuple[str, str]) -> go.Scatter:
    return go.Scatter(
        x=elapsed,
        y=values,
        mode="lines",
        name=label,
        line={"color": color, "width": 1.5},
        xaxis=axes[0],
        yaxis=axes[1],
        showlegend=False,
        hovertemplate=f"{label}: %{{y:.3f}}<extra></extra>",
    )


def _add_cursor(builder: FigureBuilder, elapsed: F64, axes: tuple[str, str], y_range: tuple[float, float]) -> None:
    """A vertical line at the current frame's time spanning the strip's fixed y range."""

    def update(k: int) -> TraceUpdate:
        return {"x": [float(elapsed[k])] * 2, "y": list(y_range)}

    builder.add_moving(
        go.Scatter(
            mode="lines",
            name="cursor",
            line={"color": "#888888", "width": 1, "dash": "dot"},
            xaxis=axes[0],
            yaxis=axes[1],
            showlegend=False,
            hoverinfo="skip",
        ),
        update,
    )


EARTH_COLOR = "#dfe6ee"  # pale grey-blue, so it never competes with the first satellite's blue


def _earth(n_lat: int = 37, n_lon: int = 73) -> go.Surface:
    lat = np.linspace(-np.pi / 2, np.pi / 2, n_lat)[:, None]
    lon = np.linspace(-np.pi, np.pi, n_lon)[None, :]
    return go.Surface(
        x=EARTH_RE * np.cos(lat) * np.cos(lon),
        y=EARTH_RE * np.cos(lat) * np.sin(lon),
        z=EARTH_RE * np.sin(lat) * np.ones_like(lon),
        name="Earth",
        colorscale=[[0.0, EARTH_COLOR], [1.0, EARTH_COLOR]],
        showscale=False,
        lighting={"ambient": 0.9, "diffuse": 0.2, "specular": 0.0, "roughness": 1.0},
        hoverinfo="skip",
        scene="scene",
    )


def _equator(n: int = 181) -> go.Scatter3d:
    lon = np.linspace(0.0, 2 * np.pi, n)
    return go.Scatter3d(
        x=EARTH_RE * np.cos(lon),
        y=EARTH_RE * np.sin(lon),
        z=np.zeros(n),
        mode="lines",
        name="Equator",
        line={"color": "#9aa7b4", "width": 2},
        showlegend=False,
        hoverinfo="skip",
        scene="scene",
    )
