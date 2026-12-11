"""The ``Scene``: a calendar epoch, one shared time grid and named satellites on it."""

from dataclasses import dataclass
from datetime import datetime
from importlib.resources import files
from os import PathLike
from typing import Literal

import numpy as np
import plotly.graph_objects as go
from numpy.typing import ArrayLike

from tag.propagation import EARTH_RE
from tag.propagation._types import F64
from tag.propagation.epoch import calendar_epoch_utc
from tag.viz._figure import FigureBuilder, frame_indices, point_at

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

    def render(self, *, max_frames: int = 1000) -> go.Figure:
        """Render the scene as a plotly figure with one animation frame per shown time.

        Frames are thinned to at most ``max_frames`` (at least 2), always keeping the first and last time; lines keep
        every time in ``ts``. Each frame updates only the moving traces, and axis ranges are fixed from the whole run.
        """
        builder = FigureBuilder(self.epoch, self.ts, frame_indices(self.ts.size, max_frames))
        self._add_inertial(builder)
        return builder.build()

    def write_html(
        self,
        path: str | PathLike[str],
        *,
        max_frames: int = 1000,
        include_plotlyjs: bool | Literal["cdn"] = True,
    ) -> None:
        """Write the rendered scene as one HTML page with the tag.viz control bar.

        Takes ``render``'s options. plotly.js is embedded by default, so the page works offline;
        ``include_plotlyjs="cdn"`` loads it from the CDN instead, for a much smaller file.
        """
        fig = self.render(max_frames=max_frames)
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

    def _states(self, label: str, states: ArrayLike) -> F64:
        arr = np.array(states, dtype=np.float64)
        expected = (self.ts.size, 6)
        if arr.shape != expected:
            raise ValueError(f"{label} must have shape {expected}, got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{label} must be finite")
        arr.setflags(write=False)
        return arr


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
