"""The ``Scene``: a calendar epoch, one shared time grid and named satellites on it."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from importlib.resources import files
from os import PathLike
from typing import Literal, TypedDict, Unpack

import numpy as np
import plotly.graph_objects as go
from numpy.typing import ArrayLike

from tag.propagation import (
    EARTH_RE,
    Ephemeris,
    covariance_to_ric,
    inter_satellite_range,
    ric_relative_position,
    sun_angle,
    sun_direction,
    vector_to_ric,
)
from tag.propagation.epoch import calendar_epoch_utc
from tag.viz._figure import FigureBuilder, StripAxes, TraceUpdate, frame_indices, point_at
from tag.viz._types import F64

# Okabe–Ito without yellow (too pale on white), assigned in the order satellites are added, cycling.
PALETTE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")
VIRTUAL_CHIEF_COLOR = "#555555"  # neutral dark grey, never a palette colour
BUBBLE_OPACITY = 0.2  # translucent, so markers inside stay visible
# Range lines belong to a pair, not one satellite, so they take their own (grey-to-black) colours.
STAT_COLORS = ("#222222", "#777777", "#444444", "#999999")
# Line dashes that tell stat lines of one colour apart: a sun-angle line takes its observer's colour and its target's
# dash; range lines cycle through STAT_COLORS, then through these.
STAT_DASHES = ("solid", "dash", "dot", "dashdot", "longdash", "longdashdot")
SUN_COLOR = "#B8860B"  # dark goldenrod: reads as the Sun without matching the palette's orange
SUN_META = "tag-viz-sun"  # the Sun trace's meta; control_bar.js finds it through layout.meta["tag_viz"]["sun_trace"]

# RIC components (R, I, C) in plot order: x = I, y = C, z = R.
_RIC_AXES = [1, 2, 0]
EARTH_COLOR = "#dfe6ee"  # pale grey-blue, so it never competes with the first satellite's blue


class RenderOptions(TypedDict, total=False):
    """``Scene.render``'s keyword options, which ``Scene.write_html`` forwards; documented on ``render``."""

    sigma: float
    show_sun: bool
    observations: Sequence[tuple[str, str]] | None
    plots: bool
    max_frames: int


@dataclass(frozen=True)
class _Satellite:
    """A satellite or virtual chief in the scene, with the states the scene draws for it.

    Unlike `tag.propagation.Satellite` (identity only), this record holds states: tag.viz is a one-off
    post-processing call, so keeping them together here is deliberate.
    """

    name: str
    truth: F64 | None  # (N, 6) ECI states
    color: str
    virtual: bool = False  # a virtual chief: a reference orbit no satellite occupies
    estimate: F64 | None = None  # (N, 6) ECI states, all-NaN rows where there is no estimate yet
    covariance: F64 | None = None  # (N, 6, 6), all-NaN rows where the estimate is
    show_covariance: bool = False

    @property
    def states(self) -> F64:
        """The satellite's best-known ECI states: truth when it has one, else its estimate (NaN rows where none)."""
        states = self.truth if self.truth is not None else self.estimate
        assert states is not None  # add() requires one of them
        return states

    def markers(self) -> list[tuple[F64, str]]:
        """(states, marker symbol) for each marker drawn: truth filled, estimate open."""
        pairs = [(self.truth, _symbol(True)), (self.estimate, _symbol(False))]
        return [(states, symbol) for states, symbol in pairs if states is not None]


class Scene:
    """Named satellites on one time grid, rendered as a playable plotly figure.

    ``epoch`` is the calendar epoch (a timezone-aware ``datetime``) and ``ts`` (N,) the offsets from it in seconds,
    finite and strictly increasing. Every array added later has one row per time in ``ts``.
    """

    def __init__(self, epoch: datetime, ts: ArrayLike) -> None:
        self.epoch = calendar_epoch_utc(epoch)
        ts_arr = np.array(ts, dtype=np.float64)
        # An ephemeris with no states checks the grid as every ephemeris does (1-D, finite, strictly increasing).
        self.ts: F64 = Ephemeris(self.epoch, ts_arr, np.full((ts_arr.size, 6), np.nan)).ts
        if self.ts.size == 0:
            raise ValueError("ts must not be empty")
        self._satellites: list[_Satellite] = []

    def add(
        self,
        name: str,
        *,
        truth: ArrayLike | None = None,
        estimate: ArrayLike | None = None,
        covariance: ArrayLike | None = None,
        color: str | None = None,
        show_covariance: bool = False,
    ) -> None:
        """Add a satellite under a unique ``name`` with its truth and/or estimated ECI states, each (N, 6).

        At least one of ``truth`` and ``estimate`` is required. An all-NaN ``estimate`` row means no estimate at that
        time (e.g. before a filter's first update). ``covariance`` (N, 6, 6) is the estimate's ECI covariance, all NaN
        exactly where the estimate is; ``show_covariance`` draws its position ellipsoid as a bubble in the RIC view.
        ``color`` is any CSS colour; by default satellites take the palette colours in the order added.
        """
        self._check_new_name(name, "satellite")
        if truth is None and estimate is None:
            raise ValueError(f"satellite {name!r} needs a truth or estimate")
        if covariance is not None and estimate is None:
            raise ValueError(f"satellite {name!r}: a covariance needs an estimate")
        if show_covariance and covariance is None:
            raise ValueError(f"satellite {name!r}: show_covariance needs a covariance")
        truth_arr = None if truth is None else self._ephemeris(f"satellite {name!r} truth", truth).eci_states
        est_arr, cov_arr = None, None
        if estimate is not None:
            est = self._ephemeris(f"satellite {name!r} estimate", estimate, covariance, every_row=False)
            est_arr, cov_arr = est.eci_states, est.covariances
        n_colored = sum(not sat.virtual for sat in self._satellites)
        self._satellites.append(
            _Satellite(
                name,
                truth_arr,
                color or PALETTE[n_colored % len(PALETTE)],
                estimate=est_arr,
                covariance=cov_arr,
                show_covariance=show_covariance,
            )
        )

    def add_virtual_chief(self, name: str, states: ArrayLike) -> None:
        """Add a virtual chief: a reference orbit ``states`` (N, 6) that no satellite occupies, for ``render(chief=)``.

        It is drawn in neutral dark grey: a dashed orbit line in the inertial view and a grey marker in the RIC view.
        Names are unique across satellites and virtual chiefs.
        """
        self._check_new_name(name, "virtual chief")
        vc_states = self._ephemeris(f"virtual chief {name!r} states", states).eci_states
        self._satellites.append(_Satellite(name, vc_states, VIRTUAL_CHIEF_COLOR, virtual=True))

    def render(
        self,
        chief: str | None = None,
        *,
        sigma: float = 1.0,
        show_sun: bool = True,
        observations: Sequence[tuple[str, str]] | None = None,
        plots: bool = True,
        max_frames: int = 1000,
    ) -> go.Figure:
        """Render the scene as a plotly figure with one animation frame per shown time.

        ``chief`` names a satellite or virtual chief; the figure then adds a RIC view about it beside the inertial one,
        with every other satellite and virtual chief drawn relative to it and a Sun vector from the origin, which
        ``show_sun`` sets visible or hidden at the start (the page has a toggle). Satellites added with
        ``show_covariance=True`` get a translucent covariance bubble there: their estimate's position ellipsoid in the
        chief's RIC axes, with semi-axes ``sigma`` times the square roots of the covariance's eigenvalues.

        Frames are thinned to at most ``max_frames`` (at least 2), always keeping the first and last time; lines keep
        every time in ``ts``. Each frame updates only the moving traces, and axis ranges are fixed from the whole run.

        ``observations`` are (observer, target) satellite-name pairs, by default every ordered pair of satellites. Below
        the 3D views, a range strip has one line per unordered pair and a sun-angle strip (degrees) one per
        observation, each with a time cursor; the readout always shows every stat's value at the current frame.
        ``plots=False`` drops the strips and keeps the readout.
        """
        if chief is not None:
            self._by_name(chief)
        if not (np.isfinite(sigma) and sigma > 0.0):
            raise ValueError(f"sigma must be positive and finite, got {sigma}")
        pairs = self._observations(observations)
        builder = FigureBuilder(self.epoch, self.ts, frame_indices(self.ts.size, max_frames))
        self._add_inertial(builder)
        if chief is not None:
            self._add_ric(builder, chief, sigma, show_sun)
        self._add_stats(builder, pairs, plots=plots)
        return builder.build()

    def write_html(
        self,
        path: str | PathLike[str],
        chief: str | None = None,
        *,
        include_plotlyjs: bool | Literal["cdn"] = True,
        **options: Unpack[RenderOptions],
    ) -> None:
        """Write the rendered scene as one HTML page with the tag.viz control bar.

        Takes ``render``'s ``chief`` and keyword ``options`` (``RenderOptions``). plotly.js is embedded by default, so
        the page works offline; ``include_plotlyjs="cdn"`` loads it from the CDN instead, for a much smaller file.
        """
        fig = self.render(chief, **options)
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
            r = sat.states[:, :3]
            builder.contain(scene, r)
            builder.add_static(_orbit_line(sat, scene, r))
            for states, symbol in sat.markers():
                builder.add_moving(_marker(sat, scene, symbol), point_at(states[:, :3]))

    def _observations(self, observations: Sequence[tuple[str, str]] | None) -> list[tuple[_Satellite, _Satellite]]:
        """The (observer, target) satellites; by default every ordered pair of satellites (never a virtual chief)."""
        satellites = [sat for sat in self._satellites if not sat.virtual]
        if observations is None:
            return [(a, b) for a in satellites for b in satellites if a is not b]
        by_name = {sat.name: sat for sat in satellites}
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
                ranges[key] = label, inter_satellite_range(observer.states[:, :3], target.states[:, :3])
        sun = sun_direction(self.epoch, self.ts)
        satellites = [sat for sat in self._satellites if not sat.virtual]
        angles = [
            (
                f"{observer.name}→{target.name}",
                observer.color,
                STAT_DASHES[satellites.index(target) % len(STAT_DASHES)],
                np.degrees(sun_angle(observer.states[:, :3], target.states[:, :3], sun)),
            )
            for observer, target in pairs
        ]
        for label, values in ranges.values():
            builder.add_readout(f"range {label}", [_reading(v, ".3f", " km") for v in values])
        for label, _, _, values in angles:
            builder.add_readout(f"sun angle {label}", [_reading(v, ".2f", "°") for v in values])
        if not plots:
            return
        elapsed = self.ts - self.ts[0]
        finite = np.concatenate([values[np.isfinite(values)] for _, values in ranges.values()])
        range_y = (0.0, (1.05 * float(finite.max()) if finite.size else 0.0) or 1.0)
        range_axes = builder.add_strip("range [km]", range_y)
        n_colors = len(STAT_COLORS)
        for j, (label, values) in enumerate(ranges.values()):
            dash = STAT_DASHES[(j // n_colors) % len(STAT_DASHES)]
            builder.add_static(_stat_line(label, elapsed, values, STAT_COLORS[j % n_colors], dash, range_axes))
        _add_cursor(builder, elapsed, range_axes, range_y)
        angle_axes = builder.add_strip("sun angle [deg]", (0.0, 180.0))
        for label, color, dash, values in angles:
            builder.add_static(_stat_line(label, elapsed, values, color, dash, angle_axes))
        _add_cursor(builder, elapsed, angle_axes, (0.0, 180.0))

    def _add_ric(self, builder: FigureBuilder, chief_name: str, sigma: float, show_sun: bool) -> None:
        """The RIC view about the chief: x = I, y = C, z = R, so radial points up."""
        scene = "scene2"
        chief = self._by_name(chief_name)
        builder.add_scene(
            scene, f"RIC about {chief.name}", ("I (in-track) [km]", "C (cross-track) [km]", "R (radial) [km]")
        )
        origin = np.zeros((1, 3))
        builder.contain(scene, origin)
        extent = 0.0  # the farthest any relative position gets from the chief
        builder.add_static(
            go.Scatter3d(
                x=origin[:, 0],
                y=origin[:, 1],
                z=origin[:, 2],
                mode="markers",
                name=chief.name,
                legendgroup=chief.name,
                showlegend=False,
                marker={"color": chief.color, "size": 6, "symbol": _symbol(chief.truth is not None)},
                scene=scene,
            )
        )
        frame = chief.states  # the chief's truth, else its estimate, defines the RIC axes
        for sat in self._satellites:
            if sat is not chief:
                rel = ric_relative_position(frame, sat.states[:, :3])[:, _RIC_AXES]
                builder.add_static(_orbit_line(sat, scene, rel, showlegend=False))
            # Every marker except whichever states define the frame (the chief's own sit at the origin): for a chief
            # with truth and estimate, its open marker shows the estimate's offset from its truth.
            for states, symbol in sat.markers():
                if states is frame:
                    continue
                rel_marker = ric_relative_position(frame, states[:, :3])[:, _RIC_AXES]
                builder.contain(scene, rel_marker)
                extent = max(extent, _farthest(rel_marker))
                builder.add_moving(_marker(sat, scene, symbol), point_at(rel_marker))
            if sat.show_covariance:
                extent = max(extent, self._add_bubble(builder, scene, sat, frame, sigma))
        # The Sun vector: the Sun's direction in the chief's RIC axes at every time, as long as the farthest relative
        # position (1 km when nothing else is drawn) so it is neither lost nor dominant. The page's Sun toggle finds
        # it by its meta tag, which the figure's page meta names.
        tips = (extent or 1.0) * vector_to_ric(frame, sun_direction(self.epoch, self.ts))[:, _RIC_AXES]
        builder.contain(scene, tips)

        def sun_at(k: int) -> dict[str, list[float]]:
            return {"x": [0.0, tips[k, 0]], "y": [0.0, tips[k, 1]], "z": [0.0, tips[k, 2]]}

        builder.page_meta["sun_trace"] = SUN_META
        builder.add_moving(
            go.Scatter3d(
                mode="lines",
                name="Sun",
                line={"color": SUN_COLOR, "width": 6},
                visible=show_sun,
                meta=SUN_META,
                hoverinfo="skip",
                scene=scene,
            ),
            sun_at,
        )

    def _add_bubble(self, builder: FigureBuilder, scene: str, sat: _Satellite, frame: F64, sigma: float) -> float:
        """The covariance bubble: the estimate's position ellipsoid in the frame's RIC axes, scaled by ``sigma``.

        A fixed triangulated unit sphere is mapped through sigma · V · diag(√λ) (P = V diag(λ) Vᵀ in plot axes) onto
        the estimate's relative position, so frames resend only the vertices. Returns its farthest reach.
        """
        assert sat.estimate is not None and sat.covariance is not None  # add() enforces it
        centre = ric_relative_position(frame, sat.estimate[:, :3])[:, _RIC_AXES]
        p = covariance_to_ric(frame, sat.covariance[:, :3, :3])[:, _RIC_AXES][:, :, _RIC_AXES]
        drawn = np.all(np.isfinite(centre), axis=1) & np.all(np.isfinite(p), axis=(1, 2))
        lam, vec = np.linalg.eigh(np.where(drawn[:, None, None], p, np.eye(3)))
        axes = sigma * vec * np.sqrt(np.clip(lam, 0.0, None))[:, None, :]  # columns: the semi-axis vectors
        # The ellipsoid's bounding box per time: centre ± sigma √diag(P).
        half = sigma * np.sqrt(np.clip(np.diagonal(p, axis1=1, axis2=2), 0.0, None))
        builder.contain(scene, (centre + half)[drawn])
        builder.contain(scene, (centre - half)[drawn])
        reach = np.linalg.norm(centre, axis=1) + np.sqrt(np.sum(axes**2, axis=1)).max(axis=1)
        unit, triangles = _unit_sphere()

        def vertices_at(k: int) -> TraceUpdate:
            if not drawn[k]:
                return {"x": [], "y": [], "z": []}
            v = centre[k] + unit @ axes[k].T
            return {"x": v[:, 0], "y": v[:, 1], "z": v[:, 2]}

        builder.add_moving(
            go.Mesh3d(
                i=triangles[:, 0],
                j=triangles[:, 1],
                k=triangles[:, 2],
                name=sat.name,
                legendgroup=sat.name,
                showlegend=False,
                color=sat.color,
                opacity=BUBBLE_OPACITY,
                hoverinfo="skip",
                scene=scene,
            ),
            vertices_at,
        )
        return float(reach[drawn].max()) if drawn.any() else 0.0

    def _check_new_name(self, name: str, kind: str) -> None:
        """Like ``Satellite``'s: a non-``str`` name is a ``TypeError``, an empty one a ``ValueError``; and unique."""
        if not isinstance(name, str):
            raise TypeError(f"{kind} name must be a str, got {type(name).__name__}")
        if not name:
            raise ValueError(f"{kind} name must be a non-empty str")
        if any(sat.name == name for sat in self._satellites):
            raise ValueError(f"a satellite or virtual chief named {name!r} is already in the scene")

    def _by_name(self, name: str) -> _Satellite:
        for sat in self._satellites:
            if sat.name == name:
                return sat
        raise ValueError(f"no satellite or virtual chief named {name!r} in the scene")

    def _ephemeris(
        self, what: str, states: ArrayLike, covariance: ArrayLike | None = None, *, every_row: bool = True
    ) -> Ephemeris:
        """``states`` (and ``covariance``) on the scene's grid, validated as an ``Ephemeris``; errors start ``what``.

        With ``every_row`` (truth, virtual chiefs) an all-NaN "no state" row is rejected too.
        """
        try:
            eph = Ephemeris(self.epoch, self.ts, states, covariance)
        except ValueError as e:
            raise ValueError(f"{what}: {e}") from None
        missing = np.isnan(eph.eci_states).all(axis=1)
        if every_row and missing.any():
            raise ValueError(f"{what}: state row {int(np.argmax(missing))} must be finite (it needs every state)")
        return eph


def _reading(value: float, spec: str, unit: str) -> str:
    """A readout value, or an em dash where it is NaN (no position yet, e.g. before an estimate's first update)."""
    return f"{value:{spec}}{unit}" if np.isfinite(value) else "—"


def _stat_line(label: str, elapsed: F64, values: F64, color: str, dash: str, axes: StripAxes) -> go.Scatter:
    """A stat's full-run line, named ``label`` in its strip's legend."""
    return go.Scatter(
        x=elapsed,
        y=values,
        mode="lines",
        name=label,
        line={"color": color, "width": 1.5, "dash": dash},
        xaxis=axes.xaxis,
        yaxis=axes.yaxis,
        legend=axes.legend,
        showlegend=True,
        hovertemplate=f"{label}: %{{y:.3f}}<extra></extra>",
    )


def _add_cursor(builder: FigureBuilder, elapsed: F64, axes: StripAxes, y_range: tuple[float, float]) -> None:
    """A vertical line at the current frame's time spanning the strip's fixed y range."""

    def update(k: int) -> TraceUpdate:
        return {"x": [float(elapsed[k])] * 2, "y": list(y_range)}

    builder.add_moving(
        go.Scatter(
            mode="lines",
            name="cursor",
            line={"color": "#888888", "width": 1, "dash": "dot"},
            xaxis=axes.xaxis,
            yaxis=axes.yaxis,
            showlegend=False,
            hoverinfo="skip",
        ),
        update,
    )


def _symbol(truth: bool) -> str:
    return "circle" if truth else "circle-open"


def _orbit_line(sat: _Satellite, scene: str, points: F64, *, showlegend: bool = True) -> go.Scatter3d:
    """The satellite's path through ``points`` (N, 3) at full resolution: dashed for a virtual chief."""
    return go.Scatter3d(
        x=points[:, 0],
        y=points[:, 1],
        z=points[:, 2],
        mode="lines",
        name=sat.name,
        legendgroup=sat.name,
        showlegend=showlegend,
        line={"color": sat.color, "width": 2, "dash": "dash" if sat.virtual else "solid"},
        scene=scene,
        hoverinfo="skip",
    )


def _marker(sat: _Satellite, scene: str, symbol: str) -> go.Scatter3d:
    return go.Scatter3d(
        mode="markers",
        name=sat.name,
        legendgroup=sat.name,
        showlegend=False,
        marker={"color": sat.color, "size": 5, "symbol": symbol},
        scene=scene,
    )


def _unit_sphere(n_lat: int = 11, n_lon: int = 24) -> tuple[F64, np.ndarray]:
    """Vertices (V, 3) and triangles (T, 3) of a unit UV sphere.

    The poles, the equator and longitudes 0°, 90°, 180°, 270° are vertices, so ±x, ±y, ±z are on it: mapped onto an
    ellipsoid, the extreme vertices are exactly its semi-axes.
    """
    lat = np.linspace(-np.pi / 2, np.pi / 2, n_lat)[1:-1, None]
    lon = np.linspace(0.0, 2 * np.pi, n_lon, endpoint=False)[None, :]
    rings = np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat) * np.ones_like(lon)], axis=-1
    ).reshape(-1, 3)
    vertices = np.vstack([[0.0, 0.0, -1.0], rings, [0.0, 0.0, 1.0]])
    south, north, n_rings = 0, len(vertices) - 1, n_lat - 2

    def at(ring: int, j: int) -> int:
        return 1 + ring * n_lon + j % n_lon

    triangles = []
    for j in range(n_lon):
        triangles.append((south, at(0, j + 1), at(0, j)))
        triangles.append((north, at(n_rings - 1, j), at(n_rings - 1, j + 1)))
        for ring in range(n_rings - 1):
            triangles.append((at(ring, j), at(ring, j + 1), at(ring + 1, j + 1)))
            triangles.append((at(ring, j), at(ring + 1, j + 1), at(ring + 1, j)))
    return vertices, np.array(triangles, dtype=np.int64)


def _farthest(points: F64) -> float:
    """The largest distance of any finite point from the origin, 0 when there are none."""
    norms = np.linalg.norm(points, axis=-1)
    norms = norms[np.isfinite(norms)]
    return float(norms.max()) if norms.size else 0.0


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
