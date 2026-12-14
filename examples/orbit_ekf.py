"""Orbit determination: track a LEO satellite from noisy 3D position fixes with an EKF, on the mission loop.

One satellite flies in the mission's world (two-body truth plus white-noise acceleration), its GNSS receiver giving a
fix every 10 s. Its flight software runs its own EKF (two-body transition, closed-form state transition matrix as the
Jacobian), started from the initial knowledge the world draws from the truth at t = 0 (10 m and 10 m/s per axis).
One fix is planted as a corrupt measurement, reported in metres instead of km: the update it gives leaves a hyperbolic
orbit, which the filter's ``accept_posterior`` hook rejects (a rejected update), so the filter keeps its prior and
carries on instead of failing at the next predict.

The mission starts at the calendar epoch 2026-12-11 12:00 UTC; times are shown in UTC.

Run:  uv run python examples/orbit_ekf.py [--seed N] [--outlier-step K] [--no-show]
Writes examples/out/orbit_ekf.html.
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from tag.filtering.models import make_orbit_model
from tag.mission import GnssSensor, Mission, OpenLoopFlightSoftware, Scenario
from tag.propagation import EARTH_MU, Satellite, TwoBodyOrbit, keplerian_to_cartesian

# The shared plotting helpers live with the filtering examples.
sys.path.insert(0, str(Path(__file__).parent / "filtering"))
from _plotting import band, chi2_bounds, nees, rmse

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)  # calendar epoch of the mission (t = 0)
DT = 10.0  # s: base tick, one fix every 10 s, and the flight software wakes at each
ACCEL_PSD = 1e-11  # km^2/s^3, white-noise unmodelled accelerations (≈ 1 mm/s^2 held over 10 s)
POS_STD = 0.01  # km (10 m) per axis
VEL_STD = 0.01  # km/s (10 m/s), initial velocity uncertainty
SAT = Satellite("leo")
# LEO: [a, e, i, raan, argp, M] (km, rad); period ≈ 94.6 min.
LEO = keplerian_to_cartesian([6878.0, 0.01, np.radians(51.6), 0.3, 1.0, 0.5])


class CorruptibleGnss:
    """The world's GNSS receiver, wrapped: the fix at tick ``corrupt_tick`` (None for none) is reported in metres
    instead of km, and every fix is kept in ``fixes`` for the plots. With the period one base tick, the world's n-th
    call is tick n."""

    def __init__(self, inner: GnssSensor, corrupt_tick: int | None) -> None:
        self.inner, self.corrupt_tick = inner, corrupt_tick
        self.name, self.observer, self.target, self.period = inner.name, inner.observer, inner.target, inner.period
        self.fixes: list[np.ndarray] = []

    def measure(self, observer_state: np.ndarray, target_state: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        z = self.inner.measure(observer_state, target_state, rng)
        if len(self.fixes) + 1 == self.corrupt_tick:
            z = 1000.0 * z
        self.fixes.append(z)
        return z


COLORS = {"truth": "#1f2937", "meas": "#9ca3af", "kf": "#2563eb", "x": "#2563eb", "y": "#dc2626", "z": "#16a34a"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--outlier-step", type=int, default=300, help="tick of the corrupt fix (t = 10 K s); -1 for none"
    )
    parser.add_argument("--no-show", action="store_true", help="don't open a browser")
    args = parser.parse_args()

    period = 2 * np.pi * np.sqrt(6878.0**3 / EARTH_MU)
    gnss = GnssSensor("gnss", SAT, period=DT, std=POS_STD)
    receiver = CorruptibleGnss(gnss, args.outlier_step if args.outlier_step >= 0 else None)
    scenario = Scenario(
        epoch=EPOCH,
        base_tick=DT,
        t_max=DT * round(period / DT),  # one orbit, a whole number of ticks
        initial_states={SAT: LEO},
        accel_psd=ACCEL_PSD,
        sensors=(receiver,),
        # The flight software knows its position to POS_STD and its velocity only roughly, to VEL_STD per axis.
        initial_knowledge={(SAT, SAT): np.diag([POS_STD**2] * 3 + [VEL_STD**2] * 3)},
    )
    fsw = OpenLoopFlightSoftware(SAT, DT, make_orbit_model(DT, ACCEL_PSD, POS_STD), {"gnss": gnss.assumed_model()})
    log = Mission(scenario, [fsw], np.random.default_rng(args.seed)).run()

    # Every row after t = 0 has a wake; t = 0 has only the initial knowledge, which the log doesn't hold.
    t, truth = log.t[1:], log.truth[SAT].eci_states[1:]
    zs = np.array(receiver.fixes)
    # UTC times for the axes (naive datetime64, which plotly draws as given).
    when = np.datetime64(EPOCH.replace(tzinfo=None), "ms") + np.round(1e3 * t).astype("timedelta64[ms]")
    estimate = log.estimates[(SAT, SAT)]
    assert estimate.covariances is not None  # an estimate's ephemeris always has them
    est, P = estimate.eci_states[1:], estimate.covariances[1:]
    sig = np.sqrt(np.diagonal(P, axis1=1, axis2=2))
    err = est - truth
    stats = log.filters[(SAT, SAT)]
    rejected = np.round(stats.t[stats.rejected] / DT).astype(int) - 1  # row of t[] (tick - 1)
    good = np.ones(len(t), dtype=bool)
    good[rejected] = False

    # Never-updated reference: the first estimate propagated by two-body alone.
    open_loop = TwoBodyOrbit(est[0]).propagate_many(t - t[0])
    e_nees = nees(truth, est, P)
    lo, hi = chi2_bounds(6, prob=0.95)
    print(f"epoch: {EPOCH:%Y-%m-%d %H:%M} UTC  ticks: {len(log.t)}  arc: {log.t[-1] / 60:.1f} min (one orbit)")
    print(
        f"position RMSE  fixes: {1e3 * rmse(zs[good] - truth[good, :3]):.1f} m   "
        f"EKF: {1e3 * rmse(err[:, :3]):.1f} m   open-loop two-body: {1e3 * rmse(open_loop[:, :3] - truth[:, :3]):.0f} m"
    )
    print(f"velocity RMSE  EKF: {1e3 * rmse(err[:, 3:]):.2f} m/s (initial knowledge {1e3 * VEL_STD:.0f} m/s/axis)")
    print(f"rejected updates at ticks {(rejected + 1).tolist()}; mean NEES {e_nees.mean():.2f} (≈ 6 when consistent)")

    fig = make_subplots(
        rows=3,
        cols=2,
        specs=[[{"type": "scene", "colspan": 2}, None], [{}, {}], [{"colspan": 2}, None]],
        subplot_titles=(
            "Orbit (km)",
            "Position error (shaded: ±2σ)",
            "Velocity error (shaded: ±2σ)",
            "NEES per step (dashed: 95% χ²(6) bounds; × rejected update)",
        ),
        row_heights=[0.45, 0.3, 0.25],
        vertical_spacing=0.07,
    )

    # 1. Orbit in 3D: truth, every 10th fix, estimate
    fig.add_trace(
        go.Scatter3d(
            x=truth[:, 0], y=truth[:, 1], z=truth[:, 2], mode="lines", name="truth", line={"color": COLORS["truth"]}
        ),
        row=1,
        col=1,
    )
    sub = np.flatnonzero(good)[::10]
    fig.add_trace(
        go.Scatter3d(
            x=zs[sub, 0],
            y=zs[sub, 1],
            z=zs[sub, 2],
            mode="markers",
            name="fixes (every 10th)",
            marker={"color": COLORS["meas"], "size": 2},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter3d(
            x=est[:, 0],
            y=est[:, 1],
            z=est[:, 2],
            mode="lines",
            name="EKF estimate",
            line={"color": COLORS["kf"], "dash": "dash"},
        ),
        row=1,
        col=1,
    )

    # 2./3. Position and velocity errors in m and m/s, with ±2σ bands
    for offset, col, unit in ((0, 1, "m"), (3, 2, "m/s")):
        for i, axis in enumerate("xyz"):
            color = COLORS[axis]
            band(fig, when, np.zeros_like(t), 1e3 * sig[:, offset + i], color, f"±2σ {axis}", 2, col)
            fig.add_trace(
                go.Scatter(
                    x=when,
                    y=1e3 * err[:, offset + i],
                    mode="lines",
                    name=f"{'' if offset == 0 else 'v'}{axis} error ({unit})",
                    line={"color": color, "width": 1},
                ),
                row=2,
                col=col,
            )

    # 4. NEES with χ² bounds and the rejected update(s)
    fig.add_trace(
        go.Scatter(x=when, y=e_nees, mode="lines", name="NEES", line={"color": COLORS["kf"], "width": 1}), row=3, col=1
    )
    for bound in (lo, hi):  # traces, not add_hline, which fails on a figure with a 3D scene
        fig.add_trace(
            go.Scatter(
                x=when[[0, -1]],
                y=[bound, bound],
                mode="lines",
                line={"color": COLORS["truth"], "dash": "dash", "width": 1},
                hoverinfo="skip",
                showlegend=False,
            ),
            row=3,
            col=1,
        )
    fig.add_trace(
        go.Scatter(
            x=when[rejected],
            y=e_nees[rejected],
            mode="markers",
            name="rejected update",
            marker={"color": COLORS["y"], "size": 10, "symbol": "x"},
        ),
        row=3,
        col=1,
    )

    fig.update_xaxes(title_text="time (UTC)", row=2, col=1)
    fig.update_yaxes(title_text="error (m)", row=2, col=1)
    fig.update_xaxes(title_text="time (UTC)", row=2, col=2)
    fig.update_yaxes(title_text="error (m/s)", row=2, col=2)
    fig.update_xaxes(title_text="time (UTC)", row=3, col=1)
    fig.update_yaxes(title_text="NEES", type="log", row=3, col=1)
    fig.update_scenes(aspectmode="data")
    fig.update_layout(
        title=f"Orbit determination EKF: LEO from {EPOCH:%Y-%m-%d %H:%M} UTC, 3D fixes ({1e3 * POS_STD:.0f} m). "
        f"Position RMSE {1e3 * rmse(zs[good] - truth[good, :3]):.1f} m → {1e3 * rmse(err[:, :3]):.1f} m",
        template="plotly_white",
        height=1300,
    )

    out = Path(__file__).parent / "out" / "orbit_ekf.html"
    out.parent.mkdir(exist_ok=True)
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"wrote {out}")
    if not args.no_show:
        fig.show()


if __name__ == "__main__":
    main()
