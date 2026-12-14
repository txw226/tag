"""A manoeuvring satellite tracked by an EKF, with its manoeuvre known (a control input) or unmodelled.

One LEO satellite from the formation sim (``tag.filtering.sims.formation``) makes a ~1 m/s impulsive burn mid-arc,
between two fixes. Two copies of the same EKF filter the same fixes: one is told about the burn
(``filter(zs, us=run.controls[sat])``: propagate to the burn, add the Δv, propagate the rest), the other isn't. The
known-manoeuvre filter stays consistent through the burn. The unmodelled one keeps flying the old orbit: its in-track
error leaves the 3σ envelope, NEES jumps by two orders of magnitude and NIS rises, and with only q = 1e-11 km²/s³ of process
noise (≈ 1 mm/s² over 10 s) it takes minutes of fixes to pull the velocity back.

Errors are shown in the satellite's own RIC frame (radial, in-track, cross-track, from the true state).

Run:  uv run python examples/filtering/manoeuvre_ekf.py [--seed N] [--no-show]
Writes examples/filtering/out/manoeuvre_ekf.html.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from _plotting import band, chi2_bounds, nees, nis, rmse
from plotly.subplots import make_subplots

from tag.filtering.kalman import FilterResult
from tag.filtering.sims.formation import make_filter, simulate
from tag.propagation import Manoeuvre, Satellite, covariance_to_ric, keplerian_to_cartesian, vector_to_ric

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)  # calendar epoch of the first fix
DT = 10.0  # s, one fix every 10 s
T_MAX = 2400.0  # s, 40 min
ACCEL_PSD = 1e-11  # km^2/s^3, white-noise unmodelled accelerations (≈ 1 mm/s^2 held over 10 s)
POS_STD = 0.01  # km (10 m) per axis
VEL_STD = 0.01  # km/s (10 m/s), initial velocity uncertainty
# LEO: [a, e, i, raan, argp, M] (km, rad); period ≈ 94.6 min.
LEO = keplerian_to_cartesian([6878.0, 0.01, np.radians(51.6), 0.3, 1.0, 0.5])
SAT = Satellite("sat")
# Mostly prograde, ~1.1 m/s, 5 s into the step 900 s -> 910 s.
MANOEUVRE = Manoeuvre(905.0, [2e-4, 1e-3, -5e-4], frame="ric")

COLORS = {"known": "#2563eb", "unmodelled": "#dc2626", "R": "#2563eb", "I": "#dc2626", "C": "#16a34a", "ink": "#1f2937"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--no-show", action="store_true", help="don't open a browser")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    x0_true = LEO.copy()
    x0_true[3:] += VEL_STD * rng.standard_normal(3)  # the filter knows the velocity only roughly
    run = simulate(EPOCH, {SAT: x0_true}, DT, T_MAX, ACCEL_PSD, POS_STD, rng, manoeuvres={SAT: [MANOEUVRE]})

    zs, controls = run.measurements[SAT][1:], run.controls[SAT]
    results: dict[str, FilterResult] = {
        "known": make_filter(run, SAT, LEO[3:], VEL_STD).filter(zs, us=controls),
        "unmodelled": make_filter(run, SAT, LEO[3:], VEL_STD).filter(zs),
    }

    t, truth = run.t[1:], run.truth[SAT].eci_states[1:]
    when = np.datetime64(EPOCH.replace(tzinfo=None), "ms") + np.round(1e3 * t).astype("timedelta64[ms]")
    manoeuvre_step = int(np.flatnonzero(~np.isnan(controls[:, 0]))[0])  # filter step holding the burn
    manoeuvre_when = np.datetime64(EPOCH.replace(tzinfo=None), "ms") + np.timedelta64(round(1e3 * MANOEUVRE.t), "ms")
    H = run.model.gnss.H_jac(truth[0])
    lo6, hi6 = chi2_bounds(6, prob=0.95)
    lo3, hi3 = chi2_bounds(3, prob=0.95)

    dv = controls[manoeuvre_step, :3]
    print(f"epoch: {EPOCH:%Y-%m-%d %H:%M} UTC  steps: {len(run.t)}  arc: {run.t[-1] / 60:.0f} min")
    print(
        f"burn: {1e3 * np.linalg.norm(dv):.2f} m/s at t = {MANOEUVRE.t:.0f} s (step {manoeuvre_step}, tau = {MANOEUVRE.t % DT:g} s)"
    )
    stats = {}
    for name, res in results.items():
        e_nees = nees(truth, res.x_post, res.P_post)
        e_nis = nis(zs, res.x_prior, res.P_prior, H, run.model.gnss.R)
        err_after = res.x_post[manoeuvre_step:] - truth[manoeuvre_step:]
        stats[name] = (e_nees, e_nis)
        print(
            f"{name:>10}: after the burn, position RMSE {1e3 * rmse(err_after[:, :3]):7.1f} m, "
            f"velocity RMSE {1e3 * rmse(err_after[:, 3:]):6.3f} m/s, mean NEES {e_nees[manoeuvre_step:].mean():8.1f} "
            f"(≈ 6), mean NIS {np.nanmean(e_nis[manoeuvre_step:]):7.1f} (≈ 3)"
        )

    fig = make_subplots(
        rows=3,
        cols=2,
        specs=[[{}, {}], [{"colspan": 2}, None], [{"colspan": 2}, None]],
        subplot_titles=(
            "Manoeuvre known: RIC position error (shaded: ±3σ)",
            "Manoeuvre unmodelled: RIC position error (shaded: ±3σ)",
            "NEES per step (dashed: 95% χ²(6) bounds)",
            "NIS per step (dotted: 95% χ²(3) bounds)",
        ),
        row_heights=[0.4, 0.3, 0.3],
        vertical_spacing=0.08,
        shared_yaxes=True,
    )

    # 1. Position error in the satellite's RIC frame, with ±3σ bands from the RIC-rotated covariance
    for col, (name, res) in enumerate(results.items(), start=1):
        err = vector_to_ric(truth, res.x_post[:, :3] - truth[:, :3])
        sig = np.sqrt(np.diagonal(covariance_to_ric(truth, res.P_post[:, :3, :3]), axis1=1, axis2=2))
        for i, axis in enumerate("RIC"):
            band(fig, when, np.zeros_like(t), 1.5 * sig[:, i], COLORS[axis], f"±3σ {axis}", 1, col)  # band is ±2·
            fig.add_trace(
                go.Scatter(
                    x=when,
                    y=1e3 * err[:, i],
                    mode="lines",
                    name=f"{axis} error (m)",
                    legendgroup=axis,
                    showlegend=col == 1,
                    line={"color": COLORS[axis], "width": 1},
                ),
                row=1,
                col=col,
            )

    # 2./3. NEES and NIS for both filters, with χ² bounds
    for row, index, (lo, hi), dash in ((2, 0, (lo6, hi6), "dash"), (3, 1, (lo3, hi3), "dot")):
        for name in results:
            fig.add_trace(
                go.Scatter(
                    x=when,
                    y=stats[name][index],
                    mode="lines",
                    name=f"{('NEES', 'NIS')[index]} {name}",
                    line={"color": COLORS[name], "width": 1},
                ),
                row=row,
                col=1,
            )
        for bound in (lo, hi):
            fig.add_hline(y=bound, line={"color": COLORS["ink"], "dash": dash, "width": 1}, row=row, col=1)
        fig.update_yaxes(type="log", title_text=("NEES", "NIS")[index], row=row, col=1)

    for row, col in ((1, 1), (1, 2), (2, 1), (3, 1)):
        fig.add_vline(x=manoeuvre_when, line={"color": COLORS["ink"], "width": 1, "dash": "dashdot"}, row=row, col=col)
        fig.update_xaxes(title_text="time (UTC)", row=row, col=col)
    fig.update_yaxes(title_text="error (m)", row=1, col=1)
    fig.update_layout(
        title=f"Manoeuvre known vs unmodelled: LEO from {EPOCH:%Y-%m-%d %H:%M} UTC, "
        f"{1e3 * np.linalg.norm(dv):.1f} m/s burn at {manoeuvre_when.astype(datetime):%H:%M:%S} UTC (dash-dot line)",
        template="plotly_white",
        height=1100,
    )

    out = Path(__file__).parent / "out" / "manoeuvre_ekf.html"
    out.parent.mkdir(exist_ok=True)
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"wrote {out}")
    if not args.no_show:
        fig.show()


if __name__ == "__main__":
    main()
