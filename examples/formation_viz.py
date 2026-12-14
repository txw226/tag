"""Formation showcase for tag.viz: a manoeuvring chief, its virtual chief and an EKF-tracked deputy.

Both satellites come from the formation sim (``tag.filtering.sims.formation``). A chief on a near-circular LEO makes a
small in-track (prograde) manoeuvre a third of the way through the run. Its virtual chief, the two-body orbit of its
initial state, is the RIC chief, so the chief is seen leaving the origin after the burn: it rises and drifts behind. A
deputy flies a drift-free relative orbit about a km away (same semi-major axis, slightly different e, RAAN and mean
anomaly) and is tracked by the orbit EKF from coarse 3D fixes; its covariance bubble (``--sigma``) shrinks as the
filter converges. Both satellites feel the same small unmodelled accelerations.
It writes two pages: the ECI page (the orbits about the Earth) and the RIC page about the virtual chief (C vs R,
C vs I, the 3D RIC view and R vs I, with the Sun toggle), with the deputy→chief sun angle and the deputy–chief range
as strips below the grid and in the readout.

The run starts at the calendar epoch 2026-12-11 12:00 UTC.

Run:  uv run python examples/formation_viz.py [--seed N] [--sigma S] [--no-show]
Writes examples/out/formation_viz_eci.html and formation_viz_ric.html (plotly.js embedded, so they work offline).
"""

from __future__ import annotations

import argparse
import webbrowser
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from tag.filtering.sims.formation import make_filter, simulate
from tag.propagation import EARTH_MU, Manoeuvre, Satellite, keplerian_to_cartesian, ric_relative_position
from tag.viz import Scene

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)  # calendar epoch of the first grid time
DT = 10.0  # s, grid step
A = 6878.0  # km, semi-major axis (period ≈ 94.6 min)
ORBITS = 1.5  # run length in periods
MANOEUVRE_AT = 1.0 / 3.0  # fraction of the run at which the chief burns
DV = 0.1e-3  # km/s (0.1 m/s) prograde
ACCEL_PSD = 1e-13  # km^2/s^3, white-noise unmodelled accelerations (≈ 0.1 mm/s^2 held over 10 s)
POS_STD = 0.2  # km (200 m) per axis
FIX_EVERY = 12  # one fix every 2 min
VEL_STD = 2e-3  # km/s (2 m/s), the filter's initial velocity uncertainty
# [a, e, i, raan, argp, M] (km, rad): the deputy differs from the chief only in e, RAAN and M (same a, so no drift).
CHIEF = keplerian_to_cartesian([A, 0.001, np.radians(51.6), 0.3, 1.0, 0.5])
DEPUTY = keplerian_to_cartesian([A, 0.0011, np.radians(51.6), 0.30005, 1.0, 0.4999])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--sigma", type=float, default=3.0, help="covariance bubble size in standard deviations")
    parser.add_argument("--no-show", action="store_true", help="don't open a browser")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    chief, deputy = Satellite("chief"), Satellite("deputy")
    period = 2 * np.pi * np.sqrt(A**3 / EARTH_MU)
    t_max = ORBITS * period
    t_manoeuvre = DT * round(MANOEUVRE_AT * t_max / DT)  # on a grid time, so that row is post-burn
    run = simulate(
        EPOCH,
        {chief: CHIEF, deputy: DEPUTY},
        DT,
        t_max,
        ACCEL_PSD,
        POS_STD,
        rng,
        manoeuvres={chief: [Manoeuvre(t_manoeuvre, [0.0, DV, 0.0], frame="ric")]},
        gnss_every=FIX_EVERY,
    )
    ts = run.t
    chief_states, virtual = run.truth[chief].eci_states, run.virtual_chief(chief).eci_states

    # The deputy's EKF starts from its first fix, so its estimate is NaN ("no estimate yet") at the first grid time.
    guess = DEPUTY[3:] + VEL_STD * rng.standard_normal(3)  # the filter knows the velocity only roughly
    result = make_filter(run, deputy, velocity_guess=guess, velocity_std=VEL_STD).filter(run.measurements[deputy][1:])
    deputy_truth = run.truth[deputy].eci_states
    estimate = np.vstack([np.full((1, 6), np.nan), result.x_post])
    covariance = np.concatenate([np.full((1, 6, 6), np.nan), result.P_post])

    scene = Scene(EPOCH, ts)
    scene.add("deputy", truth=deputy_truth, estimate=estimate, covariance=covariance, show_covariance=True)
    scene.add("chief", truth=chief_states)
    scene.add_virtual_chief("virtual chief", virtual)

    err = 1e3 * np.linalg.norm(result.x_post[:, :3] - deputy_truth[1:, :3], axis=1)
    rss_sigma = 1e3 * np.sqrt(np.trace(result.P_post[:, :3, :3], axis1=1, axis2=2))
    late_rms = np.sqrt(np.mean(err[err.size // 2 :] ** 2))
    away = np.linalg.norm(ric_relative_position(virtual, chief_states[:, :3]), axis=1)
    print(f"epoch: {EPOCH:%Y-%m-%d %H:%M} UTC  steps: {ts.size}  arc: {ts[-1] / 60:.1f} min ({ORBITS} orbits)")
    print(
        f"chief burn: {1e3 * DV:.1f} m/s in-track at t = {t_manoeuvre:.0f} s; "
        f"{away[-1]:.2f} km from its virtual chief at the end"
    )
    print(
        f"deputy position error  final: {err[-1]:.0f} m  RMS over the second half: {late_rms:.0f} m  "
        f"(RSS 1σ: {rss_sigma[0]:.0f} m at the first update, {rss_sigma[-1]:.0f} m at the end)"
    )

    out = Path(__file__).parent / "out"
    out.mkdir(exist_ok=True)
    eci, ric = out / "formation_viz_eci.html", out / "formation_viz_ric.html"
    scene.write_eci_html(eci)
    scene.write_ric_html(ric, "virtual chief", sigma=args.sigma, observations=[("deputy", "chief")])
    for page in (eci, ric):
        print(f"wrote {page}")
        if not args.no_show:
            webbrowser.open(page.as_uri())


if __name__ == "__main__":
    main()
