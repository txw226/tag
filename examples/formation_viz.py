"""Formation showcase for tag.viz: a manoeuvring chief, its virtual chief and an EKF-tracked deputy.

Both satellites fly in the mission simulation (``tag.mission``), each with its own flight software running an orbit
EKF on itself from coarse 3D GNSS fixes. A chief on a near-circular LEO makes a small in-track (prograde) manoeuvre a
third of the way through the run, pointed onboard with its own estimate. Its virtual chief, the two-body orbit of its
initial state, is the RIC chief, so the chief is seen leaving the origin after the burn: it rises and drifts behind. A
deputy flies a drift-free relative orbit about a km away (same semi-major axis, slightly different e, RAAN and mean
anomaly); its covariance bubble (``--sigma``) shrinks as its filter converges from the rough initial knowledge the
world hands it. Both satellites feel the same small unmodelled white-noise accelerations.
It writes two pages from the mission log (``scene_from_mission_log``): the ECI page (the orbits about the Earth) and
the RIC page about the virtual chief (C vs R, C vs I, the 3D RIC view and R vs I, with the Sun toggle), with the
deputy→chief sun angle and the deputy–chief range as strips below the grid and in the readout.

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

from tag.filtering.models import make_orbit_model
from tag.mission import GnssSensor, Mission, OpenLoopFlightSoftware, Scenario
from tag.propagation import (
    EARTH_MU,
    Ephemeris,
    Manoeuvre,
    Satellite,
    TwoBodyOrbit,
    keplerian_to_cartesian,
    ric_relative_position,
)
from tag.viz import scene_from_mission_log

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)  # calendar epoch of the first grid time
DT = 10.0  # s: base tick, flight software wake period and log grid
A = 6878.0  # km, semi-major axis (period ≈ 94.6 min)
ORBITS = 1.5  # run length in periods
MANOEUVRE_AT = 1.0 / 3.0  # fraction of the run at which the chief burns
DV = 0.1e-3  # km/s (0.1 m/s) prograde
ACCEL_PSD = 1e-13  # km^2/s^3, white-noise unmodelled accelerations (≈ 0.1 mm/s^2 held over 10 s)
POS_STD = 0.2  # km (200 m) per axis
FIX_PERIOD = 120.0  # s, one fix every 2 min
VEL_STD = 2e-3  # km/s (2 m/s), the initial knowledge's velocity uncertainty
P0 = np.diag([POS_STD**2] * 3 + [VEL_STD**2] * 3)  # initial knowledge covariance
# [a, e, i, raan, argp, M] (km, rad): the deputy differs from the chief only in e, RAAN and M (same a, so no drift).
CHIEF = keplerian_to_cartesian([A, 0.001, np.radians(51.6), 0.3, 1.0, 0.5])
DEPUTY = keplerian_to_cartesian([A, 0.0011, np.radians(51.6), 0.30005, 1.0, 0.4999])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--sigma", type=float, default=3.0, help="covariance bubble size in standard deviations")
    parser.add_argument("--no-show", action="store_true", help="don't open a browser")
    args = parser.parse_args()

    chief, deputy = Satellite("chief"), Satellite("deputy")
    period = 2 * np.pi * np.sqrt(A**3 / EARTH_MU)
    t_max = DT * round(ORBITS * period / DT)  # a whole number of base ticks
    t_manoeuvre = DT * round(MANOEUVRE_AT * t_max / DT)
    gnss = {sat: GnssSensor(f"gnss {sat.name}", sat, period=FIX_PERIOD, std=POS_STD) for sat in (chief, deputy)}
    scenario = Scenario(
        epoch=EPOCH,
        base_tick=DT,
        t_max=t_max,
        initial_states={chief: CHIEF, deputy: DEPUTY},
        accel_psd=ACCEL_PSD,
        sensors=tuple(gnss.values()),
        initial_knowledge={(chief, chief): P0, (deputy, deputy): P0},
    )
    model = make_orbit_model(DT, ACCEL_PSD, POS_STD)
    burn = Manoeuvre(t_manoeuvre, [0.0, DV, 0.0], frame="ric")
    flight_software = [
        OpenLoopFlightSoftware(
            sat, DT, model, {gnss[sat].name: gnss[sat].assumed_model()}, manoeuvres=[burn] if sat == chief else []
        )
        for sat in (chief, deputy)
    ]
    log = Mission(scenario, flight_software, np.random.default_rng(args.seed)).run()

    scene = scene_from_mission_log(log, show_covariance=[deputy], virtual_chiefs={"virtual chief": chief})

    ts = log.t
    chief_states, deputy_truth = log.truth[chief].eci_states, log.truth[deputy].eci_states
    virtual = Ephemeris.from_two_body_orbit(TwoBodyOrbit(CHIEF), EPOCH, ts).eci_states  # as the scene's
    estimate = log.estimates[(deputy, deputy)]
    assert estimate.covariances is not None
    valid = ~np.isnan(estimate.eci_states[:, 0])  # no estimate before the first wake
    err = 1e3 * np.linalg.norm(estimate.eci_states[valid, :3] - deputy_truth[valid, :3], axis=1)
    rss_sigma = 1e3 * np.sqrt(np.trace(estimate.covariances[valid, :3, :3], axis1=1, axis2=2))
    late_rms = np.sqrt(np.mean(err[err.size // 2 :] ** 2))
    away = np.linalg.norm(ric_relative_position(virtual, chief_states[:, :3]), axis=1)
    print(f"epoch: {EPOCH:%Y-%m-%d %H:%M} UTC  steps: {ts.size}  arc: {ts[-1] / 60:.1f} min ({ORBITS} orbits)")
    print(
        f"chief burn: {1e3 * DV:.1f} m/s in-track at t = {t_manoeuvre:.0f} s; "
        f"{away[-1]:.2f} km from its virtual chief at the end"
    )
    print(
        f"deputy position error  final: {err[-1]:.0f} m  RMS over the second half: {late_rms:.0f} m  "
        f"(RSS 1σ: {rss_sigma[0]:.0f} m at the first wake, {rss_sigma[-1]:.0f} m at the end)"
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
