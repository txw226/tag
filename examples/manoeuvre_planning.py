"""Manoeuvre planning: an intercept, a rendezvous and a closing-speed intercept to the same RIC point.

A chief flies a slightly eccentric, inclined LEO; a deputy starts a few tens of km away. After a short coast the
deputy plans, from its state and the chief's at that moment, three ways to reach the same RIC point about the chief
(0.5 km radial, 2 km behind, 0.1 km cross-track) a fixed time of flight later:

- intercept: one manoeuvre at departure; the deputy passes the point at whatever speed the Lambert arc gives;
- rendezvous: a second manoeuvre on arrival that leaves it at rest in the chief's RIC frame;
- closing-speed intercept: a second manoeuvre on arrival that keeps the direction of approach but slows it to a few
  m/s.

Each plan flies its own copy of the deputy (same starting state) in one formation sim run with the chief, under small
unmodelled accelerations the plans don't know about, and all three are drawn on one RIC page about the chief, with
their ranges to the chief as strips. It prints each plan's Δv budget and how close it gets to the point: flown
two-body (the plan's own model, so to well under a millimetre) and in the noisy sim.

The run starts at the calendar epoch 2026-12-11 12:00 UTC.

Run:  uv run python examples/manoeuvre_planning.py [--seed N] [--no-show]
Writes examples/out/manoeuvre_planning_ric.html (plotly.js embedded, so it works offline).
"""

from __future__ import annotations

import argparse
import webbrowser
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from tag.filtering.sims.formation import FormationRun, simulate
from tag.propagation import (
    Ephemeris,
    ManoeuvrePlan,
    Satellite,
    TwoBodyOrbit,
    eci_to_ric,
    plan_closing_speed_intercept,
    plan_intercept,
    plan_rendezvous,
)
from tag.viz import Scene

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)  # calendar epoch of the first grid time
DT = 10.0  # s, grid step
COAST = 300.0  # s, the deputies coast this long before planning and departing (a grid time)
TOF = 1800.0  # s, time of flight of every plan (a multiple of DT, so arrival is a grid time)
AFTER = 600.0  # s, the run goes on this long after arrival
ACCEL_STD = 1e-8  # km/s^2 (0.01 mm/s^2), unmodelled accelerations
POS_STD = 0.01  # km, fix noise (the fixes aren't used here)
CHIEF = np.array([6778.0, 0.0, 0.0, 0.0, 6.9, 3.6])  # km, km/s: slightly eccentric, inclined LEO
DEPUTY = np.array([6777.0, -20.0, 5.0, 0.02, 6.9, 3.6])  # a few tens of km away
TARGET = np.array([0.5, -2.0, 0.1])  # RIC position about the chief, km
CLOSING_SPEED = 0.002  # km/s (2 m/s), well below the coasting arrival's ~18 m/s
NAMES = ("intercept", "rendezvous", "closing-speed intercept")


def fly(seed: int, deputy_manoeuvres: dict[str, ManoeuvrePlan] | None) -> FormationRun:
    """The formation sim of the chief and one deputy copy per plan, each flying its plan's manoeuvres if given."""
    chief = Satellite("chief")
    deputies = {name: Satellite(name) for name in NAMES}
    manoeuvres = (
        {}
        if deputy_manoeuvres is None
        else {deputies[n]: p.shifted(COAST).manoeuvres for n, p in deputy_manoeuvres.items()}
    )
    return simulate(
        EPOCH,
        {chief: CHIEF, **dict.fromkeys(deputies.values(), DEPUTY)},
        DT,
        COAST + TOF + AFTER,
        ACCEL_STD,
        POS_STD,
        np.random.default_rng(seed),
        manoeuvres=manoeuvres,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--no-show", action="store_true", help="don't open a browser")
    args = parser.parse_args()

    # Plan from the true states at the end of the coast. Each satellite draws its noise from its own child of the
    # seed's generator, so a run without the manoeuvres has the same truth up to the departure.
    coasting = fly(args.seed, None)
    k0 = round(COAST / DT)
    by_name = {sat.name: sat for sat in coasting.satellites}
    chief_now = coasting.truth[by_name["chief"]].eci_states[k0]
    deputy_now = coasting.truth[by_name[NAMES[0]]].eci_states[k0]
    plans = {
        "intercept": plan_intercept(deputy_now, chief_now, TOF, TARGET),
        "rendezvous": plan_rendezvous(deputy_now, chief_now, TOF, [*TARGET, 0.0, 0.0, 0.0]),
        "closing-speed intercept": plan_closing_speed_intercept(deputy_now, chief_now, TOF, TARGET, CLOSING_SPEED),
    }
    run = fly(args.seed, plans)
    sats = {sat.name: sat for sat in run.satellites}
    k1 = round((COAST + TOF) / DT)
    chief_states = run.truth[sats["chief"]].eci_states

    departure = EPOCH + timedelta(seconds=COAST)
    arrival = departure + timedelta(seconds=TOF)
    print(f"epoch: {EPOCH:%Y-%m-%d %H:%M} UTC  steps: {run.t.size}  arc: {run.t[-1] / 60:.1f} min")
    print(f"departure: {departure:%H:%M:%S} UTC  arrival: {arrival:%H:%M:%S} UTC (tof {TOF:.0f} s)")
    print(f"target RIC position: {TARGET} km; closing speed {1e3 * CLOSING_SPEED:.1f} m/s")
    print("Δv in m/s; miss from the target RIC position at arrival, flown two-body (the plans' model) and in the sim")
    header = ("plan", "Δv dep", "Δv arr", "Δv total", "2-body miss", "sim miss", "RIC speed")
    print(f"{header[0]:<24}" + "".join(f"{h:>12}" for h in header[1:]))
    chief_two_body = TwoBodyOrbit(chief_now).propagate(TOF)
    for name, plan in plans.items():
        dvs = [1e3 * float(np.linalg.norm(m.dv)) for m in plan.manoeuvres] + [0.0]
        flown = Ephemeris.from_two_body_orbit(TwoBodyOrbit(deputy_now), EPOCH, np.array([0.0, TOF]), plan.manoeuvres)
        planned = eci_to_ric(chief_two_body, flown.eci_states[-1])  # the row at tof is post-arrival-manoeuvre
        simulated = eci_to_ric(chief_states[k1], run.truth[sats[name]].eci_states[k1])
        print(
            f"{name:<24}{dvs[0]:>12.2f}{dvs[1]:>12.2f}{1e3 * plan.total_dv:>12.2f}"
            f"{1e9 * np.linalg.norm(planned[:3] - TARGET):>9.2f} µm"
            f"{1e3 * np.linalg.norm(simulated[:3] - TARGET):>10.1f} m"
            f"{1e3 * np.linalg.norm(simulated[3:]):>8.2f} m/s"
        )

    scene = Scene(EPOCH, run.t)
    scene.add("chief", truth=chief_states)
    for name in NAMES:
        scene.add(name, truth=run.truth[sats[name]].eci_states)
    out = Path(__file__).parent / "out"
    out.mkdir(exist_ok=True)
    page = out / "manoeuvre_planning_ric.html"
    scene.write_ric_html(page, "chief", observations=[(name, "chief") for name in NAMES])
    print(f"wrote {page}")
    if not args.no_show:
        webbrowser.open(page.as_uri())


if __name__ == "__main__":
    main()
