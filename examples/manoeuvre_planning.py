"""Manoeuvre planning from the deputy's own estimates: an intercept, a rendezvous and a closing-speed intercept.

A chief flies a slightly eccentric, inclined LEO; a deputy starts a few tens of km away. Both fly in the mission
simulation (``tag.mission``). The chief just coasts. The deputy's flight software runs an orbit EKF on itself from
GNSS fixes, jointly with the chief from the initial knowledge the world handed it, predicted forward with no
measurements of the chief (examples/closed_loop_rendezvous.py measures it with a relative sensor). After a short coast it plans, from those two estimates at its
departure time, a way to reach the RIC point 0.5 km radial, 2 km behind, 0.1 km cross-track about the chief a fixed
time of flight later, queues the plan in its command schedule and flies it:

- intercept: one manoeuvre at departure; the deputy passes the point at whatever speed the Lambert arc gives;
- rendezvous: a second manoeuvre on arrival that leaves it at rest in the chief's RIC frame;
- closing-speed intercept: a second manoeuvre on arrival that keeps the direction of approach but slows it to a few
  m/s.

Each plan flies its own copy of the deputy (same starting state, each with its own draw of initial knowledge and GNSS
noise) under small unmodelled accelerations. It prints each plan's Δv budget, the miss of the plan in its own
model (two-body from the estimates, well under a millimetre), the error of the estimated deputy-to-chief state it
was planned from, and the true arrival miss, which that error drives. ``--chief-std`` sets the initial knowledge of
the chief (with 0 only the deputy's own navigation error is left). One RIC page about the true chief
shows the deputies (truth and their own estimates) and the rendezvous deputy's estimate of the chief, with its
covariance bubble, and the deputies' ranges to the chief as strips.

The run starts at the calendar epoch 2026-12-11 12:00 UTC.

Run:  uv run python examples/manoeuvre_planning.py [--seed N] [--chief-std KM] [--accel-psd Q] [--no-show]
Writes examples/out/manoeuvre_planning_ric.html (plotly.js embedded, so it works offline).
"""

from __future__ import annotations

import argparse
import webbrowser
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from tag.filtering.models import make_orbit_model
from tag.mission import GnssSensor, Mission, Planner, PlanningFlightSoftware, Scenario
from tag.propagation import (
    Ephemeris,
    Satellite,
    TwoBodyOrbit,
    eci_to_ric,
    plan_closing_speed_intercept,
    plan_intercept,
    plan_rendezvous,
)
from tag.viz import scene_from_mission_log

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)  # calendar epoch of the first grid time
DT = 10.0  # s: base tick, flight software wake period, fix period and log grid
COAST = 300.0  # s, the deputies coast this long, then plan at that wake
DEPART = COAST + DT  # s, departure: the next base tick (a command reaches the world after the wake that made it)
TOF = 1800.0  # s, time of flight of every plan (a multiple of DT, so arrival is a grid time)
AFTER = 600.0  # s, the run goes on this long after arrival
ACCEL_PSD = 1e-15  # km^2/s^3, white-noise unmodelled accelerations (≈ 0.01 mm/s^2 held over 10 s)
POS_STD = 0.01  # km, GNSS fix noise per axis
DEPUTY_KNOWLEDGE = np.diag([POS_STD**2] * 3 + [1e-5**2] * 3)  # the deputy's initial knowledge of itself
CHIEF_STD = 0.05  # km, default position std of the initial knowledge of the chief (velocity std: CHIEF_STD / 1000 s)
CHIEF = np.array([6778.0, 0.0, 0.0, 0.0, 6.9, 3.6])  # km, km/s: slightly eccentric, inclined LEO
DEPUTY = np.array([6777.0, -20.0, 5.0, 0.02, 6.9, 3.6])  # a few tens of km away
TARGET = np.array([0.5, -2.0, 0.1])  # RIC position about the chief, km
CLOSING_SPEED = 0.002  # km/s (2 m/s), well below the coasting arrival's ~18 m/s
PLANNERS: dict[str, Planner] = {
    "intercept": lambda own, chief: plan_intercept(own, chief, TOF, TARGET),
    "rendezvous": lambda own, chief: plan_rendezvous(own, chief, TOF, [*TARGET, 0.0, 0.0, 0.0]),
    "closing-speed intercept": lambda own, chief: plan_closing_speed_intercept(own, chief, TOF, TARGET, CLOSING_SPEED),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--chief-std", type=float, default=CHIEF_STD, help="chief knowledge position std, km")
    parser.add_argument("--accel-psd", type=float, default=ACCEL_PSD, help="truth noise, km^2/s^3")
    parser.add_argument("--no-show", action="store_true", help="don't open a browser")
    args = parser.parse_args()

    chief = Satellite("chief")
    deputies = {name: Satellite(name) for name in PLANNERS}
    gnss = {sat: GnssSensor(f"gnss {sat.name}", sat, period=DT, std=POS_STD) for sat in deputies.values()}
    chief_knowledge = np.diag([args.chief_std**2] * 3 + [(args.chief_std / 1000.0) ** 2] * 3)
    scenario = Scenario(
        epoch=EPOCH,
        base_tick=DT,
        t_max=DEPART + TOF + AFTER,
        initial_states={chief: CHIEF, **dict.fromkeys(deputies.values(), DEPUTY)},
        accel_psd=args.accel_psd,
        sensors=tuple(gnss.values()),
        initial_knowledge={
            pair: knowledge
            for sat in deputies.values()
            for pair, knowledge in (((sat, sat), DEPUTY_KNOWLEDGE), ((sat, chief), chief_knowledge))
        },
    )
    model = make_orbit_model(DT, args.accel_psd, POS_STD)
    flight_software = {
        name: PlanningFlightSoftware(
            sat,
            DT,
            model,
            {gnss[sat].name: gnss[sat].assumed_model()},
            target=chief,
            planner=PLANNERS[name],
            plan_at=COAST,
            depart_at=DEPART,
        )
        for name, sat in deputies.items()
    }
    log = Mission(scenario, list(flight_software.values()), np.random.default_rng(args.seed)).run()
    k_depart, k_arrive = round(DEPART / DT), round((DEPART + TOF) / DT)
    chief_truth = log.truth[chief].eci_states

    departure = EPOCH + timedelta(seconds=DEPART)
    print(f"epoch: {EPOCH:%Y-%m-%d %H:%M} UTC  steps: {log.t.size}  arc: {log.t[-1] / 60:.1f} min")
    print(f"planned at {COAST:.0f} s, departure {departure:%H:%M:%S} UTC, tof {TOF:.0f} s")
    print(f"target RIC position: {TARGET} km; closing speed {1e3 * CLOSING_SPEED:.1f} m/s")
    print(f"initial knowledge of the chief: {1e3 * args.chief_std:.0f} m, {1e6 * args.chief_std / 1000:.0f} mm/s 1σ")
    print(
        "Δv in m/s; plan miss: flown two-body from the estimates about the estimated chief (the plan's own model); "
        "est. error: of the deputy-to-chief RIC state planned from; arrival miss: true, about the true chief"
    )
    header = ("plan", "Δv dep", "Δv arr", "Δv total", "plan miss", "est. err pos", "est. err vel", "arrival miss")
    print(f"{header[0]:<24}" + "".join(f"{h:>14}" for h in header[1:]))
    for name, fsw in flight_software.items():
        plan, planned_from = fsw.plan, fsw.planned_from
        assert plan is not None and planned_from is not None
        own, believed_chief = planned_from
        dvs = [1e3 * float(np.linalg.norm(m.dv)) for m in plan.manoeuvres] + [0.0]
        flown = Ephemeris.from_two_body_orbit(TwoBodyOrbit(own), EPOCH, np.array([0.0, TOF]), plan.manoeuvres)
        planned = eci_to_ric(TwoBodyOrbit(believed_chief).propagate(TOF), flown.eci_states[-1])
        # The truth at departure is post-burn; the pre-burn deputy is the departure burn taken back off.
        true_own = log.truth[deputies[name]].eci_states[k_depart] - np.r_[np.zeros(3), plan.manoeuvres[0].dv]
        error = eci_to_ric(believed_chief, own) - eci_to_ric(chief_truth[k_depart], true_own)
        arrived = eci_to_ric(chief_truth[k_arrive], log.truth[deputies[name]].eci_states[k_arrive])
        print(
            f"{name:<24}{dvs[0]:>14.2f}{dvs[1]:>14.2f}{1e3 * plan.total_dv:>14.2f}"
            f"{1e9 * np.linalg.norm(planned[:3] - TARGET):>11.2f} µm"
            f"{1e3 * np.linalg.norm(error[:3]):>12.1f} m"
            f"{1e6 * np.linalg.norm(error[3:]):>9.1f} mm/s"
            f"{1e3 * np.linalg.norm(arrived[:3] - TARGET):>12.1f} m"
        )

    scene = scene_from_mission_log(log)
    rendezvous = log.estimates[(deputies["rendezvous"], chief)]
    scene.add(
        "chief as the rendezvous deputy believes",
        estimate=rendezvous.eci_states,
        covariance=rendezvous.covariances,
        show_covariance=True,
    )
    out = Path(__file__).parent / "out"
    out.mkdir(exist_ok=True)
    page = out / "manoeuvre_planning_ric.html"
    scene.write_ric_html(page, "chief", observations=[(name, "chief") for name in PLANNERS])
    print(f"wrote {page}")
    if not args.no_show:
        webbrowser.open(page.as_uri())


if __name__ == "__main__":
    main()
