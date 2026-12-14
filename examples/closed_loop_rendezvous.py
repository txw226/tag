"""Closed-loop rendezvous on relative navigation: a deputy plans from its own estimates of itself and of the chief.

A chief coasts on a slightly eccentric, inclined LEO; a deputy starts a few tens of km away. Both fly in the mission
simulation (``tag.mission``) under small unmodelled accelerations. The deputy's flight software runs one joint EKF
on itself and the chief: its own GNSS fixes update its own state, and range and bearing to the chief (a relative
sensor, 5 m and 0.1 mrad every 10 s) update both, correlated. After a short coast it plans, from its estimates at
departure, a rendezvous with the RIC point 0.5 km radial, 2 km behind, 0.1 km cross-track about the chief (at rest
there in the chief's frame) a fixed time of flight later, queues both manoeuvres and flies them; it keeps tracking
the chief throughout, its own burns known to its filter.

Two deputies fly side by side from the same start: "relative" as above, and "blind", with GNSS only, whose estimate
of the chief is its initial knowledge (``--chief-std``) predicted forward. Over ``--runs`` Monte Carlo runs it prints
each one's RMS error of the estimated deputy-to-chief RIC state it planned from, and its RMS true arrival miss, which
that error drives. One RIC page about the true chief (from the first run) shows both deputies (truth and their own
estimates) and the relative deputy's estimate of the chief with its covariance bubble, and the ranges as strips.

The run starts at the calendar epoch 2026-12-11 12:00 UTC.

Run:  uv run python examples/closed_loop_rendezvous.py [--seed N] [--runs N] [--chief-std KM] [--no-show]
Writes examples/out/closed_loop_rendezvous_ric.html (plotly.js embedded, so it works offline).
"""

from __future__ import annotations

import argparse
import webbrowser
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from tag.filtering.kalman.extended import MeasurementModel
from tag.filtering.models import make_orbit_model
from tag.mission import GnssSensor, Mission, MissionLog, PlanningFlightSoftware, RangeBearingSensor, Scenario
from tag.propagation import Satellite, eci_to_ric, plan_rendezvous
from tag.viz import scene_from_mission_log

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)  # calendar epoch of the first grid time
DT = 10.0  # s: base tick, flight software wake period, sensor periods and log grid
COAST = 300.0  # s, the deputies coast (and navigate) this long, then plan at that wake
DEPART = COAST + DT  # s, departure: the next base tick (a command reaches the world after the wake that made it)
TOF = 1800.0  # s, time of flight (a multiple of DT, so arrival is a grid time)
AFTER = 600.0  # s, the run goes on this long after arrival
ACCEL_PSD = 1e-15  # km^2/s^3, white-noise unmodelled accelerations (≈ 0.01 mm/s^2 held over 10 s)
POS_STD = 0.01  # km, GNSS fix noise per axis
RANGE_STD = 0.005  # km, relative range noise
BEARING_STD = 1e-4  # rad, relative azimuth and elevation noise
DEPUTY_KNOWLEDGE = np.diag([POS_STD**2] * 3 + [1e-5**2] * 3)  # the deputy's initial knowledge of itself
CHIEF_STD = 0.1  # km, default position std of the initial knowledge of the chief (velocity std: CHIEF_STD / 1000 s)
CHIEF = np.array([6778.0, 0.0, 0.0, 0.0, 6.9, 3.6])  # km, km/s: slightly eccentric, inclined LEO
DEPUTY = np.array([6777.0, -20.0, 5.0, 0.02, 6.9, 3.6])  # a few tens of km away
TARGET = np.array([0.5, -2.0, 0.1, 0.0, 0.0, 0.0])  # RIC state about the chief, km, km/s: at rest at that point


def fly(
    seed: int, chief_std: float
) -> tuple[MissionLog, dict[str, PlanningFlightSoftware], dict[str, Satellite], Satellite]:
    """One run of both deputies; the log, their flight software and satellites by name, and the chief."""
    chief = Satellite("chief")
    deputies = {name: Satellite(name) for name in ("relative", "blind")}
    gnss = {name: GnssSensor(f"gnss {name}", sat, period=DT, std=POS_STD) for name, sat in deputies.items()}
    lidar = RangeBearingSensor(
        "lidar", deputies["relative"], chief, period=DT, range_std=RANGE_STD, bearing_std=BEARING_STD
    )
    chief_knowledge = np.diag([chief_std**2] * 3 + [(chief_std / 1000.0) ** 2] * 3)
    scenario = Scenario(
        epoch=EPOCH,
        base_tick=DT,
        t_max=DEPART + TOF + AFTER,
        initial_states={chief: CHIEF, **dict.fromkeys(deputies.values(), DEPUTY)},
        accel_psd=ACCEL_PSD,
        sensors=(*gnss.values(), lidar),
        initial_knowledge={
            pair: knowledge
            for sat in deputies.values()
            for pair, knowledge in (((sat, sat), DEPUTY_KNOWLEDGE), ((sat, chief), chief_knowledge))
        },
    )
    model = make_orbit_model(DT, ACCEL_PSD, POS_STD)
    sensors: dict[str, dict[str, MeasurementModel]] = {
        "relative": {gnss["relative"].name: gnss["relative"].assumed_model(), lidar.name: lidar.assumed_model()},
        "blind": {gnss["blind"].name: gnss["blind"].assumed_model()},
    }
    flight_software = {
        name: PlanningFlightSoftware(
            sat,
            DT,
            model,
            sensors[name],
            target=chief,
            planner=lambda own, target: plan_rendezvous(own, target, TOF, TARGET),
            plan_at=COAST,
            depart_at=DEPART,
        )
        for name, sat in deputies.items()
    }
    log = Mission(scenario, list(flight_software.values()), np.random.default_rng(seed)).run()
    return log, flight_software, deputies, chief


def errors(
    log: MissionLog, fsw: PlanningFlightSoftware, deputy: Satellite, chief: Satellite
) -> tuple[np.ndarray, np.ndarray]:
    """The error of the deputy-to-chief RIC state planned from (6,) and the true arrival RIC miss (6,)."""
    assert fsw.plan is not None and fsw.planned_from is not None
    own, believed_chief = fsw.planned_from
    k_depart, k_arrive = round(DEPART / DT), round((DEPART + TOF) / DT)
    chief_truth = log.truth[chief].eci_states
    # The truth at departure is post-burn; the pre-burn deputy is the departure burn taken back off.
    true_own = log.truth[deputy].eci_states[k_depart] - np.r_[np.zeros(3), fsw.plan.manoeuvres[0].dv]
    error = eci_to_ric(believed_chief, own) - eci_to_ric(chief_truth[k_depart], true_own)
    miss = eci_to_ric(chief_truth[k_arrive], log.truth[deputy].eci_states[k_arrive]) - TARGET
    return error, miss


def rms(vectors: list[np.ndarray]) -> float:
    return float(np.sqrt(np.mean(np.sum(np.square(vectors), axis=1))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--runs", type=int, default=10, help="Monte Carlo runs")
    parser.add_argument("--chief-std", type=float, default=CHIEF_STD, help="chief knowledge position std, km")
    parser.add_argument("--no-show", action="store_true", help="don't open a browser")
    args = parser.parse_args()

    departure = EPOCH + timedelta(seconds=DEPART)
    print(f"epoch: {EPOCH:%Y-%m-%d %H:%M} UTC  planned at {COAST:.0f} s, departure {departure:%H:%M:%S} UTC")
    print(f"tof {TOF:.0f} s; target RIC position {TARGET[:3]} km, at rest")
    print(
        f"relative sensor: {1e3 * RANGE_STD:.0f} m, {1e3 * BEARING_STD:.1f} mrad every {DT:.0f} s; "
        f"initial knowledge of the chief: {1e3 * args.chief_std:.0f} m 1σ"
    )
    results: dict[str, list[tuple[np.ndarray, np.ndarray, float]]] = {"relative": [], "blind": []}
    first = None
    for run in range(args.runs):
        log, flight_software, deputies, chief = fly(args.seed + run, args.chief_std)
        first = first or (log, deputies, chief)
        for name, fsw in flight_software.items():
            assert fsw.plan is not None
            error, miss = errors(log, fsw, deputies[name], chief)
            results[name].append((error, miss, fsw.plan.total_dv))
    print(f"over {args.runs} runs, RMS; est. error: of the deputy-to-chief RIC state planned from")
    header = ("deputy", "Δv total", "est. err pos", "est. err vel", "arrival miss", "arrival vel")
    print(f"{header[0]:<12}" + "".join(f"{h:>16}" for h in header[1:]))
    for name, rows in results.items():
        dv = float(np.mean([r[2] for r in rows]))
        print(
            f"{name:<12}{1e3 * dv:>12.2f} m/s"
            f"{1e3 * rms([r[0][:3] for r in rows]):>14.1f} m"
            f"{1e6 * rms([r[0][3:] for r in rows]):>11.1f} mm/s"
            f"{1e3 * rms([r[1][:3] for r in rows]):>14.1f} m"
            f"{1e6 * rms([r[1][3:] for r in rows]):>11.1f} mm/s"
        )

    assert first is not None
    log, deputies, chief = first
    scene = scene_from_mission_log(log)
    believed = log.estimates[(deputies["relative"], chief)]
    scene.add(
        "chief as the relative deputy believes",
        estimate=believed.eci_states,
        covariance=believed.covariances,
        show_covariance=True,
    )
    out = Path(__file__).parent / "out"
    out.mkdir(exist_ok=True)
    page = out / "closed_loop_rendezvous_ric.html"
    scene.write_ric_html(page, "chief", observations=[(name, "chief") for name in deputies])
    print(f"wrote {page}")
    if not args.no_show:
        webbrowser.open(page.as_uri())


if __name__ == "__main__":
    main()
