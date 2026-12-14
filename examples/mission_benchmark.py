"""Mission loop benchmark: microseconds per satellite-tick, with idle-tick skipping on and off.

Four LEO satellites over one hour, on a 1 s and a 0.1 s base tick: truth only (no sensors, no flight software), and
each satellite with 10 s GNSS fixes and its own open-loop flight software (an orbit EKF on itself) waking every
10 s. Every case is timed with idle-tick skipping on and off (identical results); the time per satellite-tick is the
best of ``--repeats`` runs over satellites x base ticks. Then an RL profile (needs the ``rl`` extra, skipped without
it): a :class:`~tag.mission.rl.MissionEnv` with every satellite a ``DeltaVFlightSoftware`` agent (the same GNSS and
wakes, decisions every 30 s, random small burns at a tenth of the decisions, recording off), in ms per one-hour
episode and µs per environment step.

Run:  uv run python examples/mission_benchmark.py [--satellites S] [--t-max SECONDS] [--repeats N]
"""

from __future__ import annotations

import argparse
import importlib.util
import time
from datetime import UTC, datetime

import numpy as np

from tag.filtering.models import make_orbit_model
from tag.mission import FlightSoftware, GnssSensor, Mission, OpenLoopFlightSoftware, Scenario
from tag.propagation import Satellite, keplerian_to_cartesian

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
ACCEL_PSD = 1e-11  # km^2/s^3
POS_STD = 0.01  # km
PERIOD = 10.0  # s, GNSS fixes and flight software wakes
DECISION_PERIOD = 30.0  # s, RL profile
MAX_DV = 1e-4  # km/s, RL profile
P0 = np.diag([0.1**2] * 3 + [1e-4**2] * 3)


def scenario(
    n_satellites: int, base_tick: float, t_max: float, navigate: bool
) -> tuple[Scenario, tuple[GnssSensor, ...]]:
    """The scenario and its GNSS sensors (none without navigation)."""
    sats = [Satellite(f"sat{i}") for i in range(n_satellites)]
    states = {
        sat: keplerian_to_cartesian([6878.0 + i, 0.01, np.radians(51.6), 0.3, 1.0, 0.5 + 1e-3 * i])
        for i, sat in enumerate(sats)
    }
    sensors = tuple(GnssSensor(f"gnss {sat.name}", sat, PERIOD, POS_STD) for sat in sats) if navigate else ()
    run = Scenario(
        epoch=EPOCH,
        base_tick=base_tick,
        t_max=t_max,
        initial_states=states,
        accel_psd=ACCEL_PSD,
        sensors=sensors,
        initial_knowledge={(sat, sat): P0 for sat in sats} if navigate else {},
    )
    return run, sensors


def build(n_satellites: int, base_tick: float, t_max: float, navigate: bool, skip_idle: bool) -> Mission:
    run, sensors = scenario(n_satellites, base_tick, t_max, navigate)
    model = make_orbit_model(PERIOD, ACCEL_PSD, POS_STD)
    flight_software: list[FlightSoftware] = [
        OpenLoopFlightSoftware(s.observer, PERIOD, model, {s.name: s.assumed_model()}) for s in sensors
    ]
    return Mission(run, flight_software, np.random.default_rng(0), log_period=PERIOD, skip_idle=skip_idle)


def rl_episode_seconds(n_satellites: int, base_tick: float, t_max: float, repeats: int) -> tuple[float, int]:
    """Best wall time of one RL episode and its number of environment steps."""
    from tag.mission.rl import DeltaVFlightSoftware, MissionEnv

    run, sensors = scenario(n_satellites, base_tick, t_max, navigate=True)
    model = make_orbit_model(PERIOD, ACCEL_PSD, POS_STD)
    agents = [
        DeltaVFlightSoftware(
            s.observer, PERIOD, model, {s.name: s.assumed_model()}, decision_period=DECISION_PERIOD, max_dv=MAX_DV
        )
        for s in sensors
    ]
    env = MissionEnv(run, agents, seed=0)
    best, steps = np.inf, 0
    for _ in range(repeats):
        rng = np.random.default_rng(1)
        start = time.perf_counter()
        env.reset(seed=1)
        steps = 0
        while env.agents:
            burn = rng.random() < 0.1
            env.step({a: rng.uniform(-MAX_DV, MAX_DV, 3) if burn else np.zeros(3) for a in env.agents})
            steps += 1
        best = min(best, time.perf_counter() - start)
    return best, steps


def us_per_satellite_tick(
    n_satellites: int, base_tick: float, t_max: float, navigate: bool, skip_idle: bool, repeats: int
) -> float:
    best = np.inf
    for _ in range(repeats):
        mission = build(n_satellites, base_tick, t_max, navigate, skip_idle)
        start = time.perf_counter()
        mission.run()
        best = min(best, time.perf_counter() - start)
    return best / (n_satellites * mission.clock.n_ticks) * 1e6


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--satellites", type=int, default=4)
    parser.add_argument("--t-max", type=float, default=3600.0, help="seconds per run")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    print(f"{args.satellites} satellites, {args.t_max:g} s; µs per satellite-tick (best of {args.repeats})")
    print(f"{'case':<34}{'base tick':>10}{'skip on':>10}{'skip off':>10}")
    for navigate, case in [(False, "truth only"), (True, f"GNSS + flight software every {PERIOD:g} s")]:
        for base_tick in (1.0, 0.1):
            on, off = (
                us_per_satellite_tick(args.satellites, base_tick, args.t_max, navigate, skip, args.repeats)
                for skip in (True, False)
            )
            print(f"{case:<34}{base_tick:>9g}s{on:>10.2f}{off:>10.2f}")
    if importlib.util.find_spec("pettingzoo") is None:
        print("RL profile skipped: needs the rl extra (uv sync --extra rl)")
        return
    print(f"RL episode, every satellite an agent deciding every {DECISION_PERIOD:g} s (best of {args.repeats})")
    for base_tick in (1.0, 0.1):
        seconds, steps = rl_episode_seconds(args.satellites, base_tick, args.t_max, args.repeats)
        print(f"base tick {base_tick:g} s: {seconds * 1e3:.1f} ms per episode, {seconds / steps * 1e6:.0f} µs per step")


if __name__ == "__main__":
    main()
