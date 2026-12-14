"""The adapter from a mission log to a ``Scene`` (``scene_from_mission_log``)."""

from dataclasses import replace
from datetime import UTC, datetime
from functools import cache
from typing import Any

import numpy as np
import plotly.graph_objects as go
import pytest

from tag.filtering.models import make_orbit_model
from tag.mission import GnssSensor, Mission, MissionLog, OpenLoopFlightSoftware, Scenario
from tag.propagation import EARTH_MU, Ephemeris, Manoeuvre, Satellite, TwoBodyOrbit, keplerian_to_cartesian
from tag.viz import Scene, scene_from_mission_log

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
CHIEF, DEPUTY = Satellite("chief"), Satellite("deputy")
CHIEF_STATE = keplerian_to_cartesian([6878.0, 0.001, np.radians(51.6), 0.3, 1.0, 0.5])
DEPUTY_STATE = keplerian_to_cartesian([6878.0, 0.0011, np.radians(51.6), 0.30005, 1.0, 0.4999])
POS_STD = 0.01  # km
P0 = np.diag([POS_STD**2] * 3 + [1e-4] * 3)


@cache
def _log() -> MissionLog:
    """Both satellites fly with flight software tracking only itself: the chief wakes every 10 s and burns 1 m/s
    in-track at 55 s, the deputy wakes every 20 s; base tick and log grid 10 s, 120 s long."""
    sensors = tuple(GnssSensor(f"gnss {s.name}", s, period=10.0, std=POS_STD) for s in (CHIEF, DEPUTY))
    scenario = Scenario(
        epoch=EPOCH,
        base_tick=10.0,
        t_max=120.0,
        initial_states={CHIEF: CHIEF_STATE, DEPUTY: DEPUTY_STATE},
        accel_psd=1e-11,
        sensors=sensors,
        initial_knowledge={(CHIEF, CHIEF): P0, (DEPUTY, DEPUTY): P0},
    )
    model = make_orbit_model(10.0, 1e-11, POS_STD)
    chief = OpenLoopFlightSoftware(
        CHIEF,
        10.0,
        model,
        {sensors[0].name: sensors[0].assumed_model()},
        manoeuvres=[Manoeuvre(55.0, [0.0, 1e-3, 0.0], frame="ric")],
    )
    deputy = OpenLoopFlightSoftware(DEPUTY, 20.0, model, {sensors[1].name: sensors[1].assumed_model()})
    return Mission(scenario, [chief, deputy], np.random.default_rng(3), log_period=10.0).run()


def _xyz(trace: Any) -> np.ndarray:
    return np.column_stack([np.asarray(trace.x, float), np.asarray(trace.y, float), np.asarray(trace.z, float)])


def _frames(fig: go.Figure, index: int) -> list[np.ndarray]:
    return [_xyz(f.data[list(f.traces).index(index)]) for f in fig.frames]


def _eci_markers(fig: go.Figure, name: str) -> list[int]:
    """The ECI page's marker indices of ``name``, largest first: (truth, estimate) or (truth,)."""
    return sorted(
        (i for i, t in enumerate(fig.data) if t.name == name and t.type == "scatter3d" and t.mode == "markers"),
        key=lambda i: -fig.data[i].marker.size,
    )


def _rows(frames: list[np.ndarray], rows: np.ndarray) -> np.ndarray:
    return np.vstack([frames[k] for k in rows])


def test_the_scene_is_on_the_logs_grid_from_its_epoch() -> None:
    log = _log()
    scene = scene_from_mission_log(log)
    assert isinstance(scene, Scene)
    assert scene.epoch == EPOCH
    np.testing.assert_array_equal(scene.ts, log.t)


def test_every_satellite_shows_its_truth_and_its_own_estimate_at_its_times_of_validity() -> None:
    log = _log()
    fig = scene_from_mission_log(log).render_eci()
    for sat in (CHIEF, DEPUTY):
        truth_marker, estimate_marker = _eci_markers(fig, sat.name)
        np.testing.assert_array_equal(np.vstack(_frames(fig, truth_marker)), log.truth[sat].eci_states[:, :3])
        estimate = _frames(fig, estimate_marker)
        states = log.estimates[(sat, sat)].eci_states
        valid = np.flatnonzero(~np.isnan(states[:, 0]))
        assert all(len(estimate[k]) == 0 for k in set(range(len(estimate))) - set(valid))
        np.testing.assert_array_equal(_rows(estimate, valid), states[valid, :3])
    # The deputy wakes every 20 s on a 10 s grid, so it has no estimate on every other row (and none at t = 0).
    assert np.isnan(log.estimates[(DEPUTY, DEPUTY)].eci_states[[0, 1, 3], 0]).all()


def test_the_estimate_shown_can_be_another_owners() -> None:
    log = _log()
    # The chief's own estimate filed as the deputy's estimate of the chief: only that pair exists for the chief.
    moved = replace(log, estimates={(DEPUTY, CHIEF): log.estimates[(CHIEF, CHIEF)]})
    fig = scene_from_mission_log(moved, estimates={CHIEF: DEPUTY}).render_eci()
    _, estimate_marker = _eci_markers(fig, CHIEF.name)
    states = log.estimates[(CHIEF, CHIEF)].eci_states
    np.testing.assert_array_equal(_rows(_frames(fig, estimate_marker), np.arange(1, states.shape[0])), states[1:, :3])
    assert len(_eci_markers(fig, DEPUTY.name)) == 1  # the deputy has no estimate of itself in this log: truth only


def test_the_bubble_is_the_logged_covariance_and_absent_between_wakes() -> None:
    log = _log()
    scene = scene_from_mission_log(log, show_covariance=[DEPUTY])
    fig = scene.render_ric(CHIEF.name, sigma=2.0)
    assert not [t for t in fig.data if t.type == "mesh3d" and t.name == CHIEF.name]
    (bubble,) = [i for i, t in enumerate(fig.data) if t.type == "mesh3d" and t.name == DEPUTY.name]
    vertices = _frames(fig, bubble)
    covariances = log.estimates[(DEPUTY, DEPUTY)].covariances
    assert covariances is not None
    assert len(vertices[0]) == len(vertices[1]) == 0
    for k in (2, 4, 12):
        # Rotating into RIC axes keeps the eigenvalues, so the farthest vertex from the centre is the major semi-axis.
        centre = 0.5 * (vertices[k].max(axis=0) + vertices[k].min(axis=0))
        reach = np.linalg.norm(vertices[k] - centre, axis=1).max()
        np.testing.assert_allclose(reach, 2.0 * np.sqrt(np.linalg.eigvalsh(covariances[k, :3, :3])[-1]), rtol=1e-6)


def test_colours_are_passed_on() -> None:
    fig = scene_from_mission_log(_log(), colors={DEPUTY: "#123456"}).render_eci()
    assert {t.marker.color for t in fig.data if t.name == DEPUTY.name and t.mode == "markers"} == {"#123456"}


def test_a_virtual_chief_is_the_two_body_orbit_of_its_satellites_initial_state() -> None:
    log = _log()
    scene = scene_from_mission_log(log, virtual_chiefs={"virtual chief": CHIEF})
    fig = scene.render_eci()
    (marker,) = [i for i, t in enumerate(fig.data) if t.name == "virtual chief" and t.mode == "markers"]
    expected = Ephemeris.from_two_body_orbit(TwoBodyOrbit(log.truth[CHIEF].eci_states[0], EARTH_MU), EPOCH, log.t)
    np.testing.assert_array_equal(np.vstack(_frames(fig, marker)), expected.eci_states[:, :3])
    # The chief burned at 55 s, so by the end it has left its virtual chief by tens of metres.
    gap = np.linalg.norm(log.truth[CHIEF].eci_states[-1, :3] - expected.eci_states[-1, :3])
    assert 0.01 < gap < 1.0
    scene.render_ric("virtual chief")  # usable as the RIC chief


def test_rejects_satellites_and_pairs_the_log_does_not_hold() -> None:
    log = _log()
    stranger = Satellite("stranger")
    with pytest.raises(ValueError, match="stranger.*not in the mission log"):
        scene_from_mission_log(log, show_covariance=[stranger])
    with pytest.raises(ValueError, match="stranger.*not in the mission log"):
        scene_from_mission_log(log, virtual_chiefs={"v": stranger})
    with pytest.raises(ValueError, match="stranger.*not in the mission log"):
        scene_from_mission_log(log, colors={stranger: "#000000"})
    with pytest.raises(ValueError, match="no estimate of chief by deputy"):
        scene_from_mission_log(log, estimates={CHIEF: DEPUTY})
    no_estimate = replace(log, estimates={})
    with pytest.raises(ValueError, match="deputy: show_covariance needs an estimate"):
        scene_from_mission_log(no_estimate, show_covariance=[DEPUTY])
