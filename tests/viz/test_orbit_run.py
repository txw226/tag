from datetime import UTC, datetime
from typing import Any

import numpy as np
import plotly.graph_objects as go
import pytest

from tag.filtering.kalman import FilterResult
from tag.filtering.sims.orbit import OrbitRun, make_filter, simulate
from tag.viz import Scene, scene_from_orbit_run

EPOCH = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
LEO = np.array([6778.0, 0.0, 0.0, 0.0, 6.9, 3.6])  # km, km/s


def _run_and_result(steps: int = 12) -> tuple[OrbitRun, FilterResult]:
    run = simulate(LEO, 10.0, 1e-11, 0.01, np.random.default_rng(3), t_max=10.0 * (steps - 1))
    result = make_filter(run, velocity_guess=LEO[3:], velocity_std=0.01).filter(run.measurements[1:])
    return run, result


def _xyz(trace: Any) -> np.ndarray:
    return np.column_stack([np.asarray(trace.x, float), np.asarray(trace.y, float), np.asarray(trace.z, float)])


def _frames(fig: go.Figure, index: int) -> list[np.ndarray]:
    return [_xyz(f.data[list(f.traces).index(index)]) for f in fig.frames]


def _eci_markers(fig: go.Figure, name: str) -> tuple[int, int]:
    """The ECI page's (truth, estimate) marker indices: the estimate is the smaller dot."""
    truth, estimate = sorted(
        (i for i, t in enumerate(fig.data) if t.name == name and t.type == "scatter3d" and t.mode == "markers"),
        key=lambda i: -fig.data[i].marker.size,
    )
    return truth, estimate


def test_the_scene_is_on_the_runs_grid_from_the_epoch() -> None:
    run, result = _run_and_result()
    scene = scene_from_orbit_run(run, result, EPOCH)
    assert isinstance(scene, Scene)
    assert scene.epoch == EPOCH
    np.testing.assert_array_equal(scene.ts, run.t)


def test_the_estimate_is_missing_at_the_first_grid_time_then_follows_the_posterior() -> None:
    run, result = _run_and_result()
    fig = scene_from_orbit_run(run, result, EPOCH, name="deputy").render_eci()
    truth_marker, estimate_marker = _eci_markers(fig, "deputy")
    estimate = _frames(fig, estimate_marker)
    assert len(estimate[0]) == 0
    np.testing.assert_array_equal(np.vstack(estimate[1:]), result.x_post[:, :3])
    truth = _frames(fig, truth_marker)
    np.testing.assert_array_equal(np.vstack(truth), run.truth[:, :3])


def test_the_bubble_is_the_posterior_covariance_and_absent_at_the_first_grid_time() -> None:
    run, result = _run_and_result()
    scene = scene_from_orbit_run(run, result, EPOCH, name="deputy", show_covariance=True)
    scene.add_virtual_chief("reference", run.truth)
    fig = scene.render_ric("reference", sigma=2.0)
    (bubble,) = [i for i, t in enumerate(fig.data) if t.type == "mesh3d" and t.name == "deputy"]
    vertices = _frames(fig, bubble)
    assert len(vertices[0]) == 0
    for k in (1, 6, 11):
        # Rotating into RIC axes keeps the eigenvalues, so the farthest vertex from the centre is the major semi-axis.
        centre = 0.5 * (vertices[k].max(axis=0) + vertices[k].min(axis=0))
        reach = np.linalg.norm(vertices[k] - centre, axis=1).max()
        major = 2.0 * np.sqrt(np.linalg.eigvalsh(result.P_post[k - 1, :3, :3])[-1])
        np.testing.assert_allclose(reach, major, rtol=1e-6)


def test_no_bubble_unless_asked_and_the_colour_is_passed_on() -> None:
    run, result = _run_and_result()
    scene = scene_from_orbit_run(run, result, EPOCH, name="deputy", color="#123456")
    scene.add_virtual_chief("reference", run.truth)
    fig = scene.render_ric("reference")
    assert not [t for t in fig.data if t.type == "mesh3d" and t.name == "deputy"]
    assert {t.marker.color for t in fig.data if t.name == "deputy" and t.mode == "markers"} == {"#123456"}


def test_rejects_a_result_that_is_not_one_step_per_measurement_after_the_first() -> None:
    run, result = _run_and_result()
    short = FilterResult(**{k: v[:-1] for k, v in vars(result).items()})
    with pytest.raises(ValueError, match=r"10 steps.*12 grid times"):
        scene_from_orbit_run(run, short, EPOCH)
