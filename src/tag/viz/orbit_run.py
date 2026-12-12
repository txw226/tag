"""Adapter from an orbit sim run and its filter result to a ``Scene``."""

from datetime import datetime

import numpy as np

from tag.filtering.kalman import FilterResult
from tag.filtering.sims.orbit import OrbitRun
from tag.viz.scene import Scene


def scene_from_orbit_run(
    run: OrbitRun,
    result: FilterResult,
    epoch: datetime,
    *,
    name: str = "satellite",
    color: str | None = None,
    show_covariance: bool = False,
) -> Scene:
    """A ``Scene`` on the run's time grid from ``epoch``, holding one satellite ``name``: the run's truth beside the
    filter's posterior states and covariances.

    ``result`` is the filter fed ``run.measurements[1:]`` (``make_filter`` initializes from the first measurement), so
    its step k is grid time k + 1 and the estimate is NaN at the first grid time. ``color`` and ``show_covariance`` are
    passed to ``Scene.add``; add more satellites or virtual chiefs to the returned scene on the same grid.
    """
    n = run.t.size
    if result.x_post.shape[0] != n - 1:
        raise ValueError(
            f"the result has {result.x_post.shape[0]} steps, but the run's {n} grid times need {n - 1}: "
            "one per measurement after the first"
        )
    estimate = np.full((n, 6), np.nan)
    estimate[1:] = result.x_post
    covariance = np.full((n, 6, 6), np.nan)
    covariance[1:] = result.P_post
    scene = Scene(epoch, run.t)
    scene.add(
        name,
        truth=run.truth,
        estimate=estimate,
        covariance=covariance,
        color=color,
        show_covariance=show_covariance,
    )
    return scene
