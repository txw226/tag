"""Adapter from a mission log (``tag.mission.MissionLog``) to a ``Scene``."""

from collections.abc import Collection, Mapping
from types import MappingProxyType

from tag.mission import MissionLog
from tag.propagation import EARTH_MU, Ephemeris, Satellite, TwoBodyOrbit
from tag.viz.scene import Scene

_NO_SATELLITES: Mapping = MappingProxyType({})


def scene_from_mission_log(
    log: MissionLog,
    *,
    estimates: Mapping[Satellite, Satellite] = _NO_SATELLITES,
    show_covariance: Collection[Satellite] = (),
    colors: Mapping[Satellite, str] = _NO_SATELLITES,
    virtual_chiefs: Mapping[str, Satellite] = _NO_SATELLITES,
    mu: float = EARTH_MU,
) -> Scene:
    """A ``Scene`` on the log grid from the log's epoch, holding every satellite of the log, in its order and under its
    name: its truth and one flight software's estimate of it, with covariances (NaN rows between that flight
    software's wakes, as logged, so no estimate is drawn there).

    The estimate of a satellite is its own flight software's (owner = target) unless ``estimates`` maps it (the
    target) to another owner; a satellite with no such estimate in the log is drawn from truth only.
    ``show_covariance`` names the satellites whose covariance bubble is drawn and ``colors`` overrides their colours
    (``Scene.add``). ``virtual_chiefs`` maps a name to a satellite: the two-body orbit (``mu``) of that satellite's
    true state at t = 0, without its manoeuvres, is added under that name as a virtual chief. Add more to the returned
    scene on the same grid. Raises ``ValueError`` for a satellite the log doesn't hold, an estimates pair it doesn't
    hold, or a covariance asked for where no estimate is shown.
    """
    for satellite in (*estimates, *estimates.values(), *show_covariance, *colors, *virtual_chiefs.values()):
        if satellite not in log.truth:
            raise ValueError(f"{satellite!r} is not in the mission log")
    for target, owner in estimates.items():
        if (owner, target) not in log.estimates:
            raise ValueError(f"the mission log has no estimate of {target.name} by {owner.name}")
    scene = Scene(log.epoch, log.t)
    for satellite, truth in log.truth.items():
        estimate = log.estimates.get((estimates.get(satellite, satellite), satellite))
        if satellite in show_covariance and estimate is None:
            raise ValueError(f"{satellite.name}: show_covariance needs an estimate, and the log has none of it")
        scene.add(
            satellite.name,
            truth=truth.eci_states,
            estimate=None if estimate is None else estimate.eci_states,
            covariance=None if estimate is None else estimate.covariances,
            color=colors.get(satellite),
            show_covariance=satellite in show_covariance,
        )
    for name, satellite in virtual_chiefs.items():
        orbit = TwoBodyOrbit(log.truth[satellite].eci_states[0], mu)
        scene.add_virtual_chief(name, Ephemeris.from_two_body_orbit(orbit, log.epoch, log.t).eci_states)
    return scene
