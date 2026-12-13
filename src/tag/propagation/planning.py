"""Manoeuvre planners: Lambert arcs from a deputy "now" to a target in a chief's RIC frame.

Everything is two-body. The chief is copied into a `TwoBodyOrbit` and propagated to the arrival time only to
convert the target from RIC to ECI; chief manoeuvres during the arc aren't modelled. Prograde is the deputy's own
sense of motion: the solver's ``normal`` is its angular momentum r × v at departure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import numpy.typing as npt

from tag.propagation._propagation import EARTH_MU, HyperbolicOrbitError, TwoBodyOrbit, solve_lambert
from tag.propagation._types import F64
from tag.propagation.manoeuvre import Manoeuvre
from tag.propagation.ric import eci_to_ric, ric_to_eci, vector_from_ric

if TYPE_CHECKING:
    from tag.propagation import LambertBranch


@dataclass(frozen=True, eq=False, init=False)
class ManoeuvrePlan:
    """The ECI manoeuvres of a plan, with its total Δv, Lambert revolution count and branch, and arrival state.

    ``manoeuvres`` is a tuple of ``frame="eci"`` `Manoeuvre`\\ s, timed relative to the states the plan was made
    from (t = 0, and t = tof for a plan with an arrival manoeuvre). ``total_dv`` is the sum of their magnitudes
    (km/s), ``arrival_state`` (6,) the deputy's ECI state on arrival, after any arrival manoeuvre, stored as a
    read-only float64 copy. Compared by identity.
    """

    manoeuvres: tuple[Manoeuvre, ...]
    total_dv: float
    revs: int
    branch: LambertBranch | None
    arrival_state: F64

    def __init__(
        self,
        manoeuvres: tuple[Manoeuvre, ...],
        revs: int,
        branch: LambertBranch | None,
        arrival_state: npt.ArrayLike,
    ) -> None:
        state = np.array(arrival_state, dtype=np.float64)
        state.flags.writeable = False
        object.__setattr__(self, "manoeuvres", tuple(manoeuvres))
        object.__setattr__(self, "total_dv", float(sum(np.linalg.norm(m.dv) for m in manoeuvres)))
        object.__setattr__(self, "revs", revs)
        object.__setattr__(self, "branch", branch)
        object.__setattr__(self, "arrival_state", state)

    def shifted(self, t0: float) -> ManoeuvrePlan:
        """The same plan with every manoeuvre time offset by ``t0`` seconds, e.g. to the run time of its states."""
        moved = tuple(Manoeuvre(m.t + t0, m.dv, m.frame) for m in self.manoeuvres)
        return ManoeuvrePlan(moved, self.revs, self.branch, self.arrival_state)


_STILL_TOLERANCE = 1e-11
"""An arrival RIC speed at or below this fraction of the arc's ECI arrival speed |v₂| has no direction to keep."""


class _LambertArc(NamedTuple):
    """A planned Lambert arc: the departure and arrival velocities, and the chief's ECI state on arrival."""

    v1: F64
    v2: F64
    r2: F64
    chief_arrival: F64


def _state(x: npt.ArrayLike, name: str) -> F64:
    state = np.array(x, dtype=np.float64)
    if state.shape != (6,):
        raise ValueError(f"{name} state must have shape (6,), got {state.shape}")
    if not np.all(np.isfinite(state)):
        raise ValueError(f"{name} state must be finite, got {state}")
    return state


def _lambert_arc(
    deputy: F64,
    chief: F64,
    tof: float,
    target_position_ric: npt.ArrayLike,
    revs: int,
    branch: LambertBranch | None,
    retrograde: bool,
    mu: float,
) -> _LambertArc:
    """Solve the deputy's Lambert arc to the target RIC position about the two-body chief at ``tof``.

    Validates ``tof`` and the target; refuses a hyperbolic arc with ``HyperbolicOrbitError``.
    """
    if not np.isfinite(tof) or tof <= 0.0:
        raise ValueError(f"tof must be finite and > 0, got {tof}")
    target = np.array(target_position_ric, dtype=np.float64)
    if target.shape != (3,):
        raise ValueError(f"target RIC position must have shape (3,), got {target.shape}")
    if not np.all(np.isfinite(target)):
        raise ValueError(f"target RIC position must be finite, got {target}")
    chief_arrival = TwoBodyOrbit(chief, mu).propagate(tof)
    r2 = ric_to_eci(chief_arrival, np.concatenate([target, np.zeros(3)]))[:3]
    r1 = deputy[:3]
    normal = np.cross(r1, deputy[3:])
    v1, v2 = solve_lambert(r1, r2, tof, normal, mu, revs=revs, branch=branch, retrograde=retrograde)
    try:
        TwoBodyOrbit(np.concatenate([r1, v1]), mu)
    except HyperbolicOrbitError as error:
        raise HyperbolicOrbitError(
            f"the Lambert arc for tof = {tof} s is not elliptic, so it can't be propagated: {error}"
        ) from error
    return _LambertArc(v1, v2, r2, chief_arrival)


def plan_intercept(
    deputy: npt.ArrayLike,
    chief: npt.ArrayLike,
    tof: float,
    target_position_ric: npt.ArrayLike,
    *,
    revs: int = 0,
    branch: LambertBranch | None = None,
    retrograde: bool = False,
    mu: float = EARTH_MU,
) -> ManoeuvrePlan:
    """Plan one ECI manoeuvre at t = 0 that puts the deputy at ``target_position_ric`` about the chief at ``tof``.

    ``deputy`` and ``chief`` are ECI states (6,) at the same time "now" (t = 0 of the plan); the target (3,) is an
    RIC position about the chief at ``tof`` seconds later, whatever the deputy's velocity there. ``revs``,
    ``branch`` and ``retrograde`` select the Lambert arc (see `solve_lambert`); prograde is the deputy's own sense
    of motion. Units are those of ``mu`` (default km, km/s, s).

    Raises ``ValueError`` for a state not finite with shape (6,), a target not finite with shape (3,) or tof not
    finite and > 0; ``HyperbolicOrbitError`` if the Lambert arc (or the chief) isn't elliptic, because `Ephemeris`
    and the formation sim can't propagate it; ``LambertError`` from the solver.
    """
    deputy_state, chief_state = _state(deputy, "deputy"), _state(chief, "chief")
    arc = _lambert_arc(deputy_state, chief_state, tof, target_position_ric, revs, branch, retrograde, mu)
    departure = Manoeuvre(0.0, arc.v1 - deputy_state[3:])
    return ManoeuvrePlan((departure,), revs, branch, np.concatenate([arc.r2, arc.v2]))


def plan_rendezvous(
    deputy: npt.ArrayLike,
    chief: npt.ArrayLike,
    tof: float,
    target_ric_state: npt.ArrayLike,
    *,
    revs: int = 0,
    branch: LambertBranch | None = None,
    retrograde: bool = False,
    mu: float = EARTH_MU,
) -> ManoeuvrePlan:
    """Plan ECI manoeuvres at t = 0 and t = ``tof`` that put the deputy at ``target_ric_state`` about the chief.

    As `plan_intercept`, but the target (6,) is an RIC state [ρ, ρ̇] (``ρ̇`` the rate in the rotating frame, as
    `eci_to_ric`), and the arrival manoeuvre matches the target's ECI velocity, Δv = v_target − v₂.

    Raises as `plan_intercept`, and ``ValueError`` for a target not finite with shape (6,).
    """
    deputy_state, chief_state = _state(deputy, "deputy"), _state(chief, "chief")
    target = np.array(target_ric_state, dtype=np.float64)
    if target.shape != (6,):
        raise ValueError(f"target RIC state must have shape (6,), got {target.shape}")
    if not np.all(np.isfinite(target)):
        raise ValueError(f"target RIC state must be finite, got {target}")
    arc = _lambert_arc(deputy_state, chief_state, tof, target[:3], revs, branch, retrograde, mu)
    v_target = ric_to_eci(arc.chief_arrival, target)[3:]
    manoeuvres = (Manoeuvre(0.0, arc.v1 - deputy_state[3:]), Manoeuvre(tof, v_target - arc.v2))
    return ManoeuvrePlan(manoeuvres, revs, branch, np.concatenate([arc.r2, v_target]))


def plan_closing_speed_intercept(
    deputy: npt.ArrayLike,
    chief: npt.ArrayLike,
    tof: float,
    target_position_ric: npt.ArrayLike,
    closing_speed: float,
    *,
    revs: int = 0,
    branch: LambertBranch | None = None,
    retrograde: bool = False,
    mu: float = EARTH_MU,
) -> ManoeuvrePlan:
    """Plan ECI manoeuvres at t = 0 and t = ``tof``: reach ``target_position_ric`` at ``closing_speed`` in RIC.

    As `plan_intercept`, plus an arrival manoeuvre along the deputy's arrival RIC velocity ρ̇ (the rate in the
    rotating frame, as `eci_to_ric`) with magnitude ``closing_speed`` − |ρ̇|. A Δv changes ρ̇ by exactly its
    rotation into RIC axes, so the arrival manoeuvre changes only the closing speed and keeps the direction of
    approach. ``closing_speed`` = 0 leaves the deputy at rest in RIC.

    Raises as `plan_intercept`, and ``ValueError`` for a ``closing_speed`` not finite and ≥ 0, or > 0 when |ρ̇| is
    at most 1e-11·|v₂| (the coasting deputy is still in RIC, so there is no direction to keep).
    """
    if not np.isfinite(closing_speed) or closing_speed < 0.0:
        raise ValueError(f"closing speed must be finite and >= 0, got {closing_speed}")
    deputy_state, chief_state = _state(deputy, "deputy"), _state(chief, "chief")
    arc = _lambert_arc(deputy_state, chief_state, tof, target_position_ric, revs, branch, retrograde, mu)
    rate = eci_to_ric(arc.chief_arrival, np.concatenate([arc.r2, arc.v2]))[3:]
    speed = float(np.linalg.norm(rate))
    if speed <= _STILL_TOLERANCE * float(np.linalg.norm(arc.v2)):
        if closing_speed > 0.0:
            raise ValueError(
                f"the deputy arrives at rest in RIC (|ρ̇| = {speed:.3g}), so there is no direction to keep "
                f"for closing speed {closing_speed}"
            )
        dv_ric = -rate
    else:
        dv_ric = (closing_speed - speed) / speed * rate
    dv = vector_from_ric(arc.chief_arrival, dv_ric)
    manoeuvres = (Manoeuvre(0.0, arc.v1 - deputy_state[3:]), Manoeuvre(tof, dv))
    return ManoeuvrePlan(manoeuvres, revs, branch, np.concatenate([arc.r2, arc.v2 + dv]))
