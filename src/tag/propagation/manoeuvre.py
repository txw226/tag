"""Manoeuvre: an instantaneous change Δv in a satellite's velocity at a given time.

A manoeuvre doesn't name its satellite; callers pair them, for example ``{sat: [manoeuvre, ...]}``, just as
an ephemeris doesn't name its satellite.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from tag.propagation._types import F64
from tag.propagation.ric import vector_from_ric

# The axes a manoeuvre's Δv is given in: ECI, or the satellite's own RIC axes from its pre-burn state.
type ManoeuvreFrame = Literal["eci", "ric"]

_FRAMES: tuple[ManoeuvreFrame, ...] = ("eci", "ric")


@dataclass(frozen=True, eq=False, init=False)
class Manoeuvre:
    """An impulsive Δv at time ``t``: position continuous, velocity changed by ``dv``.

    ``t`` is in seconds from the calendar epoch, ``dv`` (3,) in km/s (the units of the states it's added
    to), and ``frame`` is ``"eci"`` or ``"ric"``, where ``"ric"`` means the satellite's own RIC axes
    (`tag.propagation.ric_basis`) from its pre-burn state at ``t``. The state at ``t`` is the post-burn
    state. Validated at construction (``t`` finite, ``dv`` finite with shape (3,), ``frame`` known), each
    failure a ``ValueError``; ``dv`` is stored as a read-only float64 copy. Compared by identity.
    """

    t: float
    dv: F64
    frame: ManoeuvreFrame

    def __init__(self, t: float, dv: npt.ArrayLike, frame: ManoeuvreFrame = "eci") -> None:
        time = float(t)
        if not math.isfinite(time):
            raise ValueError(f"manoeuvre t must be finite, got {t}")
        vector = np.array(dv, dtype=np.float64)
        if vector.shape != (3,):
            raise ValueError(f"manoeuvre dv must have shape (3,), got {vector.shape}")
        if not np.all(np.isfinite(vector)):
            raise ValueError(f"manoeuvre dv must be finite, got {vector}")
        if frame not in _FRAMES:
            raise ValueError(f"manoeuvre frame must be one of {_FRAMES}, got {frame!r}")
        vector.flags.writeable = False
        object.__setattr__(self, "t", time)
        object.__setattr__(self, "dv", vector)
        object.__setattr__(self, "frame", frame)

    def dv_eci(self, pre_state: npt.ArrayLike) -> F64:
        """The Δv in ECI: ``dv`` itself for an ``"eci"`` manoeuvre, or rotated from the RIC axes of the satellite's
        pre-burn ECI state ``pre_state`` (6,) for a ``"ric"`` one."""
        if self.frame == "ric":
            return vector_from_ric(pre_state, self.dv)
        return self.dv.copy()


def check_manoeuvre_times(manoeuvres: Sequence[Manoeuvre], of: str = "") -> None:
    """Raise ``ValueError`` unless the manoeuvre times are all ≥ 0 and strictly increasing.

    ``of`` names whose manoeuvres they are in the message, for example ``"of Satellite(name='chief')"``.
    """
    owner = f" {of}" if of else ""
    for index, manoeuvre in enumerate(manoeuvres):
        if manoeuvre.t < 0.0:
            raise ValueError(f"manoeuvre {index}{owner} time must be >= 0, got {manoeuvre.t}")
        if index and manoeuvre.t <= manoeuvres[index - 1].t:
            raise ValueError(
                f"manoeuvre times{owner} must be strictly increasing, fails at index {index} (t = {manoeuvre.t})"
            )
