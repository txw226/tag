"""Satellite and Ephemeris: a satellite's identity, and its states on a time grid, kept apart.

An ephemeris doesn't name its satellite; callers pair them, for example ``{sat: ephemeris}``, so one
satellite can have both a truth and an estimate ephemeris.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import numpy.typing as npt

from tag.propagation._propagation import TwoBodyOrbit
from tag.propagation.epoch import calendar_epoch_utc
from tag.propagation.manoeuvre import Manoeuvre
from tag.propagation.ric import vector_from_ric


@dataclass(frozen=True)
class Satellite:
    """A spacecraft's identity: a non-empty name. Immutable and hashable; never holds states.

    A non-``str`` name raises ``TypeError``, an empty one ``ValueError``.
    """

    name: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError(f"satellite name must be a str, got {type(self.name).__name__}")
        if not self.name:
            raise ValueError("satellite name must be a non-empty string")


@dataclass(frozen=True, eq=False, init=False)
class Ephemeris:
    """A satellite's ECI states on a time grid, with covariances when it is an estimate.

    ``epoch`` is a calendar epoch, ``ts`` (N,) the offset times in seconds, ``eci_states`` (N, 6) and
    ``covariances`` (N, 6, 6, ECI) or ``None`` (truth has none). An all-NaN state row means "no state at
    this time" (an estimate that starts after the truth still fits the shared grid); its covariance row
    is all NaN too. Validated at construction: ``ts`` finite and strictly increasing, shapes matching,
    each state row all finite or all NaN, and a naive ``epoch`` rejected (it's stored in UTC). Every
    failure is a ``ValueError``. Arrays are stored as read-only float64 copies. Compared by identity.
    """

    epoch: datetime
    ts: npt.NDArray[np.float64]
    eci_states: npt.NDArray[np.float64]
    covariances: npt.NDArray[np.float64] | None = None

    def __init__(
        self, epoch: datetime, ts: npt.ArrayLike, eci_states: npt.ArrayLike, covariances: npt.ArrayLike | None = None
    ) -> None:
        # Explicit, so inputs may be any array-like while the fields stay typed as float64 arrays.
        object.__setattr__(self, "epoch", calendar_epoch_utc(epoch))
        object.__setattr__(self, "ts", _read_only_copy(ts))
        object.__setattr__(self, "eci_states", _read_only_copy(eci_states))
        object.__setattr__(self, "covariances", None if covariances is None else _read_only_copy(covariances))
        self._validate()

    def _validate(self) -> None:
        ts, states, covs = self.ts, self.eci_states, self.covariances
        if ts.ndim != 1:
            raise ValueError(f"ts must be one-dimensional (N,), got shape {ts.shape}")
        if not np.all(np.isfinite(ts)):
            raise ValueError(f"ts must be finite, got a non-finite time at index {int(np.argmin(np.isfinite(ts)))}")
        if np.any(np.diff(ts) <= 0.0):
            raise ValueError(f"ts must be strictly increasing, fails at index {int(np.argmax(np.diff(ts) <= 0.0)) + 1}")
        n = ts.shape[0]
        if states.shape != (n, 6):
            raise ValueError(f"eci_states must have shape ({n}, 6) to match ts, got {states.shape}")
        if covs is not None and covs.shape != (n, 6, 6):
            raise ValueError(f"covariances must have shape ({n}, 6, 6) to match ts, got {covs.shape}")
        absent = np.isnan(states).all(axis=1)  # NaN rows: no state at that time
        bad = ~absent & ~np.isfinite(states).all(axis=1)
        if bad.any():
            raise ValueError(f"state row {int(np.argmax(bad))} must be all finite or all NaN")
        if covs is not None:
            flat = covs.reshape(n, 36)
            bad = np.where(absent, ~np.isnan(flat).all(axis=1), ~np.isfinite(flat).all(axis=1))
            if bad.any():
                raise ValueError(
                    f"covariance row {int(np.argmax(bad))} must be all NaN where the state is NaN, finite elsewhere"
                )

    @classmethod
    def from_two_body_orbit(
        cls, orbit: TwoBodyOrbit, epoch: datetime, ts: npt.ArrayLike, manoeuvres: Sequence[Manoeuvre] = ()
    ) -> Ephemeris:
        """Propagate ``orbit`` to every offset in ``ts``, through any ``manoeuvres``; no covariances.

        ``TwoBodyOrbit`` holds no calendar epoch, so the caller must pass as ``epoch`` the calendar epoch that
        the orbit's state corresponds to (its ``dt = 0``). Each manoeuvre is applied exactly at its time,
        even between grid points: propagate to the burn, add its Δv, then propagate on from the post-burn
        state, so a burn exactly on a grid time gives the post-burn state in that row. Burn times must be
        ≥ 0 and strictly increasing (``ValueError`` otherwise). With no manoeuvres the states equal
        ``orbit.propagate_many(ts)`` bit for bit.
        """
        times = np.asarray(ts, dtype=np.float64)
        _check_burn_times(manoeuvres)
        states = orbit.propagate_many(times)
        t_start = 0.0
        for burn in manoeuvres:
            pre = orbit.propagate(burn.t - t_start)
            post = pre.copy()
            post[3:] += vector_from_ric(pre, burn.dv) if burn.frame == "ric" else burn.dv
            orbit, t_start = TwoBodyOrbit(post, orbit.mu), burn.t
            after = times > t_start
            if after.any():
                states[after] = orbit.propagate_many(times[after] - t_start)
            states[times == t_start] = post  # exactly the post-burn state, not a round trip through the orbit
        return cls(epoch, times, states)


def _check_burn_times(manoeuvres: Sequence[Manoeuvre]) -> None:
    previous = None
    for index, burn in enumerate(manoeuvres):
        if burn.t < 0.0:
            raise ValueError(f"manoeuvre {index} time must be >= 0, got {burn.t}")
        if previous is not None and burn.t <= previous:
            raise ValueError(f"manoeuvre times must be strictly increasing, fails at index {index} (t = {burn.t})")
        previous = burn.t


def _read_only_copy(array: npt.ArrayLike) -> npt.NDArray[np.float64]:
    copy = np.array(array, dtype=np.float64)
    copy.flags.writeable = False
    return copy
