"""Mission clock: integer ticks on an explicitly set base tick, from one calendar epoch.

Time is the integer tick count k; ``t_k = k * base_tick`` is computed here and nowhere else, so time never drifts
and two runs that agree on k agree on t bit for bit. Every period (sensor, flight software wake, log) is given in
seconds and must be a whole multiple of the base tick (to a relative 1e-9); it is then held as an integer tick
count.
Event times (a manoeuvre's) map to the tick whose step holds them and their offset into it (:meth:`Clock.tick_of`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from tag.mission._frozen import F64, read_only
from tag.propagation.epoch import calendar_epoch_utc

__all__ = ["Clock"]

_MULTIPLE_TOLERANCE = 1e-9  # relative


@dataclass(frozen=True)
class Clock:
    """``epoch`` (calendar, stored in UTC) is t = 0; ticks k = 0 .. ``n_ticks`` run every ``base_tick`` seconds.

    ``t_max`` must be a whole multiple of ``base_tick``. Raises ``ValueError`` for a naive epoch, a
    ``base_tick`` that isn't finite and > 0, or a ``t_max`` that isn't a positive whole multiple of it.
    """

    epoch: datetime
    base_tick: float
    n_ticks: int

    def __init__(self, epoch: datetime, base_tick: float, t_max: float) -> None:
        base_tick = float(base_tick)
        if not (np.isfinite(base_tick) and base_tick > 0):
            raise ValueError(f"base_tick must be finite and > 0, got {base_tick}")
        object.__setattr__(self, "epoch", calendar_epoch_utc(epoch))
        object.__setattr__(self, "base_tick", base_tick)
        object.__setattr__(self, "n_ticks", self.ticks(t_max, "t_max"))

    def ticks(self, period: float, name: str) -> int:
        """``period`` (s) as a whole number (>= 1) of base ticks; ``ValueError`` naming ``name`` otherwise."""
        period = float(period)
        count = round(period / self.base_tick) if np.isfinite(period) else 0
        if count < 1 or abs(count * self.base_tick - period) > _MULTIPLE_TOLERANCE * abs(period):
            raise ValueError(
                f"{name} = {period} s is not a positive whole multiple of the base tick {self.base_tick} s"
            )
        return count

    @staticmethod
    def next_multiple(k: int, every: int) -> int:
        """The first tick after ``k`` that is a whole multiple of ``every`` ticks (a period's next due tick)."""
        return (k // every + 1) * every

    def time(self, k: int) -> float:
        """t_k = k * base_tick, in s from the epoch."""
        return k * self.base_tick

    def times(self, ks: range) -> F64:
        """t_k for every k of ``ks`` (read-only), computed as :meth:`time` does."""
        return read_only(np.array([self.time(k) for k in ks], dtype=float))

    def interval(self, k_from: int, k_to: int) -> float:
        """Seconds from tick ``k_from`` to ``k_to``, ``(k_to - k_from) * base_tick``: equal tick counts give equal
        intervals bit for bit, wherever they start."""
        return (k_to - k_from) * self.base_tick

    def tick_of(self, t: float) -> tuple[int, float]:
        """The step holding event time ``t`` (s) and the offset into it: ``(k, tau)`` with ``t`` in (t_{k-1}, t_k]
        and ``tau = t - t_{k-1}`` in (0, base_tick]. An event on a tick, t = t_k, is at the end of step k
        (``tau = base_tick`` exactly, so the state at t_k is post-event); ``tau`` is capped at ``base_tick``, since
        ``t_k - t_{k-1}`` can round away from it (e.g. base tick 0.1). t <= 0 gives k = 0 (no step holds it)."""
        k = max(0, math.ceil(t / self.base_tick))
        while self.time(k) < t:
            k += 1
        while k > 0 and self.time(k - 1) >= t:
            k -= 1
        if k == 0:
            return 0, self.base_tick
        tau = self.base_tick if t >= self.time(k) else min(t - self.time(k - 1), self.base_tick)
        return k, tau
