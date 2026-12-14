"""The command schedule: a flight software's time-ordered future manoeuvres.

A flight software queues manoeuvres (one at a time, a list, or a whole manoeuvre plan through its time shift),
cancels or replans them, and at each wake emits every pending one as a commanded manoeuvre (:meth:`CommandSchedule
.commands`); that list replaces what the world holds for its satellite, so cancelling and replanning are just a new
list. Rules, checked when queuing (``ValueError``): every manoeuvre after now (so none at t = 0; a scenario wanting
one gives the post-burn initial state), times strictly increasing, and at most one per base tick (the burn-step
model takes one manoeuvre per step). A RIC manoeuvre stays in RIC here and is pointed only when emitted, with the
flight software's own estimate of its state propagated to the burn: commands reaching the world are always ECI.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from tag.mission.clock import Clock
from tag.propagation import EARTH_MU, Manoeuvre, ManoeuvrePlan, check_manoeuvre_times, propagate_burn_step

__all__ = ["CommandSchedule", "check_commands"]


def check_commands(clock: Clock, now: int, manoeuvres: Sequence[Manoeuvre], of: str) -> None:
    """Raise ``ValueError`` unless ``manoeuvres`` (sorted by time) are all after tick ``now``, strictly increasing
    and at most one per base tick. ``of`` names whose they are in the message."""
    t_now = clock.time(now)
    for m in manoeuvres:
        if clock.tick_of(m.t)[0] <= now:
            raise ValueError(f"manoeuvre {of} at t = {m.t} s is not after now (t = {t_now} s)")
    check_manoeuvre_times(manoeuvres, of=of)
    ticks = [clock.tick_of(m.t)[0] for m in manoeuvres]
    for i in range(1, len(ticks)):
        if ticks[i] == ticks[i - 1]:
            raise ValueError(
                f"manoeuvres {of} at t = {manoeuvres[i - 1].t} s and {manoeuvres[i].t} s are in one base tick "
                f"({clock.time(ticks[i] - 1)}, {clock.time(ticks[i])}] s; at most one manoeuvre per base tick"
            )


class CommandSchedule:
    """Pending manoeuvres of one satellite (``name`` in messages), in time order, with two-body pointing about
    ``mu``. :meth:`reset` before use; :meth:`advance` at each wake drops the manoeuvres already executed."""

    def __init__(self, name: str, mu: float = EARTH_MU) -> None:
        self.name = name
        self.mu = mu
        self._clock: Clock | None = None
        self._now = 0
        self._pending: tuple[Manoeuvre, ...] = ()

    @property
    def pending(self) -> tuple[Manoeuvre, ...]:
        """The pending manoeuvres, in time order (RIC ones still in RIC)."""
        return self._pending

    @property
    def clock(self) -> Clock:
        if self._clock is None:
            raise RuntimeError("reset the command schedule before use")
        return self._clock

    def reset(self, clock: Clock, now: int = 0) -> None:
        """Start an episode on ``clock`` with nothing pending; ``now`` is the tick queued manoeuvres must follow."""
        self._clock, self._now, self._pending = clock, now, ()

    def advance(self, k: int) -> None:
        """Move now to tick ``k``, dropping the manoeuvres at or before it (the world has executed them)."""
        clock = self.clock
        self._now = k
        self._pending = tuple(m for m in self._pending if clock.tick_of(m.t)[0] > k)

    def queue(self, manoeuvres: Manoeuvre | Sequence[Manoeuvre]) -> None:
        """Add ``manoeuvres`` (times from the calendar epoch) to the pending ones. Raises ``ValueError``, changing
        nothing, if any is at or before now, two share a time, or two fall in one base tick."""
        new = (manoeuvres,) if isinstance(manoeuvres, Manoeuvre) else tuple(manoeuvres)
        merged = tuple(sorted(self._pending + new, key=lambda m: m.t))
        check_commands(self.clock, self._now, merged, f"of {self.name}")
        self._pending = merged

    def queue_plan(self, plan: ManoeuvrePlan, t0: float) -> None:
        """Queue every manoeuvre of ``plan``, planned from states at ``t0`` (s), via ``plan.shifted(t0)``."""
        self.queue(plan.shifted(t0).manoeuvres)

    def cancel(self, manoeuvre: Manoeuvre | None = None) -> None:
        """Cancel one pending ``manoeuvre`` (by identity), or all of them. Raises ``ValueError`` if it isn't
        pending."""
        if manoeuvre is None:
            self._pending = ()
            return
        if not any(m is manoeuvre for m in self._pending):
            raise ValueError(f"manoeuvre at t = {manoeuvre.t} s is not pending for {self.name}")
        self._pending = tuple(m for m in self._pending if m is not manoeuvre)

    def replan(self, manoeuvres: Sequence[Manoeuvre]) -> None:
        """Replace every pending manoeuvre with ``manoeuvres`` (validated as :meth:`queue`; nothing changes if they
        fail)."""
        merged = tuple(sorted(manoeuvres, key=lambda m: m.t))
        check_commands(self.clock, self._now, merged, f"of {self.name}")
        self._pending = merged

    def commands(self, estimate: ArrayLike | None) -> tuple[Manoeuvre, ...]:
        """The pending manoeuvres as ECI commanded manoeuvres. A RIC one is pointed with ``estimate`` (6,), the
        flight software's estimated ECI state at now, propagated two-body to the burn through the earlier ones.
        Raises ``ValueError`` for a RIC manoeuvre without an estimate."""
        if all(m.frame == "eci" for m in self._pending):
            return self._pending
        if estimate is None:
            raise ValueError(f"{self.name} has no estimate of its state to point a RIC manoeuvre with")
        state, t = np.array(estimate, dtype=float), self.clock.time(self._now)
        out = []
        for m in self._pending:
            dt = m.t - t
            dv = m.dv_eci(propagate_burn_step(state, dt, mu=self.mu))
            out.append(m if m.frame == "eci" else Manoeuvre(m.t, dv))
            state, t = propagate_burn_step(state, dt, dv, dt, mu=self.mu), m.t
        return tuple(out)
