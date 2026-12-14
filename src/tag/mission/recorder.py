"""The recorder: a passive observer of the mission loop, writing the mission log on one log grid.

Called by the loop only, never by a flight software. Truth is sampled on every log-grid tick; a flight software's
estimates are stored at their time of validity, which must be on the log grid, and stay NaN on every other row
(never filled in by propagation). Buffers are preallocated numpy arrays per channel.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal, get_args

import numpy as np
from numpy.typing import NDArray

from tag.filtering.kalman import UpdateOutcome
from tag.mission._frozen import F64, read_only
from tag.mission.boundary import FlightSoftwareOutput, UpdateRecord
from tag.mission.clock import Clock
from tag.propagation import Ephemeris, Manoeuvre, Satellite

__all__ = ["FilterLog", "MissionLog", "Recorder", "Recording"]

type Pair = tuple[Satellite, Satellite]  # (owner, target)
type Recording = Literal["full", "thin", "off"]


@dataclass(frozen=True, eq=False)
class FilterLog:
    """One flight software's filter on one target. ``unabsorbed_run`` (N,) is its lock-out counter on the log grid
    (NaN between wakes). The updates are one entry per measurement update, in the order made: ``t`` (M,), ``sensor``
    names, ``outcome`` and ``nis`` (M,) (NaN when skipped). Arrays read-only."""

    unabsorbed_run: F64
    t: F64
    sensor: tuple[str, ...]
    outcome: tuple[UpdateOutcome, ...]
    nis: F64

    @property
    def skipped(self) -> NDArray[np.bool_]:
        """(M,) bool: the updates that were skipped, a measurement reported as NaN (read-only)."""
        return self._mask(UpdateOutcome.SKIPPED)

    @property
    def rejected(self) -> NDArray[np.bool_]:
        """(M,) bool: the updates that were rejected (read-only)."""
        return self._mask(UpdateOutcome.REJECTED)

    def _mask(self, outcome: UpdateOutcome) -> NDArray[np.bool_]:
        mask = np.array([o is outcome for o in self.outcome], dtype=bool)
        mask.flags.writeable = False
        return mask


@dataclass(frozen=True, eq=False)
class MissionLog:
    """A run on the log grid ``t`` (s from the calendar ``epoch``): ``truth`` per satellite and ``estimates`` per
    (owner, target) as ephemerides (estimates with covariances, NaN rows between wakes), ``filters`` per
    (owner, target), and per satellite the manoeuvres carried out, in time order and at their exact times (not on
    the log grid): ``commanded`` as the world held them when they fired (ECI, pointed onboard) and ``executed`` as
    the world applied them (equal to the commanded ones until execution errors arrive). A cancelled command is in
    neither. Keys are in satellite order (pairs by owner, then target), whatever order flight software ran in."""

    epoch: datetime
    t: F64
    truth: dict[Satellite, Ephemeris]
    estimates: dict[Pair, Ephemeris]
    filters: dict[Pair, FilterLog]
    commanded: dict[Satellite, tuple[Manoeuvre, ...]]
    executed: dict[Satellite, tuple[Manoeuvre, ...]]


class _FilterChannel:
    def __init__(self, n: int) -> None:
        self.x = np.full((n, 6), np.nan)
        self.P = np.full((n, 6, 6), np.nan)
        self.unabsorbed_run = np.full(n, np.nan)
        self.updates: list[UpdateRecord] = []


class Recorder:
    """Records on ticks 0, ``log_ticks``, 2 ``log_ticks``, ... up to the clock's last tick. ``recording`` switches
    channels off for training: ``"full"`` keeps every channel, ``"thin"`` only truth and manoeuvres (no estimates or
    filter statistics), ``"off"`` nothing (the log has no rows and no manoeuvres). Raises ``ValueError`` for any
    other ``recording``."""

    def __init__(
        self, clock: Clock, satellites: tuple[Satellite, ...], log_ticks: int, recording: Recording = "full"
    ) -> None:
        if recording not in get_args(Recording.__value__):
            raise ValueError(f"recording must be one of {get_args(Recording.__value__)}, got {recording!r}")
        self.clock = clock
        self.satellites = satellites
        self.log_ticks = log_ticks
        self.recording = recording
        self._truth_on = recording != "off"
        self._filters_on = recording == "full"
        self._ks = range(0, clock.n_ticks + 1, log_ticks) if self._truth_on else range(0)
        self._truth = np.full((len(satellites), len(self._ks), 6), np.nan)
        self._filters: dict[Pair, _FilterChannel] = {}
        self._rows = 0  # log-grid rows reached
        self._manoeuvres: dict[Satellite, list[tuple[Manoeuvre, Manoeuvre]]] = {sat: [] for sat in satellites}

    def _row(self, k: int) -> int | None:
        return k // self.log_ticks if k % self.log_ticks == 0 else None

    def record_truth(self, k: int, states: F64) -> None:
        """The (S, 6) truth at tick ``k`` (in satellite order), kept if ``k`` is on the log grid."""
        row = self._row(k) if self._truth_on else None
        if row is not None:
            self._truth[:, row] = states
            self._rows = max(self._rows, row + 1)

    def record_manoeuvre(self, satellite: Satellite, commanded: Manoeuvre, executed: Manoeuvre) -> None:
        """A manoeuvre the world carried out for ``satellite``: as commanded and as executed."""
        if not self._truth_on:
            return
        self._manoeuvres[satellite].append((commanded, executed))

    def record_output(self, owner: Satellite, output: FlightSoftwareOutput) -> None:
        """``owner``'s report from one wake. Raises ``ValueError`` for an estimate off the log grid (when recorded)."""
        if not self._filters_on:
            return
        for estimate in output.estimates:
            row = self._row(estimate.k)
            if row is None:
                raise ValueError(
                    f"{owner.name}'s estimate of {estimate.target.name} at t = {estimate.t} s is not on the log grid "
                    f"(every {self.clock.interval(0, self.log_ticks)} s)"
                )
            channel = self._channel((owner, estimate.target))
            channel.x[row], channel.P[row] = estimate.x, estimate.P
            channel.unabsorbed_run[row] = estimate.unabsorbed_run
        for update in output.updates:
            self._channel((owner, update.target)).updates.append(update)

    def _channel(self, pair: Pair) -> _FilterChannel:
        if pair not in self._filters:
            self._filters[pair] = _FilterChannel(len(self._ks))
        return self._filters[pair]

    def log(self) -> MissionLog:
        """The mission log of the log-grid rows reached so far."""
        epoch, n = self.clock.epoch, self._rows
        t = self.clock.times(self._ks[:n])
        truth = {sat: Ephemeris(epoch, t, self._truth[i, :n]) for i, sat in enumerate(self.satellites)}
        estimates, filters = {}, {}
        # In satellite order of (owner, target), so the log doesn't depend on the order flight software ran in.
        order = {sat: i for i, sat in enumerate(self.satellites)}
        for pair in sorted(self._filters, key=lambda pair: (order[pair[0]], order[pair[1]])):
            channel = self._filters[pair]
            estimates[pair] = Ephemeris(epoch, t, channel.x[:n], channel.P[:n])
            filters[pair] = FilterLog(
                unabsorbed_run=read_only(channel.unabsorbed_run[:n]),
                t=read_only([u.t for u in channel.updates]),
                sensor=tuple(u.sensor for u in channel.updates),
                outcome=tuple(u.outcome for u in channel.updates),
                nis=read_only([u.nis for u in channel.updates]),
            )
        return MissionLog(
            epoch=epoch,
            t=t,
            truth=truth,
            estimates=estimates,
            filters=filters,
            commanded={sat: tuple(c for c, _ in pairs) for sat, pairs in self._manoeuvres.items()},
            executed={sat: tuple(e for _, e in pairs) for sat, pairs in self._manoeuvres.items()},
        )
