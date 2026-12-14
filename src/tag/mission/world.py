"""The world: the only holder of truth (ADR 0005).

Per satellite it holds the true ECI state, steps it one base tick at a time with the shared burn-step propagation
(two-body) plus that tick's white-noise acceleration kick, and holds the true sensor models, which measure the truth
snapshot at their exact times. It carries out each satellite's commanded manoeuvres (ECI, pointed onboard by its
flight software) at their exact times within the tick, as executed manoeuvres scattered by an optional execution-error
model. At reset it draws each owner's initial knowledge of a target
from the truth. Each satellite's truth noise and execution errors, each sensor's noise and each initial-knowledge draw
come from its own random stream, keyed by name (:mod:`tag.mission._random`).

Truth is kept as one (S, 6) array, so stepping it is a function of arrays (a batched or compiled step can replace
:meth:`World.advance` without changing the API).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from tag.mission._frozen import F64, read_only
from tag.mission._random import stream
from tag.mission.boundary import InitialKnowledge, Measurement
from tag.mission.clock import Clock
from tag.mission.schedule import check_commands
from tag.mission.sensors import TrueSensor
from tag.propagation import (
    EARTH_MU,
    ExecutionErrorModel,
    Manoeuvre,
    Satellite,
    WhiteNoiseAcceleration,
    propagate_burn_step,
    propagate_kicked,
    propagate_many,
)

__all__ = ["CarriedOutManoeuvre", "World"]


class CarriedOutManoeuvre(NamedTuple):
    """A manoeuvre the world carried out for ``satellite``: as ``commanded`` (ECI, pointed onboard) and as
    ``executed`` (the same object without an execution-error model)."""

    satellite: Satellite
    commanded: Manoeuvre
    executed: Manoeuvre


class World:
    """Truth for ``initial_states`` (ECI, at tick 0, in the order given) on ``clock``, with white-noise acceleration
    of spectral density ``accel_psd`` (km^2/s^3 per axis) and the true ``sensors`` (unique names, observers and
    targets among the satellites, periods whole multiples of the base tick). ``seed`` roots every random stream.
    ``execution_error`` scatters every executed manoeuvre about its command (None: executed exactly as commanded).

    Raises ``ValueError`` for a duplicate sensor name, a sensor on an unknown satellite or a bad period (naming it).
    """

    def __init__(
        self,
        clock: Clock,
        initial_states: Mapping[Satellite, ArrayLike],
        accel_psd: float,
        sensors: Sequence[TrueSensor],
        seed: np.random.SeedSequence,
        mu: float = EARTH_MU,
        execution_error: ExecutionErrorModel | None = None,
    ) -> None:
        self.clock = clock
        self.mu = mu
        self.satellites: tuple[Satellite, ...] = tuple(initial_states)
        self._index = {sat: i for i, sat in enumerate(self.satellites)}
        self._states = np.array([np.asarray(initial_states[s], dtype=float).reshape(6) for s in self.satellites])
        self._noise = WhiteNoiseAcceleration(accel_psd, clock.base_tick)
        self._seed = seed
        self._truth_rngs = [stream(seed, "truth", sat.name) for sat in self.satellites]
        self.execution_error = execution_error
        self._execution_rngs = [stream(seed, "execution", sat.name) for sat in self.satellites]
        self.sensors: tuple[TrueSensor, ...] = tuple(sensors)
        names = [s.name for s in self.sensors]
        for sensor in self.sensors:
            if names.count(sensor.name) > 1:
                raise ValueError(f"sensor name {sensor.name!r} is used more than once")
            for role in ("observer", "target"):
                if getattr(sensor, role) not in self._index:
                    raise ValueError(f"sensor {sensor.name!r}: {role} {getattr(sensor, role)!r} is not in the world")
        self._sensor_ticks = [clock.ticks(s.period, f"period of sensor {s.name!r}") for s in self.sensors]
        self._sensor_rngs = [stream(seed, "sensor", s.name) for s in self.sensors]
        self._commands: list[dict[int, Manoeuvre]] = [{} for _ in self.satellites]
        self.k = 0

    @property
    def states(self) -> F64:
        """Every satellite's true ECI state (S, 6) at the current tick, in satellite order: a read-only view, for
        the loop's recorder and referee only (never handed to a flight software)."""
        view = self._states.view()
        view.flags.writeable = False
        return view

    def state(self, satellite: Satellite) -> F64:
        """``satellite``'s true ECI state at the current tick (a read-only copy)."""
        return read_only(self._states[self._index[satellite]])

    def initial_knowledge(self, owner: Satellite, target: Satellite, covariance: ArrayLike) -> InitialKnowledge:
        """``owner``'s initial knowledge of ``target`` at the current tick: the true state plus a draw from
        N(0, ``covariance``) (symmetric positive semi-definite (6, 6); zero gives the truth), from the stream of
        the pair. Raises ``ValueError`` for an unknown satellite or a covariance of the wrong shape."""
        for sat in (owner, target):
            if sat not in self._index:
                raise ValueError(f"initial knowledge for {sat!r}, which is not in the world")
        P = np.array(covariance, dtype=float)
        if P.shape != (6, 6):
            raise ValueError(
                f"initial knowledge covariance of {owner.name}->{target.name} must be (6, 6), got {P.shape}"
            )
        # A symmetric square root, so a singular (even zero) covariance is fine.
        eigenvalues, vectors = np.linalg.eigh(P)
        root = vectors * np.sqrt(np.clip(eigenvalues, 0.0, None))
        rng = stream(self._seed, "knowledge", owner.name, target.name)
        x = self._states[self._index[target]] + root @ rng.standard_normal(6)
        return InitialKnowledge(target=target, k=self.k, t=self.clock.time(self.k), x=x, P=P)

    def set_commands(self, satellite: Satellite, commands: Sequence[Manoeuvre]) -> None:
        """Replace ``satellite``'s pending commanded manoeuvres with ``commands`` (ECI, time order). Raises
        ``ValueError`` for a RIC command (a flight software points its burns itself), one at or before the current
        tick, times not strictly increasing, or two in one base tick."""
        for m in commands:
            if m.frame != "eci":
                raise ValueError(
                    f"{satellite.name} commanded a {m.frame!r} manoeuvre at t = {m.t} s; commands reach the world in "
                    "ECI (the flight software points them with its own estimate)"
                )
        commands = tuple(commands)
        check_commands(self.clock, self.k, commands, f"commanded for {satellite.name}")
        self._commands[self._index[satellite]] = {self.clock.tick_of(m.t)[0]: m for m in commands}

    def next_event_tick(self) -> int | None:
        """The first tick after the current one at which a sensor samples or a commanded manoeuvre's step ends
        (None if neither ever happens)."""
        k = self.k
        ticks = [self.clock.next_multiple(k, every) for every in self._sensor_ticks]
        ticks += [min(commands) for commands in self._commands if commands]
        return min(ticks, default=None)

    def advance(self, ticks: int = 1) -> tuple[CarriedOutManoeuvre, ...]:
        """Step every satellite's truth ``ticks`` base ticks, from tick k to k + ``ticks``, one tick at a time:
        two-body over the base tick through any commanded manoeuvre in (t_j, t_{j+1}] at its exact offset, plus
        that tick's noise kick. The kicks of all ``ticks`` ticks are drawn at once (equal to drawing them tick by
        tick, so the result doesn't depend on how the ticks are grouped); every stretch of ticks without a burn is
        stepped in one compiled call (:func:`~tag.propagation.propagate_kicked`), and a tick with a burn
        propagates its burning satellites through :func:`~tag.propagation.propagate_burn_step`. Returns
        a :class:`CarriedOutManoeuvre` for each manoeuvre carried out, in time order (executed = commanded,
        the same object, without an execution-error model; otherwise an ECI manoeuvre at the same time drawn from
        the satellite's own execution stream, only when it burns)."""
        normals = np.empty((len(self.satellites), ticks, 6))
        for rng, z in zip(self._truth_rngs, normals, strict=True):
            rng.standard_normal(out=z)
        kicks = self._noise.kicks(normals).transpose(1, 0, 2)  # (ticks, S, 6), each satellite's draw(rng, ticks)
        dt = self.clock.base_tick
        start, end = self.k, self.k + ticks
        burn_ticks = sorted({k for commands in self._commands for k in commands if start < k <= end})
        done = []
        for k in [*burn_ticks, None]:
            # The burn-free ticks before k (to the end for None), then tick k itself.
            stop = end if k is None else k - 1
            if stop > self.k:
                self._states = propagate_kicked(self._states, dt, kicks[self.k - start : stop - start], self.mu)
                self.k = stop
            if k is None:
                break
            x = propagate_many(self._states, [dt], self.mu)[:, 0]
            for i, commands in enumerate(self._commands):
                command = commands.pop(k, None)
                if command is not None:
                    tau = self.clock.tick_of(command.t)[1]
                    executed = command
                    if self.execution_error is not None:
                        executed = Manoeuvre(
                            command.t, self.execution_error.execute(command.dv, self._execution_rngs[i])
                        )
                    x[i] = propagate_burn_step(self._states[i], dt, executed.dv, tau, mu=self.mu)
                    done.append(CarriedOutManoeuvre(self.satellites[i], command, executed))
            self._states = x + kicks[k - 1 - start]
            self.k = k
        return tuple(done)

    def measure(self) -> tuple[Measurement, ...]:
        """The measurements of every sensor due at the current tick, from the truth snapshot, in sensor order."""
        k, t = self.k, self.clock.time(self.k)
        out = []
        for sensor, every, rng in zip(self.sensors, self._sensor_ticks, self._sensor_rngs, strict=True):
            if k % every == 0:
                z = sensor.measure(
                    self._states[self._index[sensor.observer]], self._states[self._index[sensor.target]], rng
                )
                out.append(
                    Measurement(k=k, t=t, sensor=sensor.name, observer=sensor.observer, target=sensor.target, z=z)
                )
        return tuple(out)
