"""The world: the only holder of truth (ADR 0005).

Per satellite it holds the true ECI state, steps it one base tick at a time with the shared burn-step propagation
(two-body) plus that tick's white-noise acceleration kick, and holds the true sensor models, which measure the truth
snapshot at their exact times. At reset it draws each owner's initial knowledge of a target from the truth. Each
satellite's truth noise, each sensor's noise and each initial-knowledge draw come from its own random stream, keyed by
name (:mod:`tag.mission._random`).

Truth is kept as one (S, 6) array, so stepping it is a function of arrays (a batched or compiled step can replace
:meth:`World.advance` without changing the API).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike

from tag.mission._frozen import F64, read_only
from tag.mission._random import stream
from tag.mission.boundary import InitialKnowledge, Measurement
from tag.mission.clock import Clock
from tag.mission.sensors import TrueSensor
from tag.propagation import EARTH_MU, Manoeuvre, Satellite, WhiteNoiseAcceleration, propagate_burn_step

__all__ = ["World"]


class World:
    """Truth for ``initial_states`` (ECI, at tick 0, in the order given) on ``clock``, with white-noise acceleration
    of spectral density ``accel_psd`` (km^2/s^3 per axis) and the true ``sensors`` (unique names, observers and
    targets among the satellites, periods whole multiples of the base tick). ``seed`` roots every random stream.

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
    ) -> None:
        self.clock = clock
        self.mu = mu
        self.satellites: tuple[Satellite, ...] = tuple(initial_states)
        self._index = {sat: i for i, sat in enumerate(self.satellites)}
        self._states = np.array([np.asarray(initial_states[s], dtype=float).reshape(6) for s in self.satellites])
        self._noise = WhiteNoiseAcceleration(accel_psd, clock.base_tick)
        self._seed = seed
        self._truth_rngs = [stream(seed, "truth", sat.name) for sat in self.satellites]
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
        """Replace ``satellite``'s pending commanded manoeuvres. Executing them is #76's; until then a non-empty list
        raises ``NotImplementedError``."""
        if commands:
            raise NotImplementedError("executing commanded manoeuvres arrives with the command schedule (#76)")

    def advance(self) -> None:
        """Step every satellite's truth from tick k to k + 1: two-body over the base tick, plus its noise kick."""
        dt = self.clock.base_tick
        for i, rng in enumerate(self._truth_rngs):
            self._states[i] = propagate_burn_step(self._states[i], dt, mu=self.mu) + self._noise.draw(rng)
        self.k += 1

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
