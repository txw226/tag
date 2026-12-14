"""The world's true sensor models.

A true sensor has an observer and a target (the same satellite for GNSS) and a period; the world calls
:meth:`TrueSensor.measure` on the truth snapshot at every tick that is a whole multiple of the period, with the
sensor's own random stream, and the measurement goes to the observer's flight software. A flight software holds its
own assumed models, separate objects built from the same parameters by default (e.g.
:meth:`GnssSensor.assumed_model`), so a mis-modelled sensor can be tested on purpose. An assumed model acts on the
state of the target (6,) for an absolute sensor (observer = target, e.g. GNSS) and on the stacked [observer, target]
states (12,) for a relative one (e.g. :class:`RangeBearingSensor`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Protocol

import numpy as np

from tag.filtering.sensors import GnssPosition, RelativeRangeBearing
from tag.mission._frozen import F64
from tag.propagation import Satellite

__all__ = ["GnssSensor", "RangeBearingSensor", "TrueSensor"]


class TrueSensor(Protocol):
    """A sensor as the world models it. ``name`` is unique in a scenario and keys the sensor's random stream."""

    @property
    def name(self) -> str: ...

    @property
    def observer(self) -> Satellite: ...

    @property
    def target(self) -> Satellite: ...

    @property
    def period(self) -> float:
        """Seconds between samples, a whole multiple of the base tick."""
        ...

    def measure(self, observer_state: F64, target_state: F64, rng: np.random.Generator) -> F64:
        """A noisy measurement from the true ECI states (6,) of observer and target."""
        ...


@dataclass(frozen=True)
class GnssSensor:
    """A GNSS receiver on ``satellite``: its ECI position (km) with independent noise ``std`` (km) per axis, every
    ``period`` seconds. Observer and target are both ``satellite``."""

    name: str
    satellite: Satellite
    period: float
    std: float

    def __post_init__(self) -> None:
        if not (np.isfinite(self.std) and self.std >= 0):
            raise ValueError(f"GNSS std must be finite and >= 0, got {self.std}")

    @property
    def observer(self) -> Satellite:
        return self.satellite

    @property
    def target(self) -> Satellite:
        return self.satellite

    def measure(self, observer_state: F64, target_state: F64, rng: np.random.Generator) -> F64:
        return target_state[:3] + rng.standard_normal(3) * self.std

    def assumed_model(self) -> GnssPosition:
        """A flight software's model of this sensor, from the same parameters: ``GnssPosition(std, dim=3)``."""
        return GnssPosition(self.std, every=1, name=self.name, dim=3)


@dataclass(frozen=True)
class RangeBearingSensor:
    """A relative sensor on ``observer`` measuring ``target`` every ``period`` seconds: range (km, noise
    ``range_std``) and the azimuth and elevation of the line of sight in ECI axes (rad, noise ``bearing_std`` each),
    as :class:`~tag.filtering.sensors.RelativeRangeBearing`; azimuth wrapped to (-pi, pi]. Raises ``ValueError``
    if observer and target are the same satellite or a noise level isn't finite and >= 0."""

    name: str
    observer: Satellite
    target: Satellite
    period: float
    range_std: float
    bearing_std: float

    def __post_init__(self) -> None:
        if self.observer == self.target:
            raise ValueError(f"relative sensor {self.name!r}: observer and target must differ, got {self.observer!r}")
        for label in ("range_std", "bearing_std"):
            value = getattr(self, label)
            if not (np.isfinite(value) and value >= 0):
                raise ValueError(f"relative sensor {self.name!r}: {label} must be finite and >= 0, got {value}")

    def measure(self, observer_state: F64, target_state: F64, rng: np.random.Generator) -> F64:
        model = self._model
        clean = model.h(np.concatenate([observer_state, target_state]))
        return model.wrap(clean + rng.standard_normal(3) * model.noise_std)

    @cached_property
    def _model(self) -> RelativeRangeBearing:
        """The world's own instance of the measurement function (never handed to a flight software)."""
        return self.assumed_model()

    def assumed_model(self) -> RelativeRangeBearing:
        """A flight software's model of this sensor, from the same parameters, acting on [observer, target] (12,)."""
        return RelativeRangeBearing(self.range_std, self.bearing_std, every=1, name=self.name)
