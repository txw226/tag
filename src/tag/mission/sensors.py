"""The world's true sensor models.

A true sensor has an observer and a target (the same satellite for GNSS) and a period; the world calls
:meth:`TrueSensor.measure` on the truth snapshot at every tick that is a whole multiple of the period, with the
sensor's own random stream, and the measurement goes to the observer's flight software. A flight software holds its
own assumed models, separate objects built from the same parameters by default (e.g.
:meth:`GnssSensor.assumed_model`), so a mis-modelled sensor can be tested on purpose.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from tag.filtering.sensors import GnssPosition
from tag.mission._frozen import F64
from tag.propagation import Satellite

__all__ = ["GnssSensor", "TrueSensor"]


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
