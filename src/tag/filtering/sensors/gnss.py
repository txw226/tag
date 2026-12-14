"""Onboard GNSS receiver giving position fixes."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from tag.filtering.sensors.base import Sensor


class GnssPosition(Sensor):
    """Position fix z = [x, y] (``dim=2``) or z = [x, y, z] (``dim=3``, position at
    state indices 0 to 2) with independent noise ``std`` per axis.

    Linear (H = [I 0]) but usually slow: ``every=10`` gives 2 Hz at a 20 Hz
    filter rate. Blank rows of its series to NaN to simulate an outage.
    """

    def __init__(self, std: float, every: int = 10, name: str = "GNSS", dim: int = 2) -> None:
        if dim not in (2, 3):
            raise ValueError(f"dim must be 2 or 3, got {dim}")
        super().__init__([std] * dim, every, name)
        self.dim = dim
        self._H: dict[int, NDArray] = {}  # H by state length: it's constant, and built once each

    def h(self, x: NDArray) -> NDArray:
        return np.array(x[: self.dim], dtype=float)

    def H_jac(self, x: NDArray) -> NDArray:
        n = len(x)
        if n not in self._H:
            self._H[n] = self._pad(np.eye(self.dim), x)
        return self._H[n].copy()
