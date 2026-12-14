"""Helpers for values crossing the world / flight software boundary: frozen dataclasses holding read-only arrays."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

type F64 = NDArray[np.float64]


def read_only(array: ArrayLike) -> F64:
    """A read-only float64 copy of ``array``, so no holder can reach the original by reference."""
    copy = np.array(array, dtype=np.float64)
    copy.flags.writeable = False
    return copy
