"""Observation geometry between satellites: inter-satellite range and the sun angle.

Both functions take positions (3,) or (N, 3), not satellites or ephemerides, and broadcast against each other.
"""

import numpy as np
from numpy.typing import ArrayLike

from tag.propagation._types import F64


def inter_satellite_range(r_a: ArrayLike, r_b: ArrayLike) -> F64:
    """Euclidean distance between positions ``r_a`` and ``r_b``: a scalar for (3,), (N,) for (N, 3)."""
    d = np.asarray(r_b, dtype=np.float64) - np.asarray(r_a, dtype=np.float64)
    return np.asarray(np.linalg.norm(d, axis=-1))


def sun_angle(observer_r: ArrayLike, target_r: ArrayLike, sun_dir: ArrayLike) -> F64:
    """Sun angle at the observer, in radians in [0, π]: a scalar for (3,) inputs, (N,) for (N, 3).

    The angle between the observer's line of sight to the target and the Sun direction: 0 puts the Sun in the
    observer's face (the target lies sunward), π at its back. It is not the optical phase angle, which is
    measured at the target (roughly π minus this). The Sun is taken at infinity, so ``sun_dir`` (any length,
    such as `sun_direction`'s output) is the same for both satellites. Coincident observer and target have no
    line of sight and give NaN, as does a zero-length ``sun_dir``. Computed as atan2(|l x s|, l · s), accurate
    near 0 and π.
    """
    los = np.asarray(target_r, dtype=np.float64) - np.asarray(observer_r, dtype=np.float64)
    s = np.asarray(sun_dir, dtype=np.float64)
    los, s = np.broadcast_arrays(los, s)
    angle = np.arctan2(np.linalg.norm(np.cross(los, s), axis=-1), np.einsum("...i,...i->...", los, s))
    undefined = np.all(los == 0, axis=-1) | np.all(s == 0, axis=-1)
    return np.asarray(np.where(undefined, np.nan, angle))
