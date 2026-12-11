"""RIC frame transforms about a chief.

The RIC frame is rectilinear and centred on the chief: R along the chief's position, C along its orbit normal
r x v and I = C x R. A chief is just a state, (6,) or an (N, 6) chief ephemeris, so a virtual chief works exactly
like a real one.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

type _F64 = NDArray[np.float64]


def ric_basis(chief: ArrayLike) -> _F64:
    """Rows (R, I, C) of the RIC basis in inertial axes: (3, 3) for a chief (6,), (N, 3, 3) for (N, 6).

    ``basis @ x`` takes inertial components to RIC components. A NaN chief row (no state at that time) gives a
    NaN basis; a finite chief with r x v = 0 (r = 0, or rectilinear motion) has no orbit normal and raises
    ``ValueError``.
    """
    c = np.asarray(chief, dtype=np.float64)
    if c.ndim not in (1, 2) or c.shape[-1] != 6:
        raise ValueError(f"chief must be a state (6,) or a chief ephemeris (N, 6), got shape {c.shape}")
    r, v = c[..., :3], c[..., 3:]
    h = np.cross(r, v)
    degenerate = np.atleast_1d(np.all(h == 0, axis=-1))
    if degenerate.any():
        raise ValueError(f"chief has r x v = 0 (no orbit normal) at row {int(np.argmax(degenerate))}")
    r_hat = r / np.linalg.norm(r, axis=-1, keepdims=True)
    c_hat = h / np.linalg.norm(h, axis=-1, keepdims=True)
    i_hat = np.cross(c_hat, r_hat)
    return np.stack([r_hat, i_hat, c_hat], axis=-2)


def ric_relative_position(chief: ArrayLike, positions: ArrayLike) -> _F64:
    """Positions relative to the chief's, in RIC components: (3,) or (N, 3).

    ``positions`` (3,) or (N, 3) broadcasts against ``chief`` (6,) or (N, 6), so one chief can serve many
    positions and a chief ephemeris pairs row by row with positions on the same time grid.
    """
    c = np.asarray(chief, dtype=np.float64)
    return vector_to_ric(c, np.asarray(positions, dtype=np.float64) - c[..., :3])


def vector_to_ric(chief: ArrayLike, vectors: ArrayLike) -> _F64:
    """Any vectors (such as the Sun's direction) in the chief's RIC axes: rotation only, no offset.

    Shapes broadcast as in `ric_relative_position`.
    """
    return np.einsum("...ij,...j->...i", ric_basis(chief), np.asarray(vectors, dtype=np.float64))


def vector_from_ric(chief: ArrayLike, vectors: ArrayLike) -> _F64:
    """RIC components back to inertial axes, the inverse of `vector_to_ric`. Shapes broadcast the same way."""
    return np.einsum("...ji,...j->...i", ric_basis(chief), np.asarray(vectors, dtype=np.float64))


def covariance_to_ric(chief: ArrayLike, covariances: ArrayLike) -> _F64:
    """Position (3, 3) or full-state (6, 6) covariances re-expressed in the chief's RIC axes, as B P Bᵀ.

    For 6 x 6, B is block-diagonal (the basis for position and again for velocity), so the velocity components
    are inertial velocity re-expressed in RIC axes, not rates in the rotating frame: this rotates components
    only. ``covariances`` (n, n) or (N, n, n) broadcasts against ``chief`` (6,) or (N, 6).
    """
    p = np.asarray(covariances, dtype=np.float64)
    n = p.shape[-1]
    if p.ndim < 2 or n not in (3, 6) or p.shape[-2] != n:
        raise ValueError(f"covariances must be (3, 3) or (6, 6) per row, got shape {p.shape}")
    b = ric_basis(chief)
    if n == 6:
        z = np.zeros_like(b)
        b = np.concatenate([np.concatenate([b, z], axis=-1), np.concatenate([z, b], axis=-1)], axis=-2)
    return b @ p @ np.swapaxes(b, -1, -2)
