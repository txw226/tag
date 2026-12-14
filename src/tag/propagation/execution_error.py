"""Manoeuvre execution errors: how far an executed impulsive Δv scatters about the commanded one.

A thruster never delivers exactly the commanded Δv. :class:`ExecutionErrorModel` scatters it in magnitude (a
relative error, Gaussian with ``magnitude_std``) and in pointing (the direction tilted by a small angle, Gaussian
with ``pointing_std`` radians on each of the two axes across the burn, so isotropic about it). To first order the
error Δv_exec − Δv is zero-mean Gaussian with covariance

    |Δv|^2 (magnitude_std^2 u u^T + pointing_std^2 (I − u u^T)),   u = Δv / |Δv|

(:meth:`ExecutionErrorModel.covariance`), which a filter adds to its velocity covariance at a burn it knows only as
commanded. The truth draws exact executions (:meth:`ExecutionErrorModel.execute`).
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from tag.propagation._types import F64

__all__ = ["ExecutionErrorModel"]


def _dv(dv: npt.ArrayLike) -> F64:
    vector = np.asarray(dv, dtype=float)
    if vector.shape != (3,):
        raise ValueError(f"dv must have shape (3,), got {vector.shape}")
    if not np.isfinite(vector).all():
        raise ValueError(f"dv must be finite, got {vector}")
    return vector


class ExecutionErrorModel:
    """Magnitude and pointing scatter of an impulsive manoeuvre: ``magnitude_std`` relative (e.g. 0.01 = 1 %),
    ``pointing_std`` in radians per axis across the burn. Both finite and >= 0 (``ValueError`` otherwise); zero
    for both executes every command exactly."""

    def __init__(self, magnitude_std: float, pointing_std: float) -> None:
        for name, value in (("magnitude_std", magnitude_std), ("pointing_std", pointing_std)):
            if not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be finite and >= 0, got {value}")
        self.magnitude_std = float(magnitude_std)
        self.pointing_std = float(pointing_std)

    def covariance(self, dv: npt.ArrayLike) -> F64:
        """(3, 3) covariance of the executed Δv's error about the commanded ``dv`` (3,), to first order (zero for
        a zero ``dv``)."""
        dv = _dv(dv)
        norm2 = float(dv @ dv)
        if norm2 == 0.0:
            return np.zeros((3, 3))
        along = np.outer(dv, dv) / norm2
        return norm2 * (self.magnitude_std**2 * along + self.pointing_std**2 * (np.eye(3) - along))

    def execute(self, dv: npt.ArrayLike, rng: np.random.Generator) -> F64:
        """The executed Δv (3,) for the commanded ``dv``: the magnitude scaled by 1 + ``magnitude_std``·n₀ and the
        direction tilted by the angle ``pointing_std``·|(n₁, n₂)| toward (n₁, n₂) in a plane basis across the burn.
        Always draws three standard normals from ``rng``; a zero ``dv`` or zero scatter returns ``dv`` exactly."""
        dv = _dv(dv)
        n = rng.standard_normal(3)
        norm = float(np.linalg.norm(dv))
        if norm == 0.0 or self.magnitude_std == self.pointing_std == 0.0:
            return dv.copy()
        u = dv / norm
        # Any orthonormal basis across u will do (the tilt is isotropic): start from the axis least along u.
        e1 = np.cross(u, np.eye(3)[int(np.argmin(np.abs(u)))])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(u, e1)
        tilt = self.pointing_std * (n[1] * e1 + n[2] * e2)
        angle = float(np.linalg.norm(tilt))
        direction = u if angle == 0.0 else math.cos(angle) * u + math.sin(angle) * tilt / angle
        return (1.0 + self.magnitude_std * n[0]) * norm * direction
