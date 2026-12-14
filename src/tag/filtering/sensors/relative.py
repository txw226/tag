"""Relative range and bearing from an observer to a target in 3D."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from tag.filtering.sensors.base import Sensor, wrap_angle


class RelativeRangeBearing(Sensor):
    """Range and bearing from an observer to a target: z = [range, azimuth, elevation] of the relative position
    d = r_target - r_observer, with azimuth = atan2(d_y, d_x) in (-pi, pi] and elevation = atan2(d_z, |d_xy|) in
    [-pi/2, pi/2], in the axes of the state (ECI for an orbit: inertially referenced angles, as a camera with a star
    tracker gives).

    It acts on the stacked state [observer (6), target (6)]: observer position at indices 0 to 2, target position at
    6 to 8 (velocities unused). Azimuth is undefined with the target straight above or below the observer (d_xy = 0).
    """

    def __init__(self, range_std: float, bearing_std: float, every: int = 1, name: str = "relative") -> None:
        super().__init__([range_std, bearing_std, bearing_std], every, name)

    @staticmethod
    def _relative(x: NDArray) -> NDArray:
        return np.asarray(x[6:9], dtype=float) - np.asarray(x[:3], dtype=float)

    def h(self, x: NDArray) -> NDArray:
        d = self._relative(x)
        horizontal = np.hypot(d[0], d[1])
        return np.array([np.linalg.norm(d), np.arctan2(d[1], d[0]), np.arctan2(d[2], horizontal)])

    def H_jac(self, x: NDArray) -> NDArray:
        dx, dy, dz = self._relative(x)
        horizontal2 = dx * dx + dy * dy
        horizontal = np.sqrt(horizontal2)
        rho2 = horizontal2 + dz * dz
        rho = np.sqrt(rho2)
        J = np.array(
            [
                [dx / rho, dy / rho, dz / rho],
                [-dy / horizontal2, dx / horizontal2, 0.0],
                [-dx * dz / (rho2 * horizontal), -dy * dz / (rho2 * horizontal), horizontal / rho2],
            ]
        )
        H = np.zeros((self.m, len(x)))
        H[:, :3] = -J
        H[:, 6:9] = J
        return H

    def residual(self, z: NDArray, z_pred: NDArray) -> NDArray:
        """Residual with the azimuth difference wrapped to (-pi, pi]."""
        y = np.asarray(z, dtype=float) - z_pred
        y[1] = wrap_angle(y[1])
        return y

    def wrap(self, z: NDArray) -> NDArray:
        z = np.array(z, dtype=float)
        z[..., 1] = wrap_angle(z[..., 1])
        return z
