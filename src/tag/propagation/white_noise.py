"""White-noise acceleration: unmodelled forces as a continuous white-noise acceleration of spectral density ``q``.

``q`` is in km^2/s^3 per axis (with the default units): the velocity variance grows by ``q`` per second. Over an
interval ``dt`` the state change it causes, for a free particle, is zero-mean Gaussian with covariance

    q * [[dt^3/3 I, dt^2/2 I], [dt^2/2 I, dt I]]

(:func:`white_noise_acceleration_covariance`). Consecutive intervals add up exactly, so a truth kicked by this
over every base tick has the same statistics at any tick, and a filter's process noise over any interval follows
from the same ``q``. The formula ignores gravity's coupling within the interval, a relative error of about
(n dt)^2 (1e-4 for LEO at 10 s); a filter predicting over a longer interval sub-steps it (see
:class:`tag.filtering.models.OrbitModel`).
"""

from __future__ import annotations

import math

import numpy as np

from tag.propagation._types import F64


def _checked(q: float, dt: float) -> tuple[float, float]:
    q, dt = float(q), float(dt)
    if not (math.isfinite(q) and q >= 0):
        raise ValueError(f"spectral density q must be finite and >= 0, got {q}")
    if not (math.isfinite(dt) and dt > 0):
        raise ValueError(f"dt must be finite and > 0, got {dt}")
    return q, dt


def _covariance(q: float, dt: float) -> F64:
    # Written out entry by entry: np.block costs several times more, and a filter calls this on every predict.
    p, c, v = q * (dt**3 / 3), q * (dt**2 / 2), q * dt
    return np.array(
        [
            [p, 0.0, 0.0, c, 0.0, 0.0],
            [0.0, p, 0.0, 0.0, c, 0.0],
            [0.0, 0.0, p, 0.0, 0.0, c],
            [c, 0.0, 0.0, v, 0.0, 0.0],
            [0.0, c, 0.0, 0.0, v, 0.0],
            [0.0, 0.0, c, 0.0, 0.0, v],
        ]
    )


def white_noise_acceleration_covariance(q: float, dt: float) -> F64:
    """(6, 6) covariance of the position/velocity change a white-noise acceleration of spectral density ``q``
    (per axis, >= 0) causes over ``dt`` (> 0). Raises ``ValueError`` otherwise."""
    q, dt = _checked(q, dt)
    return _covariance(q, dt)


class WhiteNoiseAcceleration:
    """Exact correlated kicks of a white-noise acceleration over one interval ``dt``, for stepping a truth.

    ``covariance`` is :func:`white_noise_acceleration_covariance` ``(q, dt)``; its Cholesky factor is computed once.
    ``draw(rng)`` gives one kick (6,), ``draw(rng, n)`` n kicks (n, 6), each from 6 standard normals of ``rng``; the
    n kicks equal n single draws bit for bit, so a truth can draw the kicks of several ticks at once. ``kicks(z)``
    scales given normals the same way.
    """

    def __init__(self, q: float, dt: float) -> None:
        q, dt = _checked(q, dt)
        self.q, self.dt = q, dt
        unit = _covariance(1.0, dt)
        self.covariance: F64 = _covariance(q, dt)
        # Factor the q = 1 matrix (positive definite for dt > 0), so q = 0 just gives a zero factor. The factor is
        # [[a I, 0], [b I, c I]], applied elementwise (not as a matrix product, whose rounding can depend on how
        # many kicks are drawn at once), so n kicks drawn together equal n drawn one at a time bit for bit.
        factor = np.sqrt(q) * np.linalg.cholesky(unit)
        self._diagonal: F64 = np.diag(factor).copy()
        self._cross = float(factor[3, 0])

    def draw(self, rng: np.random.Generator, n: int | None = None) -> F64:
        """One kick (6,), or ``n`` kicks (n, 6), equal bit for bit to ``n`` single draws from the same ``rng``."""
        return self.kicks(rng.standard_normal(6 if n is None else (n, 6)))

    def kicks(self, z: F64) -> F64:
        """The kicks (..., 6) made from standard normals ``z`` (..., 6), elementwise, so normals drawn from several
        streams into one array give each stream's :meth:`draw` bit for bit."""
        kicks = z * self._diagonal
        kicks[..., 3:] += self._cross * z[..., :3]
        return kicks
