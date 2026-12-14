"""Extended Kalman filter.

Model:
    x_k = f(x_{k-1}, u_k) + w_k,   w_k ~ N(0, Q)
    z_k = h(x_k) + v_k,            v_k ~ N(0, R)

Variable intervals: ``predict(u, dt)`` calls ``f(x, u, dt)`` and ``F_jac(x, u, dt)`` and adds
``Q(x, u, dt)`` when ``Q`` is a function (a matrix ``Q`` is used as is); like ``f``, it gets the
previous posterior, so a model can make its process noise depend on the trajectory. Without a ``dt``
the filter's fixed ``dt`` (a constructor argument) is used the same way, and with neither
``f(x, u)``/``F_jac(x, u)`` are called and ``Q`` must be a matrix, as for the fixed-step sims.

The filter linearizes f around the previous posterior and h around the
prior. Jacobians come from user-supplied callables when given, otherwise
from central finite differences.

Several sensors can be fused: pass a measurement model (anything with ``h``,
``H_jac``, ``R`` and ``residual``, such as a :class:`tag.filtering.sensors.Sensor`) to
``update(z, sensor)``, or run :meth:`ExtendedKalmanFilter.filter_sensors`
over one measurement stream per sensor.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from tag.filtering.kalman._base import (
    AcceptPosterior,
    FilterResult,
    KalmanFilterBase,
    UpdateOutcome,
    _as_matrix,
    _controls,
    joseph_update,
)

# f(x, u) for a fixed step, or f(x, u, dt) for a filter predicting over a dt (see the module docstring).
TransitionFn = Callable[..., ArrayLike]
# Q(x, u, dt): process noise over the predict's dt from the previous posterior x, with control u.
ProcessNoiseFn = Callable[[NDArray, NDArray | None, float], ArrayLike]
MeasurementFn = Callable[[NDArray], ArrayLike]
ResidualFn = Callable[[NDArray, NDArray], ArrayLike]


class MeasurementModel(Protocol):
    """What ``update(z, sensor)`` needs from a sensor."""

    R: NDArray

    def h(self, x: NDArray) -> ArrayLike: ...
    def H_jac(self, x: NDArray) -> ArrayLike: ...
    def residual(self, z: NDArray, z_pred: NDArray) -> ArrayLike: ...


def _checked_dt(dt: float) -> float:
    dt = float(dt)
    if not (math.isfinite(dt) and dt > 0):
        raise ValueError(f"dt must be finite and > 0, got {dt}")
    return dt


def numerical_jacobian(fn: Callable[[NDArray], ArrayLike], x: ArrayLike, eps: float = 1e-6) -> NDArray:
    """Jacobian of ``fn`` at ``x`` by central differences.

    The step for component i is ``eps * max(1, |x_i|)``.
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    cols = []
    for i in range(x.size):
        step = eps * max(1.0, abs(x[i]))
        dx = np.zeros_like(x)
        dx[i] = step
        hi = np.asarray(fn(x + dx), dtype=float).reshape(-1)
        lo = np.asarray(fn(x - dx), dtype=float).reshape(-1)
        cols.append((hi - lo) / (2 * step))
    return np.column_stack(cols)


class ExtendedKalmanFilter(KalmanFilterBase):
    """Discrete-time extended Kalman filter.

    Args:
        f: transition ``f(x, u) -> x_next``; ``u`` is None when no control is given.
        h: default measurement ``h(x) -> z_pred``. Optional: without it, every
            update needs a ``sensor``.
        Q: (n, n) process noise covariance, or a function ``Q(x, u, dt) -> (n, n)`` of the
            previous posterior, the control and the predict's ``dt`` (then every predict needs a
            ``dt``, its own or the filter's).
        R: (m, m) measurement noise covariance for ``h``; required with ``h``.
        x0: (n,) initial state estimate.
        P0: (n, n) initial state covariance.
        F_jac: optional ``F_jac(x, u) -> (n, n)`` Jacobian of f (``F_jac(x, u, dt)`` when
            predicting over a dt); numerical if omitted.
        H_jac: optional ``H_jac(x) -> (m, n)`` Jacobian of h; numerical if omitted.
        residual: optional ``residual(z, z_pred) -> y``, e.g. to wrap angles.
            Defaults to ``z - z_pred``.
        eps: relative finite-difference step for numerical Jacobians.
        accept_posterior: optional ``accept_posterior(x, P) -> bool``; False makes the update a
            rejected update (the prior is kept). Checked per sensor in ``filter_sensors``.
            See :class:`KalmanFilterBase`.
        max_consecutive_unabsorbed: optional lock-out limit; ``None`` (default) only reports.
        dt: optional fixed step (finite, > 0) for a predict without its own ``dt``; with it,
            ``f``, ``F_jac`` and a callable ``Q`` are always given a ``dt``.
    """

    def __init__(
        self,
        f: TransitionFn,
        h: MeasurementFn | None,
        Q: ArrayLike | ProcessNoiseFn,
        R: ArrayLike | None,
        x0: ArrayLike,
        P0: ArrayLike,
        F_jac: TransitionFn | None = None,
        H_jac: Callable[[NDArray], ArrayLike] | None = None,
        residual: ResidualFn | None = None,
        eps: float = 1e-6,
        accept_posterior: AcceptPosterior | None = None,
        max_consecutive_unabsorbed: int | None = None,
        dt: float | None = None,
    ) -> None:
        x0 = np.array(x0, dtype=float).reshape(-1)
        n = x0.size
        if (h is None) != (R is None):
            raise ValueError("h and R must be given together (or both omitted to use sensors)")
        if R is not None:
            R = np.atleast_2d(np.array(R, dtype=float))
            if R.ndim != 2 or R.shape[0] != R.shape[1]:
                raise ValueError(f"R must be square (m, m), got {R.shape}")

        self.f, self.h = f, h
        self.F_jac, self.H_jac = F_jac, H_jac
        self.residual = residual
        self.eps = eps
        self.Q: NDArray | ProcessNoiseFn = Q if callable(Q) else _as_matrix("Q", Q, (n, n))
        self.dt = None if dt is None else _checked_dt(dt)
        self.R = R
        self.P = _as_matrix("P0", P0, (n, n))
        self.x = x0
        self.n = n
        self.m = None if R is None else R.shape[0]
        self._init_acceptance(accept_posterior, max_consecutive_unabsorbed)

        # Diagnostics from the most recent predict / update.
        self.F: NDArray | None = None  # transition Jacobian
        self.H: NDArray | None = None  # measurement Jacobian
        self.y: NDArray | None = None  # innovation
        self.S: NDArray | None = None  # innovation covariance
        self.K: NDArray | None = None  # Kalman gain

    @staticmethod
    def _checked(name: str, value: ArrayLike, shape: tuple[int, ...]) -> NDArray:
        arr = np.asarray(value, dtype=float)
        if len(shape) == 1:
            arr = arr.reshape(-1)
        if arr.shape != shape:
            raise ValueError(f"{name} must return shape {shape}, got {arr.shape}")
        return arr

    def predict(self, u: ArrayLike | None = None, dt: float | None = None) -> None:
        """Propagate the state through f and the covariance through its Jacobian.

        ``dt`` (finite, > 0) is the interval to predict over; ``None`` means the filter's fixed
        ``dt``, if it has one. With a dt, ``f``, ``F_jac`` and a callable ``Q`` get it.
        """
        n = self.n
        dt = self.dt if dt is None else _checked_dt(dt)
        if u is not None:
            u = np.asarray(u, dtype=float).reshape(-1)
        x = self.x
        args: tuple[NDArray | None] | tuple[NDArray | None, float] = (u,) if dt is None else (u, dt)

        if callable(self.Q):
            if dt is None:
                raise ValueError("Q is a function of dt: predict needs a dt (or give the filter a fixed dt)")
            Q = _as_matrix("Q(x, u, dt)", self.Q(x, u, dt), (n, n))
        else:
            Q = self.Q

        x_next = self._checked("f", self.f(x, *args), (n,))
        if self.F_jac is not None:
            F = self._checked("F_jac", self.F_jac(x, *args), (n, n))
        else:
            F = numerical_jacobian(lambda s: self.f(s, *args), x, self.eps)

        self.x = x_next
        self.P = F @ self.P @ F.T + Q
        self.F = F

    def update(self, z: ArrayLike | None, sensor: MeasurementModel | None = None) -> UpdateOutcome:
        """Correct the state with measurement z. ``None`` skips the update.

        With ``sensor``, its ``h``, ``H_jac``, ``R`` and ``residual`` replace the
        filter's defaults for this update. The diagnostics ``y``, ``S``, ``K`` and ``H``
        are kept even for a rejected update.
        """
        if z is None:
            return UpdateOutcome.SKIPPED
        h: MeasurementFn
        H_jac: MeasurementFn | None
        residual: ResidualFn | None
        R: NDArray
        if sensor is not None:
            h, H_jac, residual = (
                sensor.h,
                getattr(sensor, "H_jac", None),
                getattr(sensor, "residual", None),
            )
            R = np.atleast_2d(np.asarray(sensor.R, dtype=float))
        elif self.h is not None and self.R is not None:  # __init__ guarantees both or neither
            h, H_jac, residual, R = self.h, self.H_jac, self.residual, self.R
        else:
            raise ValueError("filter has no default h; pass a sensor to update()")

        n, m = self.n, R.shape[0]
        z = np.asarray(z, dtype=float).reshape(-1)
        if z.shape != (m,):
            raise ValueError(f"z must have shape ({m},), got {z.shape}")

        x = self.x
        z_pred = self._checked("h", h(x), (m,))
        if H_jac is not None:
            H = self._checked("H_jac", H_jac(x), (m, n))
        else:
            H = numerical_jacobian(h, x, self.eps)

        if residual is None:
            y = z - z_pred
        else:
            y = self._checked("residual", residual(z, z_pred), (m,))

        x, P, self.S, self.K = joseph_update(x, self.P, y, H, R)
        self.y, self.H = y, H
        return self._accept(x, P)

    def filter_sensors(
        self,
        streams: Sequence[tuple[MeasurementModel, ArrayLike]],
        us: ArrayLike | None = None,
    ) -> FilterResult:
        """Fuse several measurement streams.

        Each step predicts once, then updates with every stream whose row is
        not NaN, in the order given. Sequential updates are exact when the
        sensors' noises are independent. ``accept_posterior`` checks each sensor's
        update on its own, so rejecting one keeps the others.

        Args:
            streams: ``(sensor, zs)`` pairs, with ``zs`` of shape (N, m_sensor)
                and the same N for every stream; NaN rows mean no measurement.
            us: optional (N, p) control inputs, or a single (p,) input used every step.

        Returns:
            A :class:`FilterResult` whose ``skipped``/``rejected`` columns follow ``streams``.

        Raises:
            LockOutError: if ``max_consecutive_unabsorbed`` is set and exceeded.
        """
        if not streams:
            raise ValueError("filter_sensors needs at least one (sensor, zs) stream")
        prepared = []
        for sensor, zs in streams:
            zs = np.asarray(zs, dtype=float)
            if zs.ndim == 1:
                zs = zs.reshape(-1, 1)
            prepared.append((sensor, zs))
        N = prepared[0][1].shape[0]
        for sensor, zs in prepared:
            if zs.shape[0] != N:
                raise ValueError(f"all streams need {N} rows; {sensor!r} has {zs.shape[0]}")
        us = _controls(us, N)

        out = FilterResult.empty(N, self.n, len(prepared))
        for k in range(N):
            self.predict(None if us is None else us[k])
            out.x_prior[k], out.P_prior[k] = self.x, self.P
            outcomes = []
            for s, (sensor, zs) in enumerate(prepared):
                outcome = self.update(None if np.isnan(zs[k]).any() else zs[k], sensor)
                out.skipped[k, s] = outcome is UpdateOutcome.SKIPPED
                out.rejected[k, s] = outcome is UpdateOutcome.REJECTED
                outcomes.append(outcome)
            out.x_post[k], out.P_post[k] = self.x, self.P
            self.end_step(outcomes, k)
            out.unabsorbed_run[k] = self.consecutive_unabsorbed
        return out
