"""Burn-step propagation: two-body motion over one step that may hold an impulsive manoeuvre.

Propagate to the burn offset ``tau``, add the Δv, propagate the rest of the step. This is the one place that
transition lives, so anything stepping a satellite through a burn (truth, or a filter told about the burn) models
it identically.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from tag.propagation._propagation import EARTH_MU, TwoBodyOrbit
from tag.propagation._types import F64


def propagate_burn_step(
    rv: npt.ArrayLike, dt: float, dv: npt.ArrayLike | None = None, tau: float | None = None, *, mu: float = EARTH_MU
) -> F64:
    """Two-body propagation of state ``rv`` (6,) over ``dt``, through an impulsive burn if one is given.

    ``dv`` (3,) is added to the velocity ``tau`` seconds into the step, ``tau`` in (0, dt] (``tau = dt``: at its
    end, so the result is the post-burn state); pass both or neither. No burn is ``TwoBodyOrbit(rv, mu)
    .propagate(dt)`` bit for bit. Raises ``ValueError`` for a ``dv`` without a ``tau`` or the reverse, a ``dv``
    not of shape (3,), a non-finite ``dv`` or ``tau``, or ``tau`` outside (0, dt], and ``HyperbolicOrbitError``
    if ``rv`` or the post-burn state is not an elliptic orbit.
    """
    burn = _burn(dt, dv, tau)
    if burn is None:
        return TwoBodyOrbit(rv, mu).propagate(dt)
    dv, tau = burn
    x = TwoBodyOrbit(rv, mu).propagate(tau)
    x[3:] += dv
    return TwoBodyOrbit(x, mu).propagate(dt - tau) if tau < dt else x


def propagate_burn_step_with_stm(
    rv: npt.ArrayLike, dt: float, dv: npt.ArrayLike | None = None, tau: float | None = None, *, mu: float = EARTH_MU
) -> tuple[F64, F64]:
    """:func:`propagate_burn_step` plus its state transition matrix (6, 6): ``(rv_end, stm)``.

    The state equals :func:`propagate_burn_step`'s bit for bit. Through a burn the matrix is the chained two-body
    one, ``Phi2 @ Phi1`` (Δv is constant, so the burn itself is the identity); with no burn both are
    ``TwoBodyOrbit(rv, mu).propagate_with_stm(dt)`` bit for bit. Raises as :func:`propagate_burn_step`.
    """
    burn = _burn(dt, dv, tau)
    if burn is None:
        return TwoBodyOrbit(rv, mu).propagate_with_stm(dt)
    dv, tau = burn
    x, stm = TwoBodyOrbit(rv, mu).propagate_with_stm(tau)
    x[3:] += dv
    if tau < dt:
        x, stm2 = TwoBodyOrbit(x, mu).propagate_with_stm(dt - tau)
        stm = stm2 @ stm
    return x, stm


def _burn(dt: float, dv: npt.ArrayLike | None, tau: float | None) -> tuple[F64, float] | None:
    """The validated burn ``(dv, tau)``, or None for no burn."""
    if dv is None and tau is None:
        return None
    if dv is None or tau is None:
        raise ValueError(f"a burn needs both dv and tau, got dv={dv!r}, tau={tau!r}")
    dv = np.asarray(dv, dtype=float)
    if dv.shape != (3,):
        raise ValueError(f"burn dv must have shape (3,), got {dv.shape}")
    if not (np.isfinite(dv).all() and np.isfinite(tau)):
        raise ValueError(f"burn dv and tau must be finite, got dv={dv}, tau={tau}")
    if not 0.0 < tau <= dt:
        raise ValueError(f"burn offset tau must be in (0, dt = {dt}], got {tau}")
    return dv, float(tau)
