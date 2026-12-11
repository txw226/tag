"""The low-precision Sun direction for a calendar epoch plus offset times."""

from datetime import UTC, datetime

import numpy as np
from numpy.typing import ArrayLike

from tag.propagation._types import F64
from tag.propagation.epoch import calendar_epoch_utc

# J2000.0, taken in UTC (the ~69 s TT - UTC offset, 69.184 s, moves the Sun by under 0.001°).
_J2000 = datetime(2000, 1, 1, 12, 0, tzinfo=UTC)
_SECONDS_PER_CENTURY = 36525.0 * 86400.0


def sun_direction(epoch: datetime, ts: ArrayLike) -> F64:
    """Unit vector from the Earth's centre to the Sun at ``epoch`` plus ``ts`` seconds.

    Earth-centred inertial axes (mean equator and equinox of date). Astronomical Almanac low-precision
    solar position, with the coefficients of Vallado's Sun algorithm (*Fundamentals of Astrodynamics and
    Applications*, 2nd ed., 2001), good to about 0.01°; UTC stands in for UT1 and TT.
    A scalar ``ts`` gives shape (3,), a one-dimensional array of N times (N, 3); ``ts`` with more than one
    dimension raises ``ValueError``, as does a naive ``epoch``.
    """
    times = np.asarray(ts, dtype=np.float64)
    if times.ndim > 1:
        raise ValueError(f"ts must be a scalar or one-dimensional (N,), got shape {times.shape}")
    offset = (calendar_epoch_utc(epoch) - _J2000).total_seconds()
    t = (offset + times) / _SECONDS_PER_CENTURY  # Julian centuries since J2000
    mean_longitude = np.radians(280.460 + 36000.770 * t)  # Vallado 2nd ed.; the Almanac rounds to 36000.771
    mean_anomaly = np.radians(357.5291092 + 35999.05034 * t)
    ecliptic_longitude = (
        mean_longitude
        + np.radians(1.914666471) * np.sin(mean_anomaly)
        + np.radians(0.019994643) * np.sin(2 * mean_anomaly)
    )
    obliquity = np.radians(23.439291 - 0.0130042 * t)
    sin_lon = np.sin(ecliptic_longitude)
    return np.stack([np.cos(ecliptic_longitude), np.cos(obliquity) * sin_lon, np.sin(obliquity) * sin_lon], axis=-1)
