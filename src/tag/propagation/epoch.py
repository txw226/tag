"""Calendar epoch handling and the low-precision Sun direction.

A calendar epoch is a timezone-aware ``datetime``; offsets from it are float seconds, as everywhere
else in Tag. UTC is used directly as the time scale (UT1 and TT differences are ignored).
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import numpy.typing as npt

# J2000.0, taken in UTC (the ~64 s TT-UTC offset moves the Sun by under 0.001°).
_J2000 = datetime(2000, 1, 1, 12, 0, tzinfo=UTC)
_SECONDS_PER_CENTURY = 36525.0 * 86400.0


def calendar_epoch_utc(epoch: datetime) -> datetime:
    """Return a calendar epoch converted to UTC.

    Raises ``ValueError`` for a naive ``datetime``, so a local time is never silently taken as UTC.
    An aware one in any timezone is converted.
    """
    if epoch.tzinfo is None or epoch.utcoffset() is None:
        raise ValueError(f"calendar epoch must be a timezone-aware datetime, got naive {epoch.isoformat()}")
    return epoch.astimezone(UTC)


def sun_direction(epoch: datetime, ts: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Unit vector from the Earth's centre to the Sun at ``epoch`` plus ``ts`` seconds.

    Earth-centred inertial axes (mean equator and equinox of date). Astronomical Almanac low-precision
    solar position (as in Vallado's Sun algorithm), good to about 0.01°; UTC stands in for UT1 and TT.
    A scalar ``ts`` gives shape (3,), an array of N times (N, 3). A naive ``epoch`` raises ``ValueError``.
    """
    offset = (calendar_epoch_utc(epoch) - _J2000).total_seconds()
    t = (offset + np.asarray(ts, dtype=np.float64)) / _SECONDS_PER_CENTURY  # Julian centuries since J2000
    mean_longitude = np.radians(280.460 + 36000.771 * t)
    mean_anomaly = np.radians(357.5291092 + 35999.05034 * t)
    ecliptic_longitude = (
        mean_longitude
        + np.radians(1.914666471) * np.sin(mean_anomaly)
        + np.radians(0.019994643) * np.sin(2 * mean_anomaly)
    )
    obliquity = np.radians(23.439291 - 0.0130042 * t)
    sin_lon = np.sin(ecliptic_longitude)
    return np.stack([np.cos(ecliptic_longitude), np.cos(obliquity) * sin_lon, np.sin(obliquity) * sin_lon], axis=-1)
