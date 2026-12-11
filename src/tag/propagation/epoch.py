"""Calendar epoch handling.

A calendar epoch is a timezone-aware ``datetime``; offsets from it are float seconds, as everywhere
else in Tag. UTC is used directly as the time scale (UT1 and TT differences are ignored).
"""

from datetime import UTC, datetime


def calendar_epoch_utc(epoch: datetime) -> datetime:
    """Return a calendar epoch converted to UTC.

    Raises ``ValueError`` for a naive ``datetime``, so a local time is never silently taken as UTC.
    An aware one in any timezone is converted.
    """
    if epoch.tzinfo is None or epoch.utcoffset() is None:
        raise ValueError(f"calendar epoch must be a timezone-aware datetime, got naive {epoch.isoformat()}")
    return epoch.astimezone(UTC)
