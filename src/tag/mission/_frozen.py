"""Helpers for values crossing the world / flight software boundary: frozen dataclasses holding read-only arrays.
The same helpers as the propagation package's frozen values (``Ephemeris``, ``Manoeuvre``)."""

from tag.propagation._types import F64, read_only

__all__ = ["F64", "read_only"]
