"""Independent random streams keyed by name, so adding, removing or reordering a satellite or sensor leaves every
other stream unchanged."""

from __future__ import annotations

import zlib

import numpy as np


def stream(root: np.random.SeedSequence, group: str, *names: str) -> np.random.Generator:
    """The generator for ``(group, *names)`` under ``root``: a child seed sequence whose spawn key extends root's by
    the CRC-32 of each part (deterministic across runs, unlike ``hash``)."""
    key = tuple(zlib.crc32(part.encode()) for part in (group, *names))
    return np.random.default_rng(np.random.SeedSequence(root.entropy, spawn_key=(*root.spawn_key, *key)))
