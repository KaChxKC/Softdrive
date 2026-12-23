"""Ray-cast distance sensors: distance from the car to the nearest wall along each ray."""
from __future__ import annotations

import numpy as np

from .config import SENSOR_ANGLES_DEG, SENSOR_RANGE

SENSOR_ANGLES = np.deg2rad(SENSOR_ANGLES_DEG)


def cast_rays(pos, heading: float, walls: np.ndarray,
              angles: np.ndarray = SENSOR_ANGLES, max_range: float = SENSOR_RANGE) -> np.ndarray:
    """Distances in [0, 1] (1 = nothing within max_range), one per angle."""
    pos = np.asarray(pos, dtype=float)
    ang = heading + np.asarray(angles)
    d = np.stack([np.cos(ang), np.sin(ang)], axis=1)              # (R, 2) ray directions
    a = walls[:, 0]
    e = walls[:, 1] - a                                            # (M, 2) segment vectors
    ap = a - pos
    denom = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]          # (R, M)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (ap[None, :, 0] * e[None, :, 1] - ap[None, :, 1] * e[None, :, 0]) / denom   # along the ray
        u = (ap[None, :, 0] * d[:, None, 1] - ap[None, :, 1] * d[:, None, 0]) / denom   # along the wall
    hit = (np.abs(denom) > 1e-12) & (t >= 0) & (u >= 0) & (u <= 1)
    dist = np.where(hit, t, max_range).min(axis=1)
    return np.minimum(dist, max_range) / max_range
