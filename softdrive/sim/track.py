"""Tracks: a closed centre line plus a road width.

Any list of centre-line points works (random, hand-made or real circuits),
so loaders for custom and F1 tracks only need to produce points.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import MIN_CURVE_RADIUS, ROAD_WIDTH, TRACK_SPACING


def _resample_closed(points: np.ndarray, spacing: float) -> np.ndarray:
    """Resample a closed polyline to (roughly) even spacing."""
    closed = np.vstack([points, points[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(int(round(cum[-1] / spacing)), 8)
    s = np.linspace(0.0, cum[-1], n, endpoint=False)
    return np.stack([np.interp(s, cum, closed[:, 0]), np.interp(s, cum, closed[:, 1])], axis=1)


class Track:
    """A closed road. Driving direction follows the order of the points."""

    def __init__(self, points, width: float = ROAD_WIDTH, name: str = "", spacing: float = TRACK_SPACING):
        pts = np.asarray(points, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
            raise ValueError("points must be an (N, 2) array with N >= 3")
        if np.allclose(pts[0], pts[-1]):        # drop a repeated closing point
            pts = pts[:-1]
        self.name = name
        self.width = float(width)
        self.center = _resample_closed(pts, spacing)

        nxt = np.roll(self.center, -1, axis=0)
        self.seg_vec = nxt - self.center                       # segment i: center[i] -> center[i+1]
        self.seg_len = np.linalg.norm(self.seg_vec, axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)[:-1]])
        self.length = float(self.seg_len.sum())

        t = nxt - np.roll(self.center, 1, axis=0)              # central-difference tangent at each point
        self.tangent = t / np.linalg.norm(t, axis=1, keepdims=True)
        self.normal = np.stack([-self.tangent[:, 1], self.tangent[:, 0]], axis=1)   # points to the left
        self.left = self.center + self.normal * self.width / 2
        self.right = self.center - self.normal * self.width / 2

    # ------------------------------------------------------------------ geometry
    def walls(self) -> np.ndarray:
        """All wall segments as an (M, 2, 2) array of (start, end) points."""
        return np.concatenate(
            [np.stack([w, np.roll(w, -1, axis=0)], axis=1) for w in (self.left, self.right)], axis=0
        )

    def project(self, p) -> tuple[float, float]:
        """Distance along the centre line (s) and signed sideways offset (positive = left)."""
        p = np.asarray(p, dtype=float)
        rel = p - self.center
        u = np.clip(np.einsum("ij,ij->i", rel, self.seg_vec) / self.seg_len**2, 0.0, 1.0)
        foot = self.center + u[:, None] * self.seg_vec
        i = int(np.argmin(np.sum((p - foot) ** 2, axis=1)))
        d = self.seg_vec[i] / self.seg_len[i]
        off = p - foot[i]
        lateral = float(d[0] * off[1] - d[1] * off[0])
        return float(self.cum[i] + u[i] * self.seg_len[i]), lateral

    def point_at(self, s: float) -> np.ndarray:
        """Centre-line point at distance s along the track (wraps around)."""
        s = s % self.length
        i = int(np.searchsorted(self.cum, s, side="right") - 1)
        return self.center[i] + (s - self.cum[i]) / self.seg_len[i] * self.seg_vec[i]

    def curvature_radius(self) -> np.ndarray:
        """Radius of curvature at each centre-line point (inf on straights)."""
        d1 = (np.roll(self.center, -1, 0) - np.roll(self.center, 1, 0)) / 2
        d2 = np.roll(self.center, -1, 0) - 2 * self.center + np.roll(self.center, 1, 0)
        cross = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
        with np.errstate(divide="ignore"):
            return np.linalg.norm(d1, axis=1) ** 3 / cross

    def min_clearance(self) -> float:
        """Smallest gap between two parts of the centre line that are not neighbours.

        If this is less than the road width, the two stretches of road overlap.
        """
        c = self.center
        n = len(c)
        idx = np.arange(n)
        gap = np.abs(idx[:, None] - idx[None, :])
        along = np.minimum(gap, n - gap) * (self.length / n)
        d = np.linalg.norm(c[:, None, :] - c[None, :, :], axis=2)
        far = along > 3 * self.width
        return float(d[far].min()) if far.any() else float("inf")

    def check(self, min_curve_radius: float = MIN_CURVE_RADIUS) -> str | None:
        """None if the track is driveable, otherwise a short reason why not."""
        r = self.curvature_radius().min()
        if r < min_curve_radius:
            return f"bend too tight ({r:.1f} m < {min_curve_radius:.0f} m)"
        gap = self.min_clearance()
        if gap < 1.2 * self.width:
            return f"road overlaps itself (gap {gap:.1f} m)"
        return None

    # ------------------------------------------------------------------ files
    def to_dict(self) -> dict:
        return {"name": self.name, "width": self.width,
                "points": np.round(self.center, 3).tolist()}

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    def start_pose(self) -> tuple[np.ndarray, float]:
        """Position and heading at the start line (the first point)."""
        t = self.tangent[0]
        return self.center[0].copy(), float(np.arctan2(t[1], t[0]))


def random_track(seed: int, radius: float = 80.0, width: float = ROAD_WIDTH,
                 min_curve_radius: float = MIN_CURVE_RADIUS) -> Track:
    """Wobbly circle: a circle whose radius is bent by a few random sine waves.

    The same seed always gives the same track. If a bend is tighter than
    min_curve_radius, the waves are scaled down until it is not.
    """
    rng = np.random.default_rng(seed)
    theta = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    ks = np.arange(2, 6)
    amps = rng.uniform(0.04, 0.12, ks.size) * radius / (ks - 1)
    phases = rng.uniform(0, 2 * np.pi, ks.size)
    for _ in range(50):
        r = radius + (amps[:, None] * np.sin(ks[:, None] * theta + phases[:, None])).sum(axis=0)
        track = Track(np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1), width, name=f"random-{seed}")
        if track.curvature_radius().min() >= min_curve_radius:
            return track
        amps *= 0.8
    return track


def load_track(path) -> Track:
    """Load a track saved with Track.save (or written by hand in the same format).

    Format: {"name": str, "width": metres (optional), "points": [[x, y], ...]}
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return Track(data["points"], data.get("width", ROAD_WIDTH), name=data.get("name", Path(path).stem))


def smooth_points(points, passes: int = 1) -> np.ndarray:
    """Smooth a closed point list: each pass replaces every point by 1/4 prev + 1/2 self + 1/4 next."""
    p = np.asarray(points, dtype=float)
    for _ in range(passes):
        p = 0.25 * np.roll(p, 1, axis=0) + 0.5 * p + 0.25 * np.roll(p, -1, axis=0)
    return p


def soften_bends(points, min_curve_radius: float = MIN_CURVE_RADIUS, spacing: float = TRACK_SPACING,
                 max_passes: int = 5000, batch: int = 10) -> np.ndarray:
    """Smooth a rough closed loop until no bend is tighter than min_curve_radius."""
    p = _resample_closed(np.asarray(points, dtype=float), spacing)
    for _ in range(0, max_passes, batch):
        if Track(p, spacing=spacing).curvature_radius().min() >= min_curve_radius:
            break
        p = smooth_points(p, batch)
    return p
