"""Track editor logic: click points around a loop, it becomes a smooth road.

Kept free of pygame so it can be tested; app.py does the drawing and clicks.
"""
from __future__ import annotations

import numpy as np

from ..sim.config import ROAD_WIDTH
from ..sim.track import Track, soften_bends

PIXELS_PER_METRE = 1.0      # 980 x 800 px drawing area = 980 m x 800 m


class TrackEditor:
    def __init__(self, height: int, width: float = ROAD_WIDTH):
        self.height, self.width = height, width
        self.clicks: list[np.ndarray] = []      # in metres
        self.track: Track | None = None
        self.problem: str | None = "click at least 4 points around a loop"

    def screen_to_world(self, px, py) -> np.ndarray:
        return np.array([px, self.height - py], dtype=float) / PIXELS_PER_METRE

    def world_to_screen(self, p) -> np.ndarray:
        p = np.asarray(p, dtype=float) * PIXELS_PER_METRE
        return np.stack([p[..., 0], self.height - p[..., 1]], axis=-1)

    def add(self, p) -> None:
        self.clicks.append(np.asarray(p, dtype=float))
        self._rebuild()

    def undo(self) -> None:
        if self.clicks:
            self.clicks.pop()
            self._rebuild()

    def clear(self) -> None:
        self.clicks.clear()
        self._rebuild()

    def _rebuild(self) -> None:
        self.track, self.problem = None, None
        if len(self.clicks) < 4:
            self.problem = "click at least 4 points around a loop"
            return
        track = Track(soften_bends(np.array(self.clicks)), self.width, name="custom")
        self.track, self.problem = track, track.check()
