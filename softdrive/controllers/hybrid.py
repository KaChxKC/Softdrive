"""The hybrid driver: the fuzzy driver's 20 rules with breakpoints tuned by particle swarm optimisation.

PSO sees the 14 breakpoints as one list of numbers. Each may move up to 50% away from the
hand-set value (distances never above the sensor range, speeds never above top speed).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..sim.config import MAX_SPEED, SENSOR_RANGE
from .fuzzy import BREAKPOINTS, FuzzyDriver

SPREAD = 0.5          # allowed change, as a fraction of the hand-set value
MIN_GAP = 0.5         # neighbouring breakpoints stay at least this far apart (m or m/s)

HAND_SET = np.array([p for points in BREAKPOINTS.values() for p in points])
_TOP = np.array([MAX_SPEED if key == "speed" else SENSOR_RANGE for key, points in BREAKPOINTS.items() for _ in points])
LOW, HIGH = HAND_SET * (1 - SPREAD), np.minimum(HAND_SET * (1 + SPREAD), _TOP)


def to_breakpoints(numbers) -> dict:
    """14 numbers -> breakpoints. Sorting and a minimum gap keep close < medium < far."""
    numbers = np.asarray(numbers, dtype=float)
    if numbers.shape != HAND_SET.shape:
        raise ValueError(f"need {len(HAND_SET)} numbers, got shape {numbers.shape}")
    out, i = {}, 0
    for key, points in BREAKPOINTS.items():
        n = len(points)
        v, top = np.sort(numbers[i:i + n]), HIGH[i + n - 1]
        for k in range(1, n):
            v[k] = max(v[k], v[k - 1] + MIN_GAP)
        v[-1] = min(v[-1], top)
        for k in range(n - 2, -1, -1):
            v[k] = min(v[k], v[k + 1] - MIN_GAP)
        out[key] = tuple(float(x) for x in v)
        i += n
    return out


class HybridDriver(FuzzyDriver):
    name = "hybrid"

    @classmethod
    def from_numbers(cls, numbers) -> HybridDriver:
        return cls(to_breakpoints(numbers))

    def save(self, path, **info) -> None:
        """Write the breakpoints (and any extra info, such as the fitness) to a JSON file."""
        Path(path).write_text(json.dumps({**info, "breakpoints": self.breakpoints}, indent=1))

    @classmethod
    def load(cls, path) -> HybridDriver:
        return cls({k: tuple(v) for k, v in json.loads(Path(path).read_text())["breakpoints"].items()})
