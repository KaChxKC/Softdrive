"""The interface every driver follows (keyboard now; fuzzy, neural and hybrid later)."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Driver(ABC):
    """Turns one observation into one action.

    obs: 8 numbers in [0, 1] - 7 sensor distances (-90..90 deg) then speed.
    returns: (steer, throttle), each in [-1, 1]. Positive steer = left, negative throttle = brake.
    """

    name = "driver"

    def reset(self) -> None:
        """Called at the start of every run. Override if the driver keeps state."""

    @abstractmethod
    def act(self, obs: np.ndarray) -> tuple[float, float]: ...
