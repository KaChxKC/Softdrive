"""Kinematic bicycle model: no skidding, steering bends the path more at low wheelbase."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import ACCEL, BRAKE, DRAG, DT, MAX_SPEED, MAX_STEER_DEG, WHEELBASE

MAX_STEER = np.deg2rad(MAX_STEER_DEG)


@dataclass
class Car:
    pos: np.ndarray = field(default_factory=lambda: np.zeros(2))
    heading: float = 0.0       # radians, 0 = +x, counter-clockwise positive
    speed: float = 0.0         # m/s, never negative (no reverse gear)

    def step(self, steer: float, throttle: float, dt: float = DT) -> None:
        """steer in [-1, 1] (positive = left), throttle in [-1, 1] (negative = brake)."""
        steer = float(np.clip(steer, -1.0, 1.0))
        throttle = float(np.clip(throttle, -1.0, 1.0))
        accel = throttle * (ACCEL if throttle >= 0 else BRAKE) - DRAG * self.speed
        self.speed = float(np.clip(self.speed + accel * dt, 0.0, MAX_SPEED))
        self.heading += self.speed / WHEELBASE * np.tan(steer * MAX_STEER) * dt
        self.heading = float((self.heading + np.pi) % (2 * np.pi) - np.pi)
        self.pos = self.pos + self.speed * dt * np.array([np.cos(self.heading), np.sin(self.heading)])
