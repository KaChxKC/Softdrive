"""Kinematic bicycle model with a tyre grip limit.

Steering sets how sharply the car wants to turn. The tyres can only provide
MAX_LATERAL_ACCEL sideways, so at speed v the car can turn no tighter than a
radius of v^2 / MAX_LATERAL_ACCEL; asking for more makes it run wide (understeer).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import ACCEL, BRAKE, DRAG, DT, MAX_LATERAL_ACCEL, MAX_SPEED, MAX_STEER_DEG, WHEELBASE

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
        curvature = np.tan(steer * MAX_STEER) / WHEELBASE              # 1 / turning radius wanted
        grip = MAX_LATERAL_ACCEL / max(self.speed, 1e-6) ** 2            # 1 / tightest radius tyres allow
        curvature = float(np.clip(curvature, -grip, grip))
        self.heading += self.speed * curvature * dt
        self.heading = float((self.heading + np.pi) % (2 * np.pi) - np.pi)
        self.pos = self.pos + self.speed * dt * np.array([np.cos(self.heading), np.sin(self.heading)])
