"""Keyboard driver: arrows or WASD. Steering eases in and out instead of jumping."""
from __future__ import annotations

import numpy as np
import pygame

from ..controllers import Driver
from ..sim.config import DT

STEER_RATE = 3.0      # how fast steering moves towards full lock (per second)
RETURN_RATE = 5.0     # how fast it recentres when no key is held

DRIVE_KEYS = (pygame.K_LEFT, pygame.K_RIGHT, pygame.K_UP, pygame.K_DOWN,
              pygame.K_a, pygame.K_d, pygame.K_w, pygame.K_s)


def drive_key_held() -> bool:
    keys = pygame.key.get_pressed()
    return any(keys[k] for k in DRIVE_KEYS)


class KeyboardDriver(Driver):
    name = "keyboard"

    def __init__(self, dt: float = DT):
        self.dt = dt
        self.steer = 0.0

    def reset(self) -> None:
        self.steer = 0.0

    def act(self, obs) -> tuple[float, float]:
        keys = pygame.key.get_pressed()
        left = keys[pygame.K_LEFT] or keys[pygame.K_a]
        right = keys[pygame.K_RIGHT] or keys[pygame.K_d]
        up = keys[pygame.K_UP] or keys[pygame.K_w]
        down = keys[pygame.K_DOWN] or keys[pygame.K_s]

        target = float(left) - float(right)
        rate = STEER_RATE if target else RETURN_RATE
        step = rate * self.dt
        self.steer += float(np.clip(target - self.steer, -step, step))
        throttle = -1.0 if down else (1.0 if up else 0.0)
        return self.steer, throttle
