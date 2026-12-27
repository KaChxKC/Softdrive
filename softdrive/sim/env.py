"""Driving environment: steps the car, tracks progress, detects crashes and laps."""
from __future__ import annotations

import numpy as np

from .car import Car
from .config import DT, MAX_SPEED, MIN_AVG_SPEED, STALL_DISTANCE, STALL_TIME
from .sensors import cast_rays
from .track import Track


class DrivingEnv:
    """One car on one track.

    Observation: 7 sensor distances + speed / MAX_SPEED, all in [0, 1].
    A run ends on a crash (car centre leaves the road), after `laps` laps,
    when the car stalls (less than STALL_DISTANCE of new progress in
    stall_time seconds; None switches this off), or at the time limit (by
    default, enough time to drive the laps at MIN_AVG_SPEED, so longer tracks
    get more time). Progress is measured along the centre line, so driving
    backwards lowers it.
    """

    def __init__(self, track: Track, max_steps: int | None = None, dt: float = DT, laps: int = 1,
                 stall_time: float | None = STALL_TIME):
        if max_steps is None:
            max_steps = int(np.ceil(track.length * laps / MIN_AVG_SPEED / dt))
        self.track, self.max_steps, self.dt, self.laps = track, max_steps, dt, laps
        self.stall_steps = None if stall_time is None else int(round(stall_time / dt))
        self.walls = track.walls()
        self.reset()

    def reset(self) -> np.ndarray:
        pos, heading = self.track.start_pose()
        self.car = Car(pos=pos, heading=heading)
        self.steps = 0
        self.progress = 0.0            # metres along the centre line since the start
        self.speed_sum = 0.0
        self.crashed = False
        self.stalled = False
        self._mark, self._mark_step = 0.0, 0      # last progress mark and when it was reached
        self._s, self.lateral = self.track.project(self.car.pos)
        return self.observe()

    def observe(self) -> np.ndarray:
        rays = cast_rays(self.car.pos, self.car.heading, self.walls)
        return np.append(rays, self.car.speed / MAX_SPEED)

    def step(self, steer: float, throttle: float) -> tuple[np.ndarray, bool]:
        self.car.step(steer, throttle, self.dt)
        self.steps += 1
        self.speed_sum += self.car.speed

        s, self.lateral = self.track.project(self.car.pos)
        L = self.track.length
        self.progress += (s - self._s + L / 2) % L - L / 2      # signed change, wraps at the start line
        self._s = s
        self.crashed = abs(self.lateral) > self.track.width / 2
        if self.progress >= self._mark + STALL_DISTANCE:
            self._mark, self._mark_step = self.progress, self.steps
        elif self.stall_steps is not None and self.steps - self._mark_step >= self.stall_steps:
            self.stalled = not (self.crashed or self.finished)
        return self.observe(), self.done

    @property
    def lap_fraction(self) -> float:
        return self.progress / self.track.length

    @property
    def finished(self) -> bool:
        return self.lap_fraction >= self.laps

    @property
    def done(self) -> bool:
        return self.crashed or self.stalled or self.finished or self.steps >= self.max_steps

    @property
    def mean_speed(self) -> float:
        return self.speed_sum / max(self.steps, 1)
