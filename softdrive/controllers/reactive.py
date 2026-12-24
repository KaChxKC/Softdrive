"""Simple reactive baseline - no soft computing, just a rule of thumb.

Steer towards the side with more space; drive slower when the road ahead is short.
Used to check the scoring and as a "no soft computing" row in the results.
"""
import numpy as np

from .base import Driver

STEER_GAIN = 3.0


class ReactiveDriver(Driver):
    name = "reactive baseline"

    def act(self, obs):
        rays, speed = obs[:7], obs[7]
        right, front, left = rays[0:3].mean(), rays[3], rays[4:7].mean()   # rays: -90 .. +90 deg
        steer = float(np.clip(STEER_GAIN * (left - right), -1.0, 1.0))
        target = float(np.clip(1.2 * front, 0.25, 1.0))                     # fraction of max speed
        throttle = float(np.clip(4.0 * (target - speed), -1.0, 1.0))
        return steer, throttle
