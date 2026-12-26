"""The fuzzy driver: 20 hand-written Mamdani rules on the 7 rays and the speed.

Left and right rays share the same fuzzy sets and every steering rule has a
mirror image, so the car drives left and right bends the same way.

The breakpoints below were chosen by hand from the road geometry. Front and speed
were corrected once, on the training tracks, because the first draft braked too
late. No optimiser was used: this is the starting point that PSO improves in the
hybrid driver.
"""
from __future__ import annotations

import numpy as np

from ..sim.config import MAX_SPEED, SENSOR_RANGE
from .base import Driver
from .mamdani import Mamdani, output_words, trapezoid

INF = float("inf")
RAYS = ("r90", "r45", "r20", "front", "l20", "l45", "l90")     # same order as the observation

# Distances in metres: fully close below the 1st, medium at the 2nd, fully far above the 3rd.
# Speed in m/s: fully slow below the 1st, fully fast above the 2nd.
BREAKPOINTS = {
    "front": (12.0, 28.0, 35.0),
    "20": (9.0, 15.0, 23.0),
    "45": (4.5, 7.0, 11.0),
    "90": (3.0, 5.0, 8.0),
    "speed": (8.0, 14.0),
}

STEER_PEAKS = {"sharp right": -1.0, "right": -0.4, "straight": 0.0, "left": 0.4, "sharp left": 1.0}
THROTTLE_PEAKS = {"brake hard": -1.0, "brake": -0.5, "cruise": 0.2, "full": 1.0}

# each of these also gets its mirror image (l <-> r, left <-> right)
MIRRORED_STEER_RULES = [
    ("l45 is far and r45 is not far", "left"),                               # road opens to the left
    ("front is not far and l20 is far and r20 is not far", "left"),          # gentle bend coming
    ("front is close and l45 is far", "sharp left"),                         # tight corner
    ("front is close and l90 is far", "sharp left"),                         # hairpin
    ("r90 is close", "left"),                                                # drifting to the right edge
    ("r45 is close", "sharp left"),                                          # about to hit the right edge
]
THROTTLE_RULES = [
    ("front is far", "full"),
    ("front is medium and speed is fast", "brake hard"),
    ("front is medium and speed is slow", "cruise"),
    ("front is close and speed is fast", "brake hard"),
    ("front is close and speed is slow", "cruise"),
    ("l45 is close and speed is fast", "brake"),
    ("r45 is close and speed is fast", "brake"),
]


def _mirror(rule):
    conditions, word = rule
    swap = {"l": "r", "r": "l"}
    parts = [swap[p[0]] + p[1:] if p[1:3].isdigit() else p for p in conditions.split(" and ")]
    word = word.replace("left", "right") if "left" in word else word.replace("right", "left")
    return " and ".join(parts), word


STEER_RULES = [("front is far", "straight")]
for _rule in MIRRORED_STEER_RULES:
    STEER_RULES += [_rule, _mirror(_rule)]


def input_words(points) -> dict:
    """Fuzzy sets of one input from its breakpoints. Memberships always add up to 1."""
    if len(points) == 2:
        a, b = points
        return {"slow": (-INF, -INF, a, b), "fast": (a, b, INF, INF)}
    a, b, c = points
    return {"close": (-INF, -INF, a, b), "medium": (a, b, b, c), "far": (b, c, INF, INF)}


class FuzzyDriver(Driver):
    name = "fuzzy"

    def __init__(self, breakpoints: dict | None = None):
        self.breakpoints = dict(BREAKPOINTS if breakpoints is None else breakpoints)
        for key, points in self.breakpoints.items():
            if np.any(np.diff(points) <= 0):
                raise ValueError(f"breakpoints of {key} must increase: {points}")
        self.words = {key: input_words(p) for key, p in self.breakpoints.items()}
        self.steering = Mamdani(STEER_RULES, output_words(STEER_PEAKS))
        self.throttle = Mamdani(THROTTLE_RULES, output_words(THROTTLE_PEAKS))

    def fuzzify(self, obs) -> dict:
        """{(input, word): membership} for one observation."""
        values = {name: float(d) * SENSOR_RANGE for name, d in zip(RAYS, obs)}
        values["speed"] = float(obs[7]) * MAX_SPEED
        out = {}
        for name, value in values.items():
            key = name if name in self.words else name[1:]            # l45 and r45 share the "45" sets
            for word, shape in self.words[key].items():
                out[name, word] = float(trapezoid(value, *shape))
        return out

    def act(self, obs):
        m = self.fuzzify(obs)
        steer, throttle = self.steering.infer(m), self.throttle.infer(m)
        return float(np.clip(steer, -1.0, 1.0)), float(np.clip(throttle, -1.0, 1.0))
