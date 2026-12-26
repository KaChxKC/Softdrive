"""A small Mamdani fuzzy inference engine.

1. Fuzzify:    each input gets a membership (0-1) in each of its words.
2. Rules:      a rule is as true as its weakest condition (AND = min, NOT = 1 - membership).
3. Combine:    each output word is cut off at the strength of its strongest rule (OR = max).
4. Defuzzify:  the output is the centroid (centre of area) of the combined shape.

Rules are plain text: ("front is close and speed is not fast", "cruise").
"""
from __future__ import annotations

import numpy as np

SAMPLES = 161       # points used to measure the centroid


def trapezoid(x, a, b, c, d):
    """0 before a, rises to 1 at b, stays 1 until c, falls to 0 at d. A triangle has b == c.

    a = b = -inf gives a left shoulder, c = d = inf a right shoulder.
    """
    x = np.asarray(x, dtype=float)
    y = ((x >= b) & (x <= c)).astype(float)
    if a < b:
        y = np.where((x > a) & (x < b), (x - a) / (b - a), y)
    if c < d:
        y = np.where((x > c) & (x < d), (d - x) / (d - c), y)
    return y


def output_words(peaks: dict) -> dict:
    """Triangles from peak positions. Each reaches down to its neighbours' peaks.

    The two end triangles stick out past the last peak, so their centroid (and so
    the driver's strongest action) is exactly the end peak.
    """
    names, p = list(peaks), list(peaks.values())
    left = [2 * p[0] - p[1]] + p[:-1]
    right = p[1:] + [2 * p[-1] - p[-2]]
    return {n: (a, m, m, b) for n, a, m, b in zip(names, left, p, right)}


class Mamdani:
    """One output worked out from named inputs.

    rules:   list of (conditions, output word)
    outputs: {output word: (a, b, c, d)}
    """

    def __init__(self, rules, outputs: dict, default: float = 0.0):
        self.rules = [(self._parse(conditions), word) for conditions, word in rules]
        for _, word in self.rules:
            if word not in outputs:
                raise ValueError(f"unknown output word: {word}")
        self.outputs = outputs
        self.default = default                   # used when no rule fires at all
        self.x = np.linspace(min(s[0] for s in outputs.values()), max(s[3] for s in outputs.values()), SAMPLES)
        self.shapes = np.array([trapezoid(self.x, *s) for s in outputs.values()])
        order = list(outputs)
        self._word_index = [order.index(word) for _, word in self.rules]

    @staticmethod
    def _parse(text: str) -> list[tuple[str, str, bool]]:
        out = []
        for part in text.split(" and "):
            name, rest = part.split(" is ")
            negated = rest.startswith("not ")
            out.append((name.strip(), rest.removeprefix("not ").strip(), negated))
        return out

    def strengths(self, memberships: dict) -> list[float]:
        """How true each rule is, given {(input, word): membership}."""
        return [min(1.0 - memberships[n, w] if negated else memberships[n, w] for n, w, negated in conditions)
                for conditions, _ in self.rules]

    def infer(self, memberships: dict) -> float:
        cut = np.zeros(len(self.outputs))
        for i, s in zip(self._word_index, self.strengths(memberships)):
            cut[i] = max(cut[i], s)
        combined = np.minimum(self.shapes, cut[:, None]).max(axis=0)
        area = combined.sum()
        return float((self.x * combined).sum() / area) if area > 1e-9 else self.default
