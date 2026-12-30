"""The neural driver: a small network (8 inputs, 8 hidden neurons, 2 outputs) with tanh.

Its 90 weights are not trained with backpropagation: the genetic algorithm in
softdrive/optim/ga.py evolves them, treating each network as one list of numbers.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .base import Driver

INPUTS, HIDDEN, OUTPUTS = 8, 8, 2
N_WEIGHTS = (INPUTS + 1) * HIDDEN + (HIDDEN + 1) * OUTPUTS      # the +1 is each neuron's bias: 72 + 18 = 90


class NeuralDriver(Driver):
    name = "neural"

    def __init__(self, weights):
        self.weights = np.array(weights, dtype=float)
        if self.weights.shape != (N_WEIGHTS,):
            raise ValueError(f"need {N_WEIGHTS} weights, got shape {self.weights.shape}")
        split = (INPUTS + 1) * HIDDEN
        self.hidden = self.weights[:split].reshape(HIDDEN, INPUTS + 1)
        self.output = self.weights[split:].reshape(OUTPUTS, HIDDEN + 1)

    @classmethod
    def from_numbers(cls, numbers) -> NeuralDriver:
        return cls(numbers)

    def act(self, obs):
        x = 2.0 * np.asarray(obs) - 1.0                          # 0..1 -> -1..1, centred for tanh
        h = np.tanh(self.hidden[:, :-1] @ x + self.hidden[:, -1])
        steer, throttle = np.tanh(self.output[:, :-1] @ h + self.output[:, -1])
        return float(steer), float(throttle)

    def save(self, path, **info) -> None:
        """Write the weights (and any extra info, such as the fitness) to a JSON file."""
        data = {"layers": [INPUTS, HIDDEN, OUTPUTS], **info, "weights": self.weights.tolist()}
        Path(path).write_text(json.dumps(data, indent=1))

    @classmethod
    def load(cls, path) -> NeuralDriver:
        return cls(json.loads(Path(path).read_text())["weights"])
