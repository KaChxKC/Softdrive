import pickle

import numpy as np
import pytest

from softdrive.controllers import NeuralDriver
from softdrive.controllers.neural import N_WEIGHTS


def test_weight_count():
    assert N_WEIGHTS == 90
    with pytest.raises(ValueError):
        NeuralDriver(np.zeros(89))


def test_hand_worked_output():
    w = np.zeros(90)
    w[7] = 1.0                    # hidden neuron 0 looks at the speed input
    w[72] = 2.0                   # steering = 2 * hidden neuron 0
    w[89] = -0.5                  # throttle = its bias only
    steer, throttle = NeuralDriver(w).act(np.array([0, 0, 0, 0, 0, 0, 0, 1.0]))
    assert steer == pytest.approx(np.tanh(2 * np.tanh(1.0)))
    assert throttle == pytest.approx(np.tanh(-0.5))


def test_outputs_stay_in_range():
    rng = np.random.default_rng(0)
    for _ in range(20):
        action = NeuralDriver(rng.normal(0, 5, 90)).act(rng.random(8))
        assert all(-1 <= a <= 1 for a in action)


def test_save_load_and_pickle(tmp_path):
    rng = np.random.default_rng(1)
    driver, obs = NeuralDriver(rng.normal(size=90)), rng.random(8)
    driver.save(tmp_path / "n.json", generation=3)
    assert NeuralDriver.load(tmp_path / "n.json").act(obs) == driver.act(obs)
    assert pickle.loads(pickle.dumps(driver)).act(obs) == driver.act(obs)
