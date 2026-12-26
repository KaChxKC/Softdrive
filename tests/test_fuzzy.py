import pickle

import numpy as np
import pytest

from softdrive.controllers import FuzzyDriver
from softdrive.controllers.fuzzy import STEER_RULES, THROTTLE_RULES
from softdrive.controllers.mamdani import Mamdani, output_words, trapezoid
from softdrive.sim.config import MAX_SPEED, SENSOR_RANGE


def obs(r90=5, r45=7, r20=15, front=35, l20=15, l45=7, l90=5, speed=10):
    """Observation from metres and m/s; the defaults are the middle of a straight."""
    return np.array([*(np.array([r90, r45, r20, front, l20, l45, l90]) / SENSOR_RANGE), speed / MAX_SPEED])


def test_membership_shapes():
    assert trapezoid([0, 1, 2, 3, 4], 0, 2, 2, 4) == pytest.approx([0, 0.5, 1, 0.5, 0])
    inf = float("inf")
    assert trapezoid([-5, 1, 1.5, 9], -inf, -inf, 1, 2) == pytest.approx([1, 1, 0.5, 0])


def test_engine_on_a_hand_worked_example():
    outputs = output_words({"low": -1.0, "zero": 0.0, "high": 1.0})
    engine = Mamdani([("a is big", "high"), ("a is not big and b is big", "low")], outputs, default=0.3)
    assert engine.strengths({("a", "big"): 0.25, ("b", "big"): 0.9}) == [0.25, 0.75]
    assert engine.infer({("a", "big"): 1.0, ("b", "big"): 0.0}) == pytest.approx(1.0, abs=0.01)
    assert engine.infer({("a", "big"): 0.5, ("b", "big"): 0.5}) == pytest.approx(0.0, abs=1e-9)
    assert engine.infer({("a", "big"): 0.0, ("b", "big"): 0.0}) == 0.3        # nothing fires


def test_unknown_output_word_rejected():
    with pytest.raises(ValueError):
        Mamdani([("a is big", "sideways")], output_words({"low": -1.0, "high": 1.0}))


def test_rule_count():
    assert len(STEER_RULES) == 13 and len(THROTTLE_RULES) == 7
    assert len(set(STEER_RULES)) == 13


def test_memberships_add_up_to_one():
    rng = np.random.default_rng(0)
    driver = FuzzyDriver()
    for _ in range(50):
        m = driver.fuzzify(rng.random(8))
        for name in {n for n, _ in m}:
            assert sum(v for (n, _), v in m.items() if n == name) == pytest.approx(1.0)


def test_left_and_right_are_mirror_images():
    rng = np.random.default_rng(1)
    driver = FuzzyDriver()
    for _ in range(50):
        o = rng.random(8)
        steer, throttle = driver.act(o)
        mirrored = driver.act(np.append(o[:7][::-1], o[7]))
        assert mirrored == pytest.approx((-steer, throttle), abs=1e-9)
        assert -1 <= steer <= 1 and -1 <= throttle <= 1


def test_sensible_actions():
    driver = FuzzyDriver()
    steer, throttle = driver.act(obs())
    assert steer == pytest.approx(0, abs=1e-9) and throttle > 0.9             # clear straight: go
    assert driver.act(obs(front=20, speed=30))[1] < -0.9                      # corner coming fast: brake
    assert driver.act(obs(front=8, l45=15, l20=12, l90=12))[0] > 0.7          # tight left corner
    assert driver.act(obs(r90=2, l90=8))[0] > 0.2                             # near the right edge: go left


def test_bad_breakpoints_rejected_and_driver_can_be_sent_to_workers():
    with pytest.raises(ValueError):
        FuzzyDriver({"front": (20.0, 12.0, 32.0)})
    driver = pickle.loads(pickle.dumps(FuzzyDriver()))
    assert driver.act(obs()) == FuzzyDriver().act(obs())
