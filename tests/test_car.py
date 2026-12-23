import numpy as np
import pytest

from softdrive.sim import Car
from softdrive.sim.config import MAX_SPEED


def run(car, steer, throttle, steps):
    for _ in range(steps):
        car.step(steer, throttle)
    return car


def test_straight_ahead():
    car = run(Car(), 0.0, 1.0, 20)
    assert car.pos[0] > 0 and car.pos[1] == pytest.approx(0.0)
    assert car.speed > 0


def test_positive_steer_turns_left():
    car = run(Car(speed=5.0), 1.0, 0.0, 10)
    assert car.heading > 0 and car.pos[1] > 0


def test_speed_stays_within_limits():
    car = run(Car(), 0.0, 1.0, 2000)
    assert car.speed == pytest.approx(MAX_SPEED)
    run(car, 0.0, -1.0, 2000)
    assert car.speed == 0.0


def test_inputs_are_clipped():
    a = run(Car(speed=5.0), 1.0, 1.0, 10)
    b = run(Car(speed=5.0), 9.0, 9.0, 10)
    assert np.allclose(a.pos, b.pos) and a.heading == pytest.approx(b.heading)


def test_no_turning_when_stopped():
    car = run(Car(), 1.0, 0.0, 10)
    assert car.heading == 0.0 and np.allclose(car.pos, 0.0)
