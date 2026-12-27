import numpy as np
import pytest

from softdrive.sim import DrivingEnv, Track, random_track
from softdrive.sim.car import MAX_STEER
from softdrive.sim.config import WHEELBASE

RADIUS = 50.0


def circle_track():
    th = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    return Track(np.stack([RADIUS * np.cos(th), RADIUS * np.sin(th)], axis=1))


# constant steering that follows a circle of this radius exactly
CIRCLE_STEER = np.arctan(WHEELBASE / RADIUS) / MAX_STEER


def run(env, steer, throttle):
    done = False
    while not done:
        _, done = env.step(steer, throttle)
    return env


def test_observation_shape_and_range():
    obs = DrivingEnv(random_track(0)).reset()
    assert obs.shape == (8,) and obs.min() >= 0 and obs.max() <= 1


def test_driving_straight_crashes():
    env = run(DrivingEnv(circle_track()), 0.0, 0.5)
    assert env.crashed and not env.finished


def test_following_the_circle_completes_a_lap():
    env = DrivingEnv(circle_track())                 # 50 m circle: grip allows about 19.8 m/s
    done = False
    while not done:
        _, done = env.step(CIRCLE_STEER, 1.0 if env.car.speed < 15.0 else 0.0)
    assert env.finished and not env.crashed
    assert env.mean_speed > 0


def test_too_fast_runs_wide_and_crashes():
    env = DrivingEnv(Track(circle_track().center * 0.4))      # 20 m circle: grip allows about 12.5 m/s
    done = False
    while not done:
        _, done = env.step(np.arctan(WHEELBASE / (RADIUS * 0.4)) / MAX_STEER, 1.0)
    assert env.crashed and env.lateral < 0                    # left the road on the outside


def test_driving_backwards_loses_progress():
    env = DrivingEnv(circle_track(), max_steps=400)
    env.car.heading += np.pi                       # turn around at the start line
    done = False
    while not done:
        _, done = env.step(-CIRCLE_STEER, 1.0 if env.car.speed < 10.0 else 0.0)
    assert env.progress < 0 and not env.finished and not env.crashed


def test_step_limit_ends_run():
    env = run(DrivingEnv(circle_track(), max_steps=50), 0.0, 0.0)
    assert env.steps == 50 and not env.crashed and not env.finished


def test_parked_car_is_stopped_after_five_seconds():
    env = run(DrivingEnv(circle_track()), 0.0, 0.0)
    assert env.stalled and not env.crashed and not env.finished
    assert env.steps * env.dt == pytest.approx(5.0)


def test_stall_rule_can_be_switched_off():
    env = run(DrivingEnv(circle_track(), max_steps=200, stall_time=None), 0.0, 0.0)
    assert not env.stalled and env.steps == 200
