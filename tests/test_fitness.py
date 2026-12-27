import pytest

from softdrive.evaluation import track_fitness
from softdrive.sim.config import MAX_SPEED


def test_clean_lap_at_full_speed():
    assert track_fitness(1.0, MAX_SPEED, False) == pytest.approx(1.3)


def test_crash_is_penalised():
    assert track_fitness(0.4, 10.0, True) == pytest.approx(0.4 + 0.3 * 10.0 / MAX_SPEED - 0.5)


def test_progress_is_clipped():
    assert track_fitness(-0.2, 0.0, False) == pytest.approx(0.0)
    assert track_fitness(1.5, 0.0, False) == pytest.approx(1.0)


def test_finishing_beats_crashing_late():
    assert track_fitness(1.0, 6.0, False) > track_fitness(0.95, MAX_SPEED, True)


def test_parking_costs_as_much_as_crashing():
    assert track_fitness(0.0, 0.0, False, stalled=True) == pytest.approx(-0.5)
    assert track_fitness(0.3, 12.0, True) > track_fitness(0.0, 0.0, False, stalled=True)
