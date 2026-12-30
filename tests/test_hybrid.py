import numpy as np
import pytest

from softdrive.controllers import FuzzyDriver, HybridDriver
from softdrive.controllers.fuzzy import BREAKPOINTS
from softdrive.controllers.hybrid import HAND_SET, HIGH, LOW, MIN_GAP, to_breakpoints


def test_limits():
    assert len(HAND_SET) == 14
    assert np.all(LOW < HAND_SET) and np.all(HAND_SET <= HIGH)
    assert (LOW[2], HIGH[2]) == (17.5, 35.0)          # far: capped at the sensor range
    assert (LOW[-1], HIGH[-1]) == (7.0, 21.0)         # fast


def test_hand_set_numbers_drive_exactly_like_the_fuzzy_driver():
    assert to_breakpoints(HAND_SET) == BREAKPOINTS
    hybrid, fuzzy, rng = HybridDriver.from_numbers(HAND_SET), FuzzyDriver(), np.random.default_rng(0)
    for _ in range(20):
        obs = rng.random(8)
        assert hybrid.act(obs) == fuzzy.act(obs)


def test_any_particle_gives_a_valid_driver():
    rng = np.random.default_rng(1)
    for numbers in [LOW, HIGH, *rng.uniform(LOW, HIGH, (300, 14))]:
        points = to_breakpoints(numbers)
        flat = np.array([p for v in points.values() for p in v])
        assert all(np.all(np.diff(v) >= MIN_GAP - 1e-9) for v in points.values())
        assert np.all(flat >= LOW - 1e-9) and np.all(flat <= HIGH + 1e-9)
        HybridDriver(points)
    with pytest.raises(ValueError):
        to_breakpoints(np.ones(13))


def test_save_and_load(tmp_path):
    driver = HybridDriver.from_numbers(np.random.default_rng(2).uniform(LOW, HIGH))
    driver.save(tmp_path / "h.json", iteration=5)
    assert HybridDriver.load(tmp_path / "h.json").breakpoints == driver.breakpoints
