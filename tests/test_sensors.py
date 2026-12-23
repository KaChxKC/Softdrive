import numpy as np
import pytest

from softdrive.sim import cast_rays
from softdrive.sim.config import SENSOR_RANGE

# a straight corridor: walls at y = +5 and y = -5
CORRIDOR = np.array([[[-100.0, 5.0], [100.0, 5.0]],
                     [[-100.0, -5.0], [100.0, -5.0]]])


def test_known_distances_in_corridor():
    d = cast_rays([0.0, 0.0], 0.0, CORRIDOR) * SENSOR_RANGE
    # angles: -90, -45, -20, 0, 20, 45, 90
    assert d[0] == pytest.approx(5.0) and d[6] == pytest.approx(5.0)
    assert d[1] == pytest.approx(5 / np.sin(np.pi / 4)) and d[5] == pytest.approx(5 / np.sin(np.pi / 4))
    assert d[3] == pytest.approx(SENSOR_RANGE)      # straight ahead sees nothing in range


def test_readings_are_scaled_to_unit_range():
    d = cast_rays([0.0, 3.0], 0.3, CORRIDOR)
    assert d.shape == (7,) and d.min() >= 0 and d.max() <= 1


def test_closer_wall_reads_smaller():
    left_near = cast_rays([0.0, 4.0], 0.0, CORRIDOR)
    assert left_near[6] < left_near[0]
