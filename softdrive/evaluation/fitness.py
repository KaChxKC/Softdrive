"""The single score that GA and PSO maximise."""
from __future__ import annotations

from ..sim.config import MAX_SPEED
from .settings import CRASH_PENALTY, SPEED_BONUS


def track_fitness(lap_fraction: float, mean_speed: float, crashed: bool, stalled: bool = False) -> float:
    """Score for one run on one track.

    progress (fraction of the lap, clipped to 0..1)
    + SPEED_BONUS * average speed / max speed
    - CRASH_PENALTY if the car crashed or stalled (so parking is never safer than trying)

    A clean lap at full speed scores 1.3; crashing at the start scores about -0.5.
    """
    progress = min(max(lap_fraction, 0.0), 1.0)
    return progress + SPEED_BONUS * mean_speed / MAX_SPEED - CRASH_PENALTY * float(crashed or stalled)
