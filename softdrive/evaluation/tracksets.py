"""The fixed track sets: train (10), test (20) and F1 (3)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from ..sim import load_track, random_track
from .settings import F1_TRACKS, TEST_MIX, TEST_SEEDS, TRAIN_MIX, TRAIN_SEEDS

TRACKS_DIR = Path(__file__).resolve().parents[2] / "tracks"


@lru_cache(maxsize=None)
def train_tracks() -> tuple:
    return tuple(random_track(s, d) for s, d in zip(TRAIN_SEEDS, TRAIN_MIX))


@lru_cache(maxsize=None)
def test_tracks() -> tuple:
    return tuple(random_track(s, d) for s, d in zip(TEST_SEEDS, TEST_MIX))


@lru_cache(maxsize=None)
def f1_tracks() -> tuple:
    return tuple(load_track(TRACKS_DIR / f"{name}.json") for name in F1_TRACKS)


SETS = {"train": train_tracks, "test": test_tracks, "f1": f1_tracks}


def get_set(name: str) -> tuple:
    if name not in SETS:
        raise ValueError(f"track set must be one of {sorted(SETS)}")
    return SETS[name]()
