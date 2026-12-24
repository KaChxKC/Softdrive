from collections import Counter

import numpy as np
import pytest

from softdrive.evaluation import f1_tracks, get_set, train_tracks
from softdrive.evaluation import test_tracks as unseen_tracks
from softdrive.sim import random_track


def kinds(tracks):
    return Counter(t.name.split("-")[0] for t in tracks)


def test_set_sizes_and_mix():
    assert kinds(train_tracks()) == {"hard": 5, "medium": 3, "easy": 2}
    assert kinds(unseen_tracks()) == {"hard": 10, "medium": 6, "easy": 4}
    assert [t.name for t in f1_tracks()] == ["Monza", "Silverstone", "Spa-Francorchamps"]


def test_train_and_test_never_share_a_track():
    assert not {t.name for t in train_tracks()} & {t.name for t in unseen_tracks()}


def test_sets_are_the_same_every_time():
    a = random_track(3, "hard")
    b = random_track(3, "hard")
    assert np.allclose(a.center, b.center)


@pytest.mark.parametrize("name", ["train", "test", "f1"])
def test_every_track_is_driveable(name):
    assert all(t.check() is None for t in get_set(name))


@pytest.mark.parametrize("difficulty,lo,hi,straight", [("easy", 30, 45, 80), ("medium", 18, 25, 120), ("hard", 12, 15, 150)])
def test_difficulty_rules(difficulty, lo, hi, straight):
    for seed in range(20):
        track = random_track(seed, difficulty)
        assert track.check() is None
        assert lo <= track.curvature_radius().min() <= hi
        assert track.longest_straight() >= straight
        assert track.length == pytest.approx(1200, abs=5)


def test_tracks_are_not_round():
    """Area compared with a circle of the same length: old wobbly circles were close to 1."""
    for track in train_tracks() + unseen_tracks():
        x, y = track.center.T
        area = 0.5 * abs(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))
        assert 4 * np.pi * area / track.length ** 2 < 0.8


def test_unknown_set_or_difficulty_rejected():
    with pytest.raises(ValueError):
        get_set("nope")
    with pytest.raises(ValueError):
        random_track(0, "extreme")
