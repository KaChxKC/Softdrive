from collections import Counter

import numpy as np
import pytest

from softdrive.evaluation import f1_tracks, get_set, train_tracks
from softdrive.evaluation import test_tracks as unseen_tracks
from softdrive.sim import random_track


def kinds(tracks):
    return Counter({"random": "easy"}.get(t.name.split("-")[0], t.name.split("-")[0]) for t in tracks)


def test_set_sizes_and_mix():
    assert kinds(train_tracks()) == {"hard": 3, "easy": 2, "mixed": 5}
    assert kinds(unseen_tracks()) == {"hard": 6, "easy": 4, "mixed": 10}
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


@pytest.mark.parametrize("difficulty,lo,hi", [("easy", 30, 60), ("hard", 14, 21), ("mixed", 14, 26)])
def test_difficulty_bend_ranges(difficulty, lo, hi):
    bends = [random_track(s, difficulty).curvature_radius().min() for s in range(10)]
    assert lo <= min(bends) and max(bends) <= hi


def test_unknown_set_or_difficulty_rejected():
    with pytest.raises(ValueError):
        get_set("nope")
    with pytest.raises(ValueError):
        random_track(0, "extreme")
