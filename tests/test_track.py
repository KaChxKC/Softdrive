import numpy as np
import pytest

from softdrive.sim import Track, random_track
from softdrive.sim.config import ROAD_WIDTH


def circle(radius=50.0, n=200):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([radius * np.cos(th), radius * np.sin(th)], axis=1)


def test_custom_points_circle_length():
    track = Track(circle(50.0))
    assert track.length == pytest.approx(2 * np.pi * 50.0, rel=0.01)


def test_repeated_closing_point_is_ignored():
    pts = circle(50.0)
    a = Track(pts)
    b = Track(np.vstack([pts, pts[:1]]))
    assert a.length == pytest.approx(b.length)


def test_walls_are_road_width_apart():
    track = random_track(3)
    gaps = np.linalg.norm(track.left - track.right, axis=1)
    assert np.allclose(gaps, ROAD_WIDTH)


def test_project_gives_distance_and_side():
    track = Track(circle(50.0))          # counter-clockwise: left is the inside
    s, lateral = track.project([52.0, 0.0])
    assert min(s, track.length - s) < 0.5
    assert lateral == pytest.approx(-2.0, abs=0.05)
    s, lateral = track.project([0.0, 47.0])
    assert s == pytest.approx(track.length / 4, rel=0.02)
    assert lateral == pytest.approx(3.0, abs=0.05)


def test_point_at_wraps_around():
    track = Track(circle(50.0))
    assert np.allclose(track.point_at(0.0), track.point_at(track.length), atol=1e-6)


def test_same_seed_same_track_different_seed_different():
    assert np.allclose(random_track(7).center, random_track(7).center)
    a, b = random_track(7).center, random_track(8).center
    assert a.shape != b.shape or not np.allclose(a, b)


@pytest.mark.parametrize("seed", range(30))
def test_random_tracks_have_driveable_bends(seed):
    assert random_track(seed).curvature_radius().min() >= 12.0


def test_longest_straight_on_a_rounded_rectangle():
    a = np.linspace(0, np.pi, 100)
    right = np.stack([100 + 20 * np.sin(a), -20 * np.cos(a)], axis=1)       # 100 m sides, 20 m end arcs
    left = np.stack([-20 * np.sin(a), 20 * np.cos(a)], axis=1)
    assert Track(np.vstack([right, left])).longest_straight() == pytest.approx(100, abs=6)
    assert Track(circle(50.0)).longest_straight() == 0


def test_bad_points_rejected():
    with pytest.raises(ValueError):
        Track([[0, 0], [1, 1]])
