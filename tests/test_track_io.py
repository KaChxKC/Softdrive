import numpy as np
import pytest

from softdrive.sim import Track, load_track, random_track, smooth_points, soften_bends


def test_save_and_load_round_trip(tmp_path):
    track = random_track(4)
    path = tmp_path / "t.json"
    track.save(path)
    loaded = load_track(path)
    assert loaded.name == track.name and loaded.width == track.width
    assert loaded.length == pytest.approx(track.length, rel=1e-3)


def test_hand_written_file_without_width(tmp_path):
    path = tmp_path / "square.json"
    path.write_text('{"points": [[0,0],[200,0],[200,200],[0,200]]}')
    track = load_track(path)
    assert track.name == "square" and track.width == 10.0


def test_smoothing_keeps_points_count():
    pts = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float)
    assert smooth_points(pts, 3).shape == pts.shape


def test_soften_bends_rounds_sharp_corners():
    square = np.array([[0, 0], [200, 0], [200, 200], [0, 200]], float)
    assert Track(square).check() is not None                 # 90-degree corners are too tight
    assert Track(soften_bends(square)).check() is None


def test_check_finds_overlapping_road():
    # a long thin loop: the two sides are only 8 m apart
    th = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    thin = np.stack([300 * np.cos(th), 4 * np.sin(th)], axis=1)
    track = Track(thin)
    assert track.min_clearance() < 10.0
    assert "overlap" in track.check(min_curve_radius=0.0)
