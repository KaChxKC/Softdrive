from pathlib import Path

import pytest

from softdrive.sim import DrivingEnv, load_track

TRACKS = Path(__file__).resolve().parents[1] / "tracks"


@pytest.mark.parametrize("name", ["monza", "silverstone", "spa"])
def test_f1_track_is_driveable(name):
    track = load_track(TRACKS / f"{name}.json")
    assert track.length == pytest.approx(1500, rel=0.02)
    assert track.check() is None


def test_licence_notice_is_kept():
    assert "MIT" in (TRACKS / "LICENSE-f1-circuits.txt").read_text() or \
        "Permission is hereby granted" in (TRACKS / "LICENSE-f1-circuits.txt").read_text()


def test_time_limit_grows_with_track_length():
    env = DrivingEnv(load_track(TRACKS / "monza.json"))
    assert env.max_steps * env.dt == pytest.approx(1500 / 5.0, rel=0.02)
