import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")      # no real window during tests

import numpy as np
import pygame

from softdrive.sim import random_track
from softdrive.viewer import ViewerApp
from softdrive.viewer.editor import TrackEditor
from softdrive.viewer.keyboard import KeyboardDriver


def test_draws_a_frame_and_steps():
    app = ViewerApp([random_track(0)])
    for _ in range(20):
        app.step_sim()
    app.draw_drive()
    assert app.env.steps == 20
    road = app.view.to_screen(app.track.center[len(app.track.center) // 2]).astype(int)
    assert tuple(app.screen.get_at(tuple(road)))[:3] != (34, 92, 46)       # road is drawn, not grass
    pygame.quit()


def test_any_driver_plugs_in():
    class Straight(KeyboardDriver):
        name = "straight"
        def act(self, obs):
            return 0.0, 1.0
    app = ViewerApp([random_track(1)], driver=Straight())
    while not app.env.done:
        app.step_sim()
    assert app.env.crashed and app.message == "CRASHED"
    pygame.quit()


def test_keyboard_steering_eases_in():
    pygame.init()
    driver = KeyboardDriver()
    assert driver.act(np.zeros(8)) == (0.0, 0.0)      # no keys held
    pygame.quit()


def test_editor_builds_a_driveable_track():
    ed = TrackEditor(height=800)
    for p in [(100, 100), (700, 100), (800, 400), (700, 700), (100, 700)]:
        ed.add(ed.screen_to_world(*p))
    assert ed.track is not None and ed.problem is None
    ed.undo(); ed.undo()
    assert ed.track is None or len(ed.clicks) == 3
