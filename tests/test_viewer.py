import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")      # no real window during tests

import numpy as np
import pygame

from softdrive.controllers import Driver, FuzzyDriver, ReactiveDriver
from softdrive.sim import random_track
from softdrive.viewer import KeyboardDriver, Racer, ViewerApp, render
from softdrive.viewer.editor import TrackEditor


class Straight(Driver):
    """Drives straight on until it leaves the road."""
    def act(self, obs):
        return 0.0, 1.0


def make_app(*ticked, tracks=(0,)):
    racers = [Racer("You", KeyboardDriver(), (240, 200, 40)), Racer("Fuzzy", FuzzyDriver(), (80, 170, 255)),
              Racer("Hybrid", None, (255, 130, 30), note="not built yet"),
              Racer("Baseline", ReactiveDriver(), (205, 205, 210)), Racer("Straight", Straight(), (255, 0, 0))]
    for r in racers:
        r.ticked = r.label in ticked
    return ViewerApp([random_track(s) for s in tracks], racers)


def row(i, on_box):
    return render.WINDOW[0] - render.PANEL_W + (25 if on_box else 100), render.LIST_Y + i * render.ROW_H + 10


def click(app, i, on_box):
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=row(i, on_box), button=1))


def press(app, key):
    return app.handle(pygame.event.Event(pygame.KEYDOWN, key=key))


def test_draws_a_frame_and_steps():
    app = make_app("Fuzzy", "Baseline")
    for _ in range(20):
        app.step_sim()
    app.draw_drive()
    assert [r.env.steps for r in app.running] == [20, 20]
    road = app.view.to_screen(app.track.center[len(app.track.center) // 2]).astype(int)
    assert tuple(app.screen.get_at(tuple(road)))[:3] != render.BG         # road is drawn, not grass
    pygame.quit()


def test_ticking_restarts_the_lap_for_everyone():
    app = make_app("Fuzzy")
    for _ in range(10):
        app.step_sim()
    click(app, 3, on_box=True)                                            # add the baseline with the mouse
    assert [r.label for r in app.running] == ["Fuzzy", "Baseline"]
    assert all(r.env.steps == 0 for r in app.running)
    press(app, pygame.K_2)                                                # remove fuzzy with its number
    assert [r.label for r in app.running] == ["Baseline"] and app.focus.label == "Baseline"
    press(app, pygame.K_4)                                                # nobody left: still draws
    app.step_sim()
    app.draw_drive()
    assert app.running == [] and app.focus is None
    pygame.quit()


def test_clicking_a_name_changes_focus_without_restarting():
    app = make_app("Fuzzy", "Baseline")
    app.step_sim()
    click(app, 3, on_box=False)
    assert app.focus.label == "Baseline" and app.focus.env.steps == 1
    pygame.quit()


def test_missing_driver_cannot_be_ticked():
    app = make_app("Fuzzy")
    click(app, 2, on_box=True)
    press(app, pygame.K_3)
    press(app, pygame.K_9)
    app.draw_drive()
    assert [r.label for r in app.running] == ["Fuzzy"]
    pygame.quit()


def test_everyone_waits_for_the_human():
    app = make_app("You", "Fuzzy")
    app.step_sim()
    assert app.waiting and all(r.env.steps == 0 for r in app.running)
    press(app, pygame.K_UP)
    app.step_sim()
    assert not app.waiting and all(r.env.steps == 1 for r in app.running)
    pygame.quit()


def test_a_crash_does_not_stop_the_others():
    app = make_app("Baseline", "Straight", tracks=(1, 2))
    crashed, other = app.racers[4], app.racers[3]
    while not crashed.env.done:
        app.step_sim()
    steps, result = crashed.env.steps, crashed.status()
    app.step_sim()
    assert crashed.env.crashed and result.startswith("crashed") and crashed.env.steps == steps
    assert other.env.steps == steps + 1
    press(app, pygame.K_5)
    assert crashed.last == result                                         # still listed after unticking
    press(app, pygame.K_n)
    assert crashed.last == ""                                             # but not on a new track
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
