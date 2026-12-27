"""The viewer window: watch any driver on any track, or draw new tracks.

Drive mode:  arrows / WASD drive (keyboard driver), R restart, N next track, Esc quit
Editor mode: left click add point, right click / Backspace undo, C clear,
             S save to tracks/, Enter drive the drawn track, Esc quit
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pygame

from ..sim import DrivingEnv
from ..sim.config import DT
from . import render
from .editor import TrackEditor
from .keyboard import KeyboardDriver

DRIVE_HELP = ("arrows/WASD drive   R restart", "N next track   Esc quit")
WATCH_HELP = ("R restart   N next track", "Esc quit")
EDIT_HELP = ("click add   right-click undo   C clear", "S save   Enter drive   Esc quit")


class ViewerApp:
    def __init__(self, tracks, driver=None, tracks_dir: Path | None = None, edit: bool = False):
        pygame.init()
        pygame.display.set_caption("SoftDrive")
        self.screen = pygame.display.set_mode(render.WINDOW)
        self.fonts = (pygame.font.Font(None, 32), pygame.font.Font(None, 22))
        self.clock = pygame.time.Clock()
        self.tracks = list(tracks)
        self.driver = driver or KeyboardDriver()
        self.tracks_dir = tracks_dir
        self.editor = TrackEditor(render.WINDOW[1]) if edit else None
        self.mode = "edit" if edit else "drive"
        self.track_i = 0
        self.message = ""
        if self.mode == "drive":
            self.load(0)

    # ------------------------------------------------------------------ drive mode
    def load(self, i: int, track=None) -> None:
        self.track_i = i % len(self.tracks) if track is None else self.track_i
        self.track = track or self.tracks[self.track_i]
        self.view = render.View(self.track)
        self.bg = render.track_surface(self.track, self.view)
        self.restart()

    def restart(self) -> None:
        human = isinstance(self.driver, KeyboardDriver)
        self.env = DrivingEnv(self.track, **({"stall_time": None} if human else {}))     # a person may wait
        self.obs = self.env.reset()
        self.driver.reset()
        self.action = (0.0, 0.0)
        self.message = ""

    def step_sim(self) -> None:
        if self.env.done:
            return
        self.action = self.driver.act(self.obs)
        self.obs, done = self.env.step(*self.action)
        if done:
            t = self.env.steps * self.env.dt
            self.message = ("CRASHED" if self.env.crashed else
                            "STOPPED" if self.env.stalled else
                            f"LAP {t:.1f} s" if self.env.finished else "TIME UP")

    def draw_drive(self) -> None:
        self.screen.blit(self.bg, (0, 0))
        render.draw_car(self.screen, self.view, self.env.car, self.obs)
        render.draw_panel(self.screen, self.fonts, self.env, self.driver.name, self.action,
                          self.message, DRIVE_HELP if isinstance(self.driver, KeyboardDriver) else WATCH_HELP)

    # ------------------------------------------------------------------ editor mode
    def draw_edit(self) -> None:
        ed = self.editor
        self.screen.fill(render.BG)
        if ed.track is not None:
            L, R = ed.world_to_screen(ed.track.left), ed.world_to_screen(ed.track.right)
            colour = render.WALL if ed.problem is None else render.BAD
            for i in range(len(L)):
                j = (i + 1) % len(L)
                pygame.draw.polygon(self.screen, render.ROAD, [L[i], L[j], R[j], R[i]])
            pygame.draw.aalines(self.screen, colour, True, L.tolist())
            pygame.draw.aalines(self.screen, colour, True, R.tolist())
        pts = [ed.world_to_screen(p) for p in ed.clicks]
        if len(pts) > 1:
            pygame.draw.aalines(self.screen, render.DIM, len(pts) > 2, pts)
        for p in pts:
            pygame.draw.circle(self.screen, render.CAR, p, 4)

        x0 = render.WINDOW[0] - render.PANEL_W
        pygame.draw.rect(self.screen, render.PANEL, (x0, 0, render.PANEL_W, render.WINDOW[1]))
        big, small = self.fonts
        self.screen.blit(big.render("Track editor", True, render.TEXT), (x0 + 20, 20))
        lines = [f"points: {len(ed.clicks)}"]
        if ed.track is not None:
            lines.append(f"length: {ed.track.length:.0f} m")
        lines.append("OK - ready" if ed.problem is None else ed.problem)
        if self.message:
            lines.append(self.message)
        for k, line in enumerate(lines):
            colour = render.GOOD if line == "OK - ready" else render.TEXT
            self.screen.blit(small.render(line, True, colour), (x0 + 20, 70 + 24 * k))
        for k, line in enumerate(EDIT_HELP):
            self.screen.blit(small.render(line, True, render.DIM),
                             (x0 + 20, render.WINDOW[1] - 22 * len(EDIT_HELP) - 14 + 22 * k))

    def save_drawn(self) -> None:
        ed = self.editor
        if ed.track is None or ed.problem or self.tracks_dir is None:
            self.message = "cannot save: " + (ed.problem or "no tracks folder")
            return
        name = time.strftime("custom_%Y%m%d_%H%M%S")
        ed.track.name = name
        path = Path(self.tracks_dir) / f"{name}.json"
        ed.track.save(path)
        self.message = f"saved {path.name}"

    # ------------------------------------------------------------------ main loop
    def handle(self, event) -> bool:
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            return False
        if self.mode == "edit":
            ed = self.editor
            if event.type == pygame.MOUSEBUTTONDOWN and event.pos[0] < render.WINDOW[0] - render.PANEL_W:
                if event.button == 1:
                    ed.add(ed.screen_to_world(*event.pos))
                elif event.button == 3:
                    ed.undo()
                self.message = ""
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_BACKSPACE:
                    ed.undo()
                elif event.key == pygame.K_c:
                    ed.clear()
                elif event.key == pygame.K_s:
                    self.save_drawn()
                elif event.key == pygame.K_RETURN and ed.track is not None and ed.problem is None:
                    self.mode = "drive"
                    self.load(0, track=ed.track)
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_r:
                self.restart()
            elif event.key == pygame.K_n and self.tracks:
                self.load(self.track_i + 1)
        return True

    def run(self) -> None:
        acc, last, running = 0.0, time.perf_counter(), True
        while running:
            for event in pygame.event.get():
                running = self.handle(event) and running
            now = time.perf_counter()
            acc = min(acc + now - last, 0.25)
            last = now
            if self.mode == "drive":
                while acc >= DT:          # fixed simulation step, real-time speed
                    self.step_sim()
                    acc -= DT
                self.draw_drive()
            else:
                acc = 0.0
                self.draw_edit()
            pygame.display.flip()
            self.clock.tick(60)
        pygame.quit()
