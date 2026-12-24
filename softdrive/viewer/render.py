"""Drawing: track, car, sensor rays and the side panel. Knows nothing about keys or drivers."""
from __future__ import annotations

import numpy as np
import pygame

from ..sim.config import CAR_WIDTH, MAX_SPEED, SENSOR_RANGE
from ..sim.sensors import SENSOR_ANGLES

WINDOW = (1280, 800)
PANEL_W = 300
MARGIN = 30
CAR_LENGTH = 4.5
MIN_CAR_PIXELS = 16      # draw the car at least this long so it stays visible on big tracks

BG = (34, 92, 46)
ROAD = (70, 70, 74)
WALL = (235, 235, 235)
START = (230, 60, 60)
CAR = (240, 200, 40)
PANEL = (24, 24, 28)
TEXT = (230, 230, 230)
DIM = (140, 140, 150)
GOOD = (90, 200, 120)
BAD = (230, 80, 80)


class View:
    """Maps world metres to screen pixels so a whole track fits the left area."""

    def __init__(self, track, area=(WINDOW[0] - PANEL_W, WINDOW[1])):
        pts = np.vstack([track.left, track.right])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        w, h = area[0] - 2 * MARGIN, area[1] - 2 * MARGIN
        self.scale = min(w / (hi - lo)[0], h / (hi - lo)[1])
        self.offset = np.array([MARGIN + (w - (hi - lo)[0] * self.scale) / 2,
                                MARGIN + (h - (hi - lo)[1] * self.scale) / 2])
        self.lo, self.height = lo, area[1]

    def to_screen(self, p) -> np.ndarray:
        p = (np.asarray(p, dtype=float) - self.lo) * self.scale + self.offset
        p[..., 1] = self.height - p[..., 1]          # screen y points down
        return p


def track_surface(track, view: View, size=(WINDOW[0] - PANEL_W, WINDOW[1])) -> pygame.Surface:
    """Pre-draw the static track once."""
    surf = pygame.Surface(size)
    surf.fill(BG)
    L, R = view.to_screen(track.left), view.to_screen(track.right)
    n = len(L)
    for i in range(n):
        j = (i + 1) % n
        pygame.draw.polygon(surf, ROAD, [L[i], L[j], R[j], R[i]])
    pygame.draw.aalines(surf, WALL, True, L.tolist())
    pygame.draw.aalines(surf, WALL, True, R.tolist())
    pygame.draw.line(surf, START, L[0], R[0], 3)
    return surf


def draw_car(screen, view: View, car, obs) -> None:
    pos = view.to_screen(car.pos)
    for ang, d in zip(SENSOR_ANGLES, obs[:7]):
        a = car.heading + ang
        end = view.to_screen(car.pos + d * SENSOR_RANGE * np.array([np.cos(a), np.sin(a)]))
        colour = (int(255 * (1 - d)), int(200 * d), 60)          # red when close, green when far
        pygame.draw.aaline(screen, colour, pos, end)
    grow = max(1.0, MIN_CAR_PIXELS / (CAR_LENGTH * view.scale))     # display only, not physics
    c, s = np.cos(car.heading), np.sin(car.heading)
    fwd, side = np.array([c, s]) * CAR_LENGTH / 2 * grow, np.array([-s, c]) * CAR_WIDTH / 2 * grow
    corners = [car.pos + fwd + side, car.pos + fwd - side, car.pos - fwd - side, car.pos - fwd + side]
    pygame.draw.polygon(screen, CAR, view.to_screen(np.array(corners)).tolist())
    pygame.draw.circle(screen, (20, 20, 20), view.to_screen(car.pos + fwd * 0.6), 2)


def _bar(screen, x, y, w, value, lo=-1.0, hi=1.0, colour=TEXT):
    pygame.draw.rect(screen, (60, 60, 66), (x, y, w, 10))
    zero = x + w * (0 - lo) / (hi - lo)
    v = x + w * (np.clip(value, lo, hi) - lo) / (hi - lo)
    pygame.draw.rect(screen, colour, (min(zero, v), y, max(abs(v - zero), 1), 10))


def draw_panel(screen, fonts, env, driver_name: str, action, message: str = "", help_lines=()) -> None:
    x0 = WINDOW[0] - PANEL_W
    pygame.draw.rect(screen, PANEL, (x0, 0, PANEL_W, WINDOW[1]))
    big, small = fonts
    x, y = x0 + 20, 20

    def text(s, colour=TEXT, font=small, dy=24):
        nonlocal y
        screen.blit(font.render(s, True, colour), (x, y))
        y += dy

    text(env.track.name or "track", font=big, dy=34)
    text(f"driver: {driver_name}", DIM)
    y += 8
    t = env.steps * env.dt
    text(f"time      {t:6.1f} s  / {env.max_steps * env.dt:.0f} s")
    text(f"speed     {env.car.speed:6.1f} m/s  ({env.car.speed * 3.6:.0f} km/h)")
    text(f"lap       {100 * env.lap_fraction:6.1f} %")
    text(f"avg speed {env.mean_speed:6.1f} m/s")
    y += 8
    steer, throttle = action
    text("steer (left +)", DIM, dy=18)
    _bar(screen, x, y, PANEL_W - 40, steer); y += 22
    text("throttle / brake", DIM, dy=18)
    _bar(screen, x, y, PANEL_W - 40, throttle, colour=GOOD if throttle >= 0 else BAD); y += 22
    text("speed", DIM, dy=18)
    _bar(screen, x, y, PANEL_W - 40, env.car.speed / MAX_SPEED, 0, 1); y += 30

    text("sensors", DIM, dy=20)
    obs = env.observe()
    for ang, d in zip(np.degrees(SENSOR_ANGLES), obs[:7]):
        screen.blit(small.render(f"{ang:+4.0f}", True, DIM), (x, y - 3))
        _bar(screen, x + 50, y, PANEL_W - 90, d, 0, 1, colour=(int(255 * (1 - d)), int(200 * d), 60))
        y += 18
    y += 14

    if message:
        colour = BAD if env.crashed else GOOD
        text(message, colour, font=big, dy=34)
    y = WINDOW[1] - 22 * len(help_lines) - 14
    for line in help_lines:
        text(line, DIM, dy=22)
