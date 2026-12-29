"""One line of the viewer's driver list: a driver, its colour and its own car on the current track."""
from __future__ import annotations

from ..sim import DrivingEnv
from .keyboard import KeyboardDriver


class Racer:
    """Every racer has its own environment, so the cars never affect each other."""

    def __init__(self, label: str, driver, colour, note: str = ""):
        self.label, self.driver, self.colour = label, driver, colour
        self.note = note                 # shown instead of a result when there is no driver yet
        self.ticked = False
        self.last = ""                   # last result on this track, shown while unticked
        self.env = None

    @property
    def available(self) -> bool:
        return self.driver is not None

    @property
    def human(self) -> bool:
        return isinstance(self.driver, KeyboardDriver)

    def restart(self, track) -> None:
        self.env = DrivingEnv(track, **({"stall_time": None} if self.human else {}))      # a person may stop
        self.obs = self.env.reset()
        self.driver.reset()
        self.action = (0.0, 0.0)

    def step(self) -> None:
        if self.env.done:
            return
        self.action = self.driver.act(self.obs)
        self.obs, done = self.env.step(*self.action)
        if done:
            self.last = self.status()

    def status(self) -> str:
        """Short text for the list: progress while driving, then the result."""
        env, percent = self.env, f"{100 * self.env.lap_fraction:.0f}%"
        if env.finished:
            return f"{env.steps * env.dt:.1f} s"
        if env.crashed:
            return f"crashed {percent}"
        if env.stalled:
            return f"stopped {percent}"
        return f"time up {percent}" if env.done else percent
