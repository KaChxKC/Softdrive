"""Stage 1 check: draw a few random tracks and the path of a simple test car.

The car here uses a tiny "follow the centre line" helper (pure pursuit).
It is test code only, not one of the project's three drivers.

Run from program_files:  python scripts/plot_track.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from softdrive.sim import DrivingEnv, random_track
from softdrive.sim.car import MAX_STEER
from softdrive.sim.config import SENSOR_RANGE, WHEELBASE
from softdrive.sim.sensors import SENSOR_ANGLES

LOOKAHEAD = 12.0      # metres ahead on the centre line to aim at
TARGET_SPEED = 12.0   # m/s


def follow_centre_line(env):
    """Pure pursuit: steer towards a point a little way ahead on the centre line."""
    car = env.car
    target = env.track.point_at(env._s + LOOKAHEAD)
    dx, dy = target - car.pos
    alpha = (np.arctan2(dy, dx) - car.heading + np.pi) % (2 * np.pi) - np.pi
    steer = np.arctan(2 * WHEELBASE * np.sin(alpha) / LOOKAHEAD) / MAX_STEER
    throttle = np.clip((TARGET_SPEED - car.speed) / 5.0, -1.0, 1.0)
    return steer, throttle


def main(seeds=(0, 1, 2, 3)):
    fig, axes = plt.subplots(2, 2, figsize=(11, 11))
    for ax, seed in zip(axes.flat, seeds):
        track = random_track(seed)
        env = DrivingEnv(track)
        path, obs = [env.car.pos.copy()], env.reset()
        start_obs = obs
        while not env.done:
            obs, _ = env.step(*follow_centre_line(env))
            path.append(env.car.pos.copy())
        path = np.array(path)

        for wall in (track.left, track.right):
            loop = np.vstack([wall, wall[:1]])
            ax.plot(loop[:, 0], loop[:, 1], color="black", lw=1.2)
        c = np.vstack([track.center, track.center[:1]])
        ax.plot(c[:, 0], c[:, 1], color="grey", lw=0.6, ls="--")
        ax.plot(path[:, 0], path[:, 1], color="tab:blue", lw=1.5, label="test car path")

        pos, heading = track.start_pose()           # sensor rays at the start line
        for ang, d in zip(SENSOR_ANGLES, start_obs[:7]):
            end = pos + d * SENSOR_RANGE * np.array([np.cos(heading + ang), np.sin(heading + ang)])
            ax.plot([pos[0], end[0]], [pos[1], end[1]], color="tab:orange", lw=1)
        ax.plot(*pos, marker="o", color="tab:red", label="start")

        result = "crashed" if env.crashed else ("lap finished" if env.finished else "time limit")
        ax.set_title(f"seed {seed}: {result}, {env.lap_fraction:.2f} laps, "
                     f"{env.steps * env.dt:.0f} s, avg {env.mean_speed:.1f} m/s")
        ax.set_aspect("equal")
        ax.axis("off")
    axes.flat[0].legend(loc="upper right")

    out = ROOT / "results" / "stage1_tracks.png"
    out.parent.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
