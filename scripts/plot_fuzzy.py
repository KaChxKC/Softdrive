"""Draw the fuzzy driver's input and output sets -> results/fuzzy_sets.png

Run from program_files:  python scripts/plot_fuzzy.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from softdrive.controllers.fuzzy import FuzzyDriver
from softdrive.controllers.mamdani import trapezoid
from softdrive.sim.config import MAX_SPEED, SENSOR_RANGE

TITLES = {"front": "Front ray (m)", "20": "±20° rays (m)", "45": "±45° rays (m)", "90": "±90° rays (m)",
          "speed": "Speed (m/s)"}


def main():
    driver = FuzzyDriver()
    panels = [(TITLES[k], w, (0, MAX_SPEED if k == "speed" else SENSOR_RANGE)) for k, w in driver.words.items()]
    panels += [("Output: steering (left +)", driver.steering.outputs, (-1.6, 1.6)),
               ("Output: throttle (brake -)", driver.throttle.outputs, (-1.8, 1.8))]
    fig, axes = plt.subplots(4, 2, figsize=(11, 11))
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    for ax, (title, words, (lo, hi)) in zip(axes.flat, panels):
        x = np.linspace(lo, hi, 1000)
        for word, shape in words.items():
            y = trapezoid(x, *shape)
            line, = ax.plot(x, y, lw=2)
            top = x[y > 0.999]
            ax.text((top.min() + top.max()) / 2 if len(top) else x[np.argmax(y)], 1.04, word,
                    color=line.get_color(), ha="center", fontsize=9)
        ax.set(title=title, xlim=(lo, hi), ylim=(0, 1.18), ylabel="membership")
        ax.title.set_position((0.5, 1.02))
        ax.spines[["top", "right"]].set_visible(False)
    out = ROOT / "results" / "fuzzy_sets.png"
    out.parent.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
