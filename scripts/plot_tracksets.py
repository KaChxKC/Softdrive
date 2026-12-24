"""Draw every evaluation track (10 train, 20 test, 3 F1) with its difficulty, tightest bend and longest straight.

Run from program_files:  python scripts/plot_tracksets.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from softdrive.evaluation import f1_tracks, test_tracks, train_tracks

COLOURS = {"hard": "tab:red", "easy": "tab:green", "medium": "tab:orange", "f1": "tab:blue"}


def kind(track):
    head = track.name.split("-")[0]
    return head if head in COLOURS else "f1"


def main():
    groups = [("train", train_tracks()), ("test", test_tracks()), ("F1", f1_tracks())]
    items = [(g, t) for g, ts in groups for t in ts]
    cols = 6
    rows = int(np.ceil(len(items) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.8))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (group, t) in zip(axes.flat, items):
        k = kind(t)
        for wall in (t.left, t.right):
            loop = np.vstack([wall, wall[:1]])
            ax.plot(loop[:, 0], loop[:, 1], color=COLOURS[k], lw=0.8)
        ax.plot(*t.center[0], "k.", ms=6)          # start line
        ax.set_aspect("equal")
        ax.set_title(f"{group}: {t.name}\n{k}, bend {t.curvature_radius().min():.0f} m, "
                     f"straight {t.longest_straight():.0f} m",
                     fontsize=8)
    fig.suptitle("SoftDrive track sets (red = hard, green = easy, orange = medium, blue = F1)")
    out = ROOT / "results" / "tracksets.png"
    out.parent.mkdir(exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out, dpi=100)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
