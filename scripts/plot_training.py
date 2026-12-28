"""Draw the learning curves of the GA runs -> results/ga/learning_curves.png

Run from program_files:
    python scripts/plot_training.py                  # every run in results/ga
    python scripts/plot_training.py seed0 seed1      # only these runs
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

RUNS_DIR = Path(__file__).resolve().parents[1] / "results" / "ga"


def plot(logs: dict[str, Path], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, path in logs.items():
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        gens = [int(r["generation"]) for r in rows]
        line, = ax.plot(gens, [float(r["best_fitness"]) for r in rows], lw=2, marker="o", ms=3, label=f"{name}: best")
        ax.plot(gens, [float(r["mean_fitness"]) for r in rows], lw=1.5, ls="--", color=line.get_color(),
                label=f"{name}: average")
    ax.set(title="GA learning curve (training tracks)", xlabel="Generation", ylabel="Fitness")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", help="run names (default: all)")
    args = parser.parse_args()
    names = args.runs or sorted(p.parent.name for p in RUNS_DIR.glob("*/log.csv"))
    logs = {n: RUNS_DIR / n / "log.csv" for n in names}
    missing = [n for n, p in logs.items() if not p.exists()]
    if missing or not logs:
        sys.exit(f"no log for {', '.join(missing)}" if missing else f"no runs in {RUNS_DIR}")
    out = RUNS_DIR / "learning_curves.png"
    plot(logs, out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
