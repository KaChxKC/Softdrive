"""Draw the learning curves -> results/ga/learning_curves.png and results/pso/learning_curves.png

Run from program_files:
    python scripts/plot_training.py                       # every GA and PSO run
    python scripts/plot_training.py --only ga             # only the GA runs (or pso)
    python scripts/plot_training.py --only ga seed0 seed1 # only these runs
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def plot(logs: dict[str, Path], out: Path, title: str = "GA") -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, path in logs.items():
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        round_name = next(iter(rows[0]))                      # generation (GA) or iteration (PSO)
        rounds = [int(r[round_name]) for r in rows]
        line, = ax.plot(rounds, [float(r["best_fitness"]) for r in rows], lw=2, marker="o", ms=3, label=f"{name}: best")
        ax.plot(rounds, [float(r["mean_fitness"]) for r in rows], lw=1.5, ls="--", color=line.get_color(),
                label=f"{name}: average")
    ax.set(title=f"{title} learning curve (training tracks)", xlabel=round_name.capitalize(), ylabel="Fitness")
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
    parser.add_argument("--only", choices=["ga", "pso"], help="plot one optimiser")
    args = parser.parse_args()
    if args.runs and not args.only:
        parser.error("add --only ga or --only pso when naming runs")
    for kind in [args.only] if args.only else ["ga", "pso"]:
        folder = RESULTS_DIR / kind
        names = args.runs or sorted(p.parent.name for p in folder.glob("*/log.csv"))
        logs = {n: folder / n / "log.csv" for n in names}
        missing = [n for n, p in logs.items() if not p.exists()]
        if missing or not logs:
            print(f"no log for {', '.join(missing)}" if missing else f"no runs in {folder}")
            continue
        out = folder / "learning_curves.png"
        plot(logs, out, kind.upper())
        print(f"saved {out}")


if __name__ == "__main__":
    main()
