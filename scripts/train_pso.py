"""Tune the fuzzy driver's 14 breakpoints with particle swarm optimisation. Results go to results/pso/<name>/

Run from program_files:
    python scripts/train_pso.py --name trial --iterations 10      # short trial run
    python scripts/train_pso.py --seed 0                          # full run: 20 particles, 40 iterations -> seed0
    python scripts/train_pso.py --name seed0 --resume             # continue a stopped run

Ctrl+C stops safely: every finished iteration is already saved.
Files: best.json (best breakpoints so far), log.csv (scores per iteration), state.json (for --resume)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from softdrive.controllers.fuzzy import BREAKPOINTS
from softdrive.controllers.hybrid import HAND_SET, HIGH, LOW
from softdrive.evaluation.settings import WORKERS
from softdrive.optim import ParticleSwarm, PSOSettings
from softdrive.training import run_training


def main():
    d = PSOSettings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0, help="random seed of the run (default 0)")
    parser.add_argument("--iterations", type=int, default=d.iterations)
    parser.add_argument("--particles", type=int, default=d.particles)
    parser.add_argument("--workers", type=int, default=WORKERS, help="CPU processes used for scoring")
    parser.add_argument("--name", help="folder name in results/pso (default: seed<seed>)")
    parser.add_argument("--resume", action="store_true", help="continue a stopped run with its own settings")
    args = parser.parse_args()

    def new():
        return ParticleSwarm(LOW, HIGH, PSOSettings(args.particles, args.iterations), args.seed, start=HAND_SET)

    name = args.name or f"seed{args.seed}"
    driver = run_training(new, ParticleSwarm.load, "hybrid", name, args.resume, args.workers, "iteration", "train_pso.py")
    print("\nbreakpoints   hand-set              tuned by PSO")
    for key, points in BREAKPOINTS.items():
        print(f"{key:12s}", *(f"{p:6.1f}" for p in points), " " * (7 * (3 - len(points))), "->",
              *(f"{p:6.1f}" for p in driver.breakpoints[key]))
    print(f"\nwatch it: python scripts/view.py --driver fuzzy hybrid --hybrid-run {name} --set train")


if __name__ == "__main__":
    main()
