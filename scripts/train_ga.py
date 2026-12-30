"""Train the neural driver with the genetic algorithm. Results go to results/ga/<name>/

Run from program_files:
    python scripts/train_ga.py --name trial --generations 10      # short trial run
    python scripts/train_ga.py --seed 0                           # full run: 40 networks, 50 generations -> seed0
    python scripts/train_ga.py --name seed0 --resume              # continue a stopped run

Ctrl+C stops safely: every finished generation is already saved.
Files: best.json (best network so far), log.csv (scores per generation), state.json (for --resume)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from softdrive.controllers.neural import N_WEIGHTS
from softdrive.evaluation.settings import WORKERS
from softdrive.optim import GASettings, GeneticAlgorithm
from softdrive.training import run_training


def main():
    d = GASettings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0, help="random seed of the run (default 0)")
    parser.add_argument("--generations", type=int, default=d.generations)
    parser.add_argument("--population", type=int, default=d.population)
    parser.add_argument("--workers", type=int, default=WORKERS, help="CPU processes used for scoring")
    parser.add_argument("--name", help="folder name in results/ga (default: seed<seed>)")
    parser.add_argument("--resume", action="store_true", help="continue a stopped run with its own settings")
    args = parser.parse_args()

    def new():
        return GeneticAlgorithm(N_WEIGHTS, GASettings(population=args.population, generations=args.generations), args.seed)

    name = args.name or f"seed{args.seed}"
    run_training(new, GeneticAlgorithm.load, "neural", name, args.resume, args.workers, "generation", "train_ga.py")
    print(f"watch it: python scripts/view.py --driver neural --run {name} --set train")


if __name__ == "__main__":
    main()
