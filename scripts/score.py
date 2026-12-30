"""Score drivers on a track set: every driver drives every track once.

Run from program_files:
    python scripts/score.py                               # every driver on the 20 unseen test tracks
    python scripts/score.py fuzzy hybrid --set train      # only these drivers, on the training tracks
    python scripts/score.py hybrid --tracks               # also print the result of every track
    python scripts/score.py neural --run seed0            # a certain training run (default: newest)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from softdrive.controllers import FuzzyDriver, ReactiveDriver
from softdrive.evaluation import Evaluator, get_set
from softdrive.training import load_trained

DRIVERS = ("reactive", "fuzzy", "neural", "hybrid")


def get_driver(name: str, run: str | None, hybrid_run: str | None):
    if name in ("neural", "hybrid"):
        return load_trained(name, run if name == "neural" else hybrid_run)
    return FuzzyDriver() if name == "fuzzy" else ReactiveDriver()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("drivers", nargs="*", metavar="driver", help=f"{', '.join(DRIVERS)} (default: all)")
    parser.add_argument("--set", choices=["train", "test", "f1"], default="test")
    parser.add_argument("--tracks", action="store_true", help="print every track")
    parser.add_argument("--run", help="training run of the neural driver (folder in results/ga)")
    parser.add_argument("--hybrid-run", help="training run of the hybrid driver (folder in results/pso)")
    args = parser.parse_args()
    unknown = [d for d in args.drivers if d not in DRIVERS]
    if unknown:
        parser.error(f"unknown driver {', '.join(unknown)} (choose from {', '.join(DRIVERS)})")

    drivers = {n: get_driver(n, args.run, args.hybrid_run) for n in args.drivers or DRIVERS}
    for name in [n for n, d in drivers.items() if d is None]:
        print(f"{name}: not trained yet, skipped")
        del drivers[name]
    if not drivers:
        return

    tracks = get_set(args.set)
    with Evaluator(tracks, workers=len(drivers)) as evaluator:
        scores = dict(zip(drivers, evaluator.score(drivers.values())))
    if args.tracks:
        for name, s in scores.items():
            print(f"\n{name}")
            for r in s.runs:
                result = "crash" if r.crashed else "stall" if r.stalled else "lap" if r.finished else "time up"
                print(f"  {r.track:12s} {result:8s} laps {r.lap_fraction:5.2f}  {r.mean_speed:5.1f} m/s  {r.time:6.1f} s"
                      f"  fitness {r.fitness:5.2f}")
    print(f"\n{args.set} set, {len(tracks)} tracks\n{'driver':10s} fitness   laps  crash  stall  avg speed")
    for name, s in scores.items():
        print(f"{name:10s} {s.fitness:7.2f} {s.laps:6.2f} {s.crash_rate:6.0%} {s.stall_rate:6.0%} {s.mean_speed:6.1f} m/s")


if __name__ == "__main__":
    main()
