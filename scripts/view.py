"""Open the SoftDrive viewer. Tick drivers in the window to run them alone or together.

Run from program_files:
    python scripts/view.py                      # all bundled tracks + one random track of each difficulty, press N to switch
    python scripts/view.py --track monza        # a bundled or saved track (name in tracks/, or a .json path)
    python scripts/view.py --track hard:5       # random track with seed 5 (also easy:5, medium:5)
    python scripts/view.py --set train          # browse a track set: train, test or f1
    python scripts/view.py --driver fuzzy neural    # drivers ticked at the start: keyboard, fuzzy, neural, hybrid, reactive
    python scripts/view.py --run seed0 --hybrid-run seed0    # which training runs to use (default: newest)
    python scripts/view.py --edit               # draw a new track
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from softdrive.controllers import FuzzyDriver, ReactiveDriver
from softdrive.evaluation import get_set
from softdrive.sim import load_track, random_track
from softdrive.training import load_trained
from softdrive.viewer import COLOURS, KeyboardDriver, Racer, ViewerApp

TRACKS_DIR = ROOT / "tracks"
# --driver -> name in the list
CHOICES = {"keyboard": "You", "fuzzy": "Fuzzy", "neural": "Neural", "hybrid": "Hybrid", "reactive": "Baseline"}


def make_racers(run: str | None = None, hybrid_run: str | None = None, ticked=("keyboard",)) -> list[Racer]:
    racers = [Racer("You", KeyboardDriver(), COLOURS["You"]),
              Racer("Fuzzy", FuzzyDriver(), COLOURS["Fuzzy"]),
              Racer("Neural", load_trained("neural", run), COLOURS["Neural"], note="not trained"),
              Racer("Hybrid", load_trained("hybrid", hybrid_run), COLOURS["Hybrid"], note="not trained"),
              Racer("Baseline", ReactiveDriver(), COLOURS["Baseline"])]
    for r in racers:
        r.ticked = r.label in [CHOICES[t] for t in ticked]
        if r.ticked and not r.available:
            raise SystemExit(f"{r.label} is not trained yet - use scripts/train_{'ga' if r.label == 'Neural' else 'pso'}.py")
    return racers


def get_track(spec: str):
    for difficulty in ("easy", "medium", "hard"):
        if spec.startswith(difficulty + ":"):
            return random_track(int(spec.split(":", 1)[1]), difficulty)
    path = Path(spec)
    if not path.suffix:
        path = TRACKS_DIR / f"{spec}.json"
    return load_track(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--track", action="append", help="track to show (repeat for several)")
    parser.add_argument("--set", choices=["train", "test", "f1"], help="show a whole track set")
    parser.add_argument("--driver", nargs="+", choices=list(CHOICES), default=["keyboard"],
                        help="drivers ticked at the start")
    parser.add_argument("--run", help="training run of the neural driver (folder in results/ga, default: newest)")
    parser.add_argument("--hybrid-run", help="training run of the hybrid driver (folder in results/pso, default: newest)")
    parser.add_argument("--edit", action="store_true", help="open the track editor")
    args = parser.parse_args()

    if args.set:
        tracks = list(get_set(args.set))
    else:
        specs = args.track or [p.stem for p in sorted(TRACKS_DIR.glob("*.json"))] + ["easy:0", "medium:0", "hard:0"]
        tracks = [get_track(s) for s in specs]
    ViewerApp(tracks, make_racers(args.run, args.hybrid_run, args.driver), tracks_dir=TRACKS_DIR, edit=args.edit).run()


if __name__ == "__main__":
    main()
