"""Open the SoftDrive viewer. Tick drivers in the window to run them alone or together.

Run from program_files:
    python scripts/view.py                      # all bundled tracks + one random track of each difficulty, press N to switch
    python scripts/view.py --track monza        # a bundled or saved track (name in tracks/, or a .json path)
    python scripts/view.py --track hard:5       # random track with seed 5 (also easy:5, medium:5)
    python scripts/view.py --set train          # browse a track set: train, test or f1
    python scripts/view.py --driver fuzzy neural    # drivers ticked at the start: keyboard, fuzzy, neural, reactive
    python scripts/view.py --run seed0          # use the network from this training run (default: newest)
    python scripts/view.py --edit               # draw a new track
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from softdrive.controllers import FuzzyDriver, NeuralDriver, ReactiveDriver
from softdrive.evaluation import get_set
from softdrive.sim import load_track, random_track
from softdrive.viewer import COLOURS, KeyboardDriver, Racer, ViewerApp

TRACKS_DIR = ROOT / "tracks"
RUNS_DIR = ROOT / "results" / "ga"
CHOICES = {"keyboard": "You", "fuzzy": "Fuzzy", "neural": "Neural", "reactive": "Baseline"}      # --driver -> list name


def load_neural(run: str | None) -> NeuralDriver | None:
    """The best network of one training run, or of the newest run (None if nothing is trained yet)."""
    if run and not (RUNS_DIR / run / "best.json").exists():
        raise SystemExit(f"no trained network in {RUNS_DIR / run}")
    found = [RUNS_DIR / run / "best.json"] if run else sorted(RUNS_DIR.glob("*/best.json"),
                                                              key=lambda p: p.stat().st_mtime)
    if not found:
        return None
    print(f"neural driver: {found[-1]}")
    return NeuralDriver.load(found[-1])


def make_racers(run: str | None = None, ticked=("keyboard",)) -> list[Racer]:
    neural = load_neural(run)
    racers = [Racer("You", KeyboardDriver(), COLOURS["You"]),
              Racer("Fuzzy", FuzzyDriver(), COLOURS["Fuzzy"]),
              Racer("Neural", neural, COLOURS["Neural"], note="not trained"),
              Racer("Hybrid", None, COLOURS["Hybrid"], note="not built yet"),
              Racer("Baseline", ReactiveDriver(), COLOURS["Baseline"])]
    for r in racers:
        r.ticked = r.label in [CHOICES[t] for t in ticked]
        if r.ticked and not r.available:
            raise SystemExit("no trained network yet - train one with scripts/train_ga.py")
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
    parser.add_argument("--edit", action="store_true", help="open the track editor")
    args = parser.parse_args()

    if args.set:
        tracks = list(get_set(args.set))
    else:
        specs = args.track or [p.stem for p in sorted(TRACKS_DIR.glob("*.json"))] + ["easy:0", "medium:0", "hard:0"]
        tracks = [get_track(s) for s in specs]
    ViewerApp(tracks, make_racers(args.run, args.driver), tracks_dir=TRACKS_DIR, edit=args.edit).run()


if __name__ == "__main__":
    main()
