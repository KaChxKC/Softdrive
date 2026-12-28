"""Open the SoftDrive viewer.

Run from program_files:
    python scripts/view.py                      # all bundled tracks + one random track of each difficulty, press N to switch
    python scripts/view.py --track monza        # a bundled or saved track (name in tracks/, or a .json path)
    python scripts/view.py --track hard:5       # random track with seed 5 (also easy:5, medium:5)
    python scripts/view.py --set train          # browse a track set: train, test or f1
    python scripts/view.py --driver fuzzy       # watch a driver: fuzzy, reactive or neural (default: you drive)
    python scripts/view.py --driver neural --run seed0     # the network from one training run (default: newest)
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
from softdrive.viewer import ViewerApp

TRACKS_DIR = ROOT / "tracks"
RUNS_DIR = ROOT / "results" / "ga"
DRIVERS = {"keyboard": None, "fuzzy": FuzzyDriver, "reactive": ReactiveDriver}


def load_neural(run: str | None) -> NeuralDriver:
    """The best network of one training run, or of the newest run."""
    found = [RUNS_DIR / run / "best.json"] if run else sorted(RUNS_DIR.glob("*/best.json"),
                                                              key=lambda p: p.stat().st_mtime)
    if not found or not found[-1].exists():
        raise SystemExit(f"no trained network in {RUNS_DIR / (run or '')} - train one with scripts/train_ga.py")
    print(f"driver: {found[-1]}")
    return NeuralDriver.load(found[-1])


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
    parser.add_argument("--driver", choices=[*DRIVERS, "neural"], default="keyboard", help="who drives")
    parser.add_argument("--run", help="training run to load for --driver neural (folder in results/ga)")
    parser.add_argument("--edit", action="store_true", help="open the track editor")
    args = parser.parse_args()

    if args.set:
        tracks = list(get_set(args.set))
    else:
        specs = args.track or [p.stem for p in sorted(TRACKS_DIR.glob("*.json"))] + ["easy:0", "medium:0", "hard:0"]
        tracks = [get_track(s) for s in specs]
    make = DRIVERS.get(args.driver)
    driver = load_neural(args.run) if args.driver == "neural" else make() if make else None
    ViewerApp(tracks, driver=driver, tracks_dir=TRACKS_DIR, edit=args.edit).run()


if __name__ == "__main__":
    main()
