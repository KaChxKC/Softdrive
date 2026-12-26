# SoftDrive

Evolving self-driving agents: a fuzzy, neural and evolutionary approach to autonomous driving.

A 2D driving simulator where a car senses the track with 7 distance sensors and outputs steering and throttle. Three drivers are compared on unseen tracks:

- **Fuzzy** - hand-designed Mamdani rule base (20 rules, no optimiser)
- **Neural** - neural network whose weights are evolved by a Genetic Algorithm
- **Hybrid** - fuzzy driver whose membership functions are tuned by Particle Swarm Optimization

A simple **reactive baseline** (no soft computing: steer towards more space, slow down when the road ahead is short) is included for comparison.

A Self-Organizing Map groups driving situations, and rough-set rule induction extracts readable rules from the evolved driver.

## Track sets

| Set | Tracks | Use |
|---|---|---|
| Train | 10 random (seeds 0-9): 5 hard, 3 medium, 2 easy | Drivers are trained on these |
| Test | 20 random (seeds 100-119): 10 hard, 6 medium, 4 easy | Unseen tracks for the main results |
| F1 | Monza, Silverstone, Spa (scaled to 1.5 km) | Separate real-circuit test, never trained on |

Random tracks are 1200 m circuits built from straights, corners, hairpins, chicanes and S-bends:

| Difficulty | Tightest bend | Longest straight | Pieces |
|---|---|---|---|
| Easy | 30-45 m | 80 m or more | Wide corners, sometimes an S-bend |
| Medium | 18-25 m | 120 m or more | A chicane, sometimes an S-bend |
| Hard | 12-15 m | 150 m or more | Hairpins, chicanes, a tight corner after the main straight |

## Setup (Windows, PowerShell)

Requires Python 3.14.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run tests

```powershell
python -m pytest
```

## Run the viewer

```powershell
python scripts/view.py                    # all tracks, press N to switch
python scripts/view.py --track monza      # one track: monza, silverstone, spa, or a saved one
python scripts/view.py --track hard:5     # random track with seed 5 (also easy:5, medium:5)
python scripts/view.py --set test         # browse a track set: train, test or f1
python scripts/view.py --driver fuzzy     # watch a driver: fuzzy or reactive (default: you drive)
python scripts/view.py --edit             # draw your own track
```

Drive: arrows or WASD, R restart, N next track, Esc quit.
Editor: click to add points, right-click or Backspace to undo, C clear, S save to `tracks/`, Enter to drive it.

## Other scripts

```powershell
python scripts/plot_track.py       # a test car driving 4 random tracks -> results/stage1_tracks.png
python scripts/plot_tracksets.py   # all 33 evaluation tracks -> results/tracksets.png
python scripts/plot_fuzzy.py       # the fuzzy driver's input and output sets -> results/fuzzy_sets.png
python scripts/convert_f1.py       # re-download and convert the F1 tracks into tracks/
```

F1 circuit outlines come from [bacinger/f1-circuits](https://github.com/bacinger/f1-circuits) (MIT licence, see `tracks/LICENSE-f1-circuits.txt`).
