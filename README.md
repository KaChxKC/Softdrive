# SoftDrive

Evolving self-driving agents: a fuzzy, neural and evolutionary approach to autonomous driving.

A 2D driving simulator where a car senses the track with 7 distance sensors and outputs steering and throttle. Three drivers are compared on unseen tracks:

- **Fuzzy** - hand-designed Mamdani rule base
- **Neural** - neural network whose weights are evolved by a Genetic Algorithm
- **Hybrid** - fuzzy driver whose membership functions are tuned by Particle Swarm Optimization

A Self-Organizing Map groups driving situations, and rough-set rule induction extracts readable rules from the evolved driver.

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
python scripts/view.py --track random:5   # random track with seed 5
python scripts/view.py --edit             # draw your own track
```

Drive: arrows or WASD, R restart, N next track, Esc quit.
Editor: click to add points, right-click or Backspace to undo, C clear, S save to `tracks/`, Enter to drive it.

F1 circuit outlines come from [bacinger/f1-circuits](https://github.com/bacinger/f1-circuits) (MIT licence, see `tracks/LICENSE-f1-circuits.txt`).
