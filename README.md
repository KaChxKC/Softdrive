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

## Status

Stage 0 (setup) done. The project is built stage by stage.
