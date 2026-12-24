"""Download a few F1 circuit outlines and convert them to SoftDrive track files.

Data: https://github.com/bacinger/f1-circuits (MIT licence; notice kept in
tracks/LICENSE-f1-circuits.txt). Each circuit is converted from GPS
coordinates to metres, scaled to TARGET_LENGTH, and smoothed until no bend
is tighter than MIN_CURVE_RADIUS.

Run from program_files:  python scripts/convert_f1.py
"""
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from softdrive.sim import Track, soften_bends

BASE = "https://raw.githubusercontent.com/bacinger/f1-circuits/master/"
CIRCUITS = {                    # our file name: (dataset file, display name)
    "monza": ("circuits/it-1922.geojson", "Monza"),
    "silverstone": ("circuits/gb-1948.geojson", "Silverstone"),
    "spa": ("circuits/be-1925.geojson", "Spa-Francorchamps"),
}
TARGET_LENGTH = 1500.0          # metres
OUT = ROOT / "tracks"


def fetch(path: str) -> bytes:
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return r.read()


def lonlat_to_metres(coords) -> np.ndarray:
    """Equirectangular projection around the circuit's centre (accurate at this size)."""
    c = np.asarray(coords, dtype=float)[:, :2]
    lon0, lat0 = c.mean(axis=0)
    x = (c[:, 0] - lon0) * 111_320.0 * np.cos(np.radians(lat0))
    y = (c[:, 1] - lat0) * 110_540.0
    return np.stack([x, y], axis=1)


def outline(geojson: dict):
    feat = geojson["features"][0] if geojson.get("type") == "FeatureCollection" else geojson
    geom = feat["geometry"]
    coords = geom["coordinates"]
    if geom["type"] == "MultiLineString":
        coords = max(coords, key=len)
    return coords, feat.get("properties", {})


def convert(key: str, path: str, name: str) -> Track:
    coords, props = outline(json.loads(fetch(path)))
    pts = lonlat_to_metres(coords)
    real = Track(pts).length
    pts = pts * TARGET_LENGTH / real
    pts = soften_bends(pts)
    pts = pts * TARGET_LENGTH / Track(pts).length      # smoothing shrinks a little: rescale
    track = Track(pts, name=name)
    problem = track.check()
    print(f"{key:12s} {props.get('Name', '?')}: real {real / 1000:.2f} km -> {track.length:.0f} m, "
          f"tightest bend {track.curvature_radius().min():.1f} m, "
          f"clearance {track.min_clearance():.1f} m -> {problem or 'OK'}")
    return track, problem


def main():
    OUT.mkdir(exist_ok=True)
    failed = []
    for key, (path, name) in CIRCUITS.items():
        track, problem = convert(key, path, name)
        if problem:
            failed.append(key)
            continue
        track.save(OUT / f"{key}.json")
    (OUT / "LICENSE-f1-circuits.txt").write_bytes(
        b"Circuit outlines in this folder (monza, silverstone, spa) are converted from\n"
        b"https://github.com/bacinger/f1-circuits and are used under the following licence.\n\n"
        + fetch("LICENSE.md"))
    if failed:
        sys.exit(f"not saved (not driveable): {', '.join(failed)}")


if __name__ == "__main__":
    main()
