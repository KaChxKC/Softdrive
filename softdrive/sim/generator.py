"""Random circuits built from real track pieces: straights, corners, hairpins, chicanes and S-bends.

How it works:
1. Join a few grid squares into an L, T, S or U shape and follow its outline, with the corners
   moved about at random. Its longest side becomes the main straight.
2. Put pieces (hairpin, chicane, S-bend) on some of the other sides.
3. Round every corner with an arc; the leftover side lengths are the straights.
4. Resize the shape until the lap is the wanted length.
5. Keep the result only if it meets the difficulty rules, otherwise draw again.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import RANDOM_TRACK_LENGTH, ROAD_WIDTH
from .track import Track


@dataclass(frozen=True)
class Recipe:
    tightest: tuple[float, float]    # range for the tightest bend radius (m)
    widest: float                    # largest bend radius (m)
    straight: float                  # the longest straight must be at least this (m)
    squares: tuple[int, int]         # grid squares in the starting shape (min, max); more = more folded
    pieces: tuple[tuple[str, ...], ...]   # one of these piece lists is chosen per track


RECIPES = {
    "easy": Recipe((30.0, 45.0), 80.0, 80.0, (3, 4), (("s-bend",), ())),
    "medium": Recipe((18.0, 25.0), 55.0, 120.0, (4, 5), (("chicane", "s-bend"), ("chicane",))),
    "hard": Recipe((12.0, 15.0), 35.0, 150.0, (4, 5),
                   (("hairpin", "chicane"), ("hairpin", "hairpin"), ("hairpin", "chicane", "s-bend"))),
}
DIFFICULTIES = tuple(RECIPES)

MIN_GAP = 2.0 * ROAD_WIDTH     # centre lines of separate stretches stay at least this far apart
BEND_MARGIN = 1.02             # arcs are drawn slightly wide, as sampling every 2 m can read a touch tight
MAX_TURN = np.radians(150)       # sharpest corner
MAX_TRIES = 5000


def _outline(squares) -> np.ndarray | None:
    """Corner points round a group of unit squares, or None if the outline touches itself."""
    edges = set()
    for x, y in squares:
        ring = [(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)]
        for e in zip(ring, ring[1:] + ring[:1]):
            if e[::-1] in edges:                 # shared by two squares: not on the outside
                edges.remove(e[::-1])
            else:
                edges.add(e)
    follow = dict(edges)
    if len(follow) != len(edges):
        return None
    start = min(follow)
    loop, here = [start], follow[start]
    while here != start:
        loop.append(here)
        here = follow[here]
    return np.array(loop, dtype=float) if len(loop) == len(edges) else None


def _shape(rng, squares) -> np.ndarray:
    """A random folded loop of corners, rolled so its longest side comes first."""
    steps = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    while True:
        cells = [(0, 0)]
        for _ in range(int(rng.integers(squares[0], squares[1] + 1)) - 1):
            x, y = cells[int(rng.integers(len(cells)))]
            dx, dy = steps[int(rng.integers(4))]
            if (x + dx, y + dy) not in cells:
                cells.append((x + dx, y + dy))
        in_line = min(np.ptp(cells, axis=0)) == 0            # a plain bar would just be an oval
        p = None if len(cells) < squares[0] or in_line else _outline(cells)
        if p is not None and len(p) == 2 * len(cells) + 2:   # no 2 x 2 blocks, which would be round
            break
    turning = np.abs(np.roll(p, -1, axis=0) + np.roll(p, 1, axis=0) - 2 * p).sum(axis=1) > 0
    p = p[turning | (rng.random(len(p)) < 0.3)]              # drop most mid-side points: longer straights
    p = p + rng.uniform(-0.22, 0.22, p.shape)
    p[:, 0] *= rng.uniform(1.0, 1.3)
    a = rng.uniform(0, 2 * np.pi)
    p = p @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    if rng.random() < 0.5:                                   # half of the tracks run clockwise
        p = p[::-1]
    side = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
    return np.roll(p, -int(np.argmax(side)), axis=0)


def _piece(kind, rng, tight, wide):
    """Extra corners for one side, as (metres along, metres sideways, bend radius) from its middle."""
    side = rng.choice([-1.0, 1.0])
    if kind == "hairpin":                        # out along a finger, 180 degree turn, back again
        depth, lean = rng.uniform(55, 90), rng.uniform(-20, 20)
        base = rng.uniform(tight, max(tight, 20.0))
        half = 1.001 * tight * np.hypot(depth, lean) / depth       # a slanted finger must be a bit wider
        return [(-half, 0.0, base), (lean - half, side * depth, tight),
                (lean + half, side * depth, tight), (half, 0.0, base)]
    if kind == "chicane":                        # quick left-right (or right-left) flick
        r = rng.uniform(tight, 1.3 * tight)
        return [(-0.6 * r, -side * 0.5 * r, r), (0.6 * r, side * 0.5 * r, r)]
    r = rng.uniform(1.2 * tight, wide)           # s-bend: a longer, wider wiggle
    return [(-1.3 * r, -side * 0.45 * r, r), (0.0, side * 0.45 * r, r), (1.3 * r, -side * 0.45 * r, r)]


def _corners(shape, radii, pieces, scale):
    """Corner points and radii of the whole circuit with the shape at this scale."""
    points, bends = [], []
    n = len(shape)
    for i in range(n):
        a, b = shape[i] * scale, shape[(i + 1) % n] * scale
        points.append(a)
        bends.append(radii[i])
        if i in pieces:
            along = (b - a) / np.linalg.norm(b - a)
            across = np.array([-along[1], along[0]])
            for x, y, r in pieces[i]:
                points.append((a + b) / 2 + x * along + y * across)
                bends.append(r)
    return np.array(points), np.array(bends)


def _measure(points, bends, tightest):
    """Round each corner by an arc. Returns (directions, turn angles, radii, cuts, straights), or None if it can't fit.

    straights[i] is the straight that ends at corner i.
    """
    into = points - np.roll(points, 1, axis=0)
    side = np.sqrt((into ** 2).sum(axis=1))
    if side.min() < 1e-6:
        return None
    into = into / side[:, None]
    out = np.roll(into, -1, axis=0)
    turn = np.arctan2(into[:, 0] * out[:, 1] - into[:, 1] * out[:, 0], (into * out).sum(axis=1))
    if np.abs(turn).max() > MAX_TURN:
        return None
    half = np.tan(np.abs(turn) / 2)
    room = 0.49 * np.minimum(side, np.roll(side, -1))
    bends = np.maximum(np.minimum(bends, room / np.maximum(half, 1e-9)), tightest)     # shrink arcs that are too wide
    cut = bends * half                           # length each arc uses up on both of its sides
    straights = side - cut - np.roll(cut, 1)
    return None if straights.min() < 0 else (into, turn, bends, cut, straights)


def _draw(points, measured) -> np.ndarray:
    """Centre line with the arcs drawn in.

    It starts on the second-longest straight, so a lap does not open with the big braking zone.
    """
    into, turn, bends, cut, straights = measured
    line = []
    for p, d, r, angle, c in zip(points, into, bends, turn, cut):
        normal = (1.0 if angle >= 0 else -1.0) * np.array([-d[1], d[0]])
        t = np.linspace(0.0, abs(angle), max(int(abs(angle) * r / 0.25), 1) + 1)[:, None]
        line.append(p - d * c + r * np.sin(t) * d + r * (1 - np.cos(t)) * normal)
    first = int(np.argsort(straights)[-2])
    middle = (line[first - 1][-1] + line[first][0]) / 2
    return np.concatenate([middle[None]] + line[first:] + line[:first])


def _fit_length(shape, radii, pieces, length):
    """Resize the shape until the lap has the wanted length (bisection).

    Returns (centre line, longest straight), or None if the arcs don't fit at that size.
    """
    tightest = radii.min()
    lo, hi = 0.0, length
    best = None
    for _ in range(25):
        mid = (lo + hi) / 2
        points, bends = _corners(shape, radii, pieces, mid)
        m = _measure(points, bends, tightest)
        lap = 0.0 if m is None else m[4].sum() + (m[2] * np.abs(m[1])).sum()
        if lap < length:
            lo = mid
        else:
            hi, best = mid, (points, m, lap)
    if best is None or best[2] - length > 1.0:
        return None
    return _draw(*best[:2]), float(best[1][4].max())


def _attempt(rng, recipe: Recipe, length: float):
    tight = rng.uniform(*recipe.tightest) * BEND_MARGIN
    shape = _shape(rng, recipe.squares)
    n = len(shape)
    radii = rng.uniform(tight, recipe.widest, n)
    radii[1] = tight                             # the corner that ends the main straight is the tightest
    kinds = recipe.pieces[int(rng.integers(len(recipe.pieces)))]
    sides = rng.permutation(np.arange(1, n))[:len(kinds)]        # side 0 (main straight) stays clear
    pieces = {int(i): _piece(k, rng, tight, recipe.widest) for i, k in zip(sides, kinds)}
    return _fit_length(shape, radii, pieces, length)


def random_track(seed: int, difficulty: str = "easy", length: float = RANDOM_TRACK_LENGTH,
                 width: float = ROAD_WIDTH) -> Track:
    """A random circuit. The same seed and difficulty always give the same track.

    easy   - wide bends (tightest 30-45 m), sometimes an S-bend
    medium - a chicane and one 18-25 m corner after a straight of 120 m or more
    hard   - hairpins and chicanes (12-15 m) and a tight corner after a straight of 150 m or more
    """
    if difficulty not in RECIPES:
        raise ValueError(f"difficulty must be one of {DIFFICULTIES}")
    recipe = RECIPES[difficulty]
    rng = np.random.default_rng(seed)
    for _ in range(MAX_TRIES):
        result = _attempt(rng, recipe, length)
        if result is None or result[1] < recipe.straight + 5:
            continue
        track = Track(result[0], width, name=f"{difficulty}-{seed}")
        bend = track.curvature_radius().min()
        if recipe.tightest[0] <= bend <= recipe.tightest[1] and track.min_clearance() >= MIN_GAP:
            return track
    raise RuntimeError(f"no {difficulty} track found for seed {seed}")
