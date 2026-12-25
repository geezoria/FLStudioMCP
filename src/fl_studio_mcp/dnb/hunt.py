"""Finding a sound by ear: every round offers a few around the one liked so far, each round closer.

Nobody can say what "right" is on fourteen axes, but anybody can say which of five sounds is nearer.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence

REACH = 0.9  # How far the first round looks, on axes from -1 to 1.
_HIT, _MISS = 0.75, 0.6  # How much of that is left after a better one was found, and after none was.
_THROWS = 150
_AT_ONCE = 3  # A sound that differs in more ways than this can't be told apart by what it is like.
_PULL = 1.2

Place = Mapping[str, float]


def nearer(reach: float, found: bool) -> float:
    return round(reach * (_HIT if found else _MISS), 3)


def around(center: Place, room: Mapping[str, tuple[float, float]], reach: float, *, liked: Place | None = None, tried: Sequence[Place] = (),
           count: int = 5, seed: int = 0) -> list[dict[str, float]]:
    """`count` places `reach` or so from `center`, unlike each other and what was `tried`.

    `room` is how far every axis goes. All but the last lean to `liked`, the place the picks point to.
    """
    rng = random.Random(seed)
    axes = [axis for axis, (low, high) in room.items() if high - low > 0.1]
    if not axes or count <= 0:
        return []
    throws: list[dict[str, float]] = []
    for _ in range(_THROWS * 3):
        if len(throws) >= _THROWS:
            break
        turned = rng.sample(axes, min(rng.randint(1, _AT_ONCE), len(axes)))
        way = [rng.gauss(0, 1) for _ in turned]
        size = reach * rng.uniform(0.7, 1.2) / (math.hypot(*way) or 1.0)
        there = dict(center)
        for axis, step in zip(turned, way, strict=True):
            low, high = room[axis]
            cur = center.get(axis, 0.0)
            lo_bound, hi_bound = min(low, cur), max(high, cur)
            nxt = max(lo_bound, min(hi_bound, cur + step * size))
            # If the center already sits on a wall and the step pushes into it, step into the room instead.
            if abs(nxt - cur) < 1e-9:
                nxt = max(lo_bound, min(hi_bound, cur - step * size))
            there[axis] = nxt
        if any(abs(there.get(axis, 0.0) - center.get(axis, 0.0)) > 1e-4 for axis in axes):
            throws.append(there)
    known, out = [center, *tried], []
    for i in range(min(count, len(throws))):
        def worth(there: Place) -> float:
            fresh = min(math.dist([there.get(axis, 0.0) for axis in axes], [one.get(axis, center.get(axis, 0.0)) for axis in axes]) for one in known)
            if liked is None or i == count - 1:
                return fresh
            away = sum((there[axis] - best) ** 2 for axis, best in liked.items() if axis in there)
            return fresh / (1.0 + _PULL * away)

        best = max(throws, key=worth)
        throws.remove(best)
        out.append(best)
        known.append(best)
    return out
