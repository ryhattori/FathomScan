"""How good is the seam, measured on the picture the user actually sees.

Every earlier fix was checked against an intermediate: a residual in pixels,
a correlation peak, a unit test. All of them ran through the same clamps and
thresholds as the code being tested, so when WARP_CLAMP_UM was throwing away
every disagreement over 4.35 px, every measurement agreed the seams were
nearly fine while the stitched image was visibly doubled (2026-08-24).

This module measures the thing itself, and anchors it to a ground truth that
is present in every scan: tile A alone. Wherever two tiles overlap, the
blend of A and B covers the same tissue that A covers on its own. A perfect
seam blends two views of one scene and keeps every edge A had; a misaligned
one cancels the high frequencies and comes back soft. So the score is

    sharpness(blended overlap) / sharpness(the same overlap from A alone)

- same tissue, same exposure, same optics, no geometry assumed. 1.0 means
the blend costs nothing. 0.8 means a fifth of the detail was destroyed by
laying B down in the wrong place, which is what "ghosting, doubling,
blurred" looks like as a number.

Its blind spot, stated so it is never trusted alone: once the two tiles are
displaced further than the content correlates - about 5 px on a blurred
synthetic, more on real tissue - the blend stops looking like a ghost and
starts looking like a hard join, and the score climbs back toward 1. Below
that it falls monotonically (1 px costs 2%, 4 px costs 25% at 50/50). So it
judges a nearly-right seam, while phase correlation judges how far off a
badly wrong one is. Use both: null the residual first, then read the score.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)


def _norm(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    sd = float(a.std())
    return (a - a.mean()) / sd if sd > 1e-6 else a * 0.0


def sharpness(a: np.ndarray) -> float:
    """High-frequency energy, with the contrast normalised away.

    Misalignment cancels detail while leaving the broad shape alone, so the
    ratio of gradient energy to overall variance is what moves. Measuring
    gradient energy on its own would mostly report how much tissue is in
    frame.
    """
    n = _norm(a)
    if n.size < 16 or not np.any(n):
        return 0.0
    gy, gx = np.gradient(n)
    return float(np.mean(gx * gx + gy * gy))


def blend_pair(a: np.ndarray, b: np.ndarray, dx: int, dy: int,
               ramp: bool = True) -> Optional[tuple]:
    """Overlap of two tiles placed dx, dy apart: (blended, A alone).

    The blend is the linear cross-fade the stitcher uses, so the score
    reflects the real output and not an idealised one.
    """
    h, w = a.shape
    ax0, ax1 = max(0, dx), min(w, w + dx)
    ay0, ay1 = max(0, dy), min(h, h + dy)
    if ax1 - ax0 < 32 or ay1 - ay0 < 32:
        return None
    pa = a[ay0:ay1, ax0:ax1].astype(np.float32)
    pb = b[ay0 - dy:ay1 - dy, ax0 - dx:ax1 - dx].astype(np.float32)
    if pa.shape != pb.shape:
        return None
    # Match the levels first: a brightness step between tiles is a different
    # complaint (and has its own fix), and it would otherwise show up here as
    # a fake edge right down the middle of the overlap.
    if pb.std() > 1e-6:
        pb = (pb - pb.mean()) * (pa.std() / pb.std()) + pa.mean()
    if ramp:
        n = pa.shape[1] if abs(dx) > abs(dy) else pa.shape[0]
        t = np.linspace(0.0, 1.0, max(n, 2), dtype=np.float32)
        g = t[None, :] if abs(dx) > abs(dy) else t[:, None]
        if dx < 0 or (abs(dy) > abs(dx) and dy < 0):
            g = 1.0 - g
        blended = pa * (1.0 - g) + pb * g
    else:
        blended = 0.5 * (pa + pb)
    return blended, pa


def pair_score(a: np.ndarray, b: np.ndarray, dx: int, dy: int,
               min_sharp: float = 0.004) -> Optional[float]:
    """One seam's score, or None if there is nothing in it to judge."""
    got = blend_pair(a, b, dx, dy)
    if got is None:
        return None
    blended, alone = got
    base = sharpness(alone)
    if base < min_sharp:
        return None                    # blank glass has no detail to lose
    return sharpness(blended) / base


def scan_score(tiles: dict, positions: dict, min_pairs: int = 4) -> dict:
    """Score every seam in a scan.

    `tiles` maps (row, col) to an image, `positions` maps (row, col) to the
    (x, y) the stitcher would place it at, in tile pixels.
    """
    out = {"x": [], "y": []}
    for (r, c) in sorted(tiles):
        for (dr, dc), kind in (((0, 1), "x"), ((1, 0), "y")):
            other = (r + dr, c + dc)
            if other not in tiles or (r, c) not in positions \
                    or other not in positions:
                continue
            x1, y1 = positions[(r, c)]
            x2, y2 = positions[other]
            got = pair_score(tiles[(r, c)], tiles[other],
                             int(round(x2 - x1)), int(round(y2 - y1)))
            if got is not None:
                out[kind].append(got)
    result = {}
    for kind, scores in out.items():
        if len(scores) >= min_pairs:
            result[kind] = (float(np.median(scores)), len(scores))
    return result
