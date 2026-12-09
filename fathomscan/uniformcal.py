"""The lamp profile from a uniform slide that is not quite uniform.

A fluorescent "uniform" slide is never perfectly even: the one this rig was
calibrated on (2026-10-02) varies +/-6% at the millimeter scale and two-fold
from its middle to its ends. Divide its frames into a profile and that
unevenness is stored as illumination. Measured that day, against two tissue
scans the profile was not made from, the procedure here is what took the
seams' top-bottom mismatch from 9-25% (the shift-walk references) to within
0.4-2%:

1. Grid. The slide is photographed DEFOCUSED - its grain blurs away while the
   total light collected stays the same - at a grid of positions around one
   place, in a scrambled order. Each frame is the lamp F times the slide's own
   brightness S under it, with S smooth (a quadratic in log over the stage):
   F is the median over frames of frame / S, S is refitted to frame / F, a few
   rounds. This gets the profile's SHAPE, but not its linear tilt: a lamp
   tilted one way and a slide sloped the other give the same frames.

2. Tilt. So the same patch of slide is also photographed at two positions half
   a frame apart, A B B A (linear drift and bleaching cancel), along X and
   along Y. The patch's own brightness cancels in the ratio of its two views,
   which leaves the profile at one place in the frame over the profile at
   another: the tilt, measured. It is applied only where the ratio is the same
   across the shared half-frame, as a tilt makes it; on 2026-10-02 X was (a
   -4.9% tilt, confirmed by tissue seams) and Y was not (the ratio swung +2%
   to -4% across the overlap, and tissue showed no tilt to correct).

Built from the 2026-10-02 measurements in FathomScan-paper (analysis/
uniform_flat.py, uniform_shift_fit.py, experiments/uniform_capture.py,
shift_pairs.py). A joint solve of lamp and slide as two free grids was tried
the same day and rejected: exact on synthetic frames, it was unstable on the
real slide (7% between halves of the data), which is thick fluorescent plastic
rather than the thin sheet such a model assumes.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

SMOOTH_PX = 4.0              # final profile, gaussian sigma
REDUCE = 8                   # the grid solve's slide fit runs on 8x-reduced frames
# Blur wanted at the slide, um: the grain of the slide this was built on was
# 15-25 um; a blur radius several times that left it under 2% rms.
BLUR_RADIUS_UM = 150.0
# Numerical apertures by magnification, for the objectives FathomScan meets
# (Nikon CFI Plan Apo lambda 10x/0.45 and 20x/0.75; the 4x/0.20; a 5x).
NA_BY_MAG = {2.0: 0.10, 4.0: 0.20, 5.0: 0.15, 10.0: 0.45, 20.0: 0.75, 40.0: 0.95}
# A tilt is applied only when the two views' ratio is flat across their shared
# half-frame to within this (log units, max - min of eight bands), and the
# tilt is at least TILT_MIN_SE standard errors from zero.
TILT_FLATNESS = 0.03
TILT_MIN_SE = 2.0


def defocus_um(magnification: float, na: Optional[float] = None) -> float:
    """How far to defocus for the slide's grain to blur away: the defocus blur
    radius is about dz x tan(asin(NA)). At 4x/0.20 that is ~740 um (800 was
    used and left the grain at 2%); 10x/0.45 ~300 um; 20x/0.75 ~130 um."""
    if na is None:
        na = NA_BY_MAG.get(float(magnification))
        if na is None:
            na = min(0.95, 0.05 * float(magnification))
    return BLUR_RADIUS_UM / math.tan(math.asin(min(max(na, 0.02), 0.97)))


def grid_offsets(n: int = 5, step: float = 0.6, seed: int = 20261002) -> list:
    """Offsets in FIELDS, (fx, fy): an n x n grid at `step` fields, scrambled."""
    half = (n - 1) / 2
    pts = [((i - half) * step, (j - half) * step) for j in range(n) for i in range(n)]
    rng = np.random.default_rng(seed)
    return [pts[k] for k in rng.permutation(len(pts))]


def pair_offsets(centres: Sequence[tuple] = ((-0.6, -0.6), (0.6, -0.6), (-0.6, 0.6), (0.6, 0.6))) -> list:
    """(field center, axis, side) for A B B A half-frame pairs along X and Y at
    each center: side A is half a frame below the center, B half above."""
    out = []
    for c in centres:
        for axis in ("x", "y"):
            for side in "ABBA":
                out.append((c, axis, side))
    return out


def pair_offset_fields(centre: tuple, axis: str, side: str) -> tuple:
    s = -0.25 if side == "A" else 0.25          # +-1/4 field: A and B half a frame apart
    return (centre[0] + (s if axis == "x" else 0.0), centre[1] + (s if axis == "y" else 0.0))


def content_shift_px(offset_um: tuple, um_per_px: tuple, invert_x: bool, invert_y: bool) -> tuple:
    """How far the slide's image moves in the frame, px, when the stage moves by
    offset_um. The mosaic places a field at +dX/px (-dX if invert_x) and the same
    for Y; the content moves the other way."""
    sx = -1.0 if invert_x else 1.0
    sy = -1.0 if invert_y else 1.0
    return (-sx * offset_um[0] / um_per_px[0], -sy * offset_um[1] / um_per_px[1])


def _reduce(a: np.ndarray, k: int = REDUCE) -> np.ndarray:
    h, w = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    return a[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3))


def _slide_basis(offset_um: tuple, shape: tuple, k: int, um_per_px: tuple, invert_x: bool,
                 invert_y: bool, scale_um: float) -> np.ndarray:
    """Quadratic terms of the stage position under each pixel of a frame taken at
    offset_um (constant left out - the profile carries the level)."""
    h, w = shape
    v, u = np.mgrid[0:h, 0:w]
    sx = -1.0 if invert_x else 1.0
    sy = -1.0 if invert_y else 1.0
    X = offset_um[0] + sx * ((u + 0.5) * k - w * k / 2) * um_per_px[0]
    Y = offset_um[1] + sy * ((v + 0.5) * k - h * k / 2) * um_per_px[1]
    a, b = X / scale_um, Y / scale_um
    return np.stack([a, b, a * a, a * b, b * b], -1)


def grid_profile(frames: Sequence[np.ndarray], offsets_um: Sequence[tuple], um_per_px: tuple,
                 invert_x: bool, invert_y: bool, rounds: int = 6) -> tuple:
    """(profile at full resolution, mean 1; slide coefficients). frames are
    dark-subtracted, defocused, all the same shape."""
    from scipy.ndimage import gaussian_filter                    # noqa: PLC0415

    small = [_reduce(np.asarray(f, np.float64)) for f in frames]
    h, w = small[0].shape
    scale = max(w * REDUCE * um_per_px[0], 1.0)
    B = [_slide_basis(o, (h, w), REDUCE, um_per_px, invert_x, invert_y, scale) for o in offsets_um]
    coef = np.zeros(5)
    for _ in range(rounds):
        S = [np.exp(b @ coef) for b in B]
        F = np.median([s / q for s, q in zip(small, S)], axis=0)
        F /= F.mean()
        L = np.concatenate([np.log(np.maximum(s / F, 1e-6)).ravel() for s in small])
        X = np.concatenate([b.reshape(-1, 5) for b in B])
        X1 = np.column_stack([np.ones(len(L)), X])
        new = np.linalg.lstsq(X1, L, rcond=None)[0][1:]
        if np.max(np.abs(new - coef)) < 1e-6:
            coef = new
            break
        coef = new
    H, W = frames[0].shape
    out = np.empty((H, W), np.float64)
    step = 100
    for r0 in range(0, H, step):
        r1 = min(H, r0 + step)
        parts = []
        for f, o in zip(frames, offsets_um):
            v, u = np.mgrid[r0:r1, 0:W]
            sx = -1.0 if invert_x else 1.0
            sy = -1.0 if invert_y else 1.0
            Xs = (o[0] + sx * (u + 0.5 - W / 2) * um_per_px[0]) / scale
            Ys = (o[1] + sy * (v + 0.5 - H / 2) * um_per_px[1]) / scale
            s = np.exp(coef[0] * Xs + coef[1] * Ys + coef[2] * Xs * Xs + coef[3] * Xs * Ys + coef[4] * Ys * Ys)
            parts.append(np.asarray(f[r0:r1], np.float64) / s)
        out[r0:r1] = np.median(parts, axis=0)
    out = gaussian_filter(out, SMOOTH_PX, mode="nearest")
    return (out / out.mean()).astype(np.float32), coef


def pair_tilt(pairs: Sequence[tuple], profile: np.ndarray, shift_px: dict) -> dict:
    """The profile's residual tilt along each axis from A B B A pairs.

    pairs: (axis, A frame, B frame), each frame the mean of its two visits,
    dark-subtracted. shift_px[axis] = (dv, du): where A's content sits in B,
    b(r) ~ a(r + s). Returns per axis the tilt across the frame (log units),
    its standard error over pairs, the flatness of the ratio across the overlap
    and whether it qualifies to be applied."""
    out = {}
    H, W = profile.shape
    for axis in ("x", "y"):
        sv, su = shift_px[axis]
        sv, su = int(round(sv)), int(round(su))
        per, bands = [], []
        for ax, A, B in pairs:
            if ax != axis:
                continue
            ya, yb, xa, xb = max(0, sv), min(H, H + sv), max(0, su), min(W, W + su)
            a = (np.asarray(A, np.float64) / profile)[ya:yb, xa:xb][8:-8, 8:-8]
            b = (np.asarray(B, np.float64) / profile)[ya - sv:yb - sv, xa - su:xb - su][8:-8, 8:-8]
            ok = (a > 0) & (b > 0)
            L = np.where(ok, np.log(np.where(ok, a, 1) / np.where(ok, b, 1)), np.nan)
            per.append(float(np.nanmean(L)) / (su if axis == "x" else sv))
            prof = np.nanmean(L, axis=0 if axis == "x" else 1)
            n = len(prof) // 8 * 8
            bands.append(np.nanmean(prof[:n].reshape(8, -1), axis=1))
        if not per:
            continue
        size = W if axis == "x" else H
        tilt = float(np.mean(per)) * size
        se = float(np.std(per) / math.sqrt(len(per))) * size if len(per) > 1 else float("inf")
        band = np.mean(bands, axis=0)
        flat = float(band.max() - band.min())
        out[axis] = {"tilt": tilt, "se": se, "flatness": flat, "bands": band.tolist(), "pairs": len(per),
                     "apply": bool(flat <= TILT_FLATNESS and abs(tilt) >= TILT_MIN_SE * se)}
    return out


def apply_tilt(profile: np.ndarray, tilts: dict) -> np.ndarray:
    """profile x exp(tilt across the frame along each axis whose tilt qualified)."""
    H, W = profile.shape
    v, u = np.mgrid[0:H, 0:W]
    lg = np.zeros((H, W))
    if tilts.get("x", {}).get("apply"):
        lg += tilts["x"]["tilt"] * (u + 0.5 - W / 2) / W
    if tilts.get("y", {}).get("apply"):
        lg += tilts["y"]["tilt"] * (v + 0.5 - H / 2) / H
    out = np.asarray(profile, np.float64) * np.exp(lg)
    return (out / out.mean()).astype(np.float32)


def split_half(frames: Sequence[np.ndarray], offsets_um: Sequence[tuple], um_per_px: tuple,
               invert_x: bool, invert_y: bool) -> float:
    """How far to believe the grid profile: from the even and the odd frames
    separately, rms of their ratio at 32-px scale."""
    halves = []
    for part in (slice(0, None, 2), slice(1, None, 2)):
        p, _ = grid_profile(list(frames)[part], list(offsets_um)[part], um_per_px, invert_x, invert_y)
        halves.append(_reduce(p.astype(np.float64), 32))
    r = halves[0] / halves[1]
    return float(np.std(r / r.mean()))
