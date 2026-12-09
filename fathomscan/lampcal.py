"""Refining the stored lamp reference from a finished run's own frames.

A stored reference is measured once on a uniform slide and then trusted for
months, so it drifts: the lamp ages, and - on this rig - the file itself was
saved with its darkest corner already clipped at 0.25, leaving that corner
37% uncorrected in every scan (measured 2026-08-24). A completed run of any
specimen carries the evidence to fix that, because the specimen lands
somewhere different in every field while the lamp does not.

This reads the run's SAVED FRAMES, at full resolution. That matters: the
mosaic only ever sees tile-slot thumbnails (74 x 54 on a whole slide), and a
residual estimated from those is too coarse to measure a corner - tried on
2026-08-24, it moved the leftover from rms 0.029 to 0.027, while the same
algorithm on full frames moved it from 0.035 to 0.011.

Guarded like a measurement, not a preference: a median across many fields
(so the specimen averages away), only cells that enough LIT fields vouched
for, its own best-fit plane divided out so the uniform-slide calibration
keeps the smooth global shape it is good at, tight bounds, and a refusal to
act at all when the reference is already right - which is what makes it
converge instead of drifting run after run. And a refusal to act for a
channel whose specimen is too sparse to fill the frames it appears in
(MIN_COVERAGE): there the median follows where the tissue lies in each
frame, not the lamp.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Optional

import numpy as np

log = logging.getLogger(__name__)

GRID = 64                      # cells across the frame's long axis
MIN_FIELDS = 60
MIN_CELL = 10                  # lit fields a cell needs before it is believed
BOUNDS = (0.55, 1.8)
MIN_SPAN = 0.02                # below this the reference is already right
LIT_COUNTS = 600.0
FLOOR = 0.15
# The fields that hold specimen must hold it nearly everywhere. Every field
# is scaled by its own median before the fields are medianed together, and a
# field that is half glass has a median that is glass or tissue depending on
# which half is larger - 568's field medians spanned 24x from p10 to p90 -
# while the cells it lights are wherever the tissue happened to lie.
# Measured on a 114-field area with the linear camera (2026-09-30), against
# the scan's own overlaps, where the same tissue is seen at two places in the
# frame and no specimen can pass for lamp: the saved refinement took 385
# (every cell lit in every field) from 2.1/2.1% seam mismatch (x/y seams) to
# 0.9/0.8%, but 473 (a cell lit in 60% of fields) from 0.9/2.7% to 3.4/4.2%
# and 568 (50%) from 3.5/6.2% to 25/20%. Two halves of that run disagreed on
# 568's residual by 23% rms, more than the 17% residual itself, yet two
# repeat runs of the same grid saved corrections that agreed to 0.8%: a
# fixed property of where the tissue sits in each frame, not the lamp. 568's
# tissue masks laid over 385's own frames reproduced it - 11.7% rms error
# from coverage alone.
# The test is on the 5th percentile over cells, so no part of the frame (a
# dim corner that LIT_COUNTS never passes) escapes it: a median survives a
# minority of partial fields - a fifth of them partial measured 0.4% error,
# half of them 1.1% - but not a majority. Every channel of ten scans
# surveyed (2026-08-21 to 09-30) sat at 1.00 or below 0.55.
MIN_COVERAGE = 0.8


def _cells(img: np.ndarray, gy: int, gx: int) -> np.ndarray:
    h, w = img.shape
    hy, hx = (h // gy) * gy, (w // gx) * gx
    return img[:hy, :hx].reshape(gy, hy // gy, gx, hx // gx).mean(axis=(1, 3))


def grow(a: np.ndarray, shape: tuple) -> np.ndarray:
    """`a` interpolated up to `shape`, linearly between cell centers.

    Each value describes the center of its cell; beyond the outermost
    centers the outermost value holds. Nearest-neighbor growth put a step at
    every cell edge instead: a 29 x 40 reference grown to a 1500 x 2048 frame
    changed by up to 6% from one 51-px block to the next where this rig's
    falloff is steepest (against a full-resolution uniform-slide profile,
    2026-10-02), and every scan divided those blocks into its tiles.
    """
    a = np.asarray(a, np.float32)
    gy, gx = a.shape
    h, w = int(shape[0]), int(shape[1])
    y = np.clip((np.arange(h) + 0.5) * gy / h - 0.5, 0, gy - 1)
    x = np.clip((np.arange(w) + 0.5) * gx / w - 0.5, 0, gx - 1)
    y0, x0 = np.floor(y).astype(np.intp), np.floor(x).astype(np.intp)
    y1, x1 = np.minimum(y0 + 1, gy - 1), np.minimum(x0 + 1, gx - 1)
    fy = (y - y0).astype(np.float32)[:, None]
    fx = (x - x0).astype(np.float32)[None, :]
    top = a[np.ix_(y0, x0)] * (1 - fx) + a[np.ix_(y0, x1)] * fx
    bottom = a[np.ix_(y1, x0)] * (1 - fx) + a[np.ix_(y1, x1)] * fx
    return (top * (1 - fy) + bottom * fy).astype(np.float32)


def _resample(a: np.ndarray, shape: tuple) -> np.ndarray:
    """`a` on a grid of `shape`: nearest samples when shrinking, grow() when
    growing - so a 64-cell correction multiplied into a full-resolution
    reference does not stamp its 32-px blocks into it."""
    if shape[0] > a.shape[0] or shape[1] > a.shape[1]:
        return grow(a, shape)
    ys = np.linspace(0, a.shape[0] - 1, shape[0]).astype(np.intp)
    xs = np.linspace(0, a.shape[1] - 1, shape[1]).astype(np.intp)
    return a[np.ix_(ys, xs)].astype(np.float32)


def refine_from_frames(paths, reference: np.ndarray,
                       should_abort: Optional[Callable[[], bool]] = None,
                       label: str = "") -> Optional[tuple]:
    """(refined reference, span, worst) from a run's frames, or None.

    None means "leave the stored reference alone": too few fields, nothing
    measurable, a specimen too sparse to tell from the lamp (logged, naming
    `label`), or a residual so flat that acting on it would only bake in
    sampling noise.
    """
    import tifffile                                        # noqa: PLC0415

    paths = [Path(p) for p in paths]
    if len(paths) < MIN_FIELDS:
        return None
    first = tifffile.imread(str(paths[0]))
    gx = GRID if first.shape[1] >= first.shape[0] else \
        max(8, int(round(GRID * first.shape[1] / first.shape[0])))
    gy = max(8, int(round(gx * first.shape[0] / first.shape[1])))
    prof = _resample(reference, first.shape)
    prof = prof / float(prof.mean())

    stack = []
    for path in paths:
        if should_abort is not None and should_abort():
            return None
        try:
            frame = tifffile.imread(str(path)).astype(np.float32)
        except Exception as exc:                            # noqa: BLE001
            log.debug("lamp refinement skipped %s: %s", path.name, exc)
            continue
        if frame.shape != first.shape:
            continue
        corrected = frame / prof
        level = float(np.median(corrected[::4, ::4]))
        if level < 1.0:
            continue
        # Each field contributes its SHAPE, and only where it is lit: a cell
        # over bare glass carries background, not illumination, and on tissue
        # scans the corners are glass in many fields.
        lit = _cells(frame, gy, gx) > LIT_COUNTS
        stack.append(np.where(lit, _cells(corrected, gy, gx) / level, np.nan))
    if len(stack) < MIN_FIELDS:
        return None

    arr = np.stack(stack)
    # How fully the specimen fills the frames it is in - see MIN_COVERAGE.
    # Only fields holding some specimen count: an all-glass field beyond the
    # section adds nothing to the median, so it must not count against it.
    seen = np.isfinite(arr)
    held = seen.any(axis=(1, 2))
    cover = float(np.percentile(seen[held].mean(axis=0), 5)) if held.any() else 0.0
    if cover < MIN_COVERAGE:
        log.info("flat not refined from this run: %s - the specimen fills too "
                 "little of the frame to tell the lamp from the tissue (part of "
                 "the frame lit in only %.0f%% of the %d field(s) holding "
                 "specimen, %.0f%% needed); stored reference left alone",
                 label or "this channel", 100 * cover, int(held.sum()),
                 100 * MIN_COVERAGE)
        return None
    with np.errstate(invalid="ignore"):
        resid = np.nanmedian(arr, axis=0)
    count = seen.sum(axis=0)
    ok = np.isfinite(resid) & (count >= MIN_CELL)
    if ok.sum() < 0.5 * ok.size:
        return None
    resid = np.where(ok, resid, 1.0)
    mid = float(np.median(resid[ok]))
    if not np.isfinite(mid) or mid <= 1e-6:
        return None
    resid = np.clip(resid / mid, *BOUNDS)

    # Local structure only - the stored reference keeps its global tilt.
    h, w = resid.shape
    yy, xx = np.mgrid[0:h, 0:w]
    basis = np.stack([np.ones(resid.size), yy.ravel() / max(h - 1, 1),
                      xx.ravel() / max(w - 1, 1)], 1)
    coef, *_ = np.linalg.lstsq(basis, np.log(np.maximum(resid, 1e-3)).ravel(),
                               rcond=None)
    local = resid / np.maximum(np.exp((basis @ coef).reshape(h, w)), 1e-6)
    local = np.clip(local / max(float(np.median(local)), 1e-6), *BOUNDS)

    span = 1.0 - float(np.percentile(local, 2)) / max(
        float(np.percentile(local, 98)), 1e-6)
    worst = float(local.min())
    if span < MIN_SPAN and worst > 0.9:
        return None
    refined = _resample(reference, reference.shape) * _resample(local, reference.shape)
    level = float(refined.mean())
    if level <= 1e-6:
        return None
    return ((refined / level).astype(np.float32), span, worst)
