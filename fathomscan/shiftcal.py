"""The lamp profile, measured from any specimen by moving it about.

A flat-field reference is normally taken on a uniform slide, and this rig's
was - but the seams say it is still wrong by up to 11% in places, and a
profile estimated from a specimen scan is worse (whatever the specimen does
in the same part of every frame is stored as if it were illumination).

There is a way to measure it on ANY specimen with no such bias: photograph
the same piece of tissue at several places in the frame. If a structure
reads X where the frame is bright and 0.8X where it is dim, that factor is
the lamp, not the tissue - the tissue is the same tissue. Formally, for two
frames whose stage positions differ by a known offset d, a scene point lands
at p in one and p - d in the other, so

    log P(p) - log P(p - d) = log ( measured(p) / measured(p - d) )

after the dark pedestal comes off. Each pair of frames contributes one such
equation per overlapping cell; enough offsets chain the whole frame together
and the profile falls out of a least-squares solve, up to one overall
constant that a flat-field does not need anyway.

Small offsets are what make it work: they chain. Overlaps between adjacent
SCAN tiles only ever relate the far left edge to the far right edge, which
is why a scan can measure the frame's tilt (calibration.seam_tilt) and
nothing finer. A deliberate sequence of quarter-frame shifts relates every
part of the frame to its neighbor and recovers the whole shape.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

import numpy as np

log = logging.getLogger(__name__)

# Cells across the frame's long axis. Fine enough to describe a corner
# falloff, coarse enough that every cell is seen in many frames.
GRID = 40
# A cell must be this much above the pedestal to say anything: the ratio of
# two dim cells is noise with a bias.
MIN_SIGNAL = 300.0
# Log-ratio residual beyond which a constraint is treated as an outlier
# (debris that moved, a bleached spot, a focus slip).
HUBER = 0.08
# Pixel step used when solving, on a full-sized frame. See the note in
# solve_profile.
STRIDE = 4
# Decimation never takes a frame below this width: on a small frame there is
# nothing to save and everything to lose.
MIN_WORKING_WIDTH = 480


def _stride_for(width: int, want: int = STRIDE) -> int:
    """How far apart to sample, given how wide the frame is."""
    return max(1, min(int(want), int(width) // MIN_WORKING_WIDTH))
# How firmly neighboring cells are asked to agree, relative to a typical
# measurement. Enough to carry the dim corner, too little to flatten a lens.
SMOOTH = 0.6
BOUNDS = (0.05, 3.0)


def shift_offsets(fov_px: tuple[int, int], steps: int = 4) -> list:
    """Frame offsets to visit, in PIXELS, as (dx, dy).

    A square of quarter-frame shifts: every pair overlaps generously, and
    the smallest step relates neighboring parts of the frame directly.
    """
    w, h = fov_px
    dx, dy = w / float(steps), h / float(steps)
    out = []
    # Centered on where the stage already is, not walking away from it: an
    # all-positive pattern drifts three quarters of a frame in +x and +y,
    # which pushes toward the travel limits and leaves the field the user
    # framed. The solver only ever uses DIFFERENCES between offsets, so
    # centering costs nothing.
    cx, cy = (steps - 1) * dx / 2.0, (steps - 1) * dy / 2.0
    for j in range(steps):
        # A snake, so CONSECUTIVE frames always differ by one small step.
        # Row-major ordering jumps back across the whole frame at the end of
        # every row, and two frames that share a fifth of their area do not
        # correlate: that jump alone wrecked the measured offsets.
        cols = range(steps) if j % 2 == 0 else reversed(range(steps))
        for i in cols:
            out.append((round(i * dx - cx), round(j * dy - cy)))
    return out


def _cells(img: np.ndarray, gy: int, gx: int) -> np.ndarray:
    h, w = img.shape
    hy, hx = (h // gy) * gy, (w // gx) * gx
    return img[:hy, :hx].reshape(gy, hy // gy, gx, hx // gx).mean(axis=(1, 3))


def solve_profile(frames: list, offsets: list, dark: Optional[np.ndarray] = None,
                  grid: int = GRID, stride: int = STRIDE,
                  should_abort: Optional[Callable[[], bool]] = None
                  ) -> Optional[np.ndarray]:
    """The lamp profile at cell resolution, from frames taken at `offsets`.

    `frames` are raw camera frames; `offsets` are their stage offsets in
    frame pixels, same order. Returns a profile normalised to mean 1, or
    None if the sequence cannot constrain one.
    """
    if len(frames) < 3 or len(frames) != len(offsets):
        return None
    # Every pair contributes a ratio at every pixel, and at full resolution
    # that is 120 pairs x 3 megapixels per channel - a minute and a half of
    # arithmetic. A cell spans ~50 pixels, so every fourth one still leaves
    # about 150 samples to take a median over.
    stride = _stride_for(frames[0].shape[1], stride)
    if stride > 1:
        frames = [np.asarray(f, np.float32)[::stride, ::stride] for f in frames]
        if dark is not None:
            dark = np.asarray(dark, np.float32)[::stride, ::stride]
        offsets = [(x / float(stride), y / float(stride)) for x, y in offsets]
    h, w = frames[0].shape
    gx = grid if w >= h else max(8, int(round(grid * w / h)))
    gy = max(8, int(round(gx * h / w)))
    cell_w, cell_h = w / gx, h / gy

    prepared = []
    for frame in frames:
        f = np.asarray(frame, np.float32)
        if f.shape != (h, w):
            return None
        if dark is not None and dark.shape == f.shape:
            f = f - dark
        prepared.append(f)

    rows, cols, vals, rhs, weights = [], [], [], [], []
    n = gy * gx
    for i in range(len(frames)):
        if should_abort is not None and should_abort():
            return None
        for j in range(i + 1, len(frames)):
            px = int(round(offsets[j][0] - offsets[i][0]))
            py = int(round(offsets[j][1] - offsets[i][1]))
            if abs(px) >= w or abs(py) >= h:
                continue
            # The SAME scene pixel: (y, x) of frame i is (y - py, x - px) of
            # frame j. Their ratio is P(y,x) / P(y-py, x-px) and the
            # specimen cancels EXACTLY - which the ratio of two cell means
            # does not, because a cell mean mixes the profile's variation
            # across the cell with the specimen's. That mixing left a 4%
            # error per cell on synthetic data where this leaves 0.4%.
            ay0, ay1 = max(0, py), min(h, h + py)
            ax0, ax1 = max(0, px), min(w, w + px)
            if ay1 - ay0 < cell_h * 2 or ax1 - ax0 < cell_w * 2:
                continue
            a = prepared[i][ay0:ay1, ax0:ax1]
            b = prepared[j][ay0 - py:ay1 - py, ax0 - px:ax1 - px]
            good = (a > MIN_SIGNAL) & (b > MIN_SIGNAL)
            if good.mean() < 0.2:
                continue
            ratio = np.where(good, a / np.maximum(b, 1e-3), np.nan)
            # One constraint per cell of the overlap: the median of the
            # per-pixel ratios there, which ignores the specks where one
            # frame caught something the other did not.
            yy = (np.arange(ay0, ay1) / cell_h).astype(np.intp)
            xx = (np.arange(ax0, ax1) / cell_w).astype(np.intp)
            for cy in np.unique(yy):
                ry = ratio[yy == cy]
                sy_rows = np.flatnonzero(yy == cy)
                if sy_rows.size < 3:
                    continue
                for cx in np.unique(xx):
                    block_ = ry[:, xx == cx]
                    if block_.size < 16:
                        continue
                    with np.errstate(invalid="ignore"):
                        med = float(np.nanmedian(block_))
                    finite = int(np.sum(np.isfinite(block_)))
                    if not np.isfinite(med) or med <= 0 or finite < block_.size * 0.4:
                        continue
                    # Which cell does the matching pixel sit in?
                    src_y = int((ay0 + sy_rows[len(sy_rows) // 2] - py) / cell_h)
                    xs_cols = np.flatnonzero(xx == cx)
                    src_x = int((ax0 + xs_cols[len(xs_cols) // 2] - px) / cell_w)
                    if not (0 <= src_y < gy and 0 <= src_x < gx):
                        continue
                    here = int(cy) * gx + int(cx)
                    there = src_y * gx + src_x
                    if here == there:
                        continue
                    r = len(rhs)
                    rows.extend((r, r))
                    cols.extend((here, there))
                    vals.extend((1.0, -1.0))
                    rhs.append(float(np.log(med)))
                    weights.append(float(np.sqrt(finite)))
    if len(rhs) < n:
        log.info("shift calibration: only %d constraints for %d cells - the "
                 "sequence does not pin the profile down", len(rhs), n)
        return None

    from scipy.sparse import coo_matrix                  # noqa: PLC0415
    from scipy.sparse.linalg import lsqr                 # noqa: PLC0415

    # Measurement weights are normalised FIRST, so everything added after
    # them is on a scale that means something. Adding the smoothness rows
    # before this put their weight (0.6) up against raw sqrt(counts) of ~63
    # and they did nothing at all.
    rhs = np.asarray(rhs, np.float64)
    weights = np.asarray(weights, np.float64)
    weights /= max(float(np.median(weights)), 1e-9)
    n_measured = len(rhs)

    # Illumination is smooth - a lens does not shade in speckles - so
    # neighboring cells are asked to agree. This is what carries the dim
    # corner, which few constraints reach and which has the least signal.
    srows, scols, svals, srhs = [], [], [], []
    for cy in range(gy):
        for cx in range(gx):
            here = cy * gx + cx
            for dy_, dx_ in ((0, 1), (1, 0)):
                ny, nx = cy + dy_, cx + dx_
                if ny >= gy or nx >= gx:
                    continue
                r = n_measured + len(srhs)
                srows.extend((r, r))
                scols.extend((here, ny * gx + nx))
                svals.extend((1.0, -1.0))
                srhs.append(0.0)
    rows.extend(srows)
    cols.extend(scols)
    vals.extend(svals)
    rhs = np.append(rhs, srhs)
    weights = np.append(weights, np.full(len(srhs), SMOOTH))

    m = len(rhs)
    # One extra row anchors the mean, or the whole profile floats.
    rows.extend([m] * n)
    cols.extend(range(n))
    vals.extend([1.0 / n] * n)
    rhs = np.append(rhs, 0.0)
    weights = np.append(weights, float(np.sqrt(n_measured)))

    A = coo_matrix((np.asarray(vals, np.float64), (rows, cols)),
                   shape=(m + 1, n)).tocsr()
    base_w = weights.copy()
    solution = np.zeros(n)
    for _ in range(3):
        wA = A.multiply(weights[:, None]).tocsr()
        solution = lsqr(wA, rhs * weights, atol=1e-10, btol=1e-10,
                        iter_lim=400)[0]
        # Re-weighted from the ORIGINAL weights every round, never from the
        # last round's: scaling them down repeatedly would starve every
        # constraint after a few passes.
        resid = A @ solution - rhs
        k = n_measured
        scale = np.minimum(1.0, HUBER / np.maximum(np.abs(resid[:k]), 1e-6))
        weights[:k] = np.maximum(base_w[:k] * scale, 1e-3)

    profile = np.exp(solution.reshape(gy, gx))
    # A light smooth over the CELL grid. The solve leaves a ripple at the
    # spacing of the walk's own offsets - the stored 5x profiles carry
    # 2.4-4.6% rms of it across the central field, visible as a faint lattice
    # - and an illumination field has no structure at that scale to lose.
    # Measured against a known smooth profile (2026-08-25): worst-case error
    # 11.7% unsmoothed, 7.1% at 3x3, 8.3% at 5x5, 12.3% at 9x9; the median
    # sits at ~2.6% throughout, which is the method's own floor. Neither
    # jittering the offsets (worse: 7.8% against 3.0%) nor quadrupling the
    # positions (2.6% against 3.0%, inside the noise) touched it.
    if profile.shape[0] >= 5 and profile.shape[1] >= 5:
        pad = np.pad(profile, 1, mode="edge")
        acc = np.zeros_like(profile)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                acc += pad[1 + dy:1 + dy + profile.shape[0],
                           1 + dx:1 + dx + profile.shape[1]]
        profile = acc / 9.0
    profile = np.clip(profile / float(profile.mean()), *BOUNDS)
    span = 1.0 - float(np.percentile(profile, 2)) / max(
        float(np.percentile(profile, 98)), 1e-6)
    log.info("shift calibration: %d cells from %d constraints, profile "
             "%.3f..%.3f (%.0f%% across the frame)", n, m, profile.min(),
             profile.max(), 100 * span)
    return profile.astype(np.float32)


def measure_offsets(frames: list, planned: list) -> Optional[list]:
    """The commanded offsets, corrected for how the image actually moves.

    The stage is accurate to micrometers, so what the pictures are needed
    for is not the SIZE of each move but its SENSE: which way the image
    slides when the stage goes +x, with the camera's reverse-X and reverse-Y
    in play, and at what scale in pixels. That is two numbers for the whole
    sequence, estimated from every step at once.

    Deliberately NOT chained. Accumulating a measured step per frame lets
    fifteen small errors add up - on synthetic frames whose steps were each
    good to a pixel or two, the far corner came out 210 px adrift, and the
    profile with it.
    """
    from .seamwarp import _shift                            # noqa: PLC0415
    from scipy.ndimage import gaussian_filter                # noqa: PLC0415

    if len(frames) != len(planned) or len(frames) < 2:
        return None

    def texture(frame):
        """The specimen without the lamp.

        The profile is the same strong pattern in every frame, so two frames
        correlate hard at zero shift whatever the stage did - the vignette
        lining up with itself. Dividing by a heavily smoothed copy leaves
        the scene's own texture, which is the only thing that moves.
        """
        f = np.asarray(frame, np.float32)
        step = _stride_for(f.shape[1])
        f = f[::step, ::step]
        return f / np.maximum(gaussian_filter(f, 30.0 / step), 1e-3)

    ratios_x, ratios_y = [], []
    for i in range(1, len(frames)):
        cdx = planned[i][0] - planned[i - 1][0]
        cdy = planned[i][1] - planned[i - 1][1]
        if abs(cdx) < 8 and abs(cdy) < 8:
            continue
        a, b = texture(frames[i - 1]), texture(frames[i])
        got = _shift(a - a.mean(), b - b.mean())
        if got is None or got[2] < 0.05:
            continue
        # texture() decimates, so the shift comes back in decimated pixels
        # while the commanded step is in real ones. Comparing the two
        # straight made every ratio a quarter and the measurement refused
        # itself (2026-08-24).
        step = _stride_for(np.asarray(frames[i]).shape[1])
        dy, dx = got[0] * step, got[1] * step
        if abs(cdx) >= 8 and abs(dx) > 1.0:
            ratios_x.append(dx / cdx)
        if abs(cdy) >= 8 and abs(dy) > 1.0:
            ratios_y.append(dy / cdy)

    def factor(values, axis):
        if len(values) < 2:
            return None
        med = float(np.median(values))
        # Generous, because a consistent factor is exactly what this
        # measurement is FOR: it caught a binning mismatch that made the
        # image move 2.00x the commanded step (2026-08-24), and refusing a
        # clean factor of two threw away a perfectly good calibration. What
        # is not believable is an inconsistent one, which the spread test
        # below catches.
        if not 0.3 < abs(med) < 3.5:
            log.info("shift calibration: the image moves %.2fx the commanded "
                     "step in %s - not believable, keeping the commanded "
                     "offsets", med, axis)
            return None
        spread = float(np.median(np.abs(np.asarray(values) / med - 1.0)))
        if spread > 0.25:
            log.info("shift calibration: the steps in %s disagree with each "
                     "other by %.0f%% - not a usable measurement", axis,
                     100 * spread)
            return None
        return med

    fx = factor(ratios_x, "x")
    fy = factor(ratios_y, "y")
    if fx is None or fy is None:
        # Refusing beats guessing: if the frames have no texture to track,
        # the SENSE of the motion is unknown (this camera runs reverse-X and
        # reverse-Y), and a profile solved with the sign wrong is a mirrored
        # profile that would make every seam worse. It also means the frames
        # are too smooth for the profile solve to work anyway - usually
        # because the specimen is out of focus or off the field.
        log.info("shift calibration: the way the image moves could not be "
                 "read on both axes - refusing rather than assuming one from "
                 "the other, which would mirror the profile")
        return None
    log.info("shift calibration: the image moves %+.3f x, %+.3f y per "
             "commanded pixel", fx, fy)
    return [(p[0] * fx, p[1] * fy) for p in planned]
