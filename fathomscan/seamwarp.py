"""Seam-local warping: let overlapping tiles agree where they are mixed.

Placement is exact on this hardware (2026-08-23 census: 378 seams, median
0.0 um from the stage lattice), yet ~5% of seams still double by 2-4 um -
and the mismatch VARIES along the seam, so it is the two exposures
genuinely disagreeing (optics, specimen relief), not geometry. No rigid
placement can fix a seam that disagrees with itself; bending the content
can. This measures the local disagreement along every seam and nudges each
tile's sampling inside the blend band - and only there - so both renderings
draw shared structure at the same place.

The measurement is PAIR-LOCAL: each seam is compared through the renderer
itself (rotation, flat-field and all), and the result warps only that band.
Nothing chains tile to tile, so the drift that made whole-mosaic
registration untrustworthy for the archive cannot occur here. Tile
interiors are untouched: the stitched file stays measurement-true
everywhere except inside a blend band, where content moves by at most
WARP_CLAMP_UM toward its neighbor's rendering.

How the split keeps mixed pixels aligned: each tile is shifted by its
share of d, tapered by a raised cosine over the PAIR'S OVERLAP width from
its own facing edge (A by +d*g_A toward the seam, B by -d*g_B). Inside the
overlap the two distances to the facing edges sum to the overlap width, so
g_A + g_B = 1 exactly: every mixed pixel sees the full relative correction
d, and each tile's correction dies out smoothly by the time it is pure.
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

log = logging.getLogger(__name__)

# The most a tile's content may be bent, in micrometers. The census put the
# real disagreements at 2-4 um; anything larger is a mismeasurement.
#
# Raised to 12 on 2026-08-24 on the reasoning that it was rejecting the real
# 5.7 um error every X seam then had - and measured WORSE and put back. With
# the placement scale corrected the genuine residuals are small again, so a
# wider clamp admits nothing real and only lets bad knots bend good tiles:
# scored end to end on scan_20260824_204655, Y seams went 0.7074 at 6 um to
# 0.6800 at 12 and 0.6771 at 24, X seams 0.8746 / 0.8733 / 0.8637. The error
# was fixing the symptom at the corrector instead of the cause at the plan.
WARP_CLAMP_UM = 6.0
# Fraction of a seam's length ignored at EACH end when placing knots.
#
# ZERO, after measuring. The idea came from seeing the end eighths of a seam
# disagree by +12 px where the middle six agreed to +/-0.4 - but that was
# measured WITHOUT the wedge trim window() already does, so the app never
# saw that noise in the first place. Scored seam-by-seam against the same
# seams unwarped: on the 39-tile scan_20260824_204655 X seemed to improve
# with trim (+0.26% at 0, +1.60% at 0.12, +2.67% at 0.20), and on the
# 112-tile scan_20260824_203314 - 96 X and 105 Y seams instead of 33 and 32 -
# it REVERSED: X +2.29% at 0, +1.91% at 0.12, +1.21% at 0.20, and Y was best
# untrimmed at +2.72%. The first trend was noise the second had the
# statistics to kill. Kept as a zero constant so the experiment is on record.
SEAM_END_TRIM = 0.0
# Two-stage confidence. The direct (whitened) correlation measures the
# sharpest detail; the detrended fallback measures mid-scale structure when
# speckle is too weak. MEASUREMENT MUST RUN AT FULL RESOLUTION: rendering
# the strips at half resolution samples every ~2nd camera pixel, and the
# two tiles' sampling grids sit at different phases - on run 215907 that
# biased every Y seam's direct reading by a systematic +1.7 px while the
# full-resolution referee said 0. At scale=kx the stride is ~1.0006 and the
# artifact vanishes. The direct answer is preferred whenever confident: the
# blurred fallback can lean ~1 px toward out-of-focus structure where both
# work.
DIRECT_MIN_PEAK = 0.12
BAND_MIN_PEAK = 0.10
MIN_PEAK = BAND_MIN_PEAK      # the weakest evidence any knot may rest on
# Windows along a seam: enough to follow the along-seam variation that
# motivated this, few enough that each window keeps real content.
MAX_KNOTS = 7
MIN_WINDOW_PX = 192
# A rendered pixel this bright is specimen rather than glass.
LIT_COUNTS = 800.0
# How hard the sharper of two renderings carries their overlap, and the most
# either may be favored by. SHARP_TILT 1.0 makes the weight ratio equal the
# sharpness ratio; the bound stops a weak or mismeasured window from blanking
# a rim. Tuned against the seam sharpness the stitched file actually shows -
# see the table in tests/test_seamwarp.py.
SHARP_TILT = 1.0
SHARP_MAX = 3.0
# The most a rendering's level may be nudged toward its neighbor's inside
# their shared overlap. Strip-local and per-seam, unlike the whole-tile
# brightness matching that was disabled in mosaic.py (GAIN_BOUNDS): that one
# measured a strip and rescaled an entire tile against a canvas that already
# held rescaled tiles, and the feedback pinned 14 of 39 tiles at their clamp.
LEVEL_MAX = 1.06
# Rigid seam registration (measure_rigid, solve_positions). A seam's whole
# overlap, read straight off the two raw frames, is registered once - X and
# Y alike - and the shifts are solved together for one offset per field.
# The knots above cannot do this job: windows of a few hundred pixels,
# located by a three-point fit to a whitened correlation peak, read sub-pixel
# shifts short (the fit pulls them toward whole pixels) and scattered
# 0.63 um between windows of one seam. Scored on 3 Oct 2026 against 285
# seam-straddling frames of a whole slide (fs_4): the knots, solved, moved
# nothing (X 0.43 -> 0.42 um; no Y seam had any - find_pairs had stopped one
# row short); the whole-overlap shifts reached 0.19 um (X 0.28, Y 0.16),
# streamed 0.21 - Fiji's Grid/Collection on the same tiles 0.31. On the
# microscope (frames taken right after the scan): 0.21 um (X 0.30, Y 0.16)
# against the same scan's lattice at 0.71.
RIGID_MIN_NCC = 0.3           # below this the overlap is glass or blank
RIGID_HP_SIGMA = 8.0          # px; removes the lamp's slope, keeps cells
RIGID_MIN_STRIP = 32          # px; a thinner overlap is not measured


@dataclass
class FieldWarp:
    """Per-edge displacement knots for one field, in tile pixels.

    edges maps 'l'/'r'/'t'/'b' to (frac, dx, dy, band, sharp): knot positions
    as fractions along that edge, this tile's content displacement there, the
    taper width, and how sharp THIS tile rendered that stretch of the seam
    relative to its neighbor. The taper width is the PAIR'S OVERLAP EXTENT,
    which is what makes the split exact: within the overlap the two tiles'
    distances to their own facing edges sum to the overlap, so their
    raised-cosine tapers sum to exactly 1 and the relative correction equals
    the measured d at every mixed pixel, tapering to nothing at each tile's
    interior.

    channel_levels: per channel, {edge: level multiplier} that REPLACES the
    edges' measured level profile for that channel (22 Oct 2026). The knots'
    level is read off one channel before any field gain; once a channel's
    fields carry gains solved from that channel's own seams (solve_gains), what
    is left at a seam is that channel's residual - a constant per seam - and
    the measuring channel's profile would be wrong for it.
    """

    edges: dict = field(default_factory=dict)
    channel_levels: dict = field(default_factory=dict)

    def _level(self, edge: str, frac, level, channel: Optional[str]):
        """This edge's level profile (knot space) for `channel`."""
        own = self.channel_levels.get(channel) if channel is not None else None
        if own is None:
            return np.asarray(level, np.float32)
        return np.full(np.shape(frac), float(own.get(edge, 1.0)), np.float32)

    def support(self, lx: np.ndarray, ly: np.ndarray, tw: float, th: float
                ) -> tuple[np.ndarray, np.ndarray]:
        """(columns, rows) masks: where eval/gain/weight can differ from none.

        Every edge acts through a raised cosine across its band that is
        exactly zero beyond it, so a left or right edge reaches only the
        columns inside its band and a top or bottom edge only the rows - the
        rest of the field is untouched (displacement 0, factor 1). A renderer
        evaluates the warp there alone; the interior needs no arithmetic.
        """
        cols = np.zeros(np.shape(lx), bool)
        rows = np.zeros(np.shape(ly), bool)
        for edge, spec in self.edges.items():
            band = max(float(spec[3]), 1e-6)
            if edge == "l":
                cols |= (lx + 0.5) < band
            elif edge == "r":
                cols |= (tw - 0.5 - lx) < band
            elif edge == "t":
                rows |= (ly + 0.5) < band
            else:
                rows |= (th - 0.5 - ly) < band
        return cols, rows

    @staticmethod
    def _parts(spec):
        """(frac, dxs, dys, band, sharp, level) from a 4- to 6-element spec."""
        ones = np.ones_like(np.asarray(spec[0], np.float32))
        sharp = spec[4] if len(spec) >= 5 else ones
        level = spec[5] if len(spec) >= 6 else ones
        return spec[0], spec[1], spec[2], spec[3], sharp, level

    @staticmethod
    def _taper(edge: str, band, lx: np.ndarray, ly: np.ndarray, tw, th):
        """An edge's raised-cosine taper across the grid: over the columns
        for a left/right edge, over the rows for a top/bottom one."""
        def taper(dist):
            f = np.clip(dist / max(band, 1e-6), 0.0, 1.0)
            return (0.5 + 0.5 * np.cos(np.pi * f)).astype(np.float32)

        if edge == "l":
            return taper(lx + 0.5)
        if edge == "r":
            return taper(tw - 0.5 - lx)
        if edge == "t":
            return taper(ly + 0.5)
        return taper(th - 0.5 - ly)

    @staticmethod
    def _reach(edge: str, band, lx: np.ndarray, ly: np.ndarray, tw, th):
        """(lo, hi, taper[lo:hi]): an edge's taper cut to where it is not
        zero, or None where it reaches no pixel at all.

        Beyond the band the taper is exactly 0 (cos(pi) is exactly -1), so
        displacement added there is 0 and a factor 1 + 0 is exactly 1: the
        methods below skip that span outright instead of computing it. A
        slab outside an edge's band - the renderer asks for the band rows
        and band columns separately - costs that edge nothing.
        """
        across = FieldWarp._taper(edge, band, lx, ly, tw, th)
        nz = np.flatnonzero(across)
        if nz.size == 0:
            return None
        lo, hi = int(nz[0]), int(nz[-1]) + 1
        return lo, hi, across[lo:hi]

    def profiles(self, lx: np.ndarray, ly: np.ndarray, tw, th,
                 channel: Optional[str] = None) -> list:
        """Per edge, in order: (kind, taper, dx, dy, sharp, level).

        The 1-D factors whose outer products eval, weight and gain add up,
        for a caller that evaluates them pixel by pixel instead (the
        compiled renderer): kind 0 is a left/right edge - taper over lx, the
        rest over ly - and 1 a top/bottom one. sharp and level are None for
        an edge with none to apply, as weight and gain decide it. Built
        with the very expressions those methods use, so a pixel comes out
        the same either way.
        """
        out = []
        for edge, spec in self.edges.items():
            frac, dxs, dys, band, sharp, level = self._parts(spec)
            across = self._taper(edge, band, lx, ly, tw, th)
            t = ly / max(th, 1) if edge in ("l", "r") else lx / max(tw, 1)
            dx = np.interp(t, frac, dxs).astype(np.float32)
            dy = np.interp(t, frac, dys).astype(np.float32)
            sharp = np.asarray(sharp, np.float32)
            level = self._level(edge, frac, level, channel)
            out.append((0 if edge in ("l", "r") else 1, across, dx, dy,
                        np.interp(t, frac, sharp).astype(np.float32)
                        if np.any(np.abs(sharp - 1.0) > 1e-3) else None,
                        np.interp(t, frac, level).astype(np.float32)
                        if np.any(np.abs(level - 1.0) > 1e-4) else None))
        return out

    def gain(self, lx: np.ndarray, ly: np.ndarray, tw: int, th: int,
             channel: Optional[str] = None) -> Optional[np.ndarray]:
        """Level multiplier: stop the overlap disagreeing with itself.

        The pair's two renderings each move half way to the other inside
        their shared overlap and are left alone in the tile's interior, which
        removes the thin dark line down the seam (see _level_ratio) without
        rescaling anything a seam does not touch.
        """
        out = None
        for edge, spec in self.edges.items():
            frac, _, _, band, _, level = self._parts(spec)
            level = self._level(edge, frac, level, channel)
            if not np.any(np.abs(level - 1.0) > 1e-4):
                continue
            if out is None:
                out = np.ones((ly.size, lx.size), np.float32)
            reach = self._reach(edge, band, lx, ly, tw, th)
            if reach is None:
                continue
            lo, hi, across = reach
            if edge in ("l", "r"):
                along = np.interp(ly / max(th, 1), frac, level).astype(np.float32)
                out[:, lo:hi] *= 1.0 + np.outer(along - 1.0, across)
            else:
                along = np.interp(lx / max(tw, 1), frac, level).astype(np.float32)
                out[lo:hi, :] *= 1.0 + np.outer(across, along - 1.0)
        return None if out is None else out.astype(np.float32)

    def eval(self, lx: np.ndarray, ly: np.ndarray, tw: int, th: int
             ) -> tuple[np.ndarray, np.ndarray]:
        """(dux, duy), 2-D over the meshgrid of 1-D tile-local lx, ly."""
        dux = np.zeros((ly.size, lx.size), np.float32)
        duy = np.zeros((ly.size, lx.size), np.float32)
        for edge, spec in self.edges.items():
            frac, dxs, dys, band, _, _ = self._parts(spec)
            reach = self._reach(edge, band, lx, ly, tw, th)
            if reach is None:
                continue
            lo, hi, across = reach
            if edge in ("l", "r"):
                t = ly / max(th, 1)
                dx = np.interp(t, frac, dxs).astype(np.float32)
                dy = np.interp(t, frac, dys).astype(np.float32)
                dux[:, lo:hi] += np.outer(dx, across)
                duy[:, lo:hi] += np.outer(dy, across)
            else:
                t = lx / max(tw, 1)
                dx = np.interp(t, frac, dxs).astype(np.float32)
                dy = np.interp(t, frac, dys).astype(np.float32)
                dux[lo:hi, :] += np.outer(across, dx)
                duy[lo:hi, :] += np.outer(across, dy)
        return dux, duy

    def weight(self, lx: np.ndarray, ly: np.ndarray, tw: int, th: int
               ) -> Optional[np.ndarray]:
        """Blend multiplier: let the sharper rendering carry the overlap.

        Neighboring fields focus independently and the section is genuinely
        tilted, so the two renderings of an overlap show the same structures
        at different focus - and averaging a sharp one with a soft one is
        blur nothing downstream can undo. Measured on the stitched file of
        scan_20260824_011757: X seams held 13% LESS detail at the seam center
        than the same tissue 400 px away (0.871 against 0.997), Y seams 2.5%.

        The ratio is measured per window ALONG the seam by the same pass that
        measures the displacement, so it follows the tilt instead of judging
        a whole tile by one number. It is smooth (interpolated between knots,
        tapered over the overlap) and bounded, which is what separates it
        from the per-PIXEL "selective" blend that was tried and reverted on
        2026-08-21: that one picked a winner per pixel and fired as
        salt-and-pepper wherever two renderings of textured tissue differed.
        """
        out = None
        for edge, spec in self.edges.items():
            frac, _, _, band, sharp, _ = self._parts(spec)
            sharp = np.asarray(sharp, np.float32)
            if not np.any(np.abs(sharp - 1.0) > 1e-3):
                continue
            if out is None:
                out = np.ones((ly.size, lx.size), np.float32)
            reach = self._reach(edge, band, lx, ly, tw, th)
            if reach is None:
                continue
            lo, hi, across = reach
            if edge in ("l", "r"):
                along = np.interp(ly / max(th, 1), frac, sharp).astype(np.float32)
                # 1 in the tile's interior, the measured ratio at its rim.
                out[:, lo:hi] *= 1.0 + np.outer(along - 1.0, across)
            else:
                along = np.interp(lx / max(tw, 1), frac, sharp).astype(np.float32)
                out[lo:hi, :] *= 1.0 + np.outer(across, along - 1.0)
        return None if out is None else np.maximum(out, 0.05).astype(np.float32)


def _sharp_ratio(pa: np.ndarray, pb: np.ndarray) -> float:
    """How much of the pair's blend weight this window gives tile A.

    Sharpness is the mean squared gradient - the same currency the focus
    sweep and the per-tile blend weight already use - normalised so the two
    tiles' factors multiply to 1 and a tie leaves the blend untouched. The
    exponent SHARP_TILT decides how hard the sharper rendering wins, and the
    bound keeps a weak measurement from ever blanking a rim.
    """
    def energy(z):
        gx = np.diff(z, axis=1)
        gy = np.diff(z, axis=0)
        # Relative to the strip's own level: the two strips sit at different
        # points of the lamp profile, and brightness is not sharpness.
        lvl = max(float(np.mean(np.abs(z))), 1e-3)
        return (float(np.mean(gx * gx)) + float(np.mean(gy * gy))) / (lvl * lvl)

    ea, eb = energy(pa), energy(pb)
    if ea <= 0 or eb <= 0 or not np.isfinite(ea) or not np.isfinite(eb):
        return 1.0
    ratio = (ea / eb) ** (0.5 * SHARP_TILT)
    return float(np.clip(ratio, 1.0 / SHARP_MAX, SHARP_MAX))


def _level_ratio(pa: np.ndarray, pb: np.ndarray) -> float:
    """level(a)/level(b) over the tissue the two renderings share.

    What is left of the seam once placement is exact: the two renderings of
    one overlap disagree about its brightness by ~1% (measured tissue-
    controlled on scan_20260824_011757: right-rim/left-rim 0.995, bottom/top
    0.990 - flat-field residue and a little photobleaching of the strip's
    second exposure), and averaging two levels that differ leaves the
    overlap sitting slightly below its own surroundings: a 1.5% dark line
    down every seam, which is exactly the thin dark line visible in the
    stitched image. The sign is not systematic (46-60% either way), so
    pulling both renderings to their geometric mean removes the line without
    building a periodic ripple in its place.
    """
    # Specimen, not "not black": with a >0 gate the median sits on the glass
    # wherever tissue is sparse, and the ratio then compares two backgrounds.
    lit = (pa > LIT_COUNTS) & (pb > LIT_COUNTS)
    if lit.mean() < 0.25 or lit.sum() < 400:
        return 1.0
    la = float(np.median(pa[lit]))
    lb = float(np.median(pb[lit]))
    if la <= 0 or lb <= 0:
        return 1.0
    ratio = la / lb
    # Returned RAW. The per-seam levelling clamps it where it is used
    # (_apply_knots); the whole-slide solve must see the real number,
    # because a clamp at 6% hides exactly the fields that read as a band
    # edge - it halved what levelling could recover (measured 2026-08-24).
    return float(ratio) if np.isfinite(ratio) and 0.2 < ratio < 5.0 else 1.0


def _bandpass(z: np.ndarray) -> np.ndarray:
    """Detrended and lightly smoothed: robust structure, no vignette ramp.

    The plane fit removes the strips' opposing illumination gradients
    exactly (a sigma-20 background subtraction left enough of an ~87-px
    strip's ramp to bias blurred correlation by a pixel); the blur then
    suppresses resampling noise. Validated against the raw-tile referee on
    run 215907: this fallback agrees to ~0.1 px where the referee is
    confident.
    """
    from scipy.ndimage import gaussian_filter             # noqa: PLC0415
    h, w = z.shape
    yy, xx = np.mgrid[0:h, 0:w]
    basis = np.stack([np.ones(z.size), yy.ravel(), xx.ravel()], 1)
    coef, *_ = np.linalg.lstsq(basis, z.ravel(), rcond=None)
    return gaussian_filter(z - (basis @ coef).reshape(h, w), 1.2)


# The FFTs of the seam correlations. scipy's, in double precision as numpy's
# always was: numpy's pocketfft holds the interpreter for much of each call, so
# the seam scout's threads queued behind one another, and scipy's is 1.7x
# faster on these windows besides. On 1,128 real 10x seam windows (2026-10-06)
# the two placed every seam the same to 1.5e-13 px - rounding, not a
# difference anything downstream can see. numpy if scipy is missing.
try:
    import scipy.fft as _FFT                             # noqa: N812
except Exception:                                        # noqa: BLE001
    _FFT = np.fft


_FIELD_RE = re.compile(r"(r\d+_c\d+)")


def field_of(source: str) -> str:
    """The field id shared by one position's channels (r012_c003)."""
    m = _FIELD_RE.search(source.replace("\\", "/").rsplit("/", 1)[-1])
    return m.group(1) if m else source


def _shift(a: np.ndarray, b: np.ndarray) -> Optional[tuple[float, float, float]]:
    """(dy, dx, peak): where b's content sits relative to a's. Subpixel."""
    if a.shape != b.shape or min(a.shape) < 24:
        return None
    if a.std() < 1e-3 or b.std() < 1e-3:
        return None
    # Centered in the input's own precision, then transformed in double - what
    # numpy's FFT, which always promotes, was given before.
    fa = _FFT.rfft2(np.asarray(a - a.mean(), np.float64))
    fb = _FFT.rfft2(np.asarray(b - b.mean(), np.float64))
    r = fa * np.conj(fb)
    r /= np.maximum(np.abs(r), 1e-9)
    c = _FFT.irfft2(r, s=a.shape)
    k = np.unravel_index(int(np.argmax(c)), c.shape)
    peak = float(c[k])

    def sub(axis, kk):
        n = c.shape[axis]
        lo = c[(kk - 1) % n, k[1]] if axis == 0 else c[k[0], (kk - 1) % n]
        hi = c[(kk + 1) % n, k[1]] if axis == 0 else c[k[0], (kk + 1) % n]
        denom = (lo - 2.0 * peak + hi)
        frac = 0.5 * (lo - hi) / denom if abs(denom) > 1e-12 else 0.0
        base = float(kk - n) if kk > n / 2 else float(kk)
        return base + float(np.clip(frac, -0.5, 0.5))

    return sub(0, k[0]), sub(1, k[1]), peak


class SeamWarpStore:
    """Seam measurements accumulated while the scan is still running.

    A seam is measurable the moment both of its tiles are on disk, so a
    background worker measures them DURING acquisition, on the cores the
    stage-settle and exposure waits leave idle; writing the stitched images
    then only fills in whatever the scan's tail left unmeasured. Keys are
    (field_a, field_b, kind) - channel-free, because every channel of a
    field was exposed at the same position through the same optics.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._knots: dict[tuple, list] = {}
        # (field_a, field_b, kind) -> (dx, dy, ncc) from measure_rigid, or
        # None for a seam that was tried and could not be read.
        self._rigid: dict[tuple, Optional[tuple]] = {}
        # (field_a, field_b, kind) -> {channel: log(level_a / level_b)}
        # (measure_levels); a channel with too little tissue is left out.
        self._levels: dict[tuple, dict] = {}

    def put(self, key: tuple, knots: list) -> None:
        with self._lock:
            self._knots[key] = knots

    def get(self, key: tuple):
        with self._lock:
            return self._knots.get(key)

    def put_rigid(self, key: tuple, shift: Optional[tuple]) -> None:
        with self._lock:
            self._rigid[key] = shift

    def has_rigid(self, key: tuple) -> bool:
        with self._lock:
            return key in self._rigid

    def rigid_shifts(self) -> dict:
        """Every seam's rigid shift measured so far: {key: (dx, dy, ncc)}."""
        with self._lock:
            return {k: v for k, v in self._rigid.items() if v is not None}

    def put_levels(self, key: tuple, levels: dict) -> None:
        with self._lock:
            self._levels[key] = dict(levels)

    def has_levels(self, key: tuple) -> bool:
        with self._lock:
            return key in self._levels

    def levels(self, channel: str) -> dict:
        """One channel's seam brightness ratios so far: {key: log ratio}."""
        with self._lock:
            return {k: v[channel] for k, v in self._levels.items() if channel in v}

    def __len__(self) -> int:
        with self._lock:
            return len(self._knots)


def solve_positions(shifts: dict, pull: float = 1e-3, floor_px: float = 0.0,
                    min_seams: int = 4, frozen: Optional[dict] = None,
                    max_px: Optional[float] = None) -> tuple[dict, dict]:
    """One offset per field that best explains every seam's measured shift.

    `shifts` maps (field_a, field_b, kind) to (dx, dy, w): how far b's
    placement must move relative to a's, in mosaic px, for their overlap to
    agree (measure_rigid), and how much to trust it. Solved jointly, in
    weighted least squares, over every seam - not field by field against
    neighbors already placed, which is what made the preview's registration
    chain and drift (detail.py plan_from_mosaic). A very weak pull of every
    field toward zero, i.e. toward the calibrated lattice, fixes the free
    translation and leaves a field with no measurable seam where the lattice
    put it. It is kept weak on purpose: a whole slide's seams agree on a
    small real shear the lattice lacks (fs_4: -0.28 um of X per row), and a
    pull of 0.01 that resisted it left the Y seams' tail 0.09 um worse.

    A seam that disagrees with the rest is dropped one at a time, worst
    first, re-solving after each, until every seam left is within
    max(median + 3 robust SD of the first solution, floor_px): dropping all
    the seams over a threshold at once also took the good seams around a
    bad one, which the bad one had pulled off.

    `frozen` holds fields already written with an offset that can no longer
    change (a stitch streamed during the scan): they enter as constants, and
    only the others are solved. `max_px` bounds any offset's length.
    Returns ({field: (dx, dy)}, stats) - frozen fields included, unchanged.
    """
    from scipy.sparse import coo_matrix, identity        # noqa: PLC0415
    from scipy.sparse.linalg import spsolve              # noqa: PLC0415

    frozen = dict(frozen or {})
    seams = []
    for (fa, fb, _kind), v in shifts.items():
        if v is None or fa == fb or (fa in frozen and fb in frozen):
            continue
        seams.append((fa, fb, float(v[0]), float(v[1]), max(float(v[2]), 1e-3)))
    if len(seams) < min_seams:
        return dict(frozen), {"seams": len(seams), "solved": False}
    free = sorted(({s[0] for s in seams} | {s[1] for s in seams}) - set(frozen))
    if not free:
        return dict(frozen), {"seams": len(seams), "solved": False}
    idx = {f: i for i, f in enumerate(free)}
    n = len(free)
    ia = np.array([idx.get(s[0], -1) for s in seams])
    ib = np.array([idx.get(s[1], -1) for s in seams])
    fa_o = np.array([frozen.get(s[0], (0.0, 0.0)) for s in seams], float)
    fb_o = np.array([frozen.get(s[1], (0.0, 0.0)) for s in seams], float)
    d = np.array([(s[2], s[3]) for s in seams], float)
    w = np.array([s[4] for s in seams], float)
    lam = pull * float(np.median(w))

    def solve(keep):
        # Normal equations of sum w (o_b - o_a - d)^2 + lam sum o^2 over the
        # free fields; a frozen end moves its known offset to the right.
        rows, cols, vals = [], [], []
        rhs = np.zeros((n, 2))
        for j in np.flatnonzero(keep):
            a, b, wj = ia[j], ib[j], w[j]
            dj = d[j] + (fa_o[j] if a < 0 else 0.0) - (fb_o[j] if b < 0 else 0.0)
            if a >= 0:
                rows.append(a)
                cols.append(a)
                vals.append(wj)
                rhs[a] -= wj * dj
            if b >= 0:
                rows.append(b)
                cols.append(b)
                vals.append(wj)
                rhs[b] += wj * dj
            if a >= 0 and b >= 0:
                rows.extend((a, b))
                cols.extend((b, a))
                vals.extend((-wj, -wj))
        L = (coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()
             + lam * identity(n, format="csc"))
        o = np.asarray(spsolve(L, rhs), float).reshape(n, 2)
        oa = np.where(ia[:, None] >= 0, o[np.maximum(ia, 0)], fa_o)
        ob = np.where(ib[:, None] >= 0, o[np.maximum(ib, 0)], fb_o)
        return o, np.hypot(*(ob - oa - d).T)

    keep = np.ones(len(seams), bool)
    o, res = solve(keep)
    med = float(np.median(res))
    thr = max(med + 3.0 * 1.4826 * float(np.median(np.abs(res - med))), floor_px)
    for _ in range(len(seams) // 3):
        cand = np.where(keep, res, -1.0)
        worst = int(np.argmax(cand))
        if cand[worst] <= thr or keep.sum() <= min_seams:
            break
        keep[worst] = False
        o, res = solve(keep)
    mags = np.hypot(o[:, 0], o[:, 1])
    if max_px is not None and max_px > 0:
        o = o * np.minimum(1.0, max_px / np.maximum(mags, 1e-12))[:, None]
    offsets = dict(frozen)
    offsets.update({f: (float(o[i, 0]), float(o[i, 1])) for f, i in idx.items()})
    stats = {"solved": True, "seams": len(seams), "used": int(keep.sum()), "fields": n,
             "threshold_px": thr, "residual_median_px": float(np.median(res[keep])),
             "shift_median_px": float(np.median(mags)), "shift_max_px": float(mags.max())}
    return offsets, stats


def seam_residuals(shifts: dict, offsets: dict) -> np.ndarray:
    """How far each measured seam disagrees with a placement, in mosaic px."""
    out = []
    for (fa, fb, _kind), v in shifts.items():
        if v is None:
            continue
        oa = offsets.get(fa, (0.0, 0.0))
        ob = offsets.get(fb, (0.0, 0.0))
        out.append(float(np.hypot(ob[0] - oa[0] - v[0], ob[1] - oa[1] - v[1])))
    return np.array(out, float)


def bend_only(knots: list) -> list:
    """A seam's knots less their median: the bend along it, without its shift.

    For fields placed by their seams (solve_positions). The knots were
    measured at the lattice, so their median is the seam's rigid shift as
    THEY read it - short and noisy against the whole-overlap registration
    the fields now sit at; applied on top, it would drag the blend band back
    toward the knots' reading. What is left is the along-seam variation the
    warp exists for.
    """
    if not knots:
        return knots
    mx = float(np.median([k[1] for k in knots]))
    my = float(np.median([k[2] for k in knots]))
    return [(k[0], k[1] - mx, k[2] - my) + tuple(k[3:]) for k in knots]


def _highpass(a: np.ndarray) -> np.ndarray:
    from scipy.ndimage import gaussian_filter            # noqa: PLC0415
    a = a.astype(np.float32)
    a = a - gaussian_filter(a, RIGID_HP_SIGMA)
    return a / (float(a.std()) + 1e-6)


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised cross-correlation of two same-shape arrays (float64)."""
    n = float(a.size)
    sa, sb = float(a.sum()), float(b.sum())
    sab = float(np.einsum("ij,ij->", a, b))
    saa = float(np.einsum("ij,ij->", a, a))
    sbb = float(np.einsum("ij,ij->", b, b))
    cov = sab - sa * sb / n
    var = (saa - sa * sa / n) * (sbb - sb * sb / n)
    return cov / (np.sqrt(var) + 1e-12) if var > 0 else 0.0


def _ncc_peak(a: np.ndarray, b: np.ndarray, d0) -> Optional[tuple]:
    """(sub, peak): a quadratic fitted to the NCC at the 3 x 3 whole-pixel
    shifts around d0; sub is its vertex relative to d0."""
    h, w = a.shape
    pad = 3 + int(np.abs(d0).max())
    vals, pts = [], []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            sy, sx = int(d0[0]) + dy, int(d0[1]) + dx
            ay0, ay1 = max(0, -sy) + pad, min(h, h - sy) - pad
            ax0, ax1 = max(0, -sx) + pad, min(w, w - sx) - pad
            if ay1 - ay0 < RIGID_MIN_STRIP // 2 or ax1 - ax0 < RIGID_MIN_STRIP // 2:
                return None
            vals.append(_ncc(a[ay0:ay1, ax0:ax1], b[ay0 + sy:ay1 + sy, ax0 + sx:ax1 + sx]))
            pts.append((dy, dx))
    P = np.array(pts, float)
    X = np.c_[np.ones(len(P)), P[:, 0], P[:, 1], P[:, 0] ** 2, P[:, 1] ** 2, P[:, 0] * P[:, 1]]
    cc = np.linalg.lstsq(X, np.array(vals), rcond=None)[0]
    hess = np.array([[2 * cc[3], cc[5]], [cc[5], 2 * cc[4]]])
    try:
        sub = -np.linalg.solve(hess, cc[1:3])
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(sub)) or np.abs(sub).max() > 1.0:
        return None                                    # not a peak
    return sub, float(max(vals))


def rigid_shift(a: np.ndarray, b: np.ndarray) -> Optional[tuple]:
    """((dy, dx), ncc) with a[p] ~ b[p + d], for two same-shape strips.

    The whole-pixel peak from a windowed phase correlation; then sub-pixel
    from a quadratic fitted to the NORMALISED cross-correlation around it -
    smooth where the whitened peak is a spike - and again with b resampled by
    the estimate so far, until what is left is under 0.01 px. A quadratic
    fitted across a peak's shoulders leans toward the nearest whole pixel:
    read once, a 0.37 px shift came out 0.34, and on a synthetic grid with
    the camera turned the lean put a 0.17 px shear between fields that had
    not moved. Centered on the peak it does not lean; each pass leaves about
    a third of the error, and two or three take the shear to 0.01 px.
    """
    from scipy.ndimage import shift as _resample         # noqa: PLC0415
    if a.shape != b.shape or min(a.shape) < RIGID_MIN_STRIP:
        return None
    a = a.astype(np.float64, copy=False)
    b = b.astype(np.float64, copy=False)
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa = _FFT.rfft2(a * win)
    fb = _FFT.rfft2(b * win)
    r = fb * np.conj(fa)
    r /= np.maximum(np.abs(r), 1e-9)
    c = _FFT.irfft2(r, s=a.shape)
    i = np.array(np.unravel_index(int(np.argmax(c)), c.shape))
    d0 = np.where(i > np.array(c.shape) // 2, i - np.array(c.shape), i)
    got = _ncc_peak(a, b, d0)
    if got is None:
        return None
    sub, peak = got
    for _ in range(4):
        # b2[p] = b[p + sub], so a[p] ~ b2[p + d0 + what is left]
        again = _ncc_peak(a, _resample(b, (-sub[0], -sub[1]), order=3, mode="nearest"), d0)
        if again is None or np.abs(again[0]).max() > 0.5:
            break
        sub = sub + again[0]
        peak = max(peak, again[1])
        if np.abs(again[0]).max() < 0.01:
            break
    return (d0 + sub), float(peak)


def _turn(rotation_deg: float) -> np.ndarray:
    """The renderer's inverse map (detail.py): tile-local source = M @ output, (x, y)."""
    rad = np.radians(-rotation_deg)
    c, s = float(np.cos(rad)), float(np.sin(rad))
    return np.array([[c, s], [-s, c]])


def measure_rigid(renderer, a, b, rotation_deg: float,
                  tile_pxf: tuple) -> Optional[tuple]:
    """Where b must sit relative to a for their whole overlap to agree.

    (dx, dy, ncc): the offset o_b - o_a, in mosaic px, to add to the two
    fields' lattice corners (TilePlacement.lattice, else left/top) - or None
    when the overlap holds too little texture to say (ncc below
    RIGID_MIN_NCC: glass, a blank edge). Read off the RAW frames: no rendering, no interpolation,
    no lamp correction - the high-pass removes the lamp's slope across a
    strip, and each frame's sensor pixels are compared with the other's.

    The renderer turns each tile's content by -rotation_deg about its center
    (detail.py), so a content offset T between the raw frames lands at
    M^T T on the canvas; the lattice step is turned back the same way to say
    where in a's frame the overlap is.
    """
    ia = renderer.load(a.source)
    ib = renderer.load(b.source)
    if ia is None or ib is None or ia.shape != ib.shape:
        return None
    fh, fw = ia.shape
    k = np.array([fw / float(tile_pxf[0]), fh / float(tile_pxf[1])])   # frame px per mosaic px
    m = _turn(rotation_deg)
    la = a.lattice if getattr(a, "lattice", None) is not None else (a.left, a.top)
    lb = b.lattice if getattr(b, "lattice", None) is not None else (b.left, b.top)
    step = np.array([lb[0] - la[0], lb[1] - la[1]], float)               # lattice, mosaic px
    t0 = (m @ step) * k                                                 # b's origin in a's frame
    tx, ty = int(round(t0[0])), int(round(t0[1]))
    ya0, ya1 = max(0, ty), min(fh, fh + ty)
    xa0, xa1 = max(0, tx), min(fw, fw + tx)
    if ya1 - ya0 < RIGID_MIN_STRIP or xa1 - xa0 < RIGID_MIN_STRIP:
        return None
    got = rigid_shift(_highpass(ia[ya0:ya1, xa0:xa1]),
                      _highpass(ib[ya0 - ty:ya1 - ty, xa0 - tx:xa1 - tx]))
    if got is None or got[1] < RIGID_MIN_NCC:
        return None
    (ddy, ddx), q = got
    t = np.array([tx - ddx, ty - ddy])                                  # frame px (x, y)
    o = m.T @ (t / k) - step
    return float(o[0]), float(o[1]), float(q)


# Per-field brightness, per channel (22 Oct 2026). Neighboring fields read the
# same tissue 3-4% apart (sd; 1 seam in 10 by 5-10%) on every channel of a
# four-slide run - the lamps' pulse-to-pulse output, independently per lamp
# (473 against 568 r = -0.1). Whole-slide leveling (Mosaic.level_gains) never
# saw it: its preview-sized overlaps (3 px of a 38-px field across a holder)
# are under the 12 px it needs. One gain per field and channel, solved from
# every seam's own brightness ratio with a constant step per seam direction,
# leaves 0.6-1.3% (473 0.6-1.0%), measured offline on oct22_A/D.
LEVEL_MIN_LIT = 500           # tissue pixels both strips need (every 2nd px)
GAIN_PULL = 0.05              # a field's gain is pulled this hard toward 1
GAIN_LIMIT = 0.25             # |log gain| at most (x0.78 .. x1.28)
GAIN_ROW_WEIGHT = 10.0        # how hard a row's mean gain is held at 1 (10: 1.7-1.9% left; 100 2.1%, 1 lets 473 slide 5%)
# A lamp that changes between rows (4 Nov 2026: the 29 Oct run's first slide, 568 up 19% for row 7, down 15% from
# row 12 for the rest of the slide; 28 Oct 14:19 slot 3, 568 up 9% for rows 11-12) is a step at one row boundary in
# ONE channel. What the rows' seams say in every channel together is not a lamp - on the other slides those steps
# (5-9%) agree across 385/473/568 at r 0.7-0.9 and between slides - so each channel's step is taken less the
# median over channels and less that channel's usual offset. Outside those two events it stayed within 4% (red),
# 3.4% (473, 385); held at LAMP_MIN_STEP and LAMP_MIN_Z standard errors, the 8 slides of 28-29 Oct flag only them.
LAMP_MIN_STEP = 0.04          # log: a row boundary's step, beyond what the channels share, taken as the lamp
LAMP_MIN_Z = 4.0              # in standard errors of that boundary's own seams
LAMP_AGREE = 0.75             # share of the boundary's seams that step the same way
LAMP_MIN_SD = 0.005           # floor on a seam's scatter, so one seam on a quiet slide is not trusted outright


def measure_levels(renderer, pairs: dict, rotation_deg: float, tile_pxf: tuple,
                   profiles: Optional[dict] = None, darks: Optional[dict] = None,
                   shift: Optional[tuple] = None) -> dict:
    """{channel: log(level_a / level_b)} over the tissue two fields share.

    `pairs` is {channel: (a, b)}, the two fields' placements in that channel.
    Read off the RAW frames over their whole overlap, located as measure_rigid
    locates it (plus `shift`, the seam's rigid (dx, dy) in mosaic px, where
    measured): each strip has its dark subtracted and is divided by the lamp
    profile the stitched file divides by, and the ratio is of the medians over
    pixels that are tissue in both - above 2.5x the dimmer frame's glass level
    (its 20th percentile). Measured so on oct22_A/D: 3-4% sd between
    neighbors, 0.6-1.3% left after the gains; rendered strips thresholded on
    themselves read bright specks and agreed with it at r ~0.1. A channel with
    too little tissue there is left out.
    """
    from .detail import _resampled                       # noqa: PLC0415
    out: dict = {}
    m = _turn(rotation_deg)
    for channel, (a, b) in pairs.items():
        ia = renderer.load(a.source)
        ib = renderer.load(b.source)
        if ia is None or ib is None or ia.shape != ib.shape:
            continue
        fh, fw = ia.shape
        k = np.array([fw / float(tile_pxf[0]), fh / float(tile_pxf[1])])
        la = a.lattice if getattr(a, "lattice", None) is not None else (a.left, a.top)
        lb = b.lattice if getattr(b, "lattice", None) is not None else (b.left, b.top)
        step = np.array([lb[0] - la[0], lb[1] - la[1]], float)
        if shift is not None:
            step = step + np.array(shift[:2], float)
        t0 = (m @ step) * k
        tx, ty = int(round(t0[0])), int(round(t0[1]))
        ya0, ya1 = max(0, ty) + 8, min(fh, fh + ty) - 8
        xa0, xa1 = max(0, tx) + 8, min(fw, fw + tx) - 8
        if ya1 - ya0 < RIGID_MIN_STRIP or xa1 - xa0 < RIGID_MIN_STRIP:
            continue
        prof = (profiles or {}).get(channel)
        prof = None if prof is None else _resampled(prof, (fh, fw))
        dark = (darks or {}).get(channel) if darks else None
        dark = None if dark is None else (dark if dark.shape == (fh, fw) else _resampled(dark, (fh, fw)))

        def corrected(img, y0, y1, x0, x1, step_=2):
            v = img[y0:y1:step_, x0:x1:step_].astype(np.float32)
            if dark is not None:
                v = v - dark[y0:y1:step_, x0:x1:step_]
            if prof is not None:
                v = v / np.maximum(prof[y0:y1:step_, x0:x1:step_], 1e-3)
            return v
        pa = corrected(ia, ya0, ya1, xa0, xa1)
        pb = corrected(ib, ya0 - ty, ya1 - ty, xa0 - tx, xa1 - tx)
        glass = min(float(np.percentile(corrected(ia, 0, fh, 0, fw, 8), 20)),
                    float(np.percentile(corrected(ib, 0, fh, 0, fw, 8), 20)))
        floor = 2.5 * max(glass, 1.0)
        lit = (pa > floor) & (pb > floor)
        if int(lit.sum()) < LEVEL_MIN_LIT:
            continue
        la_, lb_ = float(np.median(pa[lit])), float(np.median(pb[lit]))
        if la_ > 0 and lb_ > 0:
            out[channel] = float(np.log(la_ / lb_))
    return out


def lamp_steps(levels: dict, rows: dict) -> tuple[dict, list]:
    """Each channel's lamp level per row, from the seams between rows: ({channel: {row: log target}}, events).

    `levels` is {channel: {(field_a, field_b, kind): log(level_a / level_b)}} (measure_levels, every channel);
    `rows` {field: row}. At each boundary between rows r and r+1, a channel's step is the median of its seams
    across it (as log(row r's copy / row r+1's)), less the median over the channels there (what they all share
    is the specimen's or the stage's, not one lamp's), less that channel's usual offset (the median of the same
    over the boundaries up to here). A step of LAMP_MIN_STEP or more that is LAMP_MIN_Z standard errors of the
    boundary's own seams, with LAMP_AGREE of them the same way, is the lamp: row r+1 and every row after it
    carry it (log target up by the step - its gains raised to undo it) until the next. Needs 3 channels; with
    fewer every target is 0. The target of a row depends only on the boundaries before it, so solving again with
    more rows never changes an earlier one. `events` is [(channel, row, log step)].
    """
    by: dict = {}
    for channel, lv in levels.items():
        b: dict = {}
        for (fa, fb, kind), v in lv.items():
            if kind != "y" or fa not in rows or fb not in rows or abs(rows[fa] - rows[fb]) != 1:
                continue
            r = min(rows[fa], rows[fb])
            b.setdefault(r, []).append(float(v) if rows[fa] < rows[fb] else -float(v))
        by[channel] = b
    targets: dict = {c: {} for c in levels}
    events: list = []
    known = sorted({r for b in by.values() for r in b})
    if len(by) < 3 or not known:
        return targets, events
    spread: dict = {}
    for c, b in by.items():
        res = [x - np.median(v) for v in b.values() if len(v) > 1 for x in v]
        spread[c] = max(1.4826 * float(np.median(np.abs(res))) if res else 0.0, LAMP_MIN_SD)
    usual: dict = {c: [] for c in by}
    level = {c: 0.0 for c in by}
    for r in range(known[0], known[-1] + 1):
        for c in by:
            targets[c].setdefault(r, level[c])
        med = {c: float(np.median(b[r])) for c, b in by.items() if r in b}
        if len(med) >= 3:
            common = float(np.median(list(med.values())))
            for c, m in med.items():
                e = m - common
                usual[c].append(e)
                step = e - float(np.median(usual[c]))
                x = np.asarray(by[c][r])
                z = step / (spread[c] / np.sqrt(x.size))
                agree = float(np.mean(np.sign(x - common - (e - step)) == np.sign(step)))
                if abs(step) >= LAMP_MIN_STEP and abs(z) >= LAMP_MIN_Z and agree >= LAMP_AGREE:
                    level[c] += step
                    events.append((c, r + 1, step))
        for c in by:
            targets[c][r + 1] = level[c]
    return targets, events


def solve_gains(levels: dict, frozen: Optional[dict] = None,
                fields: Optional[set] = None, pull: float = GAIN_PULL,
                limit: float = GAIN_LIMIT, rows: Optional[dict] = None,
                row_targets: Optional[dict] = None) -> tuple[dict, dict]:
    """One channel's field gains from its seams: ({field: log gain}, {kind: log step}).

    `levels` is {(field_a, field_b, kind): log(level_a / level_b)}. Each seam
    says log g_b - log g_a + step[kind] = log(level_a / level_b) - a gain is
    what a field's rendering is MULTIPLIED by - with one constant step per
    seam direction: what every seam shares (a lamp reference a little off at
    the frame's edges, the second exposure's bleach) and no field should be
    rescaled for. Left out, a constant step builds a ramp across the slide
    (22 Oct 2026: 30% over each slide, offline). Fields in `frozen`
    ({field: log gain}) enter as constants - their bands are written. Every
    other field is pulled toward 1 with weight `pull`, so a field with few or
    no seams stays near it, and is bounded by `limit`. Seams far off the
    first solve (over 4 MADs and 5%) are dropped and it is solved again.
    Only the fields in `fields` (default: all in the seams) are solved for.

    `rows` ({field: row}): each row's mean log gain is held at 0 (weight
    GAIN_ROW_WEIGHT). Solved row by row as a scan goes, any error in the
    step across rows is otherwise added again at every row: on oct22_E's
    first slide 473 and 568 slid to -15% over 21 rows, while the lamps hold
    no drift between rows (the offline fit with steps: flat by row). The
    fields of a row still differ from each other, as their seams say.
    `row_targets` ({row: log}, lamp_steps): a row whose lamp changed is held
    at its target instead of 0, and its gains bounded by `limit` around it.
    """
    row_targets = row_targets or {}
    frozen = dict(frozen or {})
    seen = {k[0] for k in levels} | {k[1] for k in levels}
    want = sorted((seen if fields is None else (set(fields) & seen)) - set(frozen))
    centre = {f: float(row_targets.get(rows.get(f), 0.0)) if rows else 0.0 for f in want}
    ix = {f: i for i, f in enumerate(want)}
    n = len(want)
    eqs = [(k, float(v)) for k, v in levels.items()
           if (k[0] in ix or k[0] in frozen) and (k[1] in ix or k[1] in frozen)
           and (k[0] in ix or k[1] in ix or frozen)]
    if not eqs:
        return {f: centre[f] for f in want}, {}
    keep = np.ones(len(eqs), bool)
    sol = np.zeros(n + 2)
    for _round in range(2):
        m = int(keep.sum())
        A = np.zeros((m + n, n + 2))
        rhs = np.zeros(m + n)
        r = 0
        for (key, v), use in zip(eqs, keep):
            if not use:
                continue
            fa, fb, kind = key
            c = v
            if fb in ix:
                A[r, ix[fb]] += 1.0
            else:
                c -= frozen[fb]
            if fa in ix:
                A[r, ix[fa]] -= 1.0
            else:
                c += frozen[fa]
            A[r, n + (0 if kind == "x" else 1)] = 1.0
            rhs[r] = c
            r += 1
        for i in range(n):
            A[m + i, i] = np.sqrt(pull)
            rhs[m + i] = np.sqrt(pull) * centre[want[i]]
        if rows:
            by_row: dict = {}
            for f in want:
                if f in rows:
                    by_row.setdefault(rows[f], []).append(ix[f])
            extra = np.zeros((len(by_row), n + 2))
            held = np.zeros(len(by_row))
            for j, (row, members) in enumerate(by_row.items()):
                extra[j, members] = np.sqrt(GAIN_ROW_WEIGHT) / len(members)
                held[j] = np.sqrt(GAIN_ROW_WEIGHT) * float(row_targets.get(row, 0.0))
            A = np.vstack([A, extra])
            rhs = np.append(rhs, held)
        # a direction with no seam has no step to solve: pinned at 0
        for j, kind in enumerate(("x", "y")):
            if not any(use and key[2] == kind for (key, _v), use in zip(eqs, keep)):
                A = np.vstack([A, np.eye(1, n + 2, n + j)])
                rhs = np.append(rhs, 0.0)
        sol = np.linalg.lstsq(A, rhs, rcond=None)[0]
        resid = A[:m] @ sol - rhs[:m]
        mad = float(np.median(np.abs(resid))) if m else 0.0
        bad = np.abs(resid) > max(0.05, 4.0 * 1.4826 * mad)
        if not bad.any() or bad.all():
            break
        idx = np.flatnonzero(keep)
        keep[idx[bad]] = False
    gains = {f: float(np.clip(sol[ix[f]], centre[f] - limit, centre[f] + limit)) for f in want}
    return gains, {"x": float(sol[n]), "y": float(sol[n + 1])}


def find_pairs(tiles, tw: int, th: int) -> list:
    """Adjacent same-channel pairs: ('x'|'y', (first, second)) by position."""
    tiles = sorted(tiles, key=lambda t: (t.top, t.left))
    pairs = []
    for i, a in enumerate(tiles):
        for b in tiles[i + 1:]:
            # Past any vertical overlap (oy below 2): nothing further down can
            # pair. This was "> th * 0.9", which stopped the search one row
            # short whenever the Y overlap was under 10% - every whole-slide
            # run since the overlap came down to 5-7%: no Y seam was found,
            # so none was warped or measured (fs_4: 147 of 307 seams, all X).
            if b.top - a.top > th - 2:
                break
            ox = min(a.left, b.left) + tw - max(a.left, b.left)
            oy = min(a.top, b.top) + th - max(a.top, b.top)
            # Whole-slide Y overlaps are only ~6 mosaic px (240 um), so the
            # corner-contact gate must sit well below that; degenerate strips
            # are refused by the measurement's own 24-output-px minimum.
            if ox < 2 or oy < 2:
                continue
            if ox < tw * 0.6 and oy > th * 0.6:
                pairs.append(("x", (a, b) if a.left < b.left else (b, a)))
            elif oy < th * 0.6 and ox > tw * 0.6:
                pairs.append(("y", (a, b) if a.top < b.top else (b, a)))
    return pairs


def measure_pair(renderer, kind: str, a, b, tile_px: tuple[int, int],
                 rotation_deg: float, ramp_px, scale: float,
                 um_per_out_px: float, warps: Optional[dict] = None,
                 profiles: Optional[dict] = None,
                 darks: Optional[dict] = None,
                 tile_pxf: Optional[tuple] = None) -> list:
    """One seam's knots: [(frac_along, dx_tile_px, dy_tile_px, sharp_ratio)].

    Renders each tile ALONE through the real renderer (rotation, flat-field
    and all) over windows along the overlap and phase-correlates them, so
    the measurement sees exactly what the composite will draw.

    The profile matters for the LEVEL ratio, not the shift: correlation is
    blind to smooth gain, but a ratio measured on uncorrected frames is
    mostly the lamp's vignette - the very thing the profile removes - and
    levelling fields on those numbers made every seam three times worse
    (measured 2026-08-24). Both the scan-time scout and the stitch pass the
    same stored profile, so a seam measured during the run and one measured
    afterwards still agree.
    """
    from .detail import DetailPlan                       # noqa: PLC0415

    # The overlap from the tiles' EXACT extent (Mosaic.tile_pxf); tile_px
    # stays the arrays' size for the solo renders.
    tw, th = tile_pxf if tile_pxf else tile_px
    clamp_out = WARP_CLAMP_UM / max(um_per_out_px, 1e-9)
    x0, x1 = max(a.left, b.left), min(a.left, b.left) + tw
    y0, y1 = max(a.top, b.top), min(a.top, b.top) + th

    def render_one(tile, rx0, ry0, rx1, ry1, w, h):
        solo = DetailPlan(tiles=[tile], tile_px=tile_px, tile_pxf=tile_pxf,
                          rotation_deg=rotation_deg, ramp_px=ramp_px,
                          blend=False, channels={tile.channel: {}},
                          profiles={tile.channel: (profiles or {}).get(tile.channel)},
                          darks=({tile.channel: (darks or {}).get(tile.channel)}
                                 if darks else None),
                          stitched=[], warps=warps)
        planes = renderer.render_planes(solo, rx0, ry0, rx1, ry1, w, h,
                                        [tile.channel])
        return None if planes is None else planes[tile.channel]

    def window(w0, w1):
        """One measured window: (dx, dy, sharp_ratio), or None."""
        if kind == "x":
            rx0, rx1, ry0, ry1 = x0, x1, w0, w1
        else:
            rx0, rx1, ry0, ry1 = w0, w1, y0, y1
        w_px = max(8, int(round((rx1 - rx0) * scale)))
        h_px = max(8, int(round((ry1 - ry0) * scale)))
        pa = render_one(a, rx0, ry0, rx1, ry1, w_px, h_px)
        pb = render_one(b, rx0, ry0, rx1, ry1, w_px, h_px)
        if pa is None or pb is None:
            return None
        # The strips hug the frame edges, where the camera-angle rotation
        # leaves a black wedge - at OPPOSITE sides of the two renderings.
        # Those hard mask edges out-shout the tissue once the spectrum is
        # whitened (a 6-px wedge made every whole-slide Y seam read as
        # noise), so trim the wedge before correlating.
        tan_r = abs(np.tan(np.radians(rotation_deg)))
        ty_m = min((pa.shape[0] - 24) // 2, int(np.ceil(tan_r * pa.shape[1])) + 2)
        tx_m = min((pa.shape[1] - 24) // 2, int(np.ceil(tan_r * pa.shape[0])) + 2)
        if ty_m > 0 and tx_m > 0:
            pa = pa[ty_m:pa.shape[0] - ty_m, tx_m:pa.shape[1] - tx_m]
            pb = pb[ty_m:pb.shape[0] - ty_m, tx_m:pb.shape[1] - tx_m]
        got = _shift(pa, pb)
        if got is None:
            return None
        if got[2] < DIRECT_MIN_PEAK:
            got = _shift(_bandpass(pa), _bandpass(pb))
            if got is None or got[2] < BAND_MIN_PEAK:
                return None
        dy, dx, _ = got
        if abs(dx) > clamp_out or abs(dy) > clamp_out:
            return None
        return dx, dy, _sharp_ratio(pa, pb), _level_ratio(pa, pb)

    along0, along1 = (y0, y1) if kind == "x" else (x0, x1)
    # Do not measure the last stretch at either END of a seam. Measured over
    # 52 Y seams of scan_20260824_203314 in eighths, each pair's own median
    # removed: the middle six eighths agree to +/-0.9 px with 0.4-0.8 px of
    # scatter, while the two end eighths read +6.03 px with a scatter of
    # 14.08 and +1.63 with 5.42. That is not distortion, it is noise - the
    # rotation wedge cuts the overlap there and the corner illumination is
    # down to a third of peak - and a knot fitted to it was free to bend a
    # tile corner by the whole clamp. np.interp holds the end value beyond
    # the outermost knot, so the trimmed ends inherit the nearest honest
    # measurement instead of inventing one.
    full0, full1 = along0, along1
    trim = (along1 - along0) * SEAM_END_TRIM
    along0, along1 = along0 + trim, along1 - trim
    # Windowed knots, verified in the render itself by the residual pass in
    # measure_plan_warps. A whole-strip "anchor" variant was tried
    # (2026-08-24) and verified WORSE: the whole strip and its windows
    # genuinely weight different parts of a seam whose offset varies along
    # its own length, and mixing the two frames of reference regressed
    # seams the plain windows had closed.
    length = (along1 - along0) * scale
    k = int(np.clip(length // max(MIN_WINDOW_PX, 1), 1, MAX_KNOTS))
    knots: list[tuple[float, float, float]] = []
    for j in range(k):
        w0 = along0 + (along1 - along0) * j / k
        w1 = along0 + (along1 - along0) * (j + 1) / k
        got = window(w0, w1)
        if got is None:
            continue
        # Positioned against the FULL seam, not the trimmed span, or the
        # measured middle would be stretched over the ends it never saw.
        centre = ((w0 + w1) / 2.0 - full0) / max(full1 - full0, 1e-6)
        knots.append((centre, got[0] / scale, got[1] / scale, got[2], got[3]))
    knots.sort()
    return knots


def pair_key(kind: str, a, b) -> tuple:
    return (field_of(a.source), field_of(b.source), kind)


def measure_seam(renderer, kind: str, a, b, tile_px: tuple[int, int],
                 rotation_deg: float, ramp_px, scale: float,
                 um_per_out_px: float, profiles: Optional[dict] = None,
                 darks: Optional[dict] = None,
                 tile_pxf: Optional[tuple] = None) -> list:
    """One seam, measured and then VERIFIED in its own corrected rendering.

    The second pass is the honesty check the first cannot give itself:
    whatever a window over- or under-measured, the residual sees it in the
    very rendering the composite will use and cancels it. Measured on
    scan_20260824_011757: single-pass corrections landed clean on most seams
    but overshot or missed on about a third; folding the residual in takes
    the after-warp disagreement to a median 0.9 um.

    Both passes live here so the during-scan worker and the stitcher produce
    the SAME knots - the stitched file must not depend on whether the seam
    happened to be measured early. The residual is judged with only this
    pair's own warp applied, which is what the pair's overlap sees: a tile's
    other edges are a whole tile away from this strip.
    """
    knots = measure_pair(renderer, kind, a, b, tile_px, rotation_deg,
                         ramp_px, scale, um_per_out_px, profiles=profiles,
                         darks=darks, tile_pxf=tile_pxf)
    if not knots:
        return knots
    tw, th = tile_pxf if tile_pxf else tile_px
    solo: dict = {}
    _apply_knots(solo, kind, a, b, knots, tw, th)
    resid = measure_pair(renderer, kind, a, b, tile_px, rotation_deg,
                         ramp_px, scale, um_per_out_px, warps=solo,
                         profiles=profiles, darks=darks, tile_pxf=tile_pxf)
    if not resid or len(resid) != len(knots):
        return knots
    lim = WARP_CLAMP_UM / max(um_per_out_px * scale, 1e-9)
    # Displacements accumulate; the sharpness and level ratios do NOT - they
    # are properties of the two renderings, already measured on the
    # unweighted strips by the first pass.
    return [(k[0], float(np.clip(k[1] + r[1], -lim, lim)),
             float(np.clip(k[2] + r[2], -lim, lim)), k[3], k[4])
            for k, r in zip(knots, resid)]


def warps_from_store(tiles, store, tile_px: tuple[int, int],
                     registered: bool = False) -> dict:
    """Warp fields for whatever seams among `tiles` the store already holds.

    No measuring: this is how a writer that runs DURING the scan picks up
    what the seam scout has finished so far. `registered`: the fields sit
    where their seams put them, and the warp only bends (bend_only).
    """
    tw, th = tile_px
    warps: dict = {}
    for kind, (a, b) in find_pairs(tiles, tw, th):
        knots = store.get(pair_key(kind, a, b))
        if knots:
            _apply_knots(warps, kind, a, b, bend_only(knots) if registered else knots, tw, th)
    return warps


def update_warps(warps: dict, applied: dict, tiles, store, tile_px: tuple[int, int],
                 registered: bool = False) -> dict:
    """warps_from_store, kept up to date in place instead of rebuilt.

    A streamed write asks before every band. Rebuilt each time, from every
    tile of every channel - and the channels of neighboring fields pair
    with each other too, nine times over the same seam - it cost 1.3 s a
    band by the end of a 10x whole slide (10,242 pairs for 1,138 seams;
    163 s of the writer's time over the scan, which left it 35 bands behind
    at the last field, 8 Oct 2026). Now one tile per field, and a seam is
    applied again only when its knots arrive or one of its fields moves
    (frozen in place by its seams): the same warps, for a few ms a band.
    `applied` remembers what each seam was applied with.
    """
    tw, th = tile_px
    first: dict = {}
    for t in tiles:
        if t.source:
            first.setdefault(field_of(t.source), t)
    for kind, (a, b) in find_pairs(list(first.values()), tw, th):
        key = pair_key(kind, a, b)
        knots = store.get(key)
        if not knots:
            continue
        sig = (id(knots), a.left, a.top, b.left, b.top)
        if applied.get(key) == sig:
            continue
        _apply_knots(warps, kind, a, b, bend_only(knots) if registered else knots, tw, th)
        applied[key] = sig
    return warps


def _apply_knots(warps: dict, kind: str, a, b, knots: list,
                 tw: int, th: int) -> None:
    frac = np.array([q[0] for q in knots])
    dxs = np.array([q[1] for q in knots])
    dys = np.array([q[2] for q in knots])
    # A ratio above 1 means tile a rendered that stretch sharper, so a keeps
    # it and b gives it up by the same factor: the two multiply to 1, leaving
    # the total weight of the overlap untouched.
    sharp = np.array([q[3] if len(q) > 3 else 1.0 for q in knots])
    # Both renderings move HALF way to each other (the geometric mean), so
    # the overlap stops disagreeing with itself without either tile's
    # interior being rescaled.
    lev = np.clip(np.array([q[4] if len(q) > 4 else 1.0 for q in knots]),
                  1.0 / LEVEL_MAX, LEVEL_MAX)
    gain_a = np.sqrt(np.maximum(1.0 / np.maximum(lev, 1e-6), 1e-6))
    gain_b = np.sqrt(np.maximum(lev, 1e-6))
    if kind == "x":
        ea, eb = "r", "l"
        band = max(2.0, tw - abs(a.left - b.left))
    else:
        ea, eb = "b", "t"
        band = max(2.0, th - abs(a.top - b.top))
    # _shift returns the NEGATIVE of b's displacement s relative to a
    # (verified on pure translations), and sampling at (l - u) draws content
    # displaced by +u. Aligning means moving a's copy by +s*g_a and b's by
    # -s*g_b - they meet at the same point because g_a + g_b = 1.
    for tile, edge, sign, sw, lg in (
            (a, ea, -1.0, sharp, gain_a),
            (b, eb, +1.0, 1.0 / np.maximum(sharp, 1e-6), gain_b)):
        fw = warps.setdefault(field_of(tile.source), FieldWarp())
        fw.edges[edge] = (frac, sign * dxs, sign * dys, band, sw, lg)


def measure_plan_warps(plan, renderer, scale: float, um_per_out_px: float,
                       store: Optional[SeamWarpStore] = None,
                       should_abort: Optional[Callable[[], bool]] = None,
                       progress: Optional[Callable[[float, str], None]] = None,
                       ) -> tuple:
    """Warp fields for every seam; ({field: FieldWarp}, stats, (ratios, kinds)).

    Seams already measured into `store` (by the during-scan worker) are
    reused; only the rest are measured now. `scale` is output pixels per
    tile pixel for the measurement renders - half the stitch resolution is
    plenty, the parabolic peak localises to ~0.3 px.
    """
    from .detail import plan_tile_size                   # noqa: PLC0415
    tw, th = plan_tile_size(plan)
    # One channel measures; every channel of the field is warped alike.
    by_channel: dict[str, list] = {}
    for t in plan.tiles:
        if t.source:
            by_channel.setdefault(t.channel, []).append(t)
    if not by_channel:
        return {}, {}, ({}, {})
    channel = max(by_channel, key=lambda n: len(by_channel[n]))
    pairs = find_pairs(by_channel[channel], tw, th)

    warps: dict[str, FieldWarp] = {}
    reused = measured = seams = 0
    mags: list[float] = []
    #每 seam also reports how much brighter one field renders the tissue
    # they share; collected here so a whole slide can be leveled at once.
    ratios: dict[tuple, float] = {}
    kinds: dict[tuple, str] = {}
    # The seams the scan did not get to are measured together, on every core:
    # each reads only its own two fields, so the answers are the same as one
    # at a time and are applied below in the same order. At 10x the fields
    # come faster than the during-scan worker can measure their large
    # overlaps, and 55 of 94 seams one by one held a finished section's
    # stitched files for 18 s (2026-10-06).
    todo = [(kind, a, b) for kind, (a, b) in pairs
            if store is None or store.get(pair_key(kind, a, b)) is None]
    if todo and progress is not None:
        progress(0.0, f"aligning {len(todo)} seam(s)")

    def _measure(job):
        if should_abort is not None and should_abort():
            return None
        kind, a, b = job
        # Measured AND verified here (measure_seam), so a seam the scan
        # already did and a seam done now are the same measurement.
        return measure_seam(renderer, kind, a, b, plan.tile_px,
                            plan.rotation_deg, plan.ramp_px, scale,
                            um_per_out_px, profiles=plan.profiles,
                            darks=plan.darks,
                            tile_pxf=getattr(plan, "tile_pxf", None))

    from .accel import parallel_map                     # noqa: PLC0415
    fresh = {pair_key(kind, a, b): knots
             for (kind, a, b), knots in zip(todo, parallel_map(_measure, todo))}
    for n, (kind, (a, b)) in enumerate(pairs):
        if should_abort is not None and should_abort():
            break
        key = pair_key(kind, a, b)
        if key in fresh:
            knots = fresh[key]
            measured += 1
            if store is not None and knots is not None:
                store.put(key, knots)
        else:
            knots = store.get(key)
            reused += 1
        if not knots:
            continue
        seams += 1
        mags.extend(float(np.hypot(q[1], q[2])) * um_per_out_px * scale
                    for q in knots)
        # Fields placed by their seams keep only the bend (bend_only) - for
        # a seam measured just now as much as for one from the scan: either
        # way its median is the knots' reading of a shift the placement has
        # already taken up from the whole overlap.
        _apply_knots(warps, kind, a, b,
                     bend_only(knots) if getattr(plan, "registered", False) else knots,
                     tw, th)
        vals = [q[4] for q in knots
                if len(q) > 4 and q[4] and np.isfinite(q[4]) and q[4] > 0]
        if vals:
            key = (field_of(a.source), field_of(b.source))
            ratios[key] = float(np.median(vals))
            kinds[key] = kind
    stats = {"pairs": len(pairs), "seams": seams, "from_scan": reused,
             "measured_now": measured,
             "median_um": round(float(np.median(mags)), 2) if mags else 0.0,
             "max_um": round(float(np.max(mags)), 2) if mags else 0.0}
    return warps, stats, (ratios, kinds)
