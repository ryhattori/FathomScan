"""Refine focus on the image itself, after the HL04 has done the coarse work.

The HL04 measures the first air-glass interface - the top of the coverslip -
and returns to a fixed offset from it. The tissue sits underneath, at a depth
that varies with how much mounting medium ended up in that spot, so a height
that is correct for the glass can still be tens of micrometers off the section.
At 5x the depth of field is only about +/-10 um, which is how a run in which
every field autofocused successfully still produced visibly soft images: the
2026-08-17 scan locked on all 67 fields, yet their heights scattered +/-15 um
around the best-fit plane and 51 um at worst.

So: let the HL04 place the stage, then sweep a short range around it, score
each frame, and settle on the peak. Because the coarse work is already done,
the sweep only has to cover a few tens of micrometers.

Nothing here touches hardware - the caller supplies `move` and `grab` - so the
search is testable against synthetic images with a known best height.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from . import accel, waits

log = logging.getLogger(__name__)

MoveFn = Callable[[float], None]
GrabFn = Callable[[], Optional[np.ndarray]]


@dataclass
class FineFocusResult:
    start_z: float
    best_z: float
    zs: list[float] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    moved: bool = False
    at_edge: bool = False
    contrast: float = 1.0
    # Set when the sweep stopped because there is nothing here to focus on,
    # as opposed to having swept and found no peak. The difference matters:
    # an empty field must NOT escalate to a wider sweep and must NOT be fed
    # back as evidence against the neighbors' prediction.
    empty: bool = False
    detail: str = ""

    @property
    def shift_um(self) -> float:
        return self.best_z - self.start_z

    def curve(self, width: int = 34) -> list[str]:
        """The sweep as text, for the log and the Test button.

        The marker goes on the sharpest sample. The height actually chosen sits
        between samples - the parabolic fit interpolates it - so it is reported
        on its own line rather than against a row it will rarely coincide with.
        """
        if not self.scores:
            return ["no measurements"]
        top = max(self.scores)
        best_i = max(range(len(self.scores)), key=self.scores.__getitem__)
        out = []
        for i, (z, s) in enumerate(zip(self.zs, self.scores)):
            bar = "#" * int(round(width * s / top)) if top > 0 else ""
            out.append(f"  {z:9.1f} um  {s:9.5f}  {bar}"
                       + (" <- best" if i == best_i else ""))
        out.append(f"  interpolated peak at {self.best_z:.1f} um "
                   f"({self.shift_um:+.1f} um from the start)")
        return out


# The frame is scored on a grid of blocks, and only the blocks that hold
# specimen count. Averaged over the whole field, a small piece of tissue is
# outvoted by the empty glass around it: the score barely moves through the
# sweep, the peak sits within noise, and the search either declines to move
# or moves to wherever glass debris happened to be sharpest.
GRID = 8
# How long after a fire-and-forget focus move a sweep frame is exposed - see
# sweep() for why 12 ms. A caller that pulses a lamp can wait it out itself
# (lead_s=0 here) and light the lamp inside it.
LEAD_S = 0.012
# Per-block contrast (sd/mean) above which a block is tissue no matter what:
# empty glass on this camera sits at 0.02-0.04, dim dense tissue at 0.10+.
GLASS_CONTRAST = 0.06

# Whether a field holds anything worth focusing on, decided from ONE frame.
#
# Empty glass and tissue differ in a way that needs no calibration at all:
# shot noise is INDEPENDENT between neighboring pixels, while anything real is
# smooth across them. Take first differences along a row; for pure white noise
# adjacent differences share a pixel and so anti-correlate at exactly -0.5,
# while for smooth structure they correlate positively. The sign alone tells
# them apart.
#
# Three earlier attempts are recorded so they are not retried:
#
#   sd/mean per block   rises as signal FALLS, so a dim empty field scores like
#                       a structured one. Measured on this slide, empty glass
#                       reads 0.10-0.23 on sd/mean, above the 0.06
#                       GLASS_CONTRAST used elsewhere - it cannot separate them.
#   max/median block    assumes tissue is PATCHY. A field uniformly covered in
#                       tissue has max ~ median and is called empty - the
#                       dangerous direction, a real field left unfocused.
#   excess over Poisson depends on the camera's gain and black level. Any frame
#                       whose offset is not 255 - synthetic data, another
#                       camera, a different gain - collapses, and dim
#                       defocused tissue sat right on the hole.
#
# Measured: tissue +0.61 to +0.93 across every defocus tried, including a field
# that is 94% glass with tissue in one corner; glass, pure Poisson noise and a
# flat field all -0.45 to -0.50. The threshold sits well above the noise side
# because the error is one-sided - calling tissue "empty" leaves a real field
# unfocused, while calling empty "tissue" merely costs a sweep.
SPECIMEN_SMOOTHNESS = 0.15


def specimen_smoothness(frame: np.ndarray, grid: int = GRID, bin_px: int = 1) -> float:
    """How smooth the most structured BLOCK is. -0.5 is pure noise, +1 smooth.

    Per block, not whole-frame, and that is deliberate: a field can be glass
    everywhere but one corner - the sparse-tissue case the mask already
    protects against - and a whole-frame figure lets the glass outvote the
    tissue and declare the field empty.

    `bin_px` averages bin_px x bin_px pixels first. The test asks whether
    neighboring PIXELS share structure, and what a pixel spans depends on the
    objective: a nucleus is 3-5 px at 4x but ~12 px at 10x, where its
    pixel-to-pixel steps sink under shot noise. On a brain section at 10x
    (2026-10-06, 0.68 um/px) 7-12 of 55 fields of solid tissue - thalamus,
    striatum - read as noise and were declared empty; averaged 2 x 2 first,
    1 was. Averaging white noise leaves it white noise (-0.5), so glass still
    reads as glass.
    """
    a = np.asarray(frame, dtype=np.float32)
    n = max(1, int(bin_px))
    if n > 1 and a.ndim == 2 and a.shape[0] >= n and a.shape[1] >= n:
        h, w = (a.shape[0] // n) * n, (a.shape[1] // n) * n
        a = a[:h, :w].reshape(h // n, n, w // n, n).mean(axis=(1, 3))
    if a.ndim != 2 or a.shape[1] < 2 * grid + 2 or a.shape[0] < grid:
        return 1.0                        # cannot tell: treat as specimen
    d = np.diff(a, axis=1)
    n = (d.shape[1] // grid) * grid
    if n < grid + 1:
        return 1.0
    x = _blocks(d[:, :n - 1], grid)
    y = _blocks(d[:, 1:n], grid)
    xc = x - x.mean(axis=(2, 3), keepdims=True)
    yc = y - y.mean(axis=(2, 3), keepdims=True)
    num = (xc * yc).sum(axis=(2, 3))
    den = np.sqrt((xc * xc).sum(axis=(2, 3)) * (yc * yc).sum(axis=(2, 3)))
    corr = np.where(den > 0, num / np.maximum(den, 1e-12), -0.5)
    return float(np.nanmax(corr))


def has_specimen(frame: np.ndarray,
                 threshold: float = SPECIMEN_SMOOTHNESS, bin_px: int = 1) -> bool:
    """Whether a frame holds anything worth focusing on.

    Judged on one frame and still valid while badly out of focus - which is
    the point, since it decides whether to sweep at all.
    """
    return specimen_smoothness(frame, bin_px=bin_px) >= threshold


class _SpecimenChecks:
    """specimen_smoothness of each sweep frame, computed on the sweep's worker.

    The check needs the raw frame and costs ~32 ms at bin 2; done inline it
    held every sweep step before its next move. Here it runs while the next
    frame moves and exposes. `seen()` answers from what is finished whenever
    that settles it - one frame showing specimen is enough - and waits for
    the rest only when nothing finished so far has.
    """

    def __init__(self, pool: ThreadPoolExecutor, bin_px: int = 1) -> None:
        self._pool = pool
        self._bin = max(1, int(bin_px))
        self._pending: list = []
        self._seen = False

    def _measure(self, z: float, frame: np.ndarray) -> float:
        smooth = specimen_smoothness(frame, bin_px=self._bin)
        # Log the evidence, not just the verdict. "nothing to focus on in this
        # field" is indistinguishable, from the outside, between a genuinely
        # empty field and this detector wrongly rejecting a real one - and
        # telling those apart by argument wastes an instrument session.
        log.debug("  %.1f um  smoothness %+.3f  (specimen at >= %+.2f)%s",
                  z, smooth, SPECIMEN_SMOOTHNESS,
                  "  <- specimen" if smooth >= SPECIMEN_SMOOTHNESS else "")
        return smooth

    def close(self) -> None:
        self._pool.shutdown(wait=False)

    def submit(self, z: float, frame: np.ndarray) -> None:
        self._pending.append((z, self._pool.submit(self._measure, z, frame)))

    def seen(self, wait: bool = True) -> bool:
        """Whether any frame so far holds specimen."""
        if self._seen:
            return True
        for _z, fut in self._pending:
            if fut.done() and fut.result() >= SPECIMEN_SMOOTHNESS:
                self._seen = True
                return True
        if wait:
            for _z, fut in self._pending:
                if fut.result() >= SPECIMEN_SMOOTHNESS:
                    self._seen = True
                    return True
        return False

    def values(self) -> list[tuple[float, float]]:
        """(z, smoothness) for every frame checked, waiting for all of them."""
        return [(z, fut.result()) for z, fut in self._pending]


def _blocks(a: np.ndarray, grid: int = GRID) -> np.ndarray:
    """Reshape a frame into (grid, grid, bh, bw) blocks, trimming any remainder."""
    h, w = a.shape
    bh, bw = max(h // grid, 1), max(w // grid, 1)
    a = a[:bh * grid, :bw * grid]
    return a.reshape(grid, bh, grid, bw).swapaxes(1, 2)


def specimen_mask(frame: np.ndarray, grid: int = GRID) -> np.ndarray:
    """(grid, grid) booleans: which blocks contain specimen rather than glass.

    Judged on how much STRUCTURE a block has relative to its brightness, so
    a dim block of real tissue counts and a bright, uniform block of glass
    does not. The threshold sits well above the noise floor of an empty block
    and well below any block with tissue in it.
    """
    a = np.asarray(frame, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError(f"expected a 2-D frame, got shape {a.shape}")
    b = _blocks(a, grid)
    mean = b.mean(axis=(2, 3))
    sd = b.std(axis=(2, 3))
    contrast = sd / np.maximum(mean, 1.0)

    # Empty glass is close to uniform - shot noise leaves it a few percent of
    # contrast at most - while any block with tissue in it is far above that.
    # So the split is between a tight cluster of low values and everything
    # else. It must NOT be purely relative to the field's own floor: on a
    # field that is tissue edge to edge the floor is itself tissue, and
    # "several times the floor" then selects one or two noisy blocks and
    # throws the rest of a perfectly good field away.
    lo = float(np.percentile(contrast, 25))
    # The top of the distribution against its floor - the top few blocks, not
    # the 75th percentile, because tissue may occupy only a corner and then
    # the 75th percentile is still glass.
    top = float(np.percentile(contrast, 95))
    if top < 3.0 * max(lo, 1e-6):
        # No bimodality: the field is uniformly full or uniformly empty.
        # Either way every block votes, and the caller's contrast test tells
        # a full field from an empty one.
        return np.ones_like(contrast, dtype=bool)
    # Glass is shot noise: a few percent of contrast at most, and dim. Any
    # block above GLASS_CONTRAST is tissue whatever the top blocks look like.
    # Without this absolute floor a dense, uniform field with one bright
    # feature (a striatum under a blown-out blob) counted only the blob's
    # blocks - 15 of 64, at a different height from the rest - and the sweep
    # measured a flat curve at the wrong place and declined to move. Those
    # tiles were the soft row in the mosaic.
    mask = contrast > max(min(2.5 * lo, GLASS_CONTRAST), 0.02)
    if mask.sum() < 2:
        return np.ones_like(contrast, dtype=bool)
    return mask


_energy_kernel = None
_energy_failed = False


def _compiled_energy():
    """_focus_kernel.gradient_energy, or None where numba is unavailable."""
    global _energy_kernel, _energy_failed
    if _energy_kernel is None and not _energy_failed:
        try:
            from ._focus_kernel import gradient_energy       # noqa: PLC0415
            _energy_kernel = gradient_energy
        except Exception as exc:                            # noqa: BLE001
            _energy_failed = True
            log.info("compiled focus score unavailable (%s) - numpy instead", exc)
    return _energy_kernel


def warm_compiled() -> bool:
    """Compile (or load the cached) focus kernel now, off any hot path - on
    the start-up thread that warms the renderer's - so a scan's first focus
    frame does not wait for it."""
    kernel = _compiled_energy()
    if kernel is None:
        return False
    try:
        kernel(np.ones((4, 4), np.float32), np.empty((4, 4), np.float32))
        return True
    except Exception as exc:                                # noqa: BLE001
        log.debug("warming the focus kernel failed: %s", exc)
        return False


def _gradient_energy(a: np.ndarray) -> np.ndarray:
    """gx*gx + gy*gy, exactly as np.gradient would give it, over several cores.

    Focus scoring runs once per sweep step, on a full 12-megapixel frame, and
    was 105 ms of the 153 ms each step spent being scored - `np.gradient`
    materialises TWO full-size arrays and the squaring makes a third, so a
    single score moved 144 MB through memory.

    Bit-identical, not approximately so: the frame is split into row bands with
    a one-row halo, which is exactly what a central difference needs, and the
    true first and last rows still get the one-sided difference np.gradient
    gives them. The focus metric is not something to change quietly - a peak
    that moves because the arithmetic changed would be indistinguishable from
    a peak that moved because the focus did.
    """
    kernel = _compiled_energy()
    if (kernel is not None and a.ndim == 2 and a.dtype == np.float32
            and a.shape[0] >= 2 and a.shape[1] >= 2):
        try:
            # The same bits, in one pass (_focus_kernel; 0.8 against 7 ms on
            # a 20x focus frame, 2026-10-08).
            return kernel(np.ascontiguousarray(a), np.empty(a.shape, np.float32))
        except Exception as exc:                            # noqa: BLE001
            log.debug("compiled focus score failed (%s) - numpy instead", exc)
    rows = a.shape[0]
    workers = accel.device().workers
    bands = max(1, min(workers, rows // 256))
    if bands < 2:
        gy, gx = np.gradient(a)
        return gx * gx + gy * gy

    step = (rows + bands - 1) // bands
    spans = [(lo, min(rows, lo + step)) for lo in range(0, rows, step)]

    def one(span):
        lo, hi = span
        top = max(0, lo - 1)
        bottom = min(rows, hi + 1)
        gy, gx = np.gradient(a[top:bottom])
        off = lo - top
        gy = gy[off:off + (hi - lo)]
        gx = gx[off:off + (hi - lo)]
        return gx * gx + gy * gy

    return np.concatenate(accel.parallel_map(one, spans), axis=0)


def _score_tables(frame: np.ndarray) -> tuple:
    """Everything sharpness() needs from a frame, before any mask is chosen.

    The per-block energy and brightness tables do not depend on the mask, and
    they are the expensive part - the gradient over the whole frame. Computed
    per frame on a worker DURING the sweep (while the next frame is still
    exposing), they turn the after-the-loop scoring pass from ~250 ms of
    serial work into a dictionary lookup. sharpness_from_tables() then applies
    any mask to the same numbers sharpness() would have computed, so the
    result is bit-identical to scoring the frame directly.
    """
    a = np.asarray(frame, dtype=np.float32)
    energy = _gradient_energy(a)
    eb = _blocks(energy, GRID).mean(axis=(2, 3))
    mb = _blocks(a, GRID).mean(axis=(2, 3))
    return eb, mb, float(a.mean())


def _pooled(eb: np.ndarray, mb: np.ndarray, mask: np.ndarray) -> float:
    """Gradient energy pooled over the masked blocks, normalised ONCE by their
    mean brightness squared.

    Until 2026-09-30 each block was normalised by its OWN brightness and the
    field scored by the median block, so a bright block and a dim one voted
    equally. On a tissue edge most masked blocks are dim - 3,700-4,600
    counts against 6,000-14,000 for the section itself - and their energy
    barely moves through focus (1.7-2.4x, against 6-14x for real tissue),
    peaking ~33 um above the section, where faint structure in another layer
    sits. The median was one of those blocks, so FathomScan settled 20-40 um
    off at a fifth of a brain slide's fields, the same height every run, and
    a sweep's verify could not pull it back: saved frames show the section's
    nuclei sharp only at the plane every standard focus measure agreed on.
    Pooled, a block counts in proportion to the structure it holds. On saved
    stacks of all 108 fields of that slide (stacks15, analysis/
    focus_score_eval.py) the score's own peak moved from 79 % to 100 % of
    fields within the depth of field of the plane four standard measures
    (Brenner, normalised variance, Tenengrad, Laplacian) agree on, and
    FathomScan's real sweep code run against those frames from 74-83 % to
    98-99 %. Its peak-to-baseline contrast stays on the same scale (median
    1.79 against 1.66 for the full sweep), so STRONG_PEAK and the min_contrast
    gates keep their meaning.
    """
    sel = mask & (mb > 0)
    if not sel.any():
        return 0.0
    m = float(mb[sel].mean())
    return float(eb[sel].mean()) / (m * m) if m > 0 else 0.0


def sharpness_from_tables(tables: tuple, mask: np.ndarray) -> float:
    """sharpness() from precomputed tables - the same arithmetic exactly."""
    eb, mb, _mean = tables
    return _pooled(eb, mb, mask)


# A block holding more than this share of the masked field's gradient energy,
# in the frame the mask is chosen on, is set aside for the sweep: pooled, one
# anomalous block (a fiber, a reflection, debris on the coverslip) could
# otherwise decide the field's focus alone - the reason the per-block median
# existed. A section's own blocks share the energy far more evenly.
DOMINANT_BLOCK_SHARE = 0.4


def sweep_mask(frame: np.ndarray, tables: tuple) -> np.ndarray:
    """The blocks a sweep scores: specimen_mask() of its sharpest-looking
    frame, less any single block that would dominate the pooled score."""
    mask = specimen_mask(frame)
    eb = tables[0]
    if mask.sum() >= 4:
        energy = np.where(mask, eb, 0.0)
        total = float(energy.sum())
        if total > 0:
            i = np.unravel_index(int(np.argmax(energy)), energy.shape)
            if energy[i] / total > DOMINANT_BLOCK_SHARE:
                mask = mask.copy()
                mask[i] = False
    return mask


def sharpness(frame: np.ndarray, crop: float = 0.5,
              mask: Optional[np.ndarray] = None) -> float:
    """Gradient energy over the specimen, normalised for brightness.

    `crop` is kept for callers that pass it and is no longer used to select
    the region: the specimen may sit anywhere in the frame, and a central
    crop threw away tissue in a corner. `mask` selects the blocks to score
    (see specimen_mask); it is computed once per sweep at the sharpest-looking
    frame and reused, so every step is judged on the SAME pixels - a mask
    recomputed per frame would shift with the blur and bias the peak.
    """
    if frame is None or frame.size == 0:
        return 0.0
    a = np.asarray(frame, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError(f"expected a 2-D frame, got shape {a.shape}")
    energy = _gradient_energy(a)
    if mask is None:
        mask = specimen_mask(a)
    eb = _blocks(energy, mask.shape[0]).mean(axis=(2, 3))
    mb = _blocks(a, mask.shape[0]).mean(axis=(2, 3))
    return _pooled(eb, mb, mask)


def _reduce(frame: np.ndarray, target: int = 1024) -> np.ndarray:
    """Cheap subsample so a sweep's frames can be held for one joint pass.

    Focus judgment survives a 4x stride: what defocus destroys is fine
    structure across many pixels, not single-pixel detail, and the mask and
    scores are relative measures within one sweep. Kept float32 to avoid
    holding uint16 copies that then get promoted anyway.
    """
    a = np.asarray(frame)
    if a.ndim != 2:
        raise ValueError(f"expected a 2-D frame, got shape {a.shape}")
    step = max(1, max(a.shape) // target)
    return a[::step, ::step].astype(np.float32)


def parabolic_peak(zs: list[float], scores: list[float], i: int) -> float:
    """Sub-step peak from the best sample and its two neighbors.

    The sweep step is coarser than the precision the stage can deliver, so
    fitting the local curvature recovers a better height than simply taking the
    best sample. Falls back to that sample where the three points are not
    concave.
    """
    if i <= 0 or i >= len(zs) - 1:
        return zs[i]
    y0, y1, y2 = scores[i - 1], scores[i], scores[i + 1]
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-12:
        return zs[i]
    offset = 0.5 * (y0 - y2) / denom
    if not np.isfinite(offset):
        return zs[i]
    step = zs[i + 1] - zs[i]
    return zs[i] + max(-1.0, min(1.0, offset)) * step


def sweep_lazy(
    move: MoveFn,
    grab: GrabFn,
    centre_z: float,
    step_um: float = 15.0,
    max_extensions: int = 2,
    settle_s: float = 0.03,
    min_contrast: float = 1.06,
    limits: Optional[tuple[float, float]] = None,
    should_abort: Optional[Callable[[], bool]] = None,
    move_nowait: Optional[MoveFn] = None,
    lead_s: float = LEAD_S,
    early_empty: bool = False,
    at_centre: bool = False,
    specimen_bin: int = 1,
    grab_then: Optional[Callable[[float], Optional[np.ndarray]]] = None,
) -> FineFocusResult:
    """The verify sweep, evaluated lazily: pay for range only when needed.

    The fixed five-sample sweep buys +/-30 um of capture range up front, yet
    its answer only ever comes from the best sample and its two neighbors -
    parabolic_peak() reads nothing else. So: probe center and center +/- step,
    and only when the best sample sits on an END - meaning the peak may lie
    outside - extend one further step on that side, up to `max_extensions`.
    A prediction that was right costs 3 frames; one that was off by a step
    costs 4; the worst case matches the old sweep's 5 with the same +/-30
    coverage, and a peak still on the end after that reports at_edge exactly
    as the fixed sweep would.

    `min_contrast` is lower than the wide sweep's 1.15 on purpose: three
    points spanning +/-15 um sit high on the sharpness curve, where the
    genuine peak-to-edge ratio is only ~1.1-1.2. Emptiness is not judged by
    contrast here anyway - has_specimen() sees every frame, and any field it
    never fires on is declared empty just as in sweep().

    `at_centre`: the caller has already put the axis at `centre_z` and waited
    for it, so the first probe needs neither a move nor the lead.

    `grab_then(z)`, with `move_nowait`: grab, and once the exposure is over
    send the focus to z without waiting - used whenever the next height is
    already known, so that move and its lead run inside this frame's readout
    (~22 ms at 20x) instead of after it, and the frame at z needs neither.
    The first three heights are fixed in advance; the extensions are not.
    """
    zmin, zmax = (limits if limits is not None
                  else (centre_z - 1e9, centre_z + 1e9))

    scorer = ThreadPoolExecutor(max_workers=1)
    zs: list[float] = []
    tables: list = []
    frames: list[np.ndarray] = []
    # Its own worker: on the scorer's, a check queued ahead of a table held the
    # decision that waits on the tables (2026-10-03).
    checks = _SpecimenChecks(ThreadPoolExecutor(max_workers=1), specimen_bin)

    sent: list = [None]                         # a height grab_then already sent

    def clamp(z: float) -> float:
        return max(zmin, min(zmax, z))

    def probe(z: float, then: Optional[float] = None) -> bool:
        z = clamp(z)
        if any(abs(z - q) < 1e-6 for q in zs):
            return False
        if should_abort is not None and should_abort():
            return False
        pre, sent[0] = sent[0], None
        if at_centre and not zs and z == centre_z:
            pass                                # already standing there
        elif pre is not None and abs(pre - z) < 1e-9:
            pass                                # sent during the last readout
        elif move_nowait is not None:
            move_nowait(z)
            if lead_s:
                waits.sleep(lead_s)
        else:
            move(z)
            if settle_s:
                waits.sleep(settle_s)
        nxt = None if then is None else clamp(then)
        if (nxt is not None and grab_then is not None and move_nowait is not None
                and abs(nxt - z) > 1e-6 and not any(abs(nxt - q) < 1e-6 for q in zs)):
            frame = grab_then(nxt)
            sent[0] = nxt
        else:
            frame = grab()
        if frame is None:
            return False
        reduced = _reduce(frame)
        zs.append(z)
        frames.append(reduced)
        # The table first: the decision after the last frame needs it, and on
        # the one worker a check queued ahead of it (~32 ms on a binned frame)
        # held that decision back - most of the 44 ms between a verify's last
        # frame and its move to the peak (2026-10-03 timeline).
        tables.append(scorer.submit(_score_tables, reduced))
        # Asked of the raw frame, on the worker, while the next frame moves and
        # exposes - and only while it can still change anything: one frame
        # showing specimen settles it for the sweep.
        if not checks.seen(wait=False):
            checks.submit(z, frame)
        return True

    first = (centre_z, centre_z - step_um, centre_z + step_um)
    for i, z in enumerate(first):
        probe(z, then=first[i + 1] if i + 1 < len(first) else None)
        # A gap between sections, caught in two frames instead of up to five.
        # `early_empty` is only passed for VERIFY sweeps, which are centered on
        # a prediction - so "no specimen at the predicted height nor a step
        # below it" is a gap, not a badly-started sweep. The stakes of a
        # false empty are also low there: the field is imaged at the
        # predicted height, which for a trusted surface is in focus anyway,
        # and an empty verdict neither builds nor breaks the model's trust.
        if (early_empty and i == 1 and len(zs) >= 2 and not checks.seen()
                and not (should_abort is not None and should_abort())):
            scorer.shutdown(wait=False)
            checks.close()
            move(centre_z)
            return FineFocusResult(
                start_z=centre_z, best_z=centre_z, zs=zs, scores=[],
                detail="nothing to focus on in this field (two frames at the "
                       "predicted height)", empty=True)
    if len(zs) < 3:
        scorer.shutdown(wait=False)
        checks.close()
        move(centre_z)
        return FineFocusResult(start_z=centre_z, best_z=centre_z, zs=zs,
                               scores=[],
                               detail="too few frames to judge focus")

    def order():
        return sorted(range(len(zs)), key=zs.__getitem__)

    def best_index(scores):
        return max(range(len(scores)), key=scores.__getitem__)

    ones = np.ones((GRID, GRID), bool)
    done = [f.result() for f in tables]
    rough = [sharpness_from_tables(t, ones) for t in done]
    extensions = 0
    # Extensions chase a PEAK past the window's edge. With no specimen seen in
    # any frame there is no peak to chase - the "edge" is where the noise
    # happened to be largest - and a gap tile was paying up to two extra
    # frames following it before being declared empty anyway.
    while extensions < max_extensions and checks.seen():
        idx = order()
        ordered_rough = [rough[i] for i in idx]
        b = best_index(ordered_rough)
        if 0 < b < len(idx) - 1:
            break                            # the peak is bracketed
        side = -1.0 if b == 0 else 1.0
        edge_z = zs[idx[0 if b == 0 else -1]]
        if not probe(edge_z + side * step_um):
            break
        rough.append(sharpness_from_tables(tables[-1].result(), ones))
        extensions += 1
    seen_specimen = checks.seen()
    smoothness = checks.values() if not seen_specimen else []
    scorer.shutdown(wait=False)
    checks.close()

    if not seen_specimen:
        move(centre_z)
        # Say HOW empty, and over what range. -0.5 is pure noise, so a sweep
        # that peaked at -0.45 really did see bare glass, while one that got
        # close to the threshold was a near miss and the threshold is the
        # thing to question. Without this the message is unfalsifiable.
        detail = "nothing to focus on in this field"
        if smoothness:
            best_z, best_s = max(smoothness, key=lambda p: p[1])
            detail += (f" (smoothness peaked at {best_s:+.2f} at {best_z:.1f} um, "
                       f"needs {SPECIMEN_SMOOTHNESS:+.2f}; "
                       f"swept {min(z for z, _ in smoothness):.1f}"
                       f"-{max(z for z, _ in smoothness):.1f} um)")
        return FineFocusResult(start_z=centre_z, best_z=centre_z, zs=zs,
                               scores=[], detail=detail, empty=True)

    idx = order()
    szs = [zs[i] for i in idx]
    sharpest = idx[best_index([rough[i] for i in idx])]
    mask = sweep_mask(frames[sharpest], tables[sharpest].result())
    tabs = [tables[i].result() for i in idx]
    scores = [sharpness_from_tables(t, mask) for t in tabs]
    frames.clear()

    best_i = best_index(scores)
    at_edge = best_i in (0, len(scores) - 1)
    contrast = max(scores) / max(min(scores), 1e-18)
    if at_edge or contrast < min_contrast:
        move(centre_z)
        why = ("sharpness still rising at the edge of the lazy sweep - "
               "peak outside it" if at_edge else
               f"sharpness varies only {contrast:.2f}x across the lazy sweep "
               f"(needs {min_contrast:.2f}x)")
        return FineFocusResult(start_z=centre_z, best_z=centre_z, zs=szs,
                               scores=scores, moved=False, at_edge=at_edge,
                               contrast=contrast, detail=why)

    best_z = parabolic_peak(szs, scores, best_i)
    if limits is not None:
        best_z = max(limits[0], min(limits[1], best_z))
    if move_nowait is not None:
        move_nowait(best_z)
    else:
        move(best_z)
    return FineFocusResult(
        start_z=centre_z, best_z=best_z, zs=szs, scores=scores, moved=True,
        at_edge=False, contrast=contrast,
        detail=(f"lazy sweep: peak {contrast:.2f}x, moved "
                f"{best_z - centre_z:+.1f} um, "
                f"{len(szs)} frame(s), {extensions} extension(s)"))


def sweep(
    move: MoveFn,
    grab: GrabFn,
    centre_z: float,
    span_um: float = 60.0,
    steps: int = 7,
    settle_s: float = 0.015,
    min_contrast: float = 1.15,
    crop: float = 0.5,
    limits: Optional[tuple[float, float]] = None,
    should_abort: Optional[Callable[[], bool]] = None,
    move_nowait: Optional[MoveFn] = None,
    lead_s: float = LEAD_S,
    specimen_bin: int = 1,
    grab_then: Optional[Callable[[float], Optional[np.ndarray]]] = None,
) -> FineFocusResult:
    """Step through `span_um` about `centre_z` and settle on the sharpest frame.

    `grab_then` (with `move_nowait`), as in sweep_lazy: every height here is
    known in advance, so each frame's readout carries the move to the next.

    Returns to `centre_z` and reports `moved=False` when the sweep is flat -
    an empty field of bare glass has nothing to focus on, and its sharpness
    curve is noise, so following its peak would make matters worse rather than
    better.
    """
    # `settle_s` is a pause on TOP of the focus axis having reported itself
    # idle, and the focus axis is quick: a 13 um sweep step completes in 96 ms
    # including its own settle, and servo retuning changed that by nothing
    # (measured 2026-08-20 - unlike XY, the focus axis was never the problem).
    # Halved rather than dropped, for the same reason as the XY settle: the
    # encoder cannot see the frame.
    if steps < 3:
        raise ValueError(f"need at least 3 steps to find a peak, got {steps}")
    if span_um <= 0:
        raise ValueError(f"span must be positive, got {span_um}")

    zs = [centre_z - span_um / 2.0 + i * span_um / (steps - 1) for i in range(steps)]
    if limits is not None:
        low, high = limits
        zs = [z for z in zs if low <= z <= high]
        if len(zs) < 3:
            return FineFocusResult(
                start_z=centre_z, best_z=centre_z,
                detail=f"sweep does not fit inside the focus travel {low:.0f}-{high:.0f} um")

    measured_z: list[float] = []
    frames: list[np.ndarray] = []
    # Block tables for each frame, computed on this worker while the NEXT
    # frame is exposing - the scoring pass after the loop then costs nothing.
    scorer = ThreadPoolExecutor(max_workers=1)
    table_futures: list = []
    # Its own worker: on the scorer's, a check queued ahead of a table held the
    # decision that waits on the tables (2026-10-03).
    checks = _SpecimenChecks(ThreadPoolExecutor(max_workers=1), specimen_bin)
    sent = None                                 # the height grab_then already sent
    for i, z in enumerate(zs):
        if should_abort is not None and should_abort():
            break
        if sent is not None and abs(sent - z) < 1e-9:
            pass                                # sent during the last readout
        elif move_nowait is not None:
            # Command the move and expose THROUGH it rather than waiting for
            # the axis to report idle. The focus axis spends ~78 ms per step
            # of which only ~10 ms is motion - the rest is the controller
            # satisfying its settle criterion, which this measurement does not
            # need: smearing a frame over 15 um of Z was measured to leave the
            # peak exactly where it was and the curve's contrast unchanged,
            # because the curve is ~60 um wide and the smear is symmetric.
            #
            # `lead_s` lets the motion itself finish, so what the shutter sees
            # is the settle, not the travel. Validated at three tissue
            # positions, three repeats: peak differs from a settled sweep by
            # mean 0.4 um and worst 4.2 um, against a noise floor of 1.0 um
            # mean and 8.4 um worst between two SETTLED sweeps of the same
            # field. Indistinguishable, for 439 ms a swept field.
            #
            # SWEPT for the shortest safe value, 2026-08-23, and 12 ms stays.
            # Unlike the XY settle - where exposing at 0 ms costs 10% sharpness
            # - focus settling does not blur AT ALL: sharpness was flat within
            # 0.5% from 0 to 120 ms of lead, at both a 15 um sweep step and a
            # 60 um hop. It cannot blur: residual Z ringing is sub-micron
            # against a ~11-20 um depth of field, while XY ringing smears the
            # image laterally where nothing hides it.
            #
            # Peak fidelity, the thing actually worth protecting - settled
            # reference and lead sweep run as interleaved PAIRS so
            # photobleaching hits both:
            #
            #     settled vs settled   mean 0.13 um, worst 0.18   <- floor
            #     lead  0 ms           mean 1.02 um, worst 1.10
            #     lead  4 ms           mean 0.39 um, worst 0.48
            #     lead  8 ms           mean 0.71 um, worst 1.37
            #     lead 12 ms           mean 1.49 um, worst 2.16
            #
            # Every lead agrees with a settled sweep to 1-2 um, a tenth of the
            # depth of field. But the ordering is NOT monotonic - 12 ms scores
            # worst and 4 ms best - so lead time is not what these differences
            # measure; drift and bleaching across the ~30 sweeps are. A signal
            # that will not order itself is not a signal to tune on. Cutting to
            # 4 ms would save ~8 ms x ~500 sweep frames = 4 s a slide, or
            # 0.018 s a field: not worth touching a focus parameter for.
            move_nowait(z)
            if lead_s:
                waits.sleep(lead_s)
        else:
            move(z)
            if settle_s:
                waits.sleep(settle_s)
        sent = None
        if grab_then is not None and move_nowait is not None and i + 1 < len(zs):
            frame = grab_then(zs[i + 1])
            sent = zs[i + 1]
        else:
            frame = grab()
        if frame is None:
            continue
        # Asked of every frame, on the RAW pixels before reduction, and
        # never acted on until the whole sweep is in. One badly defocused
        # frame of real tissue looks exactly like empty glass - blur smooths
        # the structure away and leaves the noise - so bailing on the first
        # frame would skip focusing a field that merely started far from its
        # peak. That is the "whole column came out soft" failure. On the
        # worker, like the tables: nothing here waits for it.
        measured_z.append(z)
        # Reduced right away, before the next frame arrives: at 12 MP a full
        # sweep held in memory would be a quarter of a gigabyte for nothing.
        reduced = _reduce(frame)
        frames.append(reduced)
        # The table ahead of the check on the one worker: the decision after
        # the last frame waits on the tables, not on a check (2026-10-03).
        table_futures.append(scorer.submit(_score_tables, reduced))
        if not checks.seen(wait=False):
            checks.submit(z, frame)

    if len(frames) < 3:
        scorer.shutdown(wait=False)
        checks.close()
        move(centre_z)
        return FineFocusResult(start_z=centre_z, best_z=centre_z,
                               zs=measured_z, scores=[],
                               detail="too few frames to judge focus")

    if not checks.seen():
        # Nothing to focus on at ANY height in the sweep - a gap between
        # sections rather than a field that happened to start out of focus.
        # Worth saying so explicitly: it stops the caller widening the sweep
        # to look harder, and stops the result being fed back as evidence
        # against the neighbors' prediction.
        scorer.shutdown(wait=False)
        checks.close()
        move(centre_z)
        return FineFocusResult(start_z=centre_z, best_z=centre_z,
                               zs=measured_z, scores=[],
                               detail="nothing to focus on in this field",
                               empty=True)

    # Where the specimen is, decided ONCE from the frame that looks sharpest
    # on a whole-field score, and then held fixed for every frame in the
    # sweep. Choosing the mask per frame would let it wander with the blur -
    # defocused tissue reads as lower contrast and drops out - and the peak
    # would be biased towards whichever frame kept the most blocks.
    tables = [f.result() for f in table_futures]
    scorer.shutdown(wait=False)
    checks.close()
    ones = np.ones((GRID, GRID), bool)
    rough = [sharpness_from_tables(t, ones) for t in tables]
    sharpest = int(np.argmax(rough))
    mask = sweep_mask(frames[sharpest], tables[sharpest])
    scores = [sharpness_from_tables(t, mask) for t in tables]
    frames.clear()

    best_i = int(np.argmax(scores))
    top = scores[best_i]
    baseline = float(np.median(scores))
    contrast = top / baseline if baseline > 0 else 1.0
    at_edge = best_i in (0, len(scores) - 1)

    if contrast < min_contrast:
        move(centre_z)
        if at_edge:
            # Flat AND rising towards an edge is the signature of a sweep that
            # sits entirely on one side of focus, not of an empty field. Say
            # so, and let the caller escalate on at_edge.
            why = (f"sharpness varies only {contrast:.2f}x and is still rising "
                   f"at the edge of the sweep - focus is probably outside it; "
                   f"consider a wider span. Keeping the autofocus height")
        else:
            why = (f"sharpness varies only {contrast:.2f}x across the sweep "
                   f"(needs {min_contrast:.2f}x) - nothing to focus on here, "
                   f"keeping the autofocus height")
        return FineFocusResult(
            start_z=centre_z, best_z=centre_z, zs=measured_z, scores=scores,
            moved=False, at_edge=at_edge, contrast=contrast, detail=why)

    best_z = parabolic_peak(measured_z, scores, best_i)
    if limits is not None:
        best_z = max(limits[0], min(limits[1], best_z))
    if move_nowait is not None:
        # Command the final move and let the CALLER absorb the settle: the
        # scan restores full camera resolution right after this returns, which
        # is ~90 ms of camera-only work the focus axis can settle under. The
        # caller is responsible for waiting on the axis before any capture.
        move_nowait(best_z)
    else:
        move(best_z)

    detail = f"peak {contrast:.2f}x above baseline, moved {best_z - centre_z:+.1f} um"
    if at_edge:
        detail += " (peak at the edge of the sweep - consider a wider span)"
    return FineFocusResult(start_z=centre_z, best_z=best_z, zs=measured_z,
                           scores=scores, moved=True, at_edge=at_edge,
                           contrast=contrast, detail=detail)
