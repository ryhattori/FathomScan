"""Measure the stage-to-image geometry from a finished scan.

Adjacent tiles overlap, so correlating them says exactly how stage motion maps
onto image motion - which settles by measurement what is otherwise guessed at:

  * whether the field of view is right (the implied micrometers per pixel)
  * which way round each axis runs (which Flip box to tick)
  * whether the camera sits square to the stage (rotation)

Two traps this exists to avoid. Every tile carries the same vignetting and
illumination profile, which correlates far more strongly than the specimen
does; without high-pass filtering first, the answer is a confident zero shift
on every pair. And a one-step shift is larger than half the image, so a plain
(circular) correlation reports it wrapped - 3253 px in a 4096-wide image comes
back as -843, which reads like a completely different answer. Unwrapping
against the shift one *expects* would beg the question, since a wrong field of
view is one of the things being tested for, so the correlation is done
zero-padded and linear, where no wrap can arise. That needs the score divided
by the overlap area, or the diminishing overlap at large shifts biases every
answer towards zero.

No Qt and no hardware here: it reads a scan folder, so it is testable against
synthetic tiles cut from a known image with a known transform.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

DEFAULT_DOWNSAMPLE = 4
# Below this correlation peak the pair is featureless - bare glass, or a field
# the section missed - and its answer is noise.
MIN_PEAK = 0.10
# The sub-pixel refinement needs enough overlap to correlate, and a correction
# beyond a few pixels means it and the coarse pass found different peaks.
MIN_REFINE_PX = 64
MAX_REFINE_PX = float(DEFAULT_DOWNSAMPLE)


@dataclass
class AxisResult:
    axis: str
    stage_move_um: float = 0.0
    along_px: float = 0.0
    across_px: float = 0.0
    um_per_px: Optional[float] = None
    rotation_deg: Optional[float] = None
    flip: Optional[bool] = None
    n_pairs: int = 0
    spread_px: float = 0.0

    @property
    def measured(self) -> bool:
        return self.n_pairs > 0 and self.um_per_px is not None


@dataclass
class GeometryReport:
    folder: Path
    channel: str = ""
    um_per_px_configured: float = 0.0
    x: AxisResult = field(default_factory=lambda: AxisResult("X"))
    y: AxisResult = field(default_factory=lambda: AxisResult("Y"))
    notes: list[str] = field(default_factory=list)

    @property
    def rotation_deg(self) -> Optional[float]:
        """One rotation describes the camera mount; average what was measured."""
        seen = [a.rotation_deg for a in (self.x, self.y) if a.rotation_deg is not None]
        return float(np.mean(seen)) if seen else None

    def describe(self) -> list[str]:
        out = [f"stitch geometry from {self.folder.name} (channel {self.channel})"]
        if self.um_per_px_configured:
            out.append(f"  configured scale: {self.um_per_px_configured:.3f} um per pixel")
        for axis in (self.x, self.y):
            if not axis.measured:
                out.append(f"  stage {axis.axis}: not measurable "
                           f"({axis.n_pairs} usable pair(s)) - featureless fields, "
                           f"or no neighbors along {axis.axis} in this scan")
                continue
            pct = 100.0 * axis.um_per_px / self.um_per_px_configured \
                if self.um_per_px_configured else float("nan")
            verdict = "correct" if 95.0 <= pct <= 105.0 else "WRONG"
            out.append(
                f"  stage {axis.axis}: {axis.n_pairs} pair(s); moving "
                f"{axis.stage_move_um:+.0f} um shifts the image {axis.along_px:+.0f} px"
            )
            out.append(
                f"     implied {axis.um_per_px:.3f} um per pixel "
                f"({pct:.1f}% of configured - field of view is {verdict})"
            )
            out.append(f"     Flip {axis.axis}: "
                       f"{'TICK IT' if axis.flip else 'leave unticked'}")
        rot = self.rotation_deg
        if rot is not None:
            out.append(f"  camera is {rot:.2f} deg off square to the stage")
            if rot > 0.5:
                drift = np.tan(np.radians(rot))
                out.append(
                    f"     Grid/Collection stitching only translates, so this "
                    f"accumulates: {1000 * drift:.0f} um of drift per millimeter "
                    f"traveled. Rotating the camera in its mount is the fix; "
                    f"nothing in software can undo it."
                )
        out.extend(f"  {n}" for n in self.notes)
        return out


def _box_blur(a: np.ndarray, k: int = 9) -> np.ndarray:
    """Box blur by summed-area table, so nothing beyond numpy is needed."""
    pad = np.pad(a, k, mode="edge")
    c = np.cumsum(np.cumsum(pad, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)))
    n = 2 * k + 1
    out = (c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]) / float(n * n)
    return out[:a.shape[0], :a.shape[1]]


def prepare(image: np.ndarray, downsample: int = DEFAULT_DOWNSAMPLE) -> np.ndarray:
    """Downsample, remove the illumination profile, normalise."""
    a = np.asarray(image)[::downsample, ::downsample].astype(np.float32)
    a = a - _box_blur(a, 9)
    a -= a.mean()
    s = a.std()
    return a / s if s > 1e-6 else a


def correlate(a: np.ndarray, b: np.ndarray,
              min_overlap: float = 0.10) -> tuple[int, int, float]:
    """(dy, dx, score) such that a(p) matches b(p - shift).

    Zero-padded, so the result is a true linear correlation and the shift is
    unambiguous over the full +/- image size - no wrap to undo. The score is
    per overlapping pixel, and shifts leaving less than `min_overlap` of the
    image in common are excluded, since a handful of pixels can agree perfectly
    by chance.
    """
    if a.shape != b.shape:
        h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
        a, b = a[:h, :w], b[:h, :w]
    h, w = a.shape
    shape = (2 * h, 2 * w)

    fa = np.fft.rfft2(a, s=shape)
    fb = np.fft.rfft2(b, s=shape)
    num = np.fft.irfft2(fa * np.conj(fb), s=shape)

    ones = np.ones((h, w), np.float32)
    fo = np.fft.rfft2(ones, s=shape)
    count = np.fft.irfft2(fo * np.conj(fo), s=shape)

    floor = min_overlap * h * w
    score = np.where(count >= floor, num / np.maximum(count, 1.0), -np.inf)
    idx = np.unravel_index(np.argmax(score), shape)
    dy = idx[0] - (shape[0] if idx[0] > h else 0)
    dx = idx[1] - (shape[1] if idx[1] > w else 0)
    peak = float(score[idx])
    return int(dy), int(dx), (peak if np.isfinite(peak) else 0.0)


def _parabolic(v: np.ndarray, i: int) -> float:
    """Sub-sample peak position from the three samples around index `i`."""
    n = len(v)
    lo, hi = v[(i - 1) % n], v[(i + 1) % n]
    d = 2.0 * v[i] - lo - hi
    return i + (0.5 * (hi - lo) / d if abs(d) > 1e-12 else 0.0)


def refine_shift(a_img: np.ndarray, b_img: np.ndarray, dx: int, dy: int,
                 k: int = 9 * DEFAULT_DOWNSAMPLE) -> Optional[tuple[float, float]]:
    """Sub-pixel correction to an integer (dx, dy), at FULL resolution.

    The coarse pass correlates a 4x downsampled image, so its answer lands on
    a 4 px lattice. `along` is thousands of pixels and does not care, but the
    ROTATION is read from `across`, which for a camera half a degree off
    square is ~8 full-resolution pixels - 2 downsampled ones. The quantisation
    was most of that answer: measured on two scans of the same specimen with
    the camera untouched, the coarse pass alone reported 0.46 and 0.38 deg,
    where refining gives 0.446 and 0.457 (2026-08-25).

    Seeded by the coarse shift and applied only to the overlap it implies, so
    the wrap ambiguity that `correlate` is zero-padded to avoid cannot return.
    A correction larger than MAX_REFINE_PX means the two passes disagree about
    which peak is real; that pair is refused rather than split.
    """
    h, w = a_img.shape[:2]
    ow, oh = w - abs(dx), h - abs(dy)
    if ow < MIN_REFINE_PX or oh < MIN_REFINE_PX:
        return None
    a = a_img[max(0, dy):max(0, dy) + oh, max(0, dx):max(0, dx) + ow]
    b = b_img[max(0, -dy):max(0, -dy) + oh, max(0, -dx):max(0, -dx) + ow]
    if a.shape != b.shape:
        return None
    # Same high pass as `prepare`, at full scale: both tiles carry identical
    # vignetting, which correlates far harder than the specimen and would
    # park the peak at zero.
    a = prepare(a, downsample=1) if k <= 0 else _hp(a, k)
    b = prepare(b, downsample=1) if k <= 0 else _hp(b, k)
    wy, wx = np.hanning(oh)[:, None], np.hanning(ow)[None, :]
    fa, fb = np.fft.rfft2(a * wy * wx), np.fft.rfft2(b * wy * wx)
    r = fa * np.conj(fb)
    r = r / np.maximum(np.abs(r), 1e-12)          # phase correlation: a sharp peak
    c = np.fft.irfft2(r, s=(oh, ow))
    iy, ix = np.unravel_index(np.argmax(c), c.shape)
    ry, rx = _parabolic(c[:, ix], int(iy)), _parabolic(c[iy, :], int(ix))
    if ry > oh / 2:
        ry -= oh
    if rx > ow / 2:
        rx -= ow
    if abs(rx) > MAX_REFINE_PX or abs(ry) > MAX_REFINE_PX:
        return None
    return float(rx), float(ry)


def _hp(a: np.ndarray, k: int) -> np.ndarray:
    a = np.asarray(a, np.float32)
    a = a - _box_blur(a, k)
    a -= a.mean()
    s = a.std()
    return a / s if s > 1e-6 else a


def overlap_floor(frame_um: float, step_um: float) -> float:
    """The smallest overlap correlate() should consider for one pair.

    correlate() ignores shifts leaving less than a fixed fraction of the frame
    in common, because a handful of pixels can agree perfectly by chance. A
    fixed 10 % is wrong for a scan whose seams overlap less than that: every
    Y pair of scan_20260929_160445 (8.3 % real overlap) came back pinned at
    the bound, unrefined, and the geometry could not be measured. Half the
    overlap the stage step implies keeps the true shift inside the search
    with margin for a field of view that is a few percent off, while never
    going below 3 % or above the old 10 %.
    """
    if frame_um <= 0:
        return 0.10
    expected = 1.0 - abs(step_um) / frame_um
    return float(min(0.10, max(0.03, 0.5 * expected)))


def measure_pair(a_img: np.ndarray, b_img: np.ndarray, axis: str,
                 downsample: int = DEFAULT_DOWNSAMPLE,
                 refine: bool = True,
                 min_overlap: float = 0.10) -> tuple[float, float, float]:
    """(along, across, peak) in full-resolution pixels for one adjacent pair.

    `min_overlap` is passed to correlate(): it must sit BELOW the overlap the
    pair really has, or the true shift is excluded and the answer is pinned
    to the bound - see overlap_floor().
    """
    a, b = prepare(a_img, downsample), prepare(b_img, downsample)
    dy, dx, peak = correlate(a, b, min_overlap)
    dx, dy = dx * downsample, dy * downsample
    if refine:
        got = refine_shift(a_img, b_img, int(dx), int(dy))
        if got is not None:
            dx, dy = dx + got[0], dy + got[1]
    return (dx, dy, peak) if axis == "X" else (dy, dx, peak)


def measure_geometry(folder: Path, channel: Optional[str] = None,
                     downsample: int = DEFAULT_DOWNSAMPLE,
                     min_peak: float = MIN_PEAK,
                     max_pairs: int = 24,
                     refine: bool = True) -> GeometryReport:
    """Work out the stage-to-image mapping from a completed scan folder."""
    import tifffile                                    # noqa: PLC0415

    folder = Path(folder)
    records_path = folder / "records.jsonl"
    if not records_path.exists():
        raise FileNotFoundError(f"no records.jsonl in {folder}")

    all_records = [json.loads(ln) for ln in
                   records_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not all_records:
        raise ValueError(f"{records_path} is empty - the run saved nothing")

    if channel is None:
        counts: dict[str, int] = {}
        for r in all_records:
            counts[r["channel"]] = counts.get(r["channel"], 0) + 1
        channel = max(counts, key=counts.get)

    recs = {(r["row"], r["col"]): r for r in all_records if r["channel"] == channel}
    report = GeometryReport(folder=folder, channel=channel)
    if not recs:
        report.notes.append(f"no images for channel {channel}")
        return report

    meta_path = folder / "acquisition.json"
    fov = None
    scale = (1.0, 1.0)
    if meta_path.exists():
        try:
            cfg = json.loads(meta_path.read_text(encoding="utf-8"))["config"]
            fov = cfg["fov_um"]
            scale = (float(cfg.get("pixel_scale_x") or 1.0), float(cfg.get("pixel_scale_y") or 1.0))
        except Exception as exc:                        # noqa: BLE001
            log.debug("could not read the field of view from %s: %s", meta_path, exc)
    first = tifffile.imread(str(folder / recs[next(iter(recs))]["file"]))
    if fov is None:
        report.notes.append("no acquisition.json - the run did not finish, so the "
                            "configured field of view is unknown")
        return report
    report.um_per_px_configured = fov[0] / first.shape[1]
    # The field the frames really cover, for judging how much each pair
    # overlaps; the configured value above stays nominal, as reported.
    field = (fov[0] * scale[0], fov[1] * scale[1])

    cache: dict[tuple[int, int], np.ndarray] = {}

    def load(key):
        if key not in cache:
            cache[key] = tifffile.imread(str(folder / recs[key]["file"]))
            if len(cache) > 6:                          # keep memory bounded
                cache.pop(next(iter(cache)))
        return cache[key]

    found = {"X": [], "Y": []}
    tried = {"X": 0, "Y": 0}
    for key in sorted(recs):
        for (dr, dc), axis in (((0, 1), "X"), ((1, 0), "Y")):
            other = (key[0] + dr, key[1] + dc)
            if other not in recs:
                continue
            if tried[axis] >= max_pairs:
                continue
            tried[axis] += 1
            a_rec, b_rec = recs[key], recs[other]
            move = (b_rec["actual_x_um"] - a_rec["actual_x_um"]) if axis == "X" \
                else (b_rec["actual_y_um"] - a_rec["actual_y_um"])
            frame_um = field[0] if axis == "X" else field[1]
            try:
                along, across, peak = measure_pair(
                    load(key), load(other), axis, downsample, refine=refine,
                    min_overlap=overlap_floor(frame_um, move))
            except Exception as exc:                    # noqa: BLE001
                log.debug("pair %s/%s failed: %s", a_rec["tile"], b_rec["tile"], exc)
                continue
            if peak >= min_peak:
                found[axis].append((move, along, across, peak))

    for axis, result in (("X", report.x), ("Y", report.y)):
        rows = found[axis]
        if not rows:
            continue
        # A pair over a mostly empty field can clear the absolute threshold and
        # still be noise. Keeping only those close to the best pair drops them,
        # which matters on a short scan where two bad pairs out of four would
        # otherwise carry the median.
        best = max(r[3] for r in rows)
        rows = [r for r in rows if r[3] >= max(min_peak, 0.4 * best)]
        result.n_pairs = len(rows)
        if not rows:
            continue
        move = float(np.median([r[0] for r in rows]))
        along = float(np.median([r[1] for r in rows]))
        across = float(np.median([r[2] for r in rows]))
        spread = float(np.percentile([r[1] for r in rows], 90)
                       - np.percentile([r[1] for r in rows], 10)) if len(rows) > 2 else 0.0
        result.stage_move_um = move
        result.along_px = along
        result.across_px = across
        result.spread_px = spread
        if along:
            # The stage moved along one of ITS axes; on a camera turned a few
            # degrees that shows up as a displacement with a component on each
            # image axis, and the pixel pitch is the move over the whole of
            # it. Dividing by the along-axis component alone overstated the
            # pitch by 1 - cos(angle): 0.2% at 3.7 deg, 3 um per tile step.
            result.um_per_px = abs(move) / float(np.hypot(along, across))
            # How far off square, as a magnitude. A signed value cannot be
            # combined across axes: the sign flips between X and Y because
            # "across" is the other image axis in each case, and flips again on
            # a mirrored axis - so averaging signed values canceled a real
            # 3.7 degree rotation to zero. Which way to turn the camera is one
            # trial to establish; that it is off square is the finding.
            result.rotation_deg = float(
                np.degrees(np.arctan2(abs(across), abs(along))))
            # a(p) matches b(p - shift), so a positive shift puts the next
            # tile's content further along the image axis. If the stage went
            # the other way, the layout is mirrored.
            result.flip = (along > 0) != (move > 0)
        if spread > abs(along) * 0.1:
            report.notes.append(
                f"stage {axis}: the pairs disagree by {spread:.0f} px - treat this "
                f"axis as indicative and rerun on a scan with more tissue in it")
    return report


# A pair counts toward the lattice when its two overlap strips agree this
# well at the registered offset (normalised cross-correlation). Glass-only
# overlaps sit near zero; tissue overlaps at 0.4-0.9 on this rig.
LATTICE_MIN_NCC = 0.3


@dataclass
class LatticeReport:
    """The stage-to-image mapping, measured to a fraction of a pixel.

    Pixel sizes are per COMMANDED stage micrometer - what stitching needs,
    whatever the stage's own scale error. Angles use the mosaic's convention
    (Rotate box, signed_rotation): the X pairs and the Y pairs each give one,
    and they differ only by the stage axes' own non-orthogonality.
    """
    folder: Path
    channel: str = ""
    tile_px: tuple = (0, 0)                  # (width, height) of the tiles measured
    um_per_px_x: Optional[float] = None
    um_per_px_y: Optional[float] = None
    se_um_per_px_x: float = 0.0
    se_um_per_px_y: float = 0.0
    angle_x_deg: Optional[float] = None
    angle_y_deg: Optional[float] = None
    se_angle_x_deg: float = 0.0
    se_angle_y_deg: float = 0.0
    n_x: int = 0
    n_y: int = 0
    tried: int = 0
    step_x_um: float = 0.0                   # median stage step of the pairs used
    step_y_um: float = 0.0
    # The calibration the scan was placed with, as recorded in its
    # acquisition.json: pixel_scale_* is fov_scale (x) and fov_scale x the Y
    # ratio (y); configured_um_per_px_* the pixel it implied.
    pixel_scale_x: Optional[float] = None
    pixel_scale_y: Optional[float] = None
    configured_um_per_px_x: Optional[float] = None
    configured_um_per_px_y: Optional[float] = None

    def implied_calibration(self) -> Optional[tuple[float, float]]:
        """(fov_scale, fov_scale_y_ratio) that would have placed this scan's
        tiles where they really are - the recorded scale corrected by the
        ratio of measured to configured pixel. None without both."""
        if not (self.measured and self.pixel_scale_x and self.pixel_scale_y
                and self.configured_um_per_px_x and self.configured_um_per_px_y):
            return None
        sx = self.pixel_scale_x * self.um_per_px_x / self.configured_um_per_px_x
        sy = self.pixel_scale_y * self.um_per_px_y / self.configured_um_per_px_y
        return sx, sy / sx

    @property
    def angle_deg(self) -> Optional[float]:
        seen = [(a, s) for a, s in ((self.angle_x_deg, self.se_angle_x_deg),
                                    (self.angle_y_deg, self.se_angle_y_deg)) if a is not None]
        return float(np.mean([a for a, _ in seen])) if seen else None

    @property
    def se_angle_deg(self) -> float:
        s = [v for a, v in ((self.angle_x_deg, self.se_angle_x_deg),
                            (self.angle_y_deg, self.se_angle_y_deg)) if a is not None]
        return float(np.sqrt(sum(v * v for v in s)) / len(s)) if s else 0.0

    @property
    def measured(self) -> bool:
        return self.um_per_px_x is not None and self.um_per_px_y is not None

    def describe(self) -> list[str]:
        out = [f"stage-to-image lattice from {self.folder.name} (channel {self.channel}): "
               f"{self.n_x} X and {self.n_y} Y seams of {self.tried}"]
        if self.um_per_px_x is not None:
            out.append(f"  X: {self.um_per_px_x:.5f} +/- {self.se_um_per_px_x:.5f} um per pixel, "
                       f"camera {self.angle_x_deg:+.4f} +/- {self.se_angle_x_deg:.4f} deg")
        if self.um_per_px_y is not None:
            out.append(f"  Y: {self.um_per_px_y:.5f} +/- {self.se_um_per_px_y:.5f} um per pixel, "
                       f"camera {self.angle_y_deg:+.4f} +/- {self.se_angle_y_deg:.4f} deg")
        if self.angle_deg is not None:
            out.append(f"  camera angle {self.angle_deg:+.4f} +/- {self.se_angle_deg:.4f} deg")
        return out


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 0 else 0.0


def _register_subpixel(a: np.ndarray, b: np.ndarray) -> tuple[Optional[np.ndarray], float]:
    """(d, ncc) with a[p] ~ b[p + d], for two same-shape high-passed strips.

    Integer peak by phase correlation, then a quadratic surface fitted to the
    NORMALISED CROSS-CORRELATION on the 5 x 5 integer shifts around it. Not a
    parabola through the phase-correlation peak: that peak is a few pixels
    wide at most and a three-point fit pulls towards whole pixels - which is
    what biased signed_rotation to -0.126 deg on a camera the seam-straddling
    ground truth put at -0.085 (2026-09-30). This estimator agreed with that
    ground truth to 0.05-0.13 px per pair.
    """
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    fa, fb = np.fft.fft2(a * win), np.fft.fft2(b * win)
    r = fb * np.conj(fa)
    c = np.fft.ifft2(r / np.maximum(np.abs(r), 1e-12)).real
    i = np.array(np.unravel_index(int(np.argmax(c)), c.shape))
    d0 = np.where(i > np.array(c.shape) // 2, i - np.array(c.shape), i)
    pad = 3 + int(np.abs(d0).max())
    vals, pts = [], []
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            sy, sx = int(d0[0]) + dy, int(d0[1]) + dx
            y0, y1 = max(0, -sy) + pad, min(h, h - sy) - pad
            x0, x1 = max(0, -sx) + pad, min(w, w - sx) - pad
            if y1 - y0 < 24 or x1 - x0 < 24:
                return None, 0.0
            vals.append(_ncc(a[y0:y1, x0:x1], b[y0 + sy:y1 + sy, x0 + sx:x1 + sx]))
            pts.append((dy, dx))
    p = np.array(pts, float)
    design = np.c_[np.ones(len(p)), p[:, 0], p[:, 1], p[:, 0] ** 2, p[:, 1] ** 2, p[:, 0] * p[:, 1]]
    k = np.linalg.lstsq(design, np.array(vals), rcond=None)[0]
    hess = np.array([[2 * k[3], k[5]], [k[5], 2 * k[4]]])
    try:
        sub = -np.linalg.solve(hess, k[1:3])
    except np.linalg.LinAlgError:
        sub = np.zeros(2)
    if not np.all(np.isfinite(sub)) or np.abs(sub).max() > 1.5:
        sub = np.zeros(2)                          # not a peak: keep the integer answer
    return d0 + sub, float(max(vals))


def _robust(values: list[float]) -> tuple[float, float, int]:
    """Median, its standard error, and how many values survived a 4-MAD cut."""
    v = np.asarray(values, float)
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med))) * 1.4826
    if mad > 0:
        v = v[np.abs(v - med) <= 4.0 * mad]
        med = float(np.median(v))
    sd = float(np.std(v)) if len(v) > 1 else 0.0
    return med, (1.2533 * sd / np.sqrt(len(v)) if len(v) else 0.0), int(len(v))


def measure_lattice(folder: Path, channel: Optional[str] = None,
                    min_ncc: float = LATTICE_MIN_NCC) -> LatticeReport:
    """Pixel size and camera angle from EVERY seam of a finished scan.

    measure_geometry answers the coarse questions - is the field of view a few
    percent out, which way does each axis run - from up to 24 pairs per axis,
    the first 24 in grid order. On a slide those are the sparse edge rows:
    scan_20260930_183142 gave it one usable X pair. That is enough to catch a
    wrong objective, not to place a seam to a micrometer, and tiles placed
    from a lattice 0.035 % and 0.025 deg out land 1.5 um off at every seam
    of a 3 mm step - which is what the delivered stitched file measured
    against frames taken straddling each seam (2026-09-30).

    So every adjacent pair is used. Each gets its integer offset from the
    zero-padded correlation measure_pair uses (so no wrap and no dependence
    on the calibration being nearly right), then a sub-pixel refinement on
    the full-resolution overlap (_register_subpixel). A pair's offset is b's
    origin in a's pixels; with the stage move that made it, it gives one
    pixel size and one angle. The answer is the median over pairs with its
    standard error, so the caller can tell a real correction from noise.
    """
    import tifffile                                    # noqa: PLC0415

    folder = Path(folder)
    records_path = folder / "records.jsonl"
    if not records_path.exists():
        raise FileNotFoundError(f"no records.jsonl in {folder}")
    all_records = [json.loads(ln) for ln in
                   records_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if channel is None and all_records:
        counts: dict[str, int] = {}
        for r in all_records:
            counts[r["channel"]] = counts.get(r["channel"], 0) + 1
        channel = max(counts, key=counts.get)
    recs = {(r["row"], r["col"]): r for r in all_records if r["channel"] == channel}
    report = LatticeReport(folder=folder, channel=channel or "")
    if len(recs) < 2:
        return report

    cfg, meta = {}, {}
    meta_path = folder / "acquisition.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            cfg = meta.get("config", {})
        except Exception as exc:                        # noqa: BLE001
            log.debug("could not read %s: %s", meta_path, exc)
    cache: dict[tuple[int, int], np.ndarray] = {}

    def load(key):
        if key not in cache:
            cache[key] = tifffile.imread(str(folder / recs[key]["file"])).astype(np.float32)
            if len(cache) > 12:                         # rows are visited in order
                cache.pop(next(iter(cache)))
        return cache[key]

    first = load(next(iter(sorted(recs))))
    th, tw = first.shape[:2]
    report.tile_px = (tw, th)
    fov = cfg.get("fov_um")
    scale = (float(cfg.get("pixel_scale_x") or 1.0), float(cfg.get("pixel_scale_y") or 1.0))
    field_um = ((fov[0] * scale[0], fov[1] * scale[1]) if fov else None)
    report.pixel_scale_x, report.pixel_scale_y = scale
    upp = meta.get("pixel_size_um") or {}
    if upp.get("x") and upp.get("y"):
        report.configured_um_per_px_x = float(upp["x"])
        report.configured_um_per_px_y = float(upp["y"])
    elif field_um:
        report.configured_um_per_px_x = field_um[0] / tw
        report.configured_um_per_px_y = field_um[1] / th

    rows: dict[str, list[tuple[float, float]]] = {"X": [], "Y": []}
    # The strips are cut INSIDE the overlap the coarse offset implies, so b's
    # side always stays within b; the margin only keeps the frame's own edge
    # (and a turned camera's empty corners) out. Small, because a Y overlap
    # of 8 % is only ~120 px on this camera.
    margin = 8
    for key in sorted(recs):
        for (dr, dc), axis in (((0, 1), "X"), ((1, 0), "Y")):
            other = (key[0] + dr, key[1] + dc)
            if other not in recs:
                continue
            report.tried += 1
            a_rec, b_rec = recs[key], recs[other]
            move_x = b_rec["actual_x_um"] - a_rec["actual_x_um"]
            move_y = b_rec["actual_y_um"] - a_rec["actual_y_um"]
            move = move_x if axis == "X" else move_y
            if abs(move) < 1e-6:
                continue
            a_img, b_img = load(key), load(other)
            floor = (overlap_floor(field_um[0] if axis == "X" else field_um[1], move)
                     if field_um else 0.03)
            try:
                dy, dx, peak = correlate(prepare(a_img), prepare(b_img), floor)
            except Exception as exc:                    # noqa: BLE001
                log.debug("pair %s/%s: %s", a_rec.get("tile"), b_rec.get("tile"), exc)
                continue
            if peak < MIN_PEAK:
                continue
            s = np.array([dy, dx]) * DEFAULT_DOWNSAMPLE      # b's origin in a's px, coarse
            y0, y1 = int(max(0, s[0]) + margin), int(min(th, th + s[0]) - margin)
            x0, x1 = int(max(0, s[1]) + margin), int(min(tw, tw + s[1]) - margin)
            if y1 - y0 < 40 or x1 - x0 < 40:
                continue
            pa = _hp(a_img[y0:y1, x0:x1], 12)
            pb = _hp(b_img[y0 - int(s[0]):y1 - int(s[0]), x0 - int(s[1]):x1 - int(s[1])], 12)
            d, ncc = _register_subpixel(pa, pb)
            if d is None or ncc < min_ncc:
                continue
            off = s - d                                 # a[p] ~ b[p - off]
            length = float(np.hypot(off[0], off[1]))
            if length <= 0:
                continue
            if axis == "X":
                angle = float(np.degrees(np.arctan(off[0] / off[1]))) if off[1] else None
            else:
                angle = float(-np.degrees(np.arctan(off[1] / off[0]))) if off[0] else None
            if angle is None:
                continue
            rows[axis].append((abs(move) / length, angle, abs(move)))

    for axis in ("X", "Y"):
        got = rows[axis]
        if len(got) < 3:
            continue
        upp, se_upp, n = _robust([g[0] for g in got])
        ang, se_ang, _ = _robust([g[1] for g in got])
        step = float(np.median([g[2] for g in got]))
        if axis == "X":
            report.um_per_px_x, report.se_um_per_px_x, report.n_x = upp, se_upp, n
            report.angle_x_deg, report.se_angle_x_deg = ang, se_ang
            report.step_x_um = step
        else:
            report.um_per_px_y, report.se_um_per_px_y, report.n_y = upp, se_upp, n
            report.angle_y_deg, report.se_angle_y_deg = ang, se_ang
            report.step_y_um = step
    return report


def resolve_rotation_sign(folder: Path, magnitude_deg: float,
                          fov_um: tuple, flip_x: bool, flip_y: bool,
                          fov_scale: float = 1.0,
                          channel: Optional[str] = None) -> Optional[tuple[float, float]]:
    """Which SIGN of the measured camera angle actually stitches better.

    The correlation measurement can only give a magnitude - the sign of
    across/along flips between the X and Y pairs and again on a mirrored
    axis, so it is not recoverable from geometry alone. But it IS decidable
    empirically, PROVIDED it is judged at the resolution seams are seen at.
    The first version of this compared registration residuals on 8.8 um/px
    mosaic thumbnails and called +-0.22 deg a coin toss; the user could SEE
    the difference, and a 2.7 um/px sweep proved them right (mean seam peak
    0.7007 at -0.22 vs 0.6906 at +0.22, systematic across 37 seams, with
    0.00 the worst angle of all). A wrong rotation leaves a misfit inside
    each overlap that translation cannot fix - ~13 um at the corners per
    0.44 deg - which is 19 camera px and 1.5 thumbnail px. Metrics must look
    where the effect lives.

    So: for every adjacent pair, cut the two overlap strips at quarter
    resolution, rotate both tiles by +magnitude and by -magnitude, high-pass
    and correlate; the correlation PEAK is how well the content agrees under
    the best translation. The sign whose mean peak is higher wins.

    Returns (signed_degrees, advantage) where advantage is the winning mean
    peak over the losing one (>1; at the 0.22-deg scale ~1.015 is already a
    systematic win). None when undecidable: too few pairs, featureless
    strips, or the two signs within 0.5% of each other.
    """
    import json                                        # noqa: PLC0415
    import tifffile                                    # noqa: PLC0415

    magnitude = abs(float(magnitude_deg))
    if magnitude < 0.02:
        return None                                    # nothing to sign

    folder = Path(folder)
    records_path = folder / "records.jsonl"
    if not records_path.exists():
        return None
    recs = [json.loads(ln) for ln in
            records_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if channel is None and recs:
        counts: dict[str, int] = {}
        for r in recs:
            counts[r["channel"]] = counts.get(r["channel"], 0) + 1
        channel = max(counts, key=counts.get)
    grid = {(r["row"], r["col"]): r for r in recs if r["channel"] == channel}
    if len(grid) < 4:
        return None

    ds = 4

    def load(rec):
        img = tifffile.imread(str(folder / rec["file"])).astype(np.float32)
        h, w = img.shape
        return img[:h // ds * ds, :w // ds * ds].reshape(
            h // ds, ds, w // ds, ds).mean(axis=(1, 3))

    frames = {k: load(r) for k, r in grid.items()}
    th, tw = next(iter(frames.values())).shape
    ux = fov_um[0] * fov_scale / tw              # um per reduced px, x
    uy = fov_um[1] * fov_scale / th              # um per reduced px, y

    pairs = []
    for (row, col), a in grid.items():
        for dr, dc in ((0, 1), (1, 0)):
            k2 = (row + dr, col + dc)
            if k2 not in grid:
                continue
            b = grid[k2]
            if dc:
                step = abs(b["actual_x_um"] - a["actual_x_um"])
                ov = int((fov_um[0] * fov_scale - step) / ux)
                if ov >= 8:
                    pairs.append(("x", (row, col), k2, min(ov, tw // 2)))
            else:
                step = abs(b["actual_y_um"] - a["actual_y_um"])
                ov = int((fov_um[1] * fov_scale - step) / uy)
                if ov >= 8:
                    pairs.append(("y", (row, col), k2, min(ov, th // 2)))
    if len(pairs) < 3:
        return None

    def rotated(deg):
        """Turn every frame by -deg about its center (the mosaic's convention)."""
        if abs(deg) < 1e-9:
            return frames
        rad = np.radians(-deg)
        c, s = float(np.cos(rad)), float(np.sin(rad))
        cy, cx = (th - 1) / 2.0, (tw - 1) / 2.0
        yy, xx = np.mgrid[0:th, 0:tw]
        gx, gy = xx - cx, yy - cy
        sx = np.clip(c * gx + s * gy + cx, 0, tw - 2)
        sy = np.clip(-s * gx + c * gy + cy, 0, th - 2)
        x0 = np.floor(sx).astype(np.intp)
        y0 = np.floor(sy).astype(np.intp)
        fx = (sx - x0).astype(np.float32)
        fy = (sy - y0).astype(np.float32)
        out = {}
        for k, t in frames.items():
            top = t[y0, x0] * (1 - fx) + t[y0, x0 + 1] * fx
            bot = t[y0 + 1, x0] * (1 - fx) + t[y0 + 1, x0 + 1] * fx
            out[k] = top * (1 - fy) + bot * fy
        return out

    def mean_peak(deg):
        turned = rotated(deg)
        peaks = []
        for axis, ka, kb, ov in pairs:
            a, b = turned[ka], turned[kb]
            if axis == "x":
                # Which edges overlap depends on the layout's handedness: on
                # a mirrored X (flip_x) the stage-x neighbor's content sits
                # to the LEFT, so a's left strip faces b's right strip.
                sa, sb = (a[:, :ov], b[:, tw - ov:]) if flip_x else                          (a[:, tw - ov:], b[:, :ov])
            else:
                sa, sb = (a[:ov, :], b[th - ov:, :]) if flip_y else                          (a[th - ov:, :], b[:ov, :])
            _dy, _dx, peak = correlate(prepare(sa, 1), prepare(sb, 1))
            peaks.append(peak)
        return float(np.mean(peaks))

    p_plus = mean_peak(magnitude)
    p_minus = mean_peak(-magnitude)
    if max(p_plus, p_minus) < MIN_PEAK:
        return None                                    # featureless strips
    lo, hi = sorted((p_plus, p_minus))
    if lo <= 0 or hi / lo < 1.005:
        return None                                    # inside the noise
    signed = magnitude if p_plus > p_minus else -magnitude
    return (signed, hi / lo)


def _subpixel(sa, sb, dx, dy, want="y", tally=None):
    """Refine one axis of an integer correlate() result to sub-pixel.

    signed_rotation reads the angle from the CROSS-axis shift, which for a
    half-degree camera over a one-step move is a couple of pixels in the 4x
    reduced frames it works on. Rounding that to an integer quantises the
    angle to ~0.15 deg steps and can collapse it to exactly zero.
    """
    got = refine_shift(np.asarray(sa, np.float32), np.asarray(sb, np.float32),
                       int(dx), int(dy))
    if got is None:
        return dy if want == "y" else dx
    if tally is not None:
        tally[0] += 1
    return (dy + got[1]) if want == "y" else (dx + got[0])


def signed_rotation(folder: Path, fov_um: tuple, flip_x: bool, flip_y: bool,
                    fov_scale: float = 1.0,
                    channel: Optional[str] = None) -> Optional[tuple[float, float, int]]:
    """The camera angle as a SIGNED number, read straight off the seams.

    The user asked the obvious question: why guess a sign at all when
    registration at the seams knows it? It does. An X-neighbor's content
    sits dy off per stage step, and atan(dy/step) IS the signed angle; the
    Y-pairs give the same angle with the opposite sign convention. The old
    "sign is unrecoverable" doctrine came from averaging the two WITHOUT the
    negation - which cancels a real angle to zero - and from strip sides
    assumed by rule rather than derived. Both are fixed here:

      theta = +atan(cross_shift_per_step)   from X-pairs
      theta = -atan(cross_shift_per_step)   from Y-pairs
      (established against synthetic tiles cut at known angles)

    and WHICH edge of a tile faces its neighbor comes from the records'
    actual stage deltas combined with the flips, so any layout handedness
    measures identically.

    Returns (signed_degrees, spread_degrees, n_pairs) - spread is the median
    absolute deviation across pairs, the honest confidence - or None when
    fewer than 3 pairs correlate.
    """
    import json                                        # noqa: PLC0415
    import tifffile                                    # noqa: PLC0415

    folder = Path(folder)
    records_path = folder / "records.jsonl"
    if not records_path.exists():
        return None
    recs = [json.loads(ln) for ln in
            records_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if channel is None and recs:
        counts: dict[str, int] = {}
        for r in recs:
            counts[r["channel"]] = counts.get(r["channel"], 0) + 1
        channel = max(counts, key=counts.get)
    grid = {(r["row"], r["col"]): r for r in recs if r["channel"] == channel}
    if len(grid) < 4:
        return None

    ds = 4

    def load(rec):
        img = tifffile.imread(str(folder / rec["file"])).astype(np.float32)
        h, w = img.shape
        return img[:h // ds * ds, :w // ds * ds].reshape(
            h // ds, ds, w // ds, ds).mean(axis=(1, 3))

    frames = {k: load(r) for k, r in grid.items()}
    th, tw = next(iter(frames.values())).shape
    ux = fov_um[0] * fov_scale / tw
    uy = fov_um[1] * fov_scale / th

    angles: list[float] = []
    refined = [0]        # pairs whose integer shift was refined off-lattice
    for (row, col), a in grid.items():
        for dr, dc in ((0, 1), (1, 0)):
            k2 = (row + dr, col + dc)
            if k2 not in grid:
                continue
            b = grid[k2]
            fa, fb = frames[(row, col)], frames[k2]
            if dc:
                step = b["actual_x_um"] - a["actual_x_um"]
                if abs(step) < 1e-6:
                    continue
                ov = max(10, min(int((fov_um[0] * fov_scale - abs(step)) / ux),
                                 tw // 2))
                # Where does b's content adjoin a? Content position along
                # image x follows stage x, mirrored when flip_x. b at LARGER
                # stage x has content to the image RIGHT normally, LEFT when
                # flipped - derive from the actual delta, assume nothing.
                b_content_right = (step > 0) != flip_x
                sa, sb = ((fa[:, tw - ov:], fb[:, :ov]) if b_content_right
                          else (fa[:, :ov], fb[:, tw - ov:]))
                dy, _dx, peak = correlate(prepare(sa, 1), prepare(sb, 1))
                dy = _subpixel(sa, sb, _dx, dy, tally=refined)
                if peak > 0.2:
                    # dy is b's content shift; per unit of image-x travel in
                    # the direction a->b's content. Sign of travel follows
                    # b_content_right.
                    travel = abs(step) if b_content_right else -abs(step)
                    angles.append(np.degrees(np.arctan((dy * uy) / travel)))
            else:
                step = b["actual_y_um"] - a["actual_y_um"]
                if abs(step) < 1e-6:
                    continue
                ov = max(10, min(int((fov_um[1] * fov_scale - abs(step)) / uy),
                                 th // 2))
                b_content_below = (step > 0) != flip_y
                sa, sb = ((fa[th - ov:, :], fb[:ov, :]) if b_content_below
                          else (fa[:ov, :], fb[th - ov:, :]))
                _dy, dx, peak = correlate(prepare(sa, 1), prepare(sb, 1))
                dx = _subpixel(sa, sb, dx, _dy, want="x", tally=refined)
                if peak > 0.2:
                    travel = abs(step) if b_content_below else -abs(step)
                    angles.append(-np.degrees(np.arctan((dx * ux) / travel)))
    if len(angles) < 3:
        return None
    med = float(np.median(angles))
    spread = float(np.median(np.abs(np.array(angles) - med)))
    # EXACT agreement across many pairs is not precision, it is quantisation:
    # every pair returned the same integer shift, so the angle is whatever
    # that integer encodes and usually zero. Real seams on real tissue always
    # scatter a little. On 2026-08-26 this path reported "+0.00 deg (spread
    # 0.000 over 12 pairs)" on a camera measured four other ways at +0.45,
    # it was applied from the GUI, and a 161-tile scan ran with rotation 0.
    # NOTE (2026-08-26): a guard was added here to refuse "exactly 0.000 with
    # zero spread", on the theory that it meant every pair had returned an
    # integer cross-shift of 0. It was WRONG and has been removed: the camera
    # had just been reseated square, 0.000 was the correct answer, and both
    # this function and measure_geometry independently confirmed it (+0.000
    # and +0.003 on scan_20260826_102543, against +0.449/+0.453 before the
    # reseat). A genuinely square camera measured on a small scan produces
    # precisely that signature, so refusing it would reject the truth.
    return (med, spread, len(angles))
