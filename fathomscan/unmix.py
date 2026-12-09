"""Bleed-through: a fixed fraction of one channel taken off another.

Through this microscope's one multiband cube, a bright fluorophore can show in a channel not meant for it - tdTomato
in the 473 channel (excited a little at 473 nm, its light passing the cube's red band): about a third of its 568
signal at 50 and 200 ms (12 Nov 2026). It shows there as a fixed fraction of its own channel's rise above the tissue
at large, so that much is taken off:

    target - fraction x max(source - the source's tissue level, 0)

in float32, rounded to whole counts and held to 1-65535 where the target was imaged (0 stays 0: no image there).
Only what the source has above the tissue at large counts as the fluorophore's, so the tissue's own glow is kept.

The rule is the scan's: kept beside its images in bleedthrough.json (RULES_FILE), so the scan window's preview, the
image window and the atlas window all show the same - each corrects what it reads or shows; the stitched files are
never changed. A scan of several areas keeps it in each area's folder.

No Qt here: the arithmetic and the file are tested without a screen.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import ndimage

log = logging.getLogger(__name__)

RULES_FILE = "bleedthrough.json"
SCAN_FILE = "acquisition.json"          # what marks a scanned area's own folder
LEVEL_PX = 2400                         # the levels (glass, tissue) from a picture this size at most


# ------------------------------------------------------------------------------------------------ rules

def clean(rules: Optional[dict], channels=None) -> dict:
    """{target: {source: fraction}} as kept: channels named as strings, fractions > 0, the channels `channels` has
    (when given); one step only - a channel that is itself corrected is no source (the first target keeps its
    rule)."""
    out: dict = {}
    have = None if channels is None else {str(c) for c in channels}
    for t, srcs in (rules or {}).items():
        for s, k in (srcs or {}).items():
            try:
                k = float(k)
            except (TypeError, ValueError):
                continue
            t_, s_ = str(t), str(s)
            if t_ == s_ or k <= 0 or (have is not None and (t_ not in have or s_ not in have)):
                continue
            out.setdefault(t_, {})[s_] = round(k, 6)
    kept: dict = {}
    for t, srcs in out.items():
        if any(t in v for v in kept.values()):
            continue
        srcs = {s: k for s, k in srcs.items() if s not in kept}
        if srcs:
            kept[t] = srcs
    return kept


def describe(rules: Optional[dict]) -> str:
    """'473 - 33.9% of 568', or '' for none."""
    return "; ".join(f"{t} - {100 * k:.1f}% of {s}" for t, srcs in sorted((rules or {}).items())
                     for s, k in sorted(srcs.items()))


def read(folder) -> Optional[dict]:
    """The rule kept for the images in `folder` (its bleedthrough.json), or None where it has none ({} is a rule
    too: none)."""
    p = Path(folder) / RULES_FILE
    if not p.exists():
        return None
    try:
        return clean(json.loads(p.read_text(encoding="utf-8")).get("unmix", {}))
    except (OSError, ValueError, AttributeError) as exc:
        log.warning("bleed-through: %s not read (%s)", p, exc)
        return None


def scan_folders(root) -> list:
    """The folders a scan's images are in: the scan's own (it holds acquisition.json), else each area's in it (a
    scan of several areas), else `root` itself."""
    root = Path(root)
    if (root / SCAN_FILE).exists():
        return [root]
    try:
        areas = [d for d in sorted(root.iterdir()) if d.is_dir() and (d / SCAN_FILE).exists()]
    except OSError:
        areas = []
    return areas or [root]


def write(folder, rules: Optional[dict]) -> Path:
    """Keep `rules` for the images in `folder` ({} for none: an explicit no, which also stands over a rule kept in
    an older registration)."""
    p = Path(folder) / RULES_FILE
    doc = {"fathomscan_bleedthrough": 1, "unmix": clean(rules),
           "note": "target - fraction x max(source - the source's tissue level, 0); the stitched files are as "
                   "scanned, FathomScan corrects what it reads"}
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    tmp.replace(p)
    return p


# ------------------------------------------------------------------------------------------------ levels

def glass_level(image: np.ndarray) -> float:
    """The glass in one channel: the median of the darkest fifth of its imaged pixels (glass and mountant cover
    most of a slide; the camera's dark level under it)."""
    pos = np.asarray(image, np.float32)
    pos = pos[pos > 0]
    if not pos.size:
        return 0.0
    return float(np.median(pos[pos <= np.percentile(pos, 20)]))


def tissue_level(image: np.ndarray) -> float:
    """The tissue at large in one channel: the median of the 85-90th percentile of its imaged pixels (above the
    glass, below what is labeled brightly)."""
    pos = np.asarray(image, np.float32)
    pos = pos[pos > 0]
    if not pos.size:
        return 0.0
    a, b = np.percentile(pos, [85.0, 90.0])
    return float(np.median(pos[(pos >= a) & (pos <= b)]))


def small(image: np.ndarray, max_px: int = LEVEL_PX) -> np.ndarray:
    """Every n-th pixel of an image, at most `max_px` on its long side: what the levels are found on."""
    step = max(1, int(np.ceil(max(image.shape) / max_px)))
    return image[::step, ::step]


def estimate(target: np.ndarray, source: np.ndarray) -> tuple:
    """How much of `source`'s signal shows in `target` (the same pixels, uncorrected; a picture of a slide or a
    scan): (fraction, pixels used) - the target's rise from the tissue at large (the source's 85-90th percentile)
    to the source's brightest 0.5 %, over the source's own rise between them (medians): the tissue's own glow in
    each channel drops out. Only right where the source's fluorophore is the one bright thing in the target's
    channel (a single-label slide - tdTomato alone; a real label in both channels in the same cells would be
    taken off too). (0, 0) with too little signal."""
    h, w = min(target.shape[0], source.shape[0]), min(target.shape[1], source.shape[1])
    t = ndimage.uniform_filter(np.asarray(target[:h, :w], np.float32), 3)
    s = ndimage.uniform_filter(np.asarray(source[:h, :w], np.float32), 3)
    seen = (t > 0) & (s > 0)
    if seen.sum() < 1000:
        return 0.0, 0
    rise_s = s[seen] - glass_level(s)
    rise_t = t[seen] - glass_level(t)
    lo_a, lo_b, hi = np.percentile(rise_s, [85.0, 90.0, 99.5])
    low = (rise_s >= lo_a) & (rise_s <= lo_b)                  # tissue at large: its own glow in both channels
    hot = rise_s > hi                                          # the fluorophore at its brightest
    ds = float(np.median(rise_s[hot]) - np.median(rise_s[low])) if hot.sum() >= 50 and low.any() else 0.0
    if ds <= max(float(np.median(rise_s[low])) if low.any() else 0.0, 1.0):     # nothing bright above the tissue
        return 0.0, int(hot.sum())
    k = (np.median(rise_t[hot]) - np.median(rise_t[low])) / ds
    return (float(k) if np.isfinite(k) and k > 0 else 0.0), int(hot.sum())


def brightness(source: np.ndarray) -> float:
    """How bright a source is above its glass (its 99.5th percentile): of several slides, the brightest decides."""
    pos = np.asarray(source, np.float32)
    pos = pos[pos > 0]
    return float(np.percentile(pos, 99.5) - glass_level(pos)) if pos.size else 0.0


# ------------------------------------------------------------------------------------------------ applying

_kern = None
_kern_failed = False


def _kernels():
    global _kern, _kern_failed
    if _kern is None and not _kern_failed:
        try:
            from . import _atlas_kernel                         # noqa: PLC0415
            _kern = _atlas_kernel
        except Exception as exc:                                # noqa: BLE001
            _kern_failed = True
            log.debug("bleed-through: compiled loop unavailable (%s) - numpy", exc)
    return _kern


def apply(target: np.ndarray, sources: list, compiled: bool = True) -> np.ndarray:
    """`target` with its bleed-through taken off: sources [(source image, fraction, the source's tissue level), ...]
    (the same pixels as `target`). float32 whole counts, 1-65535 where the target was imaged, 0 where it was not.
    One source compiled (unmix_view: the numpy arithmetic, to the last bit), else numpy."""
    t = np.asarray(target)
    kern = _kernels() if compiled else None
    if kern is not None and len(sources) == 1 and t.ndim == 2 and t.size:
        s, frac, bg = sources[0]
        s = np.asarray(s)
        if s.shape == t.shape:
            out = np.empty(t.shape, np.float32)
            kern.unmix_view(np.ascontiguousarray(t), np.ascontiguousarray(s), 0, t.shape[0], t.shape[1], 1,
                            np.float32(frac), np.float32(bg), out)
            return out
    out = t.astype(np.float32, copy=True)
    for s, frac, bg in sources:
        out -= np.float32(frac) * np.maximum(np.asarray(s, np.float32) - np.float32(bg), np.float32(0.0))
    return np.where(t > 0, np.clip(np.rint(out), 1.0, 65535.0), 0.0).astype(np.float32)


def apply_u16(target: np.ndarray, sources: list, band_px: int = 4_000_000, threads: int = 0) -> np.ndarray:
    """apply() as uint16, a band of rows at a time on threads (the compiled loop lets go of the interpreter): a whole
    slide (hundreds of megapixels) without a float32 copy of it. `threads` 0: half the cores, at most four."""
    import os                                                   # noqa: PLC0415
    t = np.asarray(target)
    out = np.empty(t.shape, np.uint16)
    rows = max(1, band_px // max(1, t.shape[1])) if t.ndim == 2 else t.shape[0]
    starts = list(range(0, t.shape[0], rows))

    def one(r):
        out[r:r + rows] = apply(t[r:r + rows], [(np.asarray(s)[r:r + rows], k, bg) for s, k, bg in sources])
    n = threads or max(1, min(4, (os.cpu_count() or 2) // 2))
    if n < 2 or len(starts) < 2:
        for r in starts:
            one(r)
        return out
    from concurrent.futures import ThreadPoolExecutor            # noqa: PLC0415
    with ThreadPoolExecutor(n, thread_name_prefix="unmix") as pool:
        list(pool.map(one, starts))
    return out
