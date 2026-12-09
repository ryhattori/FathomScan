"""Auto exposure: each channel's exposure found from the field in view.

Why (user, 2026-10-21): an exposure set by eye in the live view clipped half a
scan's tissue - the preview was then unbinned and is stretched to its own
range, so a well-filled picture says nothing about clipping.

What it aims at: a high percentile of the frame (its brightest 0.1 % left
out, so a speck of dust or a hot pixel decides nothing) at AUTO_TARGET of full
scale - headroom for fields brighter than the one in view. On the 21 Oct slide
(473, binned) a typical field gives 155 ms, against the 150 ms read off its
scans by hand; from its dimmest tenth of fields 200 ms, which clips 0.05 % of
its tissue, from its brightest tenth 115 ms.

How: the camera is linear (gamma off, 12 bits), so the level follows the
exposure on a straight line with a small offset (the pedestal, any glow). The
first frame is taken at the exposure set now; a clipped one is shortened and a
too-dark one lengthened until it can be measured; the next exposure is read off
the line through the origin, then off the line through the last two frames,
until a frame lands on the target. Two or three frames a channel usually.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

AUTO_PERCENTILE = 99.9         # the level measured: this percentile of the frame
AUTO_TARGET = 0.5              # ... put at this share of full scale
AUTO_TOLERANCE = 0.05          # a frame within this share of the target is there
AUTO_CLIPPED_MAX = 0.001       # a frame with more of its pixels at full scale is shortened
AUTO_DIM = 0.03                # a frame with its level below this share of full scale is lengthened
AUTO_STEP = 4.0                # by this factor
AUTO_MAX_FRAMES = 8
AUTO_FLAT = 1.3                # level / median below this: hardly any structure in view
SATURATED_AT = 0.995           # of full scale: a pixel counted as clipped (as the live view's readout)


@dataclass
class ExposureResult:
    exposure_us: float             # the exposure found - the last frame's, so measured
    level: float                   # its AUTO_PERCENTILE, as a share of full scale
    clipped: float                 # the share of its pixels at full scale
    contrast: float                # its level over its median: ~1 when nothing but glass is in view
    limited: str = ""              # "longest" / "shortest": the allowed range stopped it; "unsettled": out of frames
    tries: list = field(default_factory=list)   # (exposure_us, level, clipped) of each frame

    @property
    def frames(self) -> int:
        return len(self.tries)


def full_scale(frame: np.ndarray) -> float:
    return float(np.iinfo(frame.dtype).max) if np.issubdtype(frame.dtype, np.integer) else 1.0


def measure(frame: np.ndarray) -> tuple:
    """(level, clipped share, contrast) of a frame: its AUTO_PERCENTILE and its share of pixels at full scale,
    over every fourth pixel each way (a 12-MPix frame needs no more), and the level over the median."""
    sample = np.asarray(frame)[::4, ::4]
    full = full_scale(sample)
    flat = sample.ravel()
    level = float(np.percentile(flat, AUTO_PERCENTILE)) / full
    clipped = float(np.count_nonzero(flat >= full * SATURATED_AT)) / max(1, flat.size)
    median = float(np.median(flat)) / full
    return level, clipped, level / max(median, 1e-9)


def find_exposure(grab: Callable[[float], np.ndarray], start_us: float, lo_us: float, hi_us: float,
                  target: float = AUTO_TARGET, max_frames: int = AUTO_MAX_FRAMES) -> ExposureResult:
    """The exposure (us, within lo_us..hi_us) at which grab(exposure) frames have their level at `target`."""
    tries: list = []

    def clamp(e: float) -> float:
        return float(min(hi_us, max(lo_us, e)))

    def take(e: float) -> tuple:
        lvl, clp, con = measure(grab(e))
        tries.append((e, lvl, clp))
        return lvl, clp, con

    e = clamp(start_us)
    lvl, clp, con = take(e)
    prev = None                                          # the last frame on the line, for its slope
    while len(tries) < max_frames:
        if clp > AUTO_CLIPPED_MAX:                       # clipped: its level says nothing - shorter, then afresh
            if e <= lo_us:
                break
            e, prev = clamp(e / (AUTO_STEP if clp > 0.1 else 2.0)), None
        elif lvl < AUTO_DIM:                             # too dark to measure: longer
            if e >= hi_us:
                break
            e, prev = clamp(e * AUTO_STEP), None
        elif abs(lvl - target) <= AUTO_TOLERANCE * target:
            break
        else:                                            # through the origin, then through the last two frames
            slope = (lvl - prev[1]) / (e - prev[0]) if prev is not None and e != prev[0] else 0.0
            e_new = clamp(e + (target - lvl) / slope if slope > 0 else e * target / lvl)
            if abs(e_new - e) <= 0.01 * e:               # held at a bound of the range
                break
            prev, e = (e, lvl), e_new
        lvl, clp, con = take(e)
    limited = ""
    if e >= hi_us and lvl < target * (1 - AUTO_TOLERANCE):
        limited = "longest"
    elif e <= lo_us and (lvl > target * (1 + AUTO_TOLERANCE) or clp > AUTO_CLIPPED_MAX):
        limited = "shortest"
    elif clp > AUTO_CLIPPED_MAX or abs(lvl - target) > 3 * AUTO_TOLERANCE * target:
        limited = "unsettled"                            # out of frames before it landed
    return ExposureResult(e, lvl, clp, con, limited, tries)


def rounded_us(exposure_us: float) -> float:
    """An exposure to two significant figures (141.3 ms -> 140 ms, 5.73 -> 5.7): what the table shows."""
    if exposure_us <= 0:
        return exposure_us
    digits = 1 - int(np.floor(np.log10(exposure_us)))
    return float(round(exposure_us, digits))
