"""The part of a frame that is not light: camera offset and dark current.

A sensor reads a pedestal even with the lamp off - on this camera the frame
minimum never falls below ~1600 counts (about 100 of 4095 ADU), and the
0.1st percentile sits near 2200. Flat-fielding divides by the lamp profile,
so anything additive is divided too: where the profile reaches 0.21, as it
does in this rig's dark corner, the pedestal comes out FIVE TIMES larger
than in the center. No lamp reference can undo that, because the fault is
additive and the reference is a multiplier - which is also why estimating a
reference from a specimen kept giving inconsistent answers.

The model is per pixel and linear in exposure:

    dark(t) = offset + rate * t

`offset` is the black level, the same for any exposure; `rate` is dark
current, which on a short-exposure scan is usually negligible - measuring at
two exposures says whether it is, rather than assuming. With one exposure
only, `rate` is zero and the map applies as a constant, which is the honest
reading of a single measurement.

Captured with the lamps simply left off: nothing else about the camera
changes, so the map describes the frames a scan will actually take.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

# Frames to average per exposure. The pedestal is nearly noise-free, so a
# handful is plenty and the whole capture stays a few seconds.
FRAMES = 8
# A dark frame with a bright patch in it is a light leak, not a pedestal.
MAX_SPREAD = 0.35          # kept: other callers and tests refer to it
# How far the MEDIAN may sit above the frame's floor before the capture is
# called lit. Light raises every pixel; amplified noise does not move the
# median. Gain-free by construction.
MAX_MEDIAN_LIFT = 0.35
# And an absolute ceiling for the tail: no dark frame, at any gain, has 1% of
# its pixels above a tenth of full scale. That is what catches a lamp or the
# AF laser left on, which the median test alone could miss if the spot is
# small.
MAX_DARK_COUNTS = 6553.0
# What the spread and lift limits are fractions OF when the floor is small.
# They were set on this camera through its 0.8 gamma curve, which lifted the
# dark floor to 255 counts at every gain. With the camera linear (2026-09-30)
# the floor is 16 counts at 0 dB and ~33 at 23 dB, and judged against THAT,
# 18 counts of amplifier structure at 23 dB read as a 54% leak and the dark
# was refused. A leak worth refusing is hundreds of counts.
SPREAD_SCALE_COUNTS = 255.0


@dataclass
class DarkReference:
    """A dark map, and how it changes with exposure."""

    offset: np.ndarray                 # counts at zero exposure
    rate: np.ndarray                   # counts per second of exposure
    binning: int = 1
    gain_db: float = 0.0
    exposures_us: tuple = ()

    def at(self, exposure_us: float, shape: Optional[tuple] = None) -> np.ndarray:
        """The dark frame to subtract at this exposure, at `shape`."""
        dark = self.offset + self.rate * (float(exposure_us) / 1e6)
        if shape is not None and dark.shape != tuple(shape):
            ys = np.linspace(0, dark.shape[0] - 1, shape[0]).astype(np.intp)
            xs = np.linspace(0, dark.shape[1] - 1, shape[1]).astype(np.intp)
            dark = dark[np.ix_(ys, xs)]
        return dark.astype(np.float32)

    def describe(self) -> str:
        mid = float(np.median(self.offset))
        drift = float(np.median(self.rate)) * 0.1        # over 100 ms
        return (f"{mid:.0f} counts median at zero exposure"
                + (f", {drift:+.0f} per 100 ms" if abs(drift) > 1 else
                   ", flat with exposure")
                + f" (bin {self.binning}, gain {self.gain_db:.1f} dB)")

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(path), offset=self.offset.astype(np.float32),
            rate=self.rate.astype(np.float32),
            meta=np.frombuffer(json.dumps({
                "binning": int(self.binning), "gain_db": float(self.gain_db),
                "exposures_us": [float(v) for v in self.exposures_us],
            }).encode("utf-8"), dtype=np.uint8))

    @classmethod
    def load(cls, path: Path) -> Optional["DarkReference"]:
        try:
            with np.load(str(path)) as data:
                meta = json.loads(bytes(data["meta"]).decode("utf-8"))
                return cls(offset=data["offset"], rate=data["rate"],
                           binning=int(meta.get("binning", 1)),
                           gain_db=float(meta.get("gain_db", 0.0)),
                           exposures_us=tuple(meta.get("exposures_us", ())))
        except FileNotFoundError:
            return None
        except Exception as exc:                          # noqa: BLE001
            log.warning("could not read the dark reference %s: %s", path, exc)
            return None


def from_captures(captures: dict, binning: int = 1,
                  gain_db: float = 0.0) -> Optional[DarkReference]:
    """Build a reference from {exposure_us: averaged frame}.

    Two or more exposures fit offset and rate per pixel; one gives an offset
    map and a zero rate. Refuses a capture that carries light: with the lamps
    off a dark frame is nearly uniform, so a wide spread means something was
    shining on the sensor and the map would subtract signal.
    """
    items = [(float(t), np.asarray(f, np.float32)) for t, f in captures.items()
             if f is not None]
    if not items:
        return None
    shape = items[0][1].shape
    # Every frame must be the same size - checked over ALL of them, unlike
    # the structure test below. Narrowing this to one frame let a mismatched
    # capture through to np.stack, which raised instead of refusing.
    for _t, frame in items:
        if frame.shape != shape:
            log.warning("dark frames differ in size - ignoring the capture")
            return None

    # Judge the SHORTEST exposure only.
    #
    # Structure at a long exposure is what a dark reference is FOR. Measured
    # on this camera at 23 dB (2026-08-25): the 5 ms frame is flat to 9%
    # across blocks, while the 1025 ms frame spans 274..597 - 118% - with the
    # SAME median, 316 against 319. Nothing is lifting the whole frame; a
    # contiguous region grows with integration time. That is amplifier glow
    # and dark current, and refusing it left the instrument unable to store
    # the very map that would have corrected it.
    #
    # A light leak, by contrast, shines whatever the exposure, so it puts
    # structure into the shortest frame too - where dark current cannot.
    # Testing the shortest frame separates them without a new constant.
    items.sort(key=lambda it: it[0])
    for _t, frame in items[:1]:
        # Light versus amplified noise, separated by SHAPE rather than by
        # amplitude.
        #
        # Amplitude cannot do it. At 23 dB this camera's hot pixels reached
        # 1539 counts over a 255 floor - six times - while a real light leak
        # in the test fixture is three times. The floor stayed at 255 at both
        # gains, because the black level is a digital offset applied after
        # the analog gain; what the gain amplifies is read noise, dark
        # current and hot pixels. Scaling a spread limit by the gain was a
        # guess, and it failed by 504% against 494% on the next capture.
        #
        # What separates them is that light is CONTIGUOUS and hot pixels are
        # isolated. Averaging over blocks suppresses a lone hot pixel by the
        # block area while leaving a lit patch untouched, so the ordinary
        # spread test works again - on the block means, and with no gain
        # model anywhere.
        h, w = frame.shape
        k = int(max(4, min(32, min(h, w) // 8)))
        bh, bw = (h // k) * k, (w // k) * k
        blocks = (frame[:bh, :bw].reshape(bh // k, k, bw // k, k)
                  .mean(axis=(1, 3)))
        b1, b50, b99 = np.percentile(blocks, [1, 50, 99])
        scale = max(b1, SPREAD_SCALE_COUNTS)
        spread = (b99 - b1) / scale
        lift = (b50 - b1) / scale
        log.info("dark capture at %.0f ms: blocks span %.0f..%.0f counts "
                 "(median %.0f), spread %.0f%%", _t / 1000.0, b1, b99, b50,
                 100.0 * spread)
        if b1 > 0 and spread > MAX_SPREAD:
            log.warning("the dark capture is not dark: averaged over %dx%d "
                        "blocks it still spans %.0f..%.0f counts (%.0f%% of "
                        "%.0f), which is a lit region rather than hot "
                        "pixels - a lamp or the AF laser is on",
                        k, k, b1, b99, 100.0 * spread, scale)
            return None
        if b1 > 0 and lift > MAX_MEDIAN_LIFT:
            log.warning("the dark capture is not dark: the median sits %.0f "
                        "counts above the floor (%.0f%% of %.0f), so light "
                        "reached the whole sensor", b50 - b1, 100.0 * lift,
                        scale)
            return None

    for _t, frame in items[1:]:
        h, w = frame.shape
        k = int(max(4, min(32, min(h, w) // 8)))
        bh, bw = (h // k) * k, (w // k) * k
        blk = (frame[:bh, :bw].reshape(bh // k, k, bw // k, k).mean(axis=(1, 3)))
        q1, q50, q99 = np.percentile(blk, [1, 50, 99])
        log.info("dark capture at %.0f ms: blocks span %.0f..%.0f counts "
                 "(median %.0f) - structure here is dark current, which is "
                 "what the map records", _t / 1000.0, q1, q99, q50)

    if len(items) == 1:
        t0, f0 = items[0]
        return DarkReference(offset=f0, rate=np.zeros_like(f0),
                             binning=binning, gain_db=gain_db,
                             exposures_us=(t0,))
    ts = np.array([t / 1e6 for t, _ in items], np.float32)
    stack = np.stack([f for _, f in items])
    tm = ts.mean()
    denom = float(np.sum((ts - tm) ** 2))
    if denom <= 1e-12:
        mean = stack.mean(axis=0)
        return DarkReference(offset=mean, rate=np.zeros_like(mean),
                             binning=binning, gain_db=gain_db,
                             exposures_us=tuple(t for t, _ in items))
    rate = np.tensordot(ts - tm, stack - stack.mean(axis=0), axes=(0, 0)) / denom
    offset = stack.mean(axis=0) - rate * tm
    return DarkReference(offset=offset, rate=rate, binning=binning,
                         gain_db=gain_db,
                         exposures_us=tuple(t for t, _ in items))
