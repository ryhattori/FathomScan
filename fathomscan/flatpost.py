"""Post-processing that keeps a flat reference honest after it is measured.

Two automatic steps, both verified end to end on 2026-08-26:

1. deripple() - the shift solver's flat carries 3.5-5.5% rms of ripple at
   its calibration-walk period (7-9 cells; one cell is ~51 stitched px),
   which tiles across every mosaic as a fine lattice. The flat is two
   physical factors, and they want opposite treatment:

       flat = illumination x imaging

   The imaging factor has REAL structure at the ripple scale (the parfocal
   adapter's bore edge), so it must not be smoothed - it is measured
   directly, ripple-free, by photographing a defocused diffuse source under
   the objective. The illumination factor is a physically smooth LED beam,
   so at ripple scale everything in it is artifact. Dividing the imaging
   out, smoothing hard in log space, and multiplying back removes the
   ripple without touching real optics structure. The imaging factor's
   LOW-frequency errors cancel exactly in this construction (divided out,
   multiplied back), so the stored imaging profile only needs to be
   high-frequency clean - a DEFOCUSED capture; focused ones fail (their
   paper texture passed straight through: 473 went 4.13% -> 4.38% WORSE).
   Measured: 385 5.45 -> 2.45%, 473 4.13 -> 1.82%, 568 3.45 -> 1.60% rms.

2. refine_correction() - conditioning for lampcal.refine_from_frames.
   The raw refinement, applied twice, over-corrected the frame edges
   (bright bands at seam columns in dark background) and stamped its own
   64-cell noise into the image. One round, the correction smoothed
   (gaussian 1.5 cells, log space) and capped: background cells near the
   frame edge fail the lit gate, so corrections steeper than the cap are
   extrapolation, not measurement.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

log = logging.getLogger(__name__)

DERIPPLE_SIGMA_CELLS = 2.2
REFINE_SIGMA_CELLS = 1.5
REFINE_BOUNDS = (0.62, 1.35)


def imaging_profile_path(ref_dir: Path, tag: str) -> Path:
    return Path(ref_dir) / f"imaging_profile_{tag}.npy"


def load_imaging_profile(ref_dir: Path, tag: str) -> Optional[np.ndarray]:
    p = imaging_profile_path(ref_dir, tag)
    if not p.exists():
        return None
    try:
        return np.load(str(p)).astype(np.float32)
    except Exception as exc:                                # noqa: BLE001
        log.warning("imaging profile %s unreadable: %s", p.name, exc)
        return None


def ripple_rms(profile: np.ndarray) -> float:
    """High-pass rms of a cell-grid flat, % - the lattice's amplitude."""
    f = np.asarray(profile, np.float64)
    s = f / np.maximum(uniform_filter(f, 9), 1e-6) - 1
    c = s[s.shape[0] // 4:-s.shape[0] // 4 or None,
          s.shape[1] // 4:-s.shape[1] // 4 or None]
    return float(100 * c.std())


def _to_cells(a: np.ndarray, gy: int, gx: int) -> np.ndarray:
    h, w = a.shape
    return a[:h // gy * gy, :w // gx * gx].reshape(
        gy, h // gy, gx, w // gx).mean(axis=(1, 3))


def deripple(profile: np.ndarray, imaging: np.ndarray,
             sigma_cells: float = DERIPPLE_SIGMA_CELLS) -> np.ndarray:
    """The hybrid flat: smooth(profile / imaging) x imaging, scale kept."""
    f = np.asarray(profile, np.float64)
    gy, gx = f.shape
    im = np.asarray(imaging, np.float64)
    if im.shape != f.shape:
        im = _to_cells(im, gy, gx) if im.shape[0] >= gy and im.shape[1] >= gx \
            else np.ones_like(f)
    im = im / im.mean()
    illum = f / np.maximum(im, 1e-3)
    sm = np.exp(gaussian_filter(np.log(np.maximum(illum, 1e-3)),
                                sigma_cells, mode="nearest"))
    out = sm * im
    out *= f.mean() / out.mean()
    return out.astype(np.float32)


def refine_correction(refined: np.ndarray, base: np.ndarray,
                      sigma_cells: float = REFINE_SIGMA_CELLS,
                      bounds: tuple = REFINE_BOUNDS) -> np.ndarray:
    """Condition a lampcal refinement: smooth and cap the CORRECTION."""
    corr = np.asarray(refined, np.float64) / np.maximum(
        np.asarray(base, np.float64), 1e-6)
    corr = np.exp(gaussian_filter(np.log(np.maximum(corr, 1e-3)),
                                  sigma_cells, mode="nearest"))
    corr = np.clip(corr, *bounds)
    out = np.asarray(base, np.float64) * corr
    out /= out.mean()
    return out.astype(np.float32)


# ---------------------------------------------------------------- stray light

# A dark reference has the LED off, so it cannot contain the light that is
# there BECAUSE the LED is on but is not specimen: excitation leaking through
# the emission filter, glass and mounting-medium autofluorescence. That
# additive field survives a perfect multiplicative flat, and it is why the
# tile lattice stayed visible on DIM tissue after every flat improvement of
# 2026-08-26 - on dim tissue the additive term is a large fraction of the
# signal. Bare-glass tiles measure it directly: every slide scan has some.

# Relative, not absolute: on this rig the LED-on background is ~4200 counts
# above dark at 385/75 ms (glass + mounting medium + filter leakage) - an
# absolute "dim" gate of a few hundred counts found NOTHING. Bare-glass
# tiles instead identify themselves by clustering tightly at the scan's
# minimum level; anything within this factor of the dimmest tile is glass.
STRAY_DIM_FACTOR = 1.15
STRAY_MIN_TILES = 4


def stray_path(ref_dir: Path, tag: str, channel: str) -> Path:
    return Path(ref_dir) / f"stray_reference_{tag}_ch{channel}.npy"


def load_stray(ref_dir: Path, tag: str, channel: str):
    """(stray array, exposure_us) or None. Stray scales with exposure."""
    import json
    p = stray_path(ref_dir, tag, channel)
    if not p.exists():
        return None
    try:
        arr = np.load(str(p)).astype(np.float32)
        meta = json.loads(p.with_suffix(".json").read_text())
        return arr, float(meta["exposure_us"])
    except Exception as exc:                                # noqa: BLE001
        log.warning("stray reference %s unreadable: %s", p.name, exc)
        return None


def save_stray(ref_dir: Path, tag: str, channel: str,
               stray: np.ndarray, exposure_us: float, n_tiles: int) -> None:
    import json
    p = stray_path(ref_dir, tag, channel)
    np.save(str(p), stray.astype(np.float32))
    p.with_suffix(".json").write_text(json.dumps(
        {"exposure_us": float(exposure_us), "n_tiles": int(n_tiles),
         "note": "median of bare-glass tiles, dark subtracted; scales "
                 "linearly with exposure"}, indent=1))


def measure_stray(frame_paths, dark: Optional[np.ndarray],
                  dim_factor: float = STRAY_DIM_FACTOR,
                  min_tiles: int = STRAY_MIN_TILES) -> Optional[tuple]:
    """(stray, n_used) from a scan's bare-glass tiles, or None.

    Bare glass = tiles whose median (dark off) sits within `dim_factor` of
    the scan's dimmest tile. The median across them keeps dust specks and
    stray tissue fragments out; a light smooth keeps shot noise out.
    """
    import tifffile                                        # noqa: PLC0415
    levs = []
    for f in frame_paths:
        try:
            a = tifffile.imread(str(f)).astype(np.float32)
        except Exception:                                   # noqa: BLE001
            continue
        d = dark if dark is not None and dark.shape == a.shape else 0.0
        levs.append((float(np.median(a - d)), f))
    if len(levs) < min_tiles:
        return None
    levs.sort()
    cut = levs[0][0] * dim_factor
    picks = [f for lev, f in levs if lev <= cut]
    if len(picks) < min_tiles:
        return None
    stack = []
    for f in picks:
        a = tifffile.imread(str(f)).astype(np.float32)
        d = dark if dark is not None and dark.shape == a.shape else 0.0
        stack.append(a - d)
    stray = np.median(np.stack(stack), axis=0)
    stray = uniform_filter(np.maximum(stray, 0.0), 31)
    return stray.astype(np.float32), len(stack)


def resample_to(a: np.ndarray, shape: tuple) -> np.ndarray:
    ys = np.linspace(0, a.shape[0] - 1, shape[0]).astype(np.intp)
    xs = np.linspace(0, a.shape[1] - 1, shape[1]).astype(np.intp)
    return a[np.ix_(ys, xs)].astype(np.float32)
