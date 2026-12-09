"""Cropping the dim frame rim out of the OUTPUT, not out of registration.

The epi-illuminator fills ~12.4 mm of this 17.5 mm sensor, so a frame's outer
rim is dim, noisy once the flat divides by ~0.12 there, and is exactly where
every seam lands. `usable_fraction` removes it from what gets painted while
leaving the whole frame available for registration, and the scan grid steps
by the usable part so nothing is left unpainted.

    python tests/test_usable_fraction.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401

import numpy as np  # noqa: E402

from fathomscan.acquisition import Acquisition, ScanConfig  # noqa: E402
from fathomscan.detail import plan_from_mosaic, usable_mask  # noqa: E402
from fathomscan.hardware import ChannelSpec  # noqa: E402
from fathomscan.mosaic import Mosaic  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


print("== the mask keeps the middle and drops the rim ==")
m = usable_mask((200, 300), 0.9)
check("center is fully kept", m[100, 150] == 1.0, str(m[100, 150]))
check("corners are dropped", m[0, 0] == 0.0 and m[-1, -1] == 0.0)
check("about the right area survives", 0.78 < float((m > 0.5).mean()) < 0.84,
      f"{float((m > 0.5).mean()):.3f}")
edge = m[100, :]
check("the edge is feathered, not a hard step",
      0 < len(np.unique(edge[(edge > 0) & (edge < 1)])) , "no partial values")
check("fraction 1.0 is a no-op", float(usable_mask((50, 60), 1.0).min()) == 1.0)
check("a nonsense fraction is a no-op, not a blank frame",
      float(usable_mask((50, 60), 0.0).min()) == 1.0
      and float(usable_mask((50, 60), 1.5).min()) == 1.0)

print("\n== the mosaic stops painting the rim ==")
mos = Mosaic(positions=[(0, 0), (900, 0)], fov_um=(1000.0, 750.0),
             channels=["a"], align=False, flatten=False, blend=True)
shape = mos.tile_px()[::-1]
full = mos._blend_weight(shape).copy()
mos.usable_fraction = 0.9
crop = mos._blend_weight(shape)
check("the corner weight goes to zero", float(crop[0, 0]) == 0.0,
      str(float(crop[0, 0])))
check("the center weight is untouched",
      abs(float(crop[shape[0] // 2, shape[1] // 2])
          - float(full[shape[0] // 2, shape[1] // 2])) < 1e-6)
check("the cache did not serve the uncropped map",
      float(crop.sum()) < float(full.sum()),
      f"{float(crop.sum()):.0f} vs {float(full.sum()):.0f}")

print("\n== registration still sees the whole frame ==")
# _turned/_flatten_tile feed registration and are upstream of the weight;
# the crop must not alter the tile data itself.
rng = np.random.default_rng(4)
tile = (rng.random(shape) * 20000 + 5000).astype(np.uint16)
mos.usable_fraction = 1.0
a = mos._turned(mos.thumbnail(tile))[0]
mos.usable_fraction = 0.85
b = mos._turned(mos.thumbnail(tile))[0]
check("the tile handed to registration is unchanged by the crop",
      np.array_equal(np.asarray(a), np.asarray(b)))

print("\n== the plan carries it to the renderer ==")
mos.usable_fraction = 0.85
plan = plan_from_mosaic(mos, only_visible=False)
check("plan.usable_fraction matches the mosaic",
      abs(plan.usable_fraction - 0.85) < 1e-9, str(plan.usable_fraction))

print("\n== the scan grid steps by the USABLE field, so nothing is unpainted ==")
FOV = (2826.24, 2070.0)
spec = ChannelSpec("385", 1, 1, 1.0, 75000.0)


def grid_for(fraction):
    cfg = ScanConfig(corner_a=(9567.0, 17247.0), corner_b=(23541.0, 28312.0),
                     fov_um=FOV, channels=[spec], output_dir=Path("."),
                     min_overlap=0.12, usable_fraction=fraction)
    acq = Acquisition.__new__(Acquisition)      # grid only; no hardware
    acq.config = cfg
    f = float(cfg.usable_fraction)
    from fathomscan.tiling import compute_grid
    return compute_grid(cfg.corner_a, cfg.corner_b,
                        (FOV[0] * f, FOV[1] * f), cfg.min_overlap,
                        cfg.serpentine)


for frac in (1.0, 0.9, 0.85):
    g = grid_for(frac)
    xs = sorted({t.x_um for t in g.tiles})
    ys = sorted({t.y_um for t in g.tiles})
    step_x, step_y = xs[1] - xs[0], ys[1] - ys[0]
    check(f"crop {frac}: the step fits inside the usable field",
          step_x <= FOV[0] * frac + 1e-6 and step_y <= FOV[1] * frac + 1e-6,
          f"step {step_x:.0f}x{step_y:.0f} vs usable "
          f"{FOV[0]*frac:.0f}x{FOV[1]*frac:.0f}")
    band_x, band_y = FOV[0] * frac - step_x, FOV[1] * frac - step_y
    check(f"crop {frac}: a real blend band survives",
          band_x > 100 and band_y > 100, f"{band_x:.0f} x {band_y:.0f} um")

check("cropping costs tiles, and only a few",
      1.0 < len(grid_for(0.9).tiles) / len(grid_for(1.0).tiles) < 1.4,
      f"{len(grid_for(0.9).tiles)} vs {len(grid_for(1.0).tiles)}")

print()
print("== the drawn region is what comes out, at every crop ==")
# The bug this guards: Region.corners insets the tile centers by half a
# field so no tile hangs outside the drawn rectangle. With a crop only the
# CENTRAL part is painted, so insetting by half the FULL frame leaves a
# (1 - crop) x fov / 2 strip of the region unpainted on every edge - 424 um
# in x at the 0.70 crop that exposed it on 2026-08-26.
from fathomscan.regions import Region  # noqa: E402
from fathomscan.tiling import compute_grid  # noqa: E402

REG = Region(name="a", x0_um=9000.0, y0_um=17000.0,
             x1_um=23000.0, y1_um=26000.0)
for frac in (1.0, 0.9, 0.7):
    a, b = REG.corners(FOV, frac)
    o = 1.0 - (1.0 - 0.30) / frac if frac < 1.0 else 0.30
    g = compute_grid(a, b, (FOV[0] * frac, FOV[1] * frac), max(o, 0.05), True)
    xs = sorted({t.x_um for t in g.tiles})
    ys = sorted({t.y_um for t in g.tiles})
    px0, px1 = xs[0] - FOV[0] * frac / 2, xs[-1] + FOV[0] * frac / 2
    py0, py1 = ys[0] - FOV[1] * frac / 2, ys[-1] + FOV[1] * frac / 2
    check(f"crop {frac}: the painted area reaches every edge of the region",
          px0 <= 9000.5 and px1 >= 22999.5
          and py0 <= 17000.5 and py1 >= 25999.5,
          f"painted x {px0:.0f}..{px1:.0f}, y {py0:.0f}..{py1:.0f}")

check("a crop of 0 or nonsense falls back to the whole field",
      REG.corners(FOV, 0.0) == REG.corners(FOV, 1.0)
      and REG.corners(FOV, 5.0) == REG.corners(FOV, 1.0))

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All usable-fraction checks passed.")
