"""Seam-local warping: measured, gated, and it actually closes the seam.

Two tiles are cut from one texture with the right one's content displaced a
known few pixels - the content-side mismatch the 2026-08-23 census left
(2-4 um at ~5% of seams, varying along the seam, unfixable by placement).
The module must measure it, warp both contributions to meet, and refuse to
act on featureless or absurd measurements.

    python tests/test_seamwarp.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import tifffile  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

from fathomscan.detail import DetailPlan, DetailRenderer, TilePlacement  # noqa: E402
from fathomscan.seamwarp import (  # noqa: E402
    FieldWarp, SeamWarpStore, field_of, find_pairs, measure_pair,
    measure_plan_warps, pair_key,
)

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}"
          + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


SCRATCH = Path(__file__).resolve().parent / "_seamwarp_scratch"
SCRATCH.mkdir(exist_ok=True)

# One texture; the right tile's content displaced by a known amount.
DX, DY = 3.0, -2.0
rng = np.random.default_rng(7)
# Structure at more than one scale: pure low-pass noise leaves phase
# correlation nothing but quantisation noise to whiten, and the measured
# shift dilutes - real tissue is broadband, the test texture must be too.
base = (gaussian_filter(rng.normal(0.0, 1.0, (1000, 1500)), 2.5)
        + 0.4 * gaussian_filter(rng.normal(0.0, 1.0, (1000, 1500)), 0.8))
tex = (3000.0 + 900.0 * base / base.std()).astype(np.float64)
shifted = np.roll(np.roll(tex, int(DY), axis=0), int(DX), axis=1)

TW, TH = 800, 1000
A_PATH = SCRATCH / "r000_c000_ch385.tif"
B_PATH = SCRATCH / "r000_c001_ch385.tif"
tifffile.imwrite(A_PATH, np.clip(tex[:, :TW], 0, 65535).astype(np.uint16))
tifffile.imwrite(B_PATH, np.clip(shifted[:, 600:600 + TW], 0,
                                 65535).astype(np.uint16))

a = TilePlacement(channel="385", source=str(A_PATH), left=0.0, top=0.0,
                  tile_w=TW, tile_h=TH)
b = TilePlacement(channel="385", source=str(B_PATH), left=600.0, top=0.0,
                  tile_w=TW, tile_h=TH)
plan = DetailPlan(tiles=[a, b], tile_px=(TW, TH), rotation_deg=0.0,
                  ramp_px=(100, 100), blend=True,
                  channels={"385": {"colour": (255, 255, 255), "black": 0,
                                    "white": 65535, "visible": True}},
                  profiles={"385": None})
renderer = DetailRenderer(cache_size=8)

print("== measurement ==")
pairs = find_pairs([a, b], TW, TH)
check("the pair is found as an X seam",
      len(pairs) == 1 and pairs[0][0] == "x", str(pairs))
warps, stats, _levels = measure_plan_warps(plan, renderer, scale=1.0,
                                  um_per_out_px=1.0)
check("one seam measured", stats["seams"] == 1, str(stats))
fa = warps.get(field_of(str(A_PATH)))
fb = warps.get(field_of(str(B_PATH)))
check("both fields got a warp edge",
      fa is not None and "r" in fa.edges and fb is not None
      and "l" in fb.edges, str(warps.keys()))
_, adx, ady, band, asharp, _alev = fa.edges["r"]
_, _, _, _, bsharp, _blev = fb.edges["l"]
check("the displacement magnitude is recovered",
      abs(abs(np.median(adx)) - abs(DX)) < 0.5
      and abs(abs(np.median(ady)) - abs(DY)) < 0.5,
      f"dx {np.median(adx):+.2f} dy {np.median(ady):+.2f}")
check("the taper spans the overlap", abs(band - 200.0) < 1e-6, f"{band}")
check("median magnitude is honest",
      2.5 < stats["median_um"] < 4.5, str(stats))

print("\n== the warp closes the seam ==")


def band_sharpness(with_warps):
    plan.warps = with_warps
    planes = renderer.render_planes(plan, 620, 200, 780, 800, 160, 600,
                                    ["385"])
    g = planes["385"]
    return float(np.mean(np.diff(g, axis=1) ** 2)
                 + np.mean(np.diff(g, axis=0) ** 2))


dull = band_sharpness(None)
crisp = band_sharpness(warps)
check("the doubled band gets sharper once warped",
      crisp > dull * 1.15, f"{dull:.1f} -> {crisp:.1f}")

# Against ground truth: a correct warp makes both contributions land at the
# same place, so the composite should nearly equal the warped left tile
# alone - while the unwarped composite differs from the plain left tile by
# the full doubled spread.
def solo_a(with_warps):
    solo = DetailPlan(tiles=[a], tile_px=(TW, TH), rotation_deg=0.0,
                      ramp_px=(100, 100), blend=False, channels=plan.channels,
                      profiles={"385": None}, warps=with_warps)
    return renderer.render_planes(solo, 620, 200, 780, 800, 160, 600,
                                  ["385"])["385"]


def composite(with_warps):
    plan.warps = with_warps
    return renderer.render_planes(plan, 620, 200, 780, 800, 160, 600,
                                  ["385"])["385"]


def grad_diff(x, y):
    return float(np.mean(np.abs(np.diff(x - y, axis=1))))


worse = grad_diff(composite(None), solo_a(None))
better = grad_diff(composite(warps), solo_a(warps))
check("the warped composite matches its own warped tile",
      better < worse * 0.6, f"{worse:.2f} -> {better:.2f}")

print("\n== gates ==")
flat = np.full((TH, TW), 1200, np.uint16)
FA = SCRATCH / "r010_c000_ch385.tif"
FB = SCRATCH / "r010_c001_ch385.tif"
tifffile.imwrite(FA, flat)
tifffile.imwrite(FB, flat)
fa2 = TilePlacement(channel="385", source=str(FA), left=0.0, top=0.0,
                    tile_w=TW, tile_h=TH)
fb2 = TilePlacement(channel="385", source=str(FB), left=600.0, top=0.0,
                    tile_w=TW, tile_h=TH)
check("featureless tiles measure nothing",
      measure_pair(renderer, "x", fa2, fb2, (TW, TH), 0.0, (100, 100),
                   1.0, 1.0) == [])

big = np.clip(np.roll(tex, 14, axis=1)[:, 600:600 + TW], 0,
              65535).astype(np.uint16)
BB = SCRATCH / "r020_c001_ch385.tif"
tifffile.imwrite(BB, big)
bb = TilePlacement(channel="385", source=str(BB), left=600.0, top=0.0,
                   tile_w=TW, tile_h=TH)
check("a shift past the clamp is refused (mismeasure, not correction)",
      measure_pair(renderer, "x", a, bb, (TW, TH), 0.0, (100, 100),
                   1.0, 1.0) == [])

print("\n== the store hands scan-time measurements to the stitcher ==")
store = SeamWarpStore()
store.put(pair_key("x", a, b), [(0.5, -DX, -DY, 1.0, 1.0)])
w2, s2, _l2 = measure_plan_warps(plan, renderer, scale=1.0, um_per_out_px=1.0,
                            store=store)
check("a stored seam is not re-measured",
      s2["from_scan"] == 1 and s2["measured_now"] == 0, str(s2))
check("stored knots build the same warp edges",
      field_of(str(A_PATH)) in w2 and "r" in w2[field_of(str(A_PATH))].edges)

print("\n== sharpness weighting ==")
check("the two tiles' sharpness factors multiply to 1",
      abs(float(np.median(asharp)) * float(np.median(bsharp)) - 1.0) < 1e-3,
      f"{np.median(asharp):.3f} x {np.median(bsharp):.3f}")
# One tile deliberately softened: the blur must lose the overlap.
soft = SCRATCH / "r030_c001_ch385.tif"
from scipy.ndimage import gaussian_filter as _gf  # noqa: E402
tifffile.imwrite(soft, np.clip(_gf(shifted[:, 600:600 + TW], 2.0), 0,
                               65535).astype(np.uint16))
bs = TilePlacement(channel="385", source=str(soft), left=600.0, top=0.0,
                   tile_w=TW, tile_h=TH)
kn = measure_pair(renderer, "x", a, bs, (TW, TH), 0.0, (100, 100), 1.0, 1.0)
ratios = [q[3] for q in kn]
check("the sharp tile is favored over a blurred neighbor",
      ratios and min(ratios) > 1.3, f"ratios {[round(r, 2) for r in ratios]}")
w2 = {}
from fathomscan.seamwarp import _apply_knots  # noqa: E402
_apply_knots(w2, "x", a, bs, kn, TW, TH)
wa = w2[field_of(str(A_PATH))].weight(np.array([TW - 1.0]), np.array([500.0]),
                                     TW, TH)
wb = w2[field_of(str(soft))].weight(np.array([0.0]), np.array([500.0]), TW, TH)
check("its blend weight rises while the blurred one's falls",
      wa is not None and wb is not None and wa[0, 0] > 1.2 and wb[0, 0] < 0.85,
      f"sharp {None if wa is None else wa[0,0]:.2f} "
      f"soft {None if wb is None else wb[0,0]:.2f}")
check("a tie leaves the blend alone",
      FieldWarp(edges={"r": (np.array([0.5]), np.array([0.0]),
                             np.array([0.0]), 200.0, np.array([1.0]))}
                ).weight(np.array([TW - 1.0]), np.array([5.0]), TW, TH) is None)

print("\n== eval geometry ==")
fw = FieldWarp()
fw.edges["r"] = (np.array([0.5]), np.array([2.0]), np.array([0.0]), 200.0,
                 np.array([1.0]))
dux, _ = fw.eval(np.array([TW - 1.0, TW - 100.0, TW - 199.0, 100.0]),
                 np.array([500.0]), TW, TH)
check("full at its edge, half mid-overlap, gone at the interior",
      abs(dux[0, 0] - 2.0) < 0.05 and abs(dux[0, 1] - 1.0) < 0.05
      and dux[0, 2] < 0.1 and dux[0, 3] == 0.0,
      str(dux))

for f in SCRATCH.glob("*"):
    f.unlink()
SCRATCH.rmdir()

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All seam-warp checks passed.")
