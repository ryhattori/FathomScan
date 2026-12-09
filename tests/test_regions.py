"""Regions drawn on an overview must become the right patch of slide.

The chain is: a rectangle dragged on the mosaic -> mosaic pixels -> stage
micrometers -> tile centers -> a grid. A sign error anywhere in it scans the
wrong part of the slide, which is only obvious hours later.

    python tests/test_regions.py
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fathomscan.mosaic import Mosaic  # noqa: E402
from fathomscan.regions import (  # noqa: E402
    Region, from_drag, next_name, summarise, total_area_mm2,
)
from fathomscan.tiling import compute_grid  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


FOV = (2826.24, 2070.0)

print("== a region is a rectangle on the slide ==")
r = Region("roi1", 1000.0, 2000.0, 6000.0, 5000.0)
check("width and height", r.width_um == 5000.0 and r.height_um == 3000.0)
check("area in mm2", abs(r.area_mm2 - 15.0) < 1e-9, str(r.area_mm2))
check("centre", r.centre() == (3500.0, 3500.0), str(r.centre()))

for label, args in (("zero width", ("a", 1.0, 0.0, 1.0, 5.0)),
                    ("zero height", ("a", 0.0, 1.0, 5.0, 1.0))):
    try:
        Region(*args)
        check(f"{label} is refused", False, "no error raised")
    except ValueError:
        check(f"{label} is refused", True)

print("\n== dragging in any direction gives the same region ==")
a = from_drag(6000.0, 5000.0, 1000.0, 2000.0, "roi1")
b = from_drag(1000.0, 2000.0, 6000.0, 5000.0, "roi1")
check("bottom-right to top-left matches the reverse", a == b, f"{a} vs {b}")
check("corners are ordered", a.x0_um < a.x1_um and a.y0_um < a.y1_um)
try:
    from_drag(100.0, 100.0, 101.0, 900.0, "roi1", min_um=200.0)
    check("a sliver is refused", False, "no error raised")
except ValueError as exc:
    check("a sliver is refused", "drag a larger one" in str(exc), str(exc))

print("\n== the grid covers the region, not just its center ==")
big = Region("roi1", 0.0, 0.0, 12000.0, 9000.0)
ca, cb = big.corners(FOV)
grid = compute_grid(ca, cb, FOV, 0.2)
xs = [t.x_um for t in grid]
ys = [t.y_um for t in grid]
left_edge = min(xs) - FOV[0] / 2
right_edge = max(xs) + FOV[0] / 2
top_edge = min(ys) - FOV[1] / 2
bottom_edge = max(ys) + FOV[1] / 2
check("the tiles reach the left edge", abs(left_edge - big.x0_um) < 1.0,
      f"{left_edge:.1f} vs {big.x0_um}")
check("and the right edge", abs(right_edge - big.x1_um) < 1.0,
      f"{right_edge:.1f} vs {big.x1_um}")
check("and the top", abs(top_edge - big.y0_um) < 1.0, f"{top_edge:.1f}")
check("and the bottom", abs(bottom_edge - big.y1_um) < 1.0, f"{bottom_edge:.1f}")
check("without wandering outside it",
      left_edge >= big.x0_um - 1 and right_edge <= big.x1_um + 1,
      "tiles spill past the drawn rectangle")

print("\n== a region smaller than one field is a single tile on its middle ==")
tiny = Region("roi1", 5000.0, 5000.0, 5400.0, 5300.0)
ca, cb = tiny.corners(FOV)
check("both corners are the center", ca == cb == tiny.centre(), f"{ca} {cb}")
check("which is one tile", len(compute_grid(ca, cb, FOV, 0.2)) == 1,
      str(len(compute_grid(ca, cb, FOV, 0.2))))

narrow = Region("roi1", 0.0, 0.0, 400.0, 9000.0)      # thin but tall
ca, cb = narrow.corners(FOV)
check("a thin region keeps its long axis tiled",
      ca[0] == cb[0] == narrow.centre()[0] and ca[1] != cb[1], f"{ca} {cb}")

print("\n== names do not collide ==")
check("the first is area1", next_name([]) == "area1")
check("then area2", next_name([Region("area1", 0, 0, 1, 1)]) == "area2")
check("gaps are filled",
      next_name([Region("area1", 0, 0, 1, 1), Region("area3", 0, 0, 1, 1)]) == "area2")

print("\n== a rectangle drawn on the mosaic lands on the right slide area ==")
# Round trip through the mosaic's own mapping, for every flip combination -
# the flips are exactly where a sign error would hide.
positions = [(10000.0 + c * 2261.0, 40000.0 - r * 1656.0)
             for r in range(4) for c in range(5)]
for fx in (False, True):
    for fy in (False, True):
        m = Mosaic(positions, FOV, ["385"], flip_x=fx, flip_y=fy)
        for stage in ((12000.0, 38000.0), (20000.0, 35000.0), (10000.0, 40000.0)):
            px, py = m.px_from_stage(*stage)
            back = m.stage_from_px(px, py)
            ok = abs(back[0] - stage[0]) < m.um_per_px and \
                abs(back[1] - stage[1]) < m.um_per_px
            if not ok:
                check(f"flip_x={fx} flip_y={fy}: {stage} survives the round trip",
                      False, f"came back {back}")
                break
        else:
            check(f"flip_x={fx} flip_y={fy}: stage <-> pixel round trips", True)

print("\n== and the region it produces covers what was drawn ==")
m = Mosaic(positions, FOV, ["385"], flip_x=True)
# Drag a box over the middle of the canvas.
x0, y0 = m.width * 0.25, m.height * 0.25
x1, y1 = m.width * 0.75, m.height * 0.75
ax, ay = m.stage_from_px(x0, y0)
bx, by = m.stage_from_px(x1, y1)
region = from_drag(ax, ay, bx, by, "roi1")
check("the region is a quarter of the canvas area",
      abs(region.width_um - m.width * 0.5 * m.um_per_px) < m.um_per_px,
      f"{region.width_um:.0f} um wide")
inside_x = m.x0_um <= region.x0_um and region.x1_um <= m.x1_um
inside_y = m.y0_um <= region.y0_um and region.y1_um <= m.y1_um
check("and sits inside the scanned area", inside_x and inside_y,
      f"{region} vs x {m.x0_um:.0f}-{m.x1_um:.0f}, y {m.y0_um:.0f}-{m.y1_um:.0f}")

print("\n== summaries ==")
check("no regions says so", "whole marked area" in summarise([]))
regions = [Region("roi1", 0, 0, 2000, 2000), Region("roi2", 5000, 5000, 6000, 7000)]
check("area adds up", abs(total_area_mm2(regions) - (4.0 + 2.0)) < 1e-9,
      str(total_area_mm2(regions)))
text = summarise(regions, FOV)
check("each region is listed", "roi1" in text and "roi2" in text, text)
check("tile counts are given", "tiles" in text, text)

print("\n== a region survives being saved and reloaded ==")
r = Region("roi7", 1.5, 2.5, 3.5, 4.5)
check("round trip", Region.from_dict(r.to_dict()) == r, str(Region.from_dict(r.to_dict())))


print("\n== the area readout uses the SCAN's overlap ==")
# describe() used compute_grid's 0.20 default while scans ran the configured
# value, so one area advertised 48 tiles and then scanned as 35 (2026-08-22).
_r = Region("area1", 0.0, 0.0, 12000.0, 13200.0)
_fov = (2826.24, 2070.0)
_at20 = _r.describe(_fov, 0.20)
_at09 = _r.describe(_fov, 0.09)
check("a different overlap gives a different tile count", _at20 != _at09,
      f"{_at20} | {_at09}")
check("less overlap means fewer tiles",
      int(_at09.split(",")[-1].split()[0]) < int(_at20.split(",")[-1].split()[0]),
      f"{_at09} vs {_at20}")
check("the default is still 0.20 for callers that pass nothing",
      _r.describe(_fov) == _at20)
check("summarise threads it through too",
      summarise([_r], _fov, 0.09) != summarise([_r], _fov, 0.20))

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All region checks passed.")
