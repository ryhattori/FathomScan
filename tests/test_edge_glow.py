"""A coverslip's rim glowing into the mountant beside it (findtissue.edge_glow, Survey.plan_area): drawn maps, 40 um
pixels, the level 730 as on the 12 Nov 2026 survey.

  - a rim along the left side fading 3 mm into the mountant, the whole slide's length, three sections in its
    middle (one touching the glow, its outer strip dim): without the rule the box runs the slide's length; with it,
    the box holds the sections and every section pixel, and not the rim's ends
  - a clean narrow rim with dark glass beyond (side_rims finds it): the boxes as before
  - no rim: no glow found

    python tests/test_edge_glow.py
"""

import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

from fathomscan import findtissue as F  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


M = F.MAP_UM
H, W = 1250, 600                       # 50 x 24 mm
LEVEL = 730.0
yy, xx = np.mgrid[0:H, 0:W].astype(float)
SECTIONS = [(400, 280), (650, 290), (900, 275)]   # centers (row, col): 8 x 6 mm sections


def sections_mask():
    m = np.zeros((H, W), bool)
    for r, c in SECTIONS:
        m |= ((yy - r) / 75.0) ** 2 + ((xx - c) / 100.0) ** 2 <= 1.0
    return m


def draw(rim="glow", seed=3):
    rng = np.random.default_rng(seed)
    img = np.full((H, W), 200.0)
    if rim == "glow":                  # the rim at 2 mm, its glow fading over 1-4 mm, ragged from row to row
        img = np.where((xx >= 47) & (xx <= 52), 2300.0, img)
        fade = np.repeat(rng.uniform(20, 120, H // 25 + 1), 25)[:H, None]
        img = np.maximum(img, np.where(xx > 52, 200 + 1300 * np.exp(-(xx - 52) / fade), 0))
    elif rim == "clean":               # a 1 mm rim, dark glass beyond it
        img = np.where((xx >= 40) & (xx < 65), 2200.0, img)
    sec = sections_mask()
    img = np.where(sec, 1800.0, img)
    dim = sec & ~np.roll(sec, 12, axis=1)           # each section's right-hand 0.5 mm dim (as on slide 2)
    img = np.where(dim, 900.0, img)
    return img + rng.normal(0, 15, img.shape), sec


def plan(img, glow=True):
    s = F.Survey.__new__(F.Survey)
    s.search = [(0.0, 0.0, W * M, H * M)]
    s.fov = (3533.0, 2588.0)
    s.margin_um = 300.0
    s.split = False
    s.tissue_map = lambda a: (img, np.ones(img.shape, bool), (0.0, 0.0))
    return s.plan_area(0, LEVEL, _glow=glow)


def covers(res, sec):
    ys, xs = np.nonzero(sec)
    X, Y = (xs + 0.5) * M, (ys + 0.5) * M
    ok = np.zeros(xs.size, bool)
    for b in res["boxes"]:
        ok |= (X >= b.x0_um) & (X <= b.x1_um) & (Y >= b.y0_um) & (Y <= b.y1_um)
    return ok.all()


print("a rim glowing into the mountant along the left side:")
img, sec = draw("glow")
old, new = plan(img, glow=False), plan(img)
span = lambda r: (min(b.y0_um for b in r["boxes"]), max(b.y1_um for b in r["boxes"]))
check("without the rule the box runs the slide's length", span(old)[1] - span(old)[0] > 45000, str(span(old)))
y0, y1 = (min(r for r, _ in SECTIONS) - 75) * M, (max(r for r, _ in SECTIONS) + 75) * M
check("with it, the box ends near the sections (within their margins)",
      span(new)[0] >= y0 - 1000 and span(new)[1] <= y1 + 1000, f"{span(new)} vs {(y0, y1)}")
check("and holds every section pixel, the dim strips too", covers(new, sec))
check("glow was found", new["glow_mm2"] > 10, str(new["glow_mm2"]))

print("a clean narrow rim with dark glass beyond it:")
img2, sec2 = draw("clean")
a2, b2 = plan(img2, glow=False), plan(img2)
check("side_rims has it: the boxes as before",
      [(b.x0_um, b.y0_um, b.x1_um, b.y1_um) for b in a2["boxes"]] == [(b.x0_um, b.y0_um, b.x1_um, b.y1_um) for b in b2["boxes"]]
      and b2["glow_mm2"] == 0)
check("and they hold the sections", covers(b2, sec2))

print("no rim:")
img3, sec3 = draw("none")
check("no glow found", not F.edge_glow(img3, np.ones(img3.shape, bool), LEVEL, (0, 0, H, W)).any())

print()
print("FAILED: " + ", ".join(FAILURES) if FAILURES else "all passed")
sys.exit(1 if FAILURES else 0)
