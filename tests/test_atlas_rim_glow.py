"""A coverslip rim's glow taken off a section's tissue (atlas.rim_glow, 2 Dec 2026): a smooth band across the image
from its edge is glow; a section's own tissue (grained: nuclei) is not, wherever it lies.

  - a section with a rim's glow band across the top of its box (smooth, the rim's sharp line in it, a dimmer fringe
    joined to the section): the band and its fringe taken, the section kept
  - a section that fills its box from side to side (a cerebellum spanning its box): nothing taken
  - a section touching the image's edge, with smooth parts inside it (ventricles filled): nothing taken
  - a rim's bright line at the slide's edge (grained), joined to a section by a thin strand, patchy haze past it:
    the line, the haze and the strand taken, the section and a thick flap of it reaching into the band kept
  - the texture is asked for only where tissue spans the image from near an edge

    python tests/test_atlas_rim_glow.py
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401

import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

from fathomscan import atlas as A  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


PX = 20.0                                                     # um per grid pixel
rng = np.random.default_rng(4)
H, W = 300, 400
yy, xx = np.mgrid[0:H, 0:W]


def section(cy, cx, ry, rx):
    m = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1
    return m


def scene(sec, band=None, fringe=None):
    img = np.full((H, W), 100.0)
    tex = np.full((H, W), 0.005)                              # glass: smooth
    img[sec] = 1000.0 * rng.normal(1.0, 0.08, int(sec.sum()))
    tex[sec] = rng.uniform(0.04, 0.15, int(sec.sum()))        # tissue: grained
    if band is not None:
        img[band] = 700.0
        tex[band] = rng.uniform(0.008, 0.02, int(band.sum()))
        line = band & (yy == band.nonzero()[0].min() + 8)
        img[line] = 2500.0                                    # the rim's sharp line
        tex[line] = 0.08
    if fringe is not None:
        img[fringe] = 600.0
        tex[fringe] = rng.uniform(0.02, 0.06, int(fringe.sum()))
    tissue = img > 400.0
    return tissue, tex, img


print("== a rim's glow across the box ==")
sec = section(158, 200, 80, 140)                        # its top at row 78: the fringe joined to it
band = (yy >= 20) & (yy < 60) & (xx >= 5) & (xx < W - 5)
fringe = (yy >= 60) & (yy < 78) & (xx >= 5) & (xx < W - 5)                          # 360 um deep, as measured
img_mask = np.zeros((H, W), bool); img_mask[:, 5:W - 5] = True
tissue, tex, img = scene(sec, band, fringe)
img = np.where(img_mask, img, 0.0)
g = A.rim_glow(tissue & img_mask, tex, img, PX)
check("the band taken", (g & band).sum() >= 0.95 * (tissue & band).sum(), f"{int((g & band).sum())} of {int((tissue & band).sum())}")
check("... and its dim fringe", (g & fringe).sum() >= 0.9 * fringe.sum(), f"{int((g & fringe).sum())} of {int(fringe.sum())}")
check("the section kept whole", (g & sec).sum() == 0, f"{int((g & sec).sum())} taken")

print("\n== a section filling its box ==")
sec2 = section(150, 200, 100, 210) & img_mask
t2, x2, i2 = scene(sec2)
i2 = np.where(img_mask, i2, 0.0)
g2 = A.rim_glow(t2, x2, i2, PX)
check("nothing taken", not g2.any(), f"{int(g2.sum())} taken")

print("\n== a section at the image's edge, smooth inside ==")
sec3 = (yy >= 0) & (yy < 200) & img_mask
t3, x3, i3 = scene(sec3)
ventricle = (np.abs(yy - 100) < 25) & (np.abs(xx - 200) < 15)
i3[ventricle] = 600.0
x3[ventricle] = 0.005
i3 = np.where(img_mask, i3, 0.0)
g3 = A.rim_glow(i3 > 400.0, x3, i3, PX)
check("nothing taken (its rows are full but grained)", not g3.any(), f"{int(g3.sum())} taken")

print("\n== a rim's bright line at the slide's edge, joined to a section by a strand ==")
sec5 = section(170, 200, 80, 140)                       # its top at row 90
band5 = (yy < 50) & img_mask                            # the glow from the slide's edge (the image's first row)
t5, x5, i5 = scene(sec5)
i5[band5] = 700.0
x5[band5] = rng.uniform(0.008, 0.02, int(band5.sum()))
haze = (yy < 5) & img_mask & (rng.random((H, W)) < 0.4)  # past the line, patchy: rows not full
i5[(yy < 5) & img_mask] = 100.0
i5[haze] = 600.0
line5 = (yy >= 6) & (yy < 13) & img_mask                # the line: bright, grained, 140 um
strand = (xx >= 100) & (xx < 103) & (yy >= 6) & (yy < 130)  # 60 um wide, down to the section
flap = (xx >= 250) & (xx < 268) & (yy >= 15) & (yy < 130)   # a flap of the section up into the band, 360 um wide
for m, v in ((line5, 2500.0), (strand, 1000.0), (flap, 1000.0)):
    i5[m] = v * rng.normal(1.0, 0.08, int(m.sum()))
    x5[m] = rng.uniform(0.04, 0.15, int(m.sum()))
i5 = np.where(img_mask, i5, 0.0)
t5 = (i5 > 400.0)
g5 = A.rim_glow(t5, x5, i5, PX)
check("the line taken", (g5 & line5).sum() >= 0.95 * line5.sum(), f"{int((g5 & line5).sum())} of {int(line5.sum())}")
check("... and the patchy haze past it", (g5 & haze).sum() >= 0.95 * haze.sum(), f"{int((g5 & haze).sum())} of {int(haze.sum())}")
check("the strand in the band taken but its foot", (g5 & strand & (yy < 40)).sum() >= 0.95 * (strand & (yy < 40)).sum(),
      f"{int((g5 & strand & (yy < 40)).sum())} of {int((strand & (yy < 40)).sum())}")
check("the section kept whole", (g5 & sec5).sum() == 0, f"{int((g5 & sec5).sum())} taken")
fb = flap & (yy < 50)                                   # (a few of its edge pixels dim enough for the fringe: noise)
check("... and its flap in the band", (g5 & fb).sum() <= 0.03 * fb.sum(), f"{int((g5 & fb).sum())} of {int(fb.sum())} taken")

print("\n== the texture only where needed ==")
asked = []
t4, x4, i4 = scene(section(150, 200, 80, 120))
A.rim_glow(t4, lambda: asked.append(1) or x4, i4, PX)
check("not asked for a section with glass round it", not asked)

print()
print("ALL PASSED" if not FAILURES else f"{len(FAILURES)} FAILED: {FAILURES}")
sys.exit(1 if FAILURES else 0)
