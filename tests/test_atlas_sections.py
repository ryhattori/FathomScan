"""Sections found on slides packed close, and how a slide is stood up.

On synthetic slides (bright ellipses on dark glass):

  - two sections that touch, or lie closer than the gap that keeps a torn section whole, are found as two
    (find_sections splits a region much larger than the slide's usual section); a large section is not cut
  - a column of close-packed sections is not joined into one by the rule that sets the olfactory bulbs under
    their hemispheres (group_pieces: each group takes in one smaller group at most, judged by its own size),
    and a smaller piece joins the section it lies under, not one it lies over
  - haze only just above the tissue level is not taken for a section, but a faintly stained section as low,
    grained where haze is smooth, is
  - a box nearly all tissue, part of it brightly labeled, outlined with the slide's tissue level: the pale
    tissue kept, not taken for glass (tissue_mask's level)
  - two whole sections side by side on a slide of whole sections are not taken for the halves of one, while
    two halves are (_half_pairs), and so are two bulbs cut as wide as tall
  - a piece as large as the bulb above it, reaching up past a pair's lower edge, lies beside the pair, not under
    it; a smaller one there joins it
  - a DEPTH reading at half its series' scale is brought to the series' median, about its middle (_series_scale)
  - a registration that names the retired plain Kim atlas opens with the combined one (current_atlas)
  - a slide of a few large sections lying on their side and many small wider-than-tall pieces is turned
    (upright_turn goes by area, not by count)

  - letters printed on the glass at a slide's end are no sections, and the sections are those of the slide
    without them; a grained piece as near the end is kept (_print_end)
  - a torn-off hemisphere lying between its section and the next, too small to be a section, goes whole
    with its own section (_split_region), not cut between the two; where the next section's box takes in part
    of it, that section's fit leaves it out (Section.apart, _drop_apart)
  - a section torn into pieces that share its box is drawn into its frame on the glass's level, not one raised
    by the other pieces' tissue (PiecedSlide.glass)
  - a section in pieces whose box starts at the slide's edge, under a rim's glow: the glow is no tissue of its
    pieces (its texture read from where the clipped crop starts)

    python tests/test_atlas_sections.py
"""

import os
import sys
os.environ["FATHOMSCAN_GROUP_BY_MODEL"] = "0"     # the rules: drawn slides are no tissue the slide model knows
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

import numpy as np  # noqa: E402
import tifffile  # noqa: E402

from fathomscan import atlas as A  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


UM = 20.0                                         # um per overview pixel (step 1)


def ellipse(img, cy, cx, ry, rx, value=1000.0):
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    img[((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0] = value


def slide_image(shape=(700, 1400)):
    rng = np.random.default_rng(1)
    return rng.normal(100.0, 5.0, shape).astype(np.float32)


print("== close and touching sections found apart ==")
img = slide_image((1000, 1400))
for k in range(10):                               # ten sections in two rows, 0.8 mm apart: well clear
    ellipse(img, 150 + 300 * (k // 5), 140 + (k % 5) * 260, 100, 110)
ellipse(img, 750, 140, 100, 110)                  # two lying 0.2 mm apart: closer than the join gap
ellipse(img, 750, 140 + 230, 100, 110)
ellipse(img, 750, 700, 100, 110)                  # two touching
ellipse(img, 750, 700 + 205, 100, 110)
ellipse(img, 750, 1220, 120, 160)                 # one large section on its own
found = A.find_sections(img, 1, UM)
check("all fifteen sections found, the close and the touching ones apart", len(found) == 15, str(len(found)))
import json  # noqa: E402
try:
    json.dumps([s.to_dict() for s in found])
    saved = True
except TypeError as exc:
    saved = str(exc)
check("sections cut apart can be saved (plain numbers in their boxes)", saved is True, str(saved))
big = max(found, key=lambda s: s.area_mm2)
check("the large one whole", abs((big.box[3] - big.box[1]) - 321) <= 6, str(big.box))

print("")
print("== a column of close-packed sections stays a column ==")
tmp = Path(tempfile.mkdtemp(prefix="fathomscan_sections_"))
col = slide_image((1500, 500))
for k in range(5):                                # sections 0.4 mm apart, each a little smaller than the last
    ellipse(col, 140 + k * 290, 250, 120 - 6 * k, 160 - 8 * k)
tifffile.imwrite(tmp / "stitched_ch385.tif", col.astype(np.uint16), resolution=(1e4 / UM, 1e4 / UM),
                 resolutionunit="CENTIMETER")
slide = A.Slide({"385": tmp / "stitched_ch385.tif"}, um_per_px=UM)
secs = A.find_sections(col, 1, UM)
grouped = A.group_pieces(slide, secs, "385")
check("five found", len(secs) == 5, str(len(secs)))
check("and not joined: still five", len(grouped) == 5, str([(s.number, s.note) for s in grouped]))


def stacked(small_row):
    """A large section and a smaller one 0.5 mm above or below it: how many group_pieces makes of them."""
    im = slide_image((900, 500))
    ellipse(im, 450, 250, 120, 180)
    ellipse(im, small_row, 250, 50, 90)
    path = tmp / f"stack_{small_row}.tif"
    tifffile.imwrite(path, im.astype(np.uint16), resolution=(1e4 / UM, 1e4 / UM), resolutionunit="CENTIMETER")
    sl = A.Slide({"385": path}, um_per_px=UM)
    return len(A.find_sections(im, 1, UM)), len(A.group_pieces(sl, A.find_sections(im, 1, UM), "385"))


check("a smaller piece under a section joins it (the bulbs under their hemispheres)", stacked(645) == (2, 1),
      str(stacked(645)))
check("one above it does not", stacked(255) == (2, 2), str(stacked(255)))

print("")
print("== a coverslip's rim along a long side, and its glow (25 Nov 2026) ==")


def rim_slide(rim=True, gap_px=4):
    rng = np.random.default_rng(4)
    img = slide_image((500, 1400))
    for k in range(5):                            # five grained sections, their tops gap_px from the glow's end
        tis = np.zeros(img.shape, bool)
        yy, xx = np.mgrid[0:500, 0:1400]
        tis[((yy - (40 + gap_px + 90)) / 90.0) ** 2 + ((xx - (140 + 270 * k)) / 110.0) ** 2 <= 1.0] = True
        img[tis] = rng.normal(1000.0, 250.0, int(tis.sum()))
    if rim:
        img[:8] = 420.0                            # the rim, 0.16 mm (as on 25 Nov: ~1.2-1.6 x the tissue level,
        glow = np.linspace(400.0, 100.0, 60)[:, None]     # under a label's 1.5 x); its glow, fading smoothly
        img[8:68] = np.maximum(img[8:68], glow + rng.normal(0.0, 5.0, (60, 1400)))     # into the glass (1.2 mm)
    return img


f_r = A.find_sections(rim_slide(), 1, UM)
check("sections close to a rim's glow: five, apart", len(f_r) == 5, str([s_.box for s_ in f_r]))
check("... none of them reaching the slide's edge (the rim and its glow left out)",
      f_r and min(s_.box[0] for s_ in f_r) >= 20, str([s_.box for s_ in f_r]))
f_n = A.find_sections(rim_slide(rim=False), 1, UM)
check("the same sections with no rim: found as before", len(f_n) == 5 and all(
      abs(a_.box[0] - b_.box[0]) <= 2 and abs(a_.box[2] - b_.box[2]) <= 2 for a_, b_ in zip(f_r, f_n)),
      f"{[s_.box for s_ in f_n]} vs {[s_.box for s_ in f_r]}")
f_t = A.find_sections(rim_slide(gap_px=-30), 1, UM)                   # sections reaching into the glow
check("grained tissue inside the glow's band is kept (only smooth glow taken off)",
      len(f_t) == 5 and min(s_.box[0] for s_ in f_t) <= 18, str([s_.box for s_ in f_t]))


def speck(img):                                   # a grained 0.3 mm2 speck between two sections, near the top
    rng = np.random.default_rng(5)
    img[16:44, 261:289] = rng.normal(1000.0, 250.0, (28, 28))
    return img


f_s = A.find_sections(speck(rim_slide(rim=False)), 1, UM)
f_sr = A.find_sections(speck(rim_slide()), 1, UM)
check("a speck under EDGE_DEBRIS_MM2 in a rim's glow is no section (with no rim, kept as a tip)",
      len(f_s) == 6 and len(f_sr) == 5, f"{len(f_s)} without a rim, {len(f_sr)} with")

print("")
print("== a maker's mark printed on the glass at a slide's end (2 Dec 2026) ==")


def print_slide(mark=True, near=False):
    rng = np.random.default_rng(6)
    img = slide_image((600, 2400))
    yy, xx = np.mgrid[0:600, 0:2400]
    centres = [(300, 330 + 260 * k, 90.0, 110.0) for k in range(8)]     # eight grained sections, ~12 mm2 each,
    if near:                                                            # the first 4.4 mm from the slide's end
        centres.append((300, 80, 50.0, 50.0))                           # a small grained piece 1-2.6 mm in
    for cy, cx, ry, rx in centres:
        tis = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0
        img[tis] = rng.normal(1000.0, 250.0, int(tis.sum()))
    if mark:                                     # letters 1.7 mm2 each, bright and smooth, 0.2-2.8 mm from the end
        for c0 in (10, 50, 90):
            img[230:370, c0:c0 + 30] = 900.0 + rng.normal(0.0, 5.0, (140, 30))
        img[290:310, 125:140] = 900.0 + rng.normal(0.0, 5.0, (20, 15))
    return img


f_m = A.find_sections(print_slide(), 1, UM)
f_0 = A.find_sections(print_slide(mark=False), 1, UM)
check("letters printed at a slide's end are no sections", f_m and min(s_.box[1] for s_ in f_m) >= 150,
      str([s_.box for s_ in f_m]))
check("... and the sections are those of the same slide with no print",
      [s_.box for s_ in f_m] == [s_.box for s_ in f_0], f"{[s_.box for s_ in f_m]} vs {[s_.box for s_ in f_0]}")
f_g = A.find_sections(print_slide(mark=False, near=True), 1, UM)
check("a grained piece as near the end, with no print, is kept", len(f_g) == 9 and
      min(s_.box[1] for s_ in f_g) < 60, str([s_.box for s_ in f_g]))


print("")
print("== a torn hemisphere between its section and the next (2 Dec 2026) ==")


def torn_slide(lobe=False):
    rng = np.random.default_rng(7)
    img = slide_image((800, 1500))
    yy, xx = np.mgrid[0:800, 0:1500]

    def put(m):
        img[m] = rng.normal(1000.0, 250.0, int(m.sum()))

    def ell(cy, cx):
        return ((yy - cy) / 90.0) ** 2 + ((xx - cx) / 120.0) ** 2 <= 1.0

    put(ell(250, 150))
    put(ell(250, 420))
    t = ell(250, 720)                             # torn: its right hemisphere 60 um apart, 140 um from the next
    put(t & (xx < 760))
    put(t & (xx >= 763))
    put(ell(250, 967))
    if lobe:                                      # the next section's lobe reaching in under the hemisphere
        put(((yy - 335) / 20.0) ** 2 + ((xx - 880) / 90.0) ** 2 <= 1.0)
    put(ell(250, 1250))
    for cx in (150, 420, 690, 960, 1230):         # a row of whole sections below: the usual section's size
        put(ell(600, cx))
    return img


f_t = [s_ for s_ in A.find_sections(torn_slide(), 1, UM) if s_.box[0] < 400]
check("a torn-off hemisphere goes whole with its own section, not cut between it and the next",
      len(f_t) == 5 and f_t[2].box[3] >= 838 and f_t[3].box[1] >= 845, str([s_.box for s_ in f_t]))
im_l = torn_slide(lobe=True)
f_l = [s_ for s_ in A.use_rims(A.find_sections(im_l, 1, UM)) if s_.box[0] < 400]
path_l = tmp / "torn_lobe.tif"
tifffile.imwrite(path_l, np.clip(im_l, 0, 65535).astype(np.uint16), resolution=(1e4 / UM, 1e4 / UM),
                 resolutionunit="CENTIMETER")
sl_l = A.Slide({"385": path_l}, um_per_px=UM)
nb = f_l[3] if len(f_l) == 5 else None
gone_l = None
if nb is not None:
    i_l, u_l = A.section_image(sl_l, nb, "385", UM, margin_um=0.0, average=True)
    gone_l = (A._drop_apart(sl_l, nb, "385", i_l, u_l) == 0) & (i_l != 0)
cols_l = np.nonzero(gone_l)[1] + nb.box[1] if gone_l is not None and gone_l.any() else None
check("... where the next section's box takes in part of it, that section's fit leaves it out (Section.apart)",
      cols_l is not None and cols_l.min() >= nb.box[1] and cols_l.max() <= 845 and gone_l.sum() > 3000,
      f"{[(s_.box, s_.apart) for s_ in f_l]}, gone {None if gone_l is None else int(gone_l.sum())}")
d_l = A.Section.from_dict(nb.to_dict()) if nb is not None else None
check("... and the mark is saved and read back", d_l is not None and d_l.apart == nb.apart and nb.apart,
      str(None if nb is None else nb.apart))


print("")
print("== a section torn into pieces that share its box: the frame's glass is the glass (2 Dec 2026) ==")
rng_g = np.random.default_rng(8)
im_g = slide_image((400, 900))
yy_g, xx_g = np.mgrid[0:400, 0:900]
for cx in (180, 450, 720):                        # three pieces side by side, all in one box
    m_g = ((yy_g - 200) / 120.0) ** 2 + ((xx_g - cx) / 130.0) ** 2 <= 1.0
    im_g[m_g] = rng_g.normal(1000.0, 250.0, int(m_g.sum()))
path_g = tmp / "torn_three.tif"
tifffile.imwrite(path_g, np.clip(im_g, 0, 65535).astype(np.uint16), resolution=(1e4 / UM, 1e4 / UM),
                 resolutionunit="CENTIMETER")
sl_g = A.Slide({"385": path_g}, um_per_px=UM)
box_g = (80, 50, 320, 850)
cuts_g = [(200.0, 315.0, 0.0, -1.0),               # left of column 315; between 315 and 585; right of 585
          ((200.0, 315.0, 0.0, 1.0), (200.0, 585.0, 0.0, -1.0)),
          (200.0, 585.0, 0.0, 1.0)]
c_g = A.Piece(box_g).centre
pcs_g = A._fit_frame([A.Piece(box_g, 0.0, False, (c_g[0], c_g[1] + 40.0 * k), cut=cut) for k, cut in enumerate(cuts_g)])
sec_g = A.Section(1, box_g)
sec_g.pieces, sec_g.frame = pcs_g, A._frame_size(pcs_g)
view_g, _s = A.section_view(sl_g, sec_g)
glass_g = view_g.glass("385")
check("a frame's glass: the glass between the pieces, not the other pieces' tissue", 90.0 <= glass_g <= 110.0,
      f"{glass_g:.1f} (glass ~100, tissue ~1000)")

print("")
print("== a section in pieces at the slide's edge, under a rim's glow (25 Nov 2026) ==")
rng_e = np.random.default_rng(9)
im_e = slide_image((500, 900))
im_e[:8] = 420.0                                  # a rim along the slide's top edge and its smooth glow (1.2 mm)
im_e[8:68] = np.maximum(im_e[8:68], np.linspace(400.0, 100.0, 60)[:, None] + rng_e.normal(0.0, 5.0, (60, 900)))
yy_e, xx_e = np.mgrid[0:500, 0:900]
for cx in (300, 600):                             # a section torn in two halves, just below the glow
    m_e = ((yy_e - 190) / 100.0) ** 2 + ((xx_e - cx) / 140.0) ** 2 <= 1.0
    im_e[m_e] = rng_e.normal(1000.0, 250.0, int(m_e.sum()))
path_e = tmp / "edge_glow_pieces.tif"
tifffile.imwrite(path_e, np.clip(im_e, 0, 65535).astype(np.uint16), resolution=(1e4 / UM, 1e4 / UM),
                 resolutionunit="CENTIMETER")
sl_e = A.Slide({"385": path_e}, um_per_px=UM)
box_e = (0, 140, 300, 760)                         # from the slide's top edge: its glow read with the edge clipped
c_e = A.Piece(box_e).centre
pcs_e = A._fit_frame([A.Piece(box_e, 0.0, False, (c_e[0], c_e[1]), cut=(150.0, 450.0, 0.0, -1.0)),
                      A.Piece(box_e, 0.0, False, (c_e[0], c_e[1] + 40.0), cut=(150.0, 450.0, 0.0, 1.0))])
sec_e = A.Section(1, box_e)
sec_e.pieces, sec_e.frame = pcs_e, A._frame_size(pcs_e)
view_e, _s = A.section_view(sl_e, sec_e)
glow_rows = []
for k_e in range(2):
    keep_e, step_e = view_e._outline(k_e)
    glow_rows.append(int(keep_e[:int(60 / step_e)].sum()))
check("a piece's box at the slide's edge: the rim's glow is no tissue of it", max(glow_rows) == 0,
      f"glow pixels kept per piece: {glow_rows}")

print("")
print("== a section's faint rim inside its box ==")
img = slide_image((600, 800))
for k in range(4):
    ellipse(img, 300, 120 + k * 190, 108, 78, value=250.0)  # the faint rim, 8 px (160 um) wide ...
    ellipse(img, 300, 120 + k * 190, 100, 70)                # ... round the bright tissue
found = A.find_sections(img, 1, UM, threshold=400.0)
A.use_rims(found)
s0 = found[0]
check("the box takes in the rim, not the glass beyond it",
      abs((s0.box[2] - s0.box[0]) - 217) <= 4 and abs((s0.box[3] - s0.box[1]) - 157) <= 4, str(s0.box))

print("")
print("== haze is not a section ==")
img = slide_image()
for k in range(4):
    ellipse(img, 400, 150 + k * 300, 100, 110)
img[0:160, 400:900] = 210.0                       # a glow along the slide's top edge, just over the tissue level
check("the haze at the top edge dropped", len(A.find_sections(img, 1, UM, threshold=200.0)) == 4,
      str(len(A.find_sections(img, 1, UM, threshold=200.0))))

img = slide_image()
rng = np.random.default_rng(3)
yy, xx = np.mgrid[0:700, 0:1400]
faint = ((yy - 350) / 200.0) ** 2 + ((xx - 350) / 220.0) ** 2 <= 1.0
img[faint] = 210.0 + 40.0 * rng.standard_normal(int(faint.sum()))     # a faint section, as low as the haze
glow = ((yy - 350) / 200.0) ** 2 + ((xx - 1000) / 220.0) ** 2 <= 1.0
img[glow] = 210.0 + 5.0 * rng.standard_normal(int(glow.sum()))        # a glow as large, with only the glass's grain
found = A.find_sections(img, 1, UM, threshold=200.0)
check("a faint but grained section kept, a smooth glow as faint and as large dropped",
      len(found) == 1 and found[0].box[3] < 700, str([s.box for s in found]))

print("")
print("== a box nearly all tissue, part of it brightly labeled ==")
rng = np.random.default_rng(4)
box = rng.normal(100.0, 5.0, (200, 200)).astype(np.float32)          # glass round the edge ...
box[10:190, 10:190] = rng.normal(300.0, 20.0, (180, 180))             # ... pale tissue filling the box ...
box[10:190, 10:100] = rng.normal(3000.0, 200.0, (180, 90))            # ... half of it brightly labeled
pale = np.zeros(box.shape, bool)
pale[14:186, 104:186] = True
own = A.tissue_mask(box, UM)
withlevel = A.tissue_mask(box, UM, level=200.0)
check("by the box's own level the pale tissue reads as glass (why the slide's level is wanted)",
      own[pale].mean() < 0.5, f"{own[pale].mean():.2f}")
check("with the slide's tissue level it is tissue, and the glass is not",
      withlevel[pale].mean() > 0.99 and not withlevel[:5, :].any(), f"{withlevel[pale].mean():.2f}")
check("a slide's level above the box's own changes nothing",
      np.array_equal(A.tissue_mask(box, UM, level=1e5), own))
lv_path = tmp / "level_slide.tif"
lv_img = slide_image()
ellipse(lv_img, 350, 700, 200, 300, value=300.0)
tifffile.imwrite(lv_path, lv_img)
level = A.slide_tissue_level(A.Slide({"385": lv_path}, um_per_px=UM), "385")
check("the slide's tissue level lies between its glass and its tissue", level is not None and 110 < level < 300,
      str(level))

print("")
print("== small tissue kept, small junk not ==")


def grained(img, cy, cx, ry, rx, rng, value=1000.0):
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    m = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0
    img[m] = value * (1.0 + 0.4 * rng.standard_normal(int(m.sum())))


rng = np.random.default_rng(2)
img = slide_image((800, 1600))
grained(img, 100, 100, 30, 35, rng)               # a bulb tip, 1.3 mm2, first on the slide
for k in range(4):                                # whole sections
    grained(img, 400, 300 + k * 320, 120, 130, rng)
ellipse(img, 100, 700, 25, 30)                    # a smooth blob
img[80:110, 1000:1200] = 0                        # (room for the shred)
for k in range(8):                                # a torn shred: grained, but a thin zigzag
    grained(img, 60 + (k % 2) * 40, 1000 + k * 22, 6, 14, rng)
found = A.find_sections(img, 1, UM)
check("the tip kept, the blob and the shred not", len(found) == 5 and found[0].area_mm2 < 2.0,
      str([(s.number, round(s.area_mm2, 2), s.box) for s in found]))
tmp_tip = tmp / "stitched_tip.tif"
under = slide_image((900, 600))
grained(under, 300, 300, 120, 200, rng)          # a section with a tip 0.8 mm below it
grained(under, 300 + 120 + 40 + 30, 300, 30, 35, rng)
tifffile.imwrite(tmp_tip, under.astype(np.uint16), resolution=(1e4 / UM, 1e4 / UM), resolutionunit="CENTIMETER")
found = A.find_sections(under, 1, UM)
grouped = A.group_pieces(A.Slide({"385": tmp_tip}, um_per_px=UM), found, "385")
check("a tip under a section joins it", len(found) == 2 and len(grouped) == 1, f"{len(found)} -> {len(grouped)}")
sec_list = [A.Section(1, (0, 0, 300, 300), 30.0), A.Section(2, (0, 400, 60, 460), 1.0),
            A.Section(3, (0, 800, 300, 1100), 30.0)]
tmp_blank = tmp / "stitched_blank.tif"
tifffile.imwrite(tmp_blank, slide_image((400, 1200)).astype(np.uint16), resolution=(1e4 / UM, 1e4 / UM),
                 resolutionunit="CENTIMETER")
kept = A.group_pieces(A.Slide({"385": tmp_blank}, um_per_px=UM), sec_list, "385")
check("a tip on its own among whole sections is dropped (a scrap)", len(kept) == 2, str(len(kept)))
row = [A.Section(1, (0, 0, 300, 300), 30.0), A.Section(2, (0, 400, 100, 500), 3.0),
       A.Section(3, (0, 600, 60, 660), 1.0), A.Section(4, (0, 800, 300, 1100), 30.0)]
kept = A.group_pieces(A.Slide({"385": tmp_blank}, um_per_px=UM), row, "385")
check("a tip beside a small section is in the row of bulb sections: kept (27 Nov 2026)", len(kept) == 4,
      str(len(kept)))

# DEPTH's slide model reading a tip above a section as that section's: refused (bulbs lie under their hemispheres)
_map_was = A.slide_section_map
smap = np.full((400, 1200), -1, np.int32)
smap[200:380, 0:300] = 0                          # the section ...
smap[0:60, 100:160] = 0                           # ... and a tip above it, read as the same section
smap[200:380, 600:900] = 1
A.slide_section_map = lambda slide, channel: (smap, 1)
_by_model_was, A.GROUP_BY_MODEL = A.GROUP_BY_MODEL, True     # this check is of the model's grouping
try:
    above = [A.Section(1, (200, 0, 380, 300), 30.0), A.Section(2, (0, 100, 60, 160), 1.0),
             A.Section(3, (200, 600, 380, 900), 30.0)]
    got = A.group_pieces(A.Slide({"385": tmp_blank}, um_per_px=UM), above, "385")
finally:
    A.slide_section_map, A.GROUP_BY_MODEL = _map_was, _by_model_was
check("a tip the slide model puts with the section below it stays a section of its own",
      len(got) == 3 and all(not s.pieces for s in got), str([(s.box, len(s.pieces or [])) for s in got]))

print("")
print("== halves, and two whole sections side by side ==")


def sec(n, box, area):
    return A.Section(n, box, area)


wholes = [sec(i + 1, (0, i * 400, 300, i * 400 + 380), 30.0) for i in range(6)]
medullas = [sec(7, (400, 0, 700, 220), 20.0), sec(8, (400, 240, 700, 460), 19.5)]
pairs = A._half_pairs(wholes + medullas, 20.0)
check("two whole medulla sections among whole sections: not halves", not any(set(p) == {6, 7} for p in pairs),
      str(pairs))
halves = [sec(1, (0, 0, 300, 160), 11.0), sec(2, (0, 180, 300, 340), 11.5)] + \
    [sec(i + 3, (400, i * 400, 700, i * 400 + 380), 28.0) for i in range(5)]
pairs = A._half_pairs(halves, 20.0)
check("two halves among whole sections: halves", (0, 1) in pairs or (1, 0) in pairs, str(pairs))
row, x = [], 0                                    # bulb pairs 40 px apart inside; between pairs 50, 15, 60, 10
for k, between in enumerate([50, 15, 60, 10, 0]):
    row += [sec(2 * k + 1, (0, x, 150, x + 100), 4.0), sec(2 * k + 2, (0, x + 140, 150, x + 240), 4.0)]
    x += 240 + between
pairs = sorted(tuple(sorted(p)) for p in A._half_pairs(row, 20.0))
check("a row of pairs whose sections lie closer than their halves: paired in step",
      pairs == [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)], str(pairs))
only_halves = [sec(i + 1, (0, i * 170, 300, i * 170 + 160), 9.0) for i in range(6)]
check("a slide of halves alone: paired as before", len(A._half_pairs(only_halves, 20.0)) == 3)
square = [sec(1, (0, 0, 100, 110), 3.4), sec(2, (0, 140, 100, 250), 3.3)] + \
    [sec(i + 3, (400, i * 400, 700, i * 400 + 380), 28.0) for i in range(5)]
check("two bulbs cut as wide as tall (the back of the bulbs): paired", len(A._half_pairs(square, 20.0)) == 1,
      str(A._half_pairs(square, 20.0)))
square_big = [sec(1, (0, 0, 150, 165), 7.0), sec(2, (0, 200, 150, 365), 7.0)] + square[2:]
check("two larger pieces as wide as tall: not", not A._half_pairs(square_big, 20.0),
      str(A._half_pairs(square_big, 20.0)))


def beside(ry, rx, cy):
    """A pair of bulbs, the right one hanging lower, and a piece below the left one reaching up past the pair's
    lower edge: how many sections group_pieces makes of them."""
    im = slide_image((700, 600))
    ellipse(im, 200, 200, 80, 70)
    ellipse(im, 230, 360, 100, 70)
    ellipse(im, cy, 180, ry, rx)
    path = tmp / f"beside_{ry}.tif"
    tifffile.imwrite(path, im.astype(np.uint16), resolution=(1e4 / UM, 1e4 / UM), resolutionunit="CENTIMETER")
    sl = A.Slide({"385": path}, um_per_px=UM)
    found = A.find_sections(im, 1, UM)
    return len(found), len(A.group_pieces(sl, found, "385"))


check("a piece as large as the bulb above it, reaching up past the pair's edge, stays apart (it lies beside)",
      beside(80, 70, 390) == (3, 2), str(beside(80, 70, 390)))
check("a smaller one there joins them (a bulb under its caps)", beside(60, 50, 370) == (3, 1),
      str(beside(60, 50, 370)))

print("")
print("== a reading far from its series' scale is brought to it ==")


def entry(s, w=400, h=300, upx=10.0, at=(5000.0, 200.0, 4000.0)):
    u = np.array([w * upx * s / A.QUICKNII_UM, 0.0, 0.0])
    v = np.array([0.0, 0.0, -h * upx * s / A.QUICKNII_UM])
    o = np.asarray(at) - u / 2 - v / 2
    return {"anchoring": list(np.concatenate([o, u, v])), "width": w, "height": h}


found = {k: entry(1.1 + 0.01 * k) for k in range(1, 7)}
found[7] = entry(0.5)
upxs = {k: 10.0 for k in found}
before = {k: list(e["anchoring"]) for k, e in found.items()}
A._series_scale(found, upxs)
s7 = A.QUICKNII_UM * np.linalg.norm(found[7]["anchoring"][3:6]) / (400 * 10.0)
mid7 = np.asarray(found[7]["anchoring"][0:3]) + np.asarray(found[7]["anchoring"][3:6]) / 2 + \
    np.asarray(found[7]["anchoring"][6:9]) / 2
check("a section read at half the series' scale is set to its median", abs(s7 - 1.135) < 0.01, f"{s7:.3f}")
check("about its middle", np.allclose(mid7, (5000.0, 200.0, 4000.0)), str(mid7))
check("the sections near the median are left as read", all(found[k]["anchoring"] == before[k] for k in range(1, 7)))

print("")
print("== hemispheres that each came off with their bulb, or were cut short by the scan's edge ==")


class _Shape:
    shape = (1200, 2000)


wholes4 = [sec(10 + k, (800, 300 * k, 1000, 300 * k + 260), 30.0) for k in range(4)]   # whole: wider than tall
frontal = [sec(1, (0, 400, 150, 510), 3.4), sec(2, (170, 420, 230, 490), 0.9),          # a hemisphere, its bulb
           sec(3, (0, 530, 230, 640), 4.3)]                                             # the other, one with its bulb
cut = [sec(4, (400, 0, 600, 70), 3.7), sec(5, (402, 90, 597, 240), 9.2)]                # cut short by the edge
pieces = frontal + cut + wholes4
groups = [[0, 1], [2], [3], [4]] + [[5 + k] for k in range(4)]
got = A._pair_groups(_Shape(), pieces, [list(g) for g in groups], [], 20.0, A.PIECE_GAP_UM)
got = sorted(sorted(g) for g in got)
check("the two hemispheres, one with its bulb under it, one section", [0, 1, 2] in got, str(got))
check("the half cut short by the edge with its other half", [3, 4] in got, str(got))
check("whole sections side by side stay apart", all([5 + k] in got for k in range(4)), str(got))
two_whole = [sec(1, (0, 0, 200, 260), 30.0), sec(2, (210, 30, 240, 90), 1.0), sec(3, (0, 300, 200, 560), 30.0),
             sec(4, (210, 330, 240, 390), 1.0)] + wholes4
got = A._pair_groups(_Shape(), two_whole, [[0, 1], [2, 3]] + [[4 + k] for k in range(4)], [], 20.0, A.PIECE_GAP_UM)
check("two whole sections, each with a scrap, stay apart", sorted(sorted(g) for g in got)[:2] == [[0, 1], [2, 3]],
      str(got))

print("")
print("== touching pieces cut apart ==")
rng = np.random.default_rng(3)
a_pts = np.column_stack([rng.normal(100, 15, 300), rng.normal(100, 20, 300)])
b_pts = np.column_stack([rng.normal(110, 15, 300), rng.normal(170, 20, 300)])
line = A._separating_line(a_pts, b_pts)
side = lambda P: (P[:, 0] - line[0]) * line[2] + (P[:, 1] - line[1]) * line[3]   # noqa: E731
check("the line parts the two sets (each on its own side)", line is not None and np.mean(side(a_pts) >= 0) > 0.95
      and np.mean(side(b_pts) < 0) > 0.95, str(line))
check("no line for two sets lying in each other", A._separating_line(a_pts, a_pts[::-1] + 0.1) is None)
p = A.Piece((0, 0, 300, 400), cut=(150.0, 200.0, 0.0, -1.0))
check("a piece's cut kept when saved", A.Piece.from_dict(p.to_dict()).cut == p.cut
      and "cut" not in A.Piece((0, 0, 1, 1)).to_dict())
touch = slide_image((400, 600))
ellipse(touch, 200, 200, 120, 110)                     # two pieces touching: one region
ellipse(touch, 200, 410, 120, 110)
path = tmp / "touching.tif"
tifffile.imwrite(path, touch.astype(np.uint16), resolution=(1e4 / UM, 1e4 / UM), resolutionunit="CENTIMETER")
tslide = A.Slide({"385": path}, um_per_px=UM)
box = (60, 70, 340, 540)
h, w = box[2] - box[0], box[3] - box[1]
cut = (200.0, 305.0, 0.0, -1.0)                        # left of column 305
sec2 = A.Section(1, box, 15.0, pieces=[A.Piece(box, at=(h / 2, w / 2), cut=cut),
                                      A.Piece(box, at=(h / 2, w / 2), cut=(200.0, 305.0, 0.0, 1.0))],
                 frame=(h, w))
view, _s = A.section_view(tslide, sec2)
k = view.piece_index(np.array([140.0, 140.0]), np.array([130.0, 340.0]))   # frame points in each ellipse
check("each piece holds its side of the cut", list(k) == [0, 1], str(k))

print("")
print("== a slide of large sections on their side and many small pieces is turned ==")
side = [sec(i + 1, (0, i * 300, 400, i * 300 + 250), 25.0) for i in range(6)]          # taller than wide: on side
bulbs = [sec(i + 7, (500, i * 120, 560, i * 120 + 100), 2.5) for i in range(14)]       # wider than tall: small
check("turned (by area, not by the number of small pieces)", A.upright_turn(side + bulbs, 20.0) == 1)
check("a slide of upright sections is not", A.upright_turn(
    [sec(i + 1, (0, i * 420, 250, i * 420 + 400), 25.0) for i in range(6)] + bulbs, 20.0) == 0)

print("")
print("== the slide's label end, and its glow along the edge, are no section ==")


def label_end_slide(rng):
    """Two rows of grained sections; along the left edge the label end's glare, and its smooth glow spreading
    over the glass along the top edge and round the first section (2026-11-02: runE slot 4, 19oct_1656 slot 4)."""
    im = slide_image((800, 1600))
    yy, xx = np.mgrid[0:800, 0:1600].astype(np.float32)
    im += 1500.0 * np.exp(-np.clip(xx - 40, 0, None) / 25.0) * np.exp(-yy / 150.0) + \
        900.0 * np.exp(-np.clip(xx - 40, 0, None) / 400.0) * np.exp(-yy / 70.0)
    im[:, :40] = 3000.0 + rng.normal(0.0, 5.0, (800, 40))
    for k in range(8):
        grained(im, 200 + 380 * (k // 4), 200 + (k % 4) * 370, 130, 140, rng)
    return im


im = label_end_slide(np.random.default_rng(5))
found = A.find_sections(im, 1, UM)
check("the eight sections found, each on its own, none reaching the label end",
      len(found) == 8 and all(s.box[1] > 40 and (s.box[3] - s.box[1]) < 340 for s in found),
      str([s.box for s in found]))
mirrored = A.find_sections(im[:, ::-1].copy(), 1, UM)
check("a label end on the right: the same", len(mirrored) == 8 and
      sorted((s.box[0], 1600 - s.box[3]) for s in mirrored) == sorted((s.box[0], s.box[1]) for s in found),
      str([s.box for s in mirrored]))
zg = np.zeros((800, 1600), np.float32)            # glass exactly 0 (inverted bright field: DEPTH's damage benchmark)
rng = np.random.default_rng(6)
for k in range(8):
    grained(zg, 200 + 380 * (k // 4), 200 + (k % 4) * 370, 130, 140, rng)
zg = np.clip(zg, 0, None)
found = A.find_sections(zg, 1, UM)
check("glass that reads exactly 0 is glass, not padding: the eight sections found",
      len(found) == 8 and not A._padding(zg).any(), str([s.box for s in found]))
pad = slide_image((800, 1600))
pad[:, -6:] = 0                                   # a mosaic's padding: a few lines of 0s along its edge
check("a mosaic's few 0s along its edge are still its padding",
      A._padding(pad)[:, -6:].all() and not A._padding(pad)[:, :-6].any())

print("")
print("== a registration made with the retired plain Kim atlas opens with the one offered for it ==")
reg = tmp / "old_registration.json"
A.save_registration(reg, tslide, [sec2], "kim_mouse_isotropic_20um")
_s, _secs, name, _doc = A.load_registration(reg)
check("opened with the Kim labels and the bulbs' front", name == "kim_ccfbulb_mouse_20um", name)
check("the retired one not offered", "kim_mouse_isotropic_20um" not in A.ATLASES and A.DEFAULT_ATLAS in A.ATLASES)
check("nor the Kim atlas's first version without the bulbs' front, at 10 or 25 um: each offered with it",
      all(A.current_atlas(k) in A.ATLASES and A.current_atlas(k) in A.COMBINED_ATLASES and k not in A.ATLASES
          for k in ("kim_mouse_10um", "kim_mouse_25um")))
check("an atlas still offered keeps its name", A.current_atlas("allen_mouse_25um") == "allen_mouse_25um")

print("")
if FAILURES:
    print(f"{len(FAILURES)} FAILED: " + "; ".join(FAILURES))
    sys.exit(1)
print("all passed")
