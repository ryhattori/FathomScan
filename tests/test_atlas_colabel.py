"""Cells positive for a marker (atlas.measure_items with positive_channels, atlas.cell_signals).

  - a section whose 385 channel holds nuclei and whose 568 channel marks some of them (and some spots that are
    no cell's): the cells found in 385, those positive in 568 counted - no more, no fewer - their share and
    density per region, and the spots away from any cell not counted
  - a marker too faint (under the threshold) is not counted; a lower threshold counts it
  - two markers: those positive in both counted too
  - the series' totals add the positive cells up and give their share and density over the whole series
  - every cell's own row (cells_out): its place in the atlas, its region, its signal in each marker
  - cell_signals in strips as on the whole image, to the last bit

    python tests/test_atlas_colabel.py
"""

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401

import numpy as np  # noqa: E402
import tifffile  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

import atlas_synthetic as S  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


TMP = Path(tempfile.mkdtemp(prefix="fathomscan_colabel_"))
os.environ["BRAINGLOBE_DIR"] = str(TMP / "brainglobe")
S.make_atlas(TMP / "brainglobe")
from fathomscan import atlas as A  # noqa: E402
atlas = A.Atlas.load(S.NAME)
BOX = (420, 600)
TRUE = A.Placement(3000.0, S.CENTRE[1], S.CENTRE[2], source="truth")
rng = np.random.default_rng(7)

_img, drawn, _x = S.draw_section(TRUE, BOX)
# evenly bright tissue (its regions the atlas's, as placed): a narrow band of one region between two dimmer ones
# makes peaks of its own along its edges, which the cell detector counts as it would in tissue - not what is tested
img = ndi.gaussian_filter(np.where(drawn > 0, 1500.0, S.GLASS), 2.0).astype(np.float32)
tissue = ndi.binary_erosion(drawn > 0, iterations=10)
spots = []                                                   # nuclei at least 9 px apart, inside the tissue
for i in rng.permutation(np.argwhere(tissue)):
    if all(np.hypot(*(i - c)) >= 9 for c in spots):
        spots.append(i)
    if len(spots) == 40:
        break
nuclei, extra = spots[:30], spots[30:35]                    # 30 nuclei; 5 marker spots that are no nucleus
POS = 12                                                    # the first 12 nuclei carry the marker (568) ...
FAINT = 6                                                   # ... the next 6 a faint one (1.5 x noise)
BOTH = 7                                                    # the first 7 a second marker too (473)


def spots_image(where, amp):
    a = np.zeros(BOX, np.float32)
    for (y, x), v in zip(where, np.broadcast_to(amp, len(where))):
        a[y, x] = v
    return 2 * np.pi * ndi.gaussian_filter(a, 1.0)


noise = 20.0
ch385 = img + spots_image(nuclei, 2000.0)
ch568 = 0.3 * img + spots_image(nuclei[:POS] + extra, 1500.0) + spots_image(nuclei[POS:POS + FAINT], 1.5 * noise)
ch473 = 0.5 * img + spots_image(nuclei[:BOTH], 1200.0)
folder = TMP / "slide"
folder.mkdir()
for ch, im in (("385", ch385), ("473", ch473), ("568", ch568)):
    view = np.full((BOX[0] + 200, BOX[1] + 200), 0.3 * S.GLASS if ch == "568" else S.GLASS, np.float32)
    view[100:100 + BOX[0], 100:100 + BOX[1]] = im
    view += rng.normal(0, noise, view.shape).astype(np.float32)
    tifffile.imwrite(str(folder / f"stitched_ch{ch}.tif"), np.clip(view, 0, 65535).astype(np.uint16),
                     resolution=(1e4 / S.UM_PX, 1e4 / S.UM_PX), resolutionunit="CENTIMETER")
slide = A.Slide.from_folder(folder)
sec = A.Section(1, (100, 100, 100 + BOX[0], 100 + BOX[1]))
sec.placement = A.Placement.from_dict(TRUE.to_dict())
sec2 = A.Section(2, (100, 100, 100 + BOX[0], 100 + BOX[1]))   # the same tissue twice: a series of two
sec2.placement = A.Placement.from_dict(TRUE.to_dict())
items = A.slide_items(slide, [sec, sec2])

print("== positive cells, one marker ==")
opts = A.MeasureOptions(area=True, intensity=(), channels=(), cells=True, cell_channel="385",
                        cell_method="spots", cell_threshold=4.0,         # pixel-sized nuclei: the spot finder
                        positive_measure="spot",                         # ... and a marker at the nucleus
                        positive_channels=("568",), positive_threshold=3.0, hemispheres=False, level="leaf",
                        label_um=S.UM_PX, tissue_only=True)
cells_out = []
rows = A.measure_items(items[:1], atlas, opts, cells_out=cells_out)
cells_out = list(A.cell_rows(cells_out))                     # a section's columns, a cell at a time
n_cells = sum(r["cells"] for r in rows)
n_pos = sum(r["cells_pos_568"] for r in rows)
check("the nuclei found in the cell channel", n_cells == 30, str(n_cells))
check(f"those carrying the marker counted: {POS}, not the faint ones nor the spots away from any nucleus",
      n_pos == POS, str(n_pos))
r = max(rows, key=lambda r_: r_["cells"])
check("a region's share (%) and density of positive cells",
      abs(r["pct_pos_568"] - 100.0 * r["cells_pos_568"] / r["cells"]) < 1e-9
      and abs(r["pos_568_per_mm2"] - r["cells_pos_568"] / r["area_mm2"]) < 1e-9, str(r))
check("every cell's own row: its atlas point, region and signal", len(cells_out) == 30
      and {"atlas_ap_um", "atlas_dv_um", "atlas_ml_um", "region_id", "acronym", "568_signal", "568_positive"}
      <= set(cells_out[0]) and sum(c["568_positive"] for c in cells_out) == POS
      and all(abs(c["atlas_ap_um"] - 3000.0) < 1.0 for c in cells_out))
sig_pos = sorted(c["568_signal"] for c in cells_out if c["568_positive"])
sig_neg = sorted(c["568_signal"] for c in cells_out if not c["568_positive"])
check("the marker's cells stand far above the rest", sig_pos[0] > 10 * max(sig_neg[-1], 1.0), f"{sig_pos[:3]} {sig_neg[-3:]}")

opts_low = A.MeasureOptions(**{**opts.__dict__, "positive_threshold": 0.8})
low = sum(r["cells_pos_568"] for r in A.measure_items(items[:1], atlas, opts_low))
check("a lower threshold takes in the faint ones too", low >= POS + FAINT, str(low))

print("\n== two markers ==")
opts2 = A.MeasureOptions(**{**opts.__dict__, "positive_channels": ("568", "473")})
rows2 = A.measure_items(items, atlas, opts2)
one = [r for r in rows2 if r["section"] == 1]
check("positive in each, and in both", sum(r["cells_pos_568"] for r in one) == POS
      and sum(r["cells_pos_473"] for r in one) == BOTH and sum(r["cells_pos_568+473"] for r in one) == BOTH,
      str([(r["cells_pos_568"], r["cells_pos_473"], r["cells_pos_568+473"]) for r in one]))
tot = A.series_totals(rows2, 100.0)
t = max(tot, key=lambda r_: r_.get("cells", 0))
check("the series' totals: the positive cells added up, their share and density over all",
      t["cells_pos_568"] == 2 * max(r["cells_pos_568"] for r in one)
      and abs(t["pct_pos_568"] - 100.0 * t["cells_pos_568"] / t["cells"]) < 1e-9
      and abs(t["pos_568_per_mm2"] - t["cells_pos_568"] / t["area_mm2_summed"]) < 1e-9, str(t))
check("the cell channel itself is not taken for a marker",
      not any(k.startswith("cells_pos_385") for k in A.measure_items(
          items[:1], atlas, A.MeasureOptions(**{**opts.__dict__, "positive_channels": ("385", "568")}))[0]))

chunks = []
A.measure_items(items, atlas, opts2, cells_out=chunks)
A.write_cells_csv(chunks, TMP / "cells.csv")
import csv  # noqa: E402
back = list(csv.DictReader(open(TMP / "cells.csv", encoding="utf-8")))
check("the cells' table written: a row a cell of both sections, each marker's columns",
      len(back) == 60 and sum(int(r["568_positive"]) for r in back) == 2 * POS
      and sum(int(r["473_positive"]) for r in back) == 2 * BOTH and back[0]["acronym"] != "", str(len(back)))

print("\n== calls corrected by eye (Review cells) ==")
# one positive cell made negative and one negative made positive: the counts and the cells' table follow, and the
# corrections are kept with the section
one_out: list = []
A.measure_items(items[:1], atlas, opts, cells_out=one_out)
cols = one_out[0]
pos_j = int(np.flatnonzero(cols["568_positive"] == 1)[0])
neg_j = int(np.flatnonzero(cols["568_positive"] == 0)[0])
sec0 = items[0].section
um = items[0].slide.um_per_px
half = ((sec0.box[3] - sec0.box[1]) * um / 2.0, (sec0.box[2] - sec0.box[0]) * um / 2.0)
def _rc(j):  # noqa: E302 - the cell's full-resolution position in the box, from its x/y in um
    return [(cols["y_um"][j] + half[1]) / um - 0.5, (cols["x_um"][j] + half[0]) / um - 0.5]
sec0.cell_calls = [[*_rc(pos_j), "568", 0], [*_rc(neg_j), "568", 1]]
fixed_out: list = []
fixed = A.measure_items(items[:1], atlas, opts, cells_out=fixed_out)
check("the corrected calls counted so (one off, one on: the same number)",
      sum(r["cells_pos_568"] for r in fixed) == POS)
check("and in the cells' table", int(fixed_out[0]["568_positive"][pos_j]) == 0
      and int(fixed_out[0]["568_positive"][neg_j]) == 1)
sec0.cell_calls = [[*_rc(pos_j), "568", 0]]
check("one taken off: one fewer", sum(r["cells_pos_568"] for r in A.measure_items(items[:1], atlas, opts)) == POS - 1)
back_sec = A.Section.from_dict(sec0.to_dict())
check("kept with the section (registration file)", back_sec.cell_calls == sec0.cell_calls, str(back_sec.cell_calls))
check("a call for another channel changes nothing here",
      A.apply_cell_calls(np.array([[5.0, 5.0]]), np.array([True]), [[5.0, 5.0, "473", 0]], "568").tolist() == [True])
check("a call too far from any cell changes nothing",
      A.apply_cell_calls(np.array([[5.0, 5.0]]), np.array([True]), [[9.0, 9.0, "568", 0]], "568").tolist() == [True])
sec0.cell_calls = []

print("\n== cell_signals ==")
big = np.tile(ch568, (6, 1)) + rng.normal(0, noise, (6 * BOX[0], BOX[1])).astype(np.float32)
rc = np.array([[y + k * BOX[0], x] for k in range(6) for (y, x) in nuclei], float)
got, nz = A.cell_signals(big, rc)
cpu = os.cpu_count
os.cpu_count = lambda: 1                                     # one strip
try:
    one_strip, nz1 = A.cell_signals(big, rc)
finally:
    os.cpu_count = cpu
check("in strips as on the whole image, to the last bit", np.array_equal(got, one_strip) and nz == nz1)
check("no cells: nothing", len(A.cell_signals(big, np.zeros((0, 2)))[0]) == 0)

print("\n== nuclei: blobs of a nucleus's size, not the tissue's texture ==")
from scipy import ndimage  # noqa: E402
UM4 = 1.69                                                   # 4x pixels
rng2 = np.random.default_rng(7)
H2, W2 = 600, 600
tissue = np.zeros((H2, W2), np.float32)
tissue[50:550, 50:550] = 400.0                               # a section on dark glass
tissue[50:550, 300:550] = 150.0                              # ... half of it dim (white matter)
tissue = ndimage.gaussian_filter(tissue, 12.0)               # edges as soft as a section's
texture = ndimage.gaussian_filter(rng2.normal(0, 1, (H2, W2)), 0.7).astype(np.float32)
texture *= 12.0 / texture.std() * tissue / 400.0            # fine grain, finer than a nucleus, as bright as the stain
centres = []
while len(centres) < 300:                                    # ~900 per mm2, as gray matter at 4x
    y, x = rng2.integers(70, 530, 2)
    if x < 290 and all((y - a_) ** 2 + (x - b_) ** 2 > 11 ** 2 for a_, b_ in centres):
        centres.append((int(y), int(x)))                     # nuclei in the bright half only
blob = np.zeros((H2, W2), np.float32)
for y, x in centres:
    blob[y, x] = 1.0
blob = ndimage.gaussian_filter(blob, 8.0 / 2.355 / UM4) * 2 * np.pi * (8.0 / 2.355 / UM4) ** 2 * 250.0
img2 = tissue + texture + blob + rng2.normal(0, 4, (H2, W2)).astype(np.float32)
nuc = A.detect_nuclei(img2, UM4, 8.0, 4.0)
tree_hits = [min((y - a_) ** 2 + (x - b_) ** 2 for a_, b_ in centres) <= 3 ** 2 for y, x in nuc]
check("the nuclei found, each where one is", 280 <= len(nuc) <= 320 and np.mean(tree_hits) > 0.9,
      f"{len(nuc)} found, {np.mean(tree_hits):.2f} on one")
check("none in the dim half's texture", int(np.sum(nuc[:, 1] > 300)) <= 3, str(int(np.sum(nuc[:, 1] > 300))))
spots = A.detect_cells(img2, 4.0)
check("where the spot finder counted the texture: far more than the nuclei", len(spots) > 3 * len(centres),
      str(len(spots)))
cpu = os.cpu_count
os.cpu_count = lambda: 2                                     # one strip
try:
    one = A.detect_nuclei(img2, UM4, 8.0, 4.0)
finally:
    os.cpu_count = cpu
check("in strips as on the whole image", np.array_equal(np.sort(one, 0), np.sort(nuc, 0)))
check("an empty image: nothing", len(A.detect_nuclei(np.zeros((40, 40), np.float32), UM4)) == 0)
o_n = A.MeasureOptions(cells=True, cell_channel="385")
check("nuclei the default, spots on asking", o_n.cell_method == "nuclei" and
      len(A.find_cells(img2, A.MeasureOptions(cell_method="spots", cell_threshold=4.0), UM4)) == len(spots))

print("\n== the threshold from the data ==")
neg = rng2.lognormal(np.log(1.2), 0.35, 4000)
pos = rng2.lognormal(np.log(12.0), 0.3, 400)
t, sep = A.auto_threshold(np.concatenate([neg, pos]))
called = np.concatenate([neg, pos]) >= t
check("two groups: the threshold between them", sep and 2.5 < t < 7.0, f"{t}, {sep}")
check("... calling nearly every cell as its group", np.mean(called[:4000]) < 0.01 and np.mean(called[4000:]) > 0.99)
t1, sep1 = A.auto_threshold(rng2.lognormal(np.log(2.0), 0.5, 5000))
check("one group: none, said so", t1 is None and sep1 is False, f"{t1}, {sep1}")
check("too few cells: none", A.auto_threshold(np.ones(10))[1] is False)
print("\n== a marker that fills the cell body (mRuby in Camk2a cells) ==")
H3 = 700
sec3 = np.zeros((H3, H3), np.float32)
sec3[100:600, 100:600] = 1.0
sec3 = ndimage.gaussian_filter(sec3, 6.0)                    # a section on glass
dapi = 50 + 400 * sec3
cents = []
while len(cents) < 400:
    y, x = rng2.integers(130, 570, 2)
    if all((y - a_) ** 2 + (x - b_) ** 2 > 14 ** 2 for a_, b_ in cents):
        cents.append((int(y), int(x)))
dot = np.zeros((H3, H3), np.float32)
for y, x in cents:
    dot[y, x] = 1.0
s_n = 8.0 / 2.355 / UM4
dapi = dapi + ndimage.gaussian_filter(dot, s_n) * 2 * np.pi * s_n ** 2 * 300
lab = np.zeros((H3, H3), np.float32)                         # 70 % of the cells filled, blurred as at 4x
for y, x in cents[:280]:
    lab[y, x] = 1.0
s_b = 14.0 / 2.355 / UM4
ruby = 40 + 150 * sec3 + ndimage.gaussian_filter(lab, s_b) * 2 * np.pi * s_b ** 2 * 900
ruby = (ruby + rng2.normal(0, 8, ruby.shape)).astype(np.float32)
rc3 = np.array(cents, float)
bm = A.body_map(ruby, UM4, dapi.astype(np.float32), 12.0)
sb = A.signals_at(bm, rc3)[0]
t3, sep3 = A.auto_threshold(sb)
called3 = sb >= (t3 if sep3 else 3.0)
check("cell body: two groups, the filled cells above the dip", sep3 and called3[:280].mean() > 0.95
      and called3[280:].mean() < 0.3, f"{t3}, {called3[:280].mean():.2f}, {called3[280:].mean():.2f}")
check("cell body: unlabeled tissue near 1", 0.7 < float(np.median(sb[280:])) < 3.0, str(float(np.median(sb[280:]))))

print("\n== a cell body against the tissue round it (20x) ==")
UM20 = 0.34
H5 = 400
yy5, xx5 = np.mgrid[0:H5, 0:H5]
neuro = np.full((H5, H5), 500.0, np.float32)                 # labeled neuropil
somas = [(100, 100), (100, 300), (300, 100), (200, 200)]
for k_, (cy_, cx_) in enumerate(somas):                      # three labeled cell bodies, one unlabeled (the last)
    disc = (yy5 - cy_) ** 2 + (xx5 - cx_) ** 2 <= (6.0 / UM20) ** 2
    neuro[disc] = 900.0 if k_ < 3 else 250.0
neuro = ndimage.gaussian_filter(neuro, 1.0 / UM20) + rng2.normal(0, 10, neuro.shape).astype(np.float32) + 100.0
lc = A.local_contrast(neuro, np.array(somas, float), UM20, glass=100.0)
check("labeled bodies above their surroundings, the unlabeled one below", np.all(lc[:3] > 1.2) and lc[3] < 0.8,
      str(np.round(lc, 2)))
check("no cells: nothing", len(A.local_contrast(neuro, np.zeros((0, 2)), UM20)) == 0)
check("on by default at 10x/20x pixels with the cell-body measure, not at 4x or at the nucleus",
      A.local_applies(A.MeasureOptions(), 0.34) and A.local_applies(A.MeasureOptions(), 0.68)
      and not A.local_applies(A.MeasureOptions(), 1.69)
      and not A.local_applies(A.MeasureOptions(positive_measure="spot"), 0.34)
      and A.local_applies(A.MeasureOptions(positive_local=True), 1.69)
      and not A.local_applies(A.MeasureOptions(positive_local=False), 0.34))
opts_l = A.MeasureOptions(**{**opts.__dict__, "positive_measure": "body", "positive_local": True})
cl_out = []
A.measure_items(items[:1], atlas, opts_l, cells_out=cl_out)
check("asked for: each cell's body against its surroundings in the cells' table",
      "568_body_vs_surroundings" in cl_out[0])

print("\n== labeled area: each region's tissue labeled in a channel ==")
opts_lab = A.MeasureOptions(area=True, intensity=("mean", "labelled"), channels=("568",), cells=False,
                            hemispheres=False, level="leaf", label_um=S.UM_PX, tissue_only=True)
rows_lab = A.measure_items(items, atlas, opts_lab)
vals_lab = [r["568_labelled"] for r in rows_lab if r.get("568_labelled") != ""]
check("a share per region, 0-100 %, with the threshold it used", vals_lab and all(0 <= v <= 100 for v in vals_lab)
      and all("568_labelled_threshold" in r and r["568_labelled_from"] in ("cells", "pixels", "manual") for r in rows_lab), str(vals_lab[:4]))
tot_lab = A.series_totals(rows_lab)
if tot_lab is not None:
    check("over the series: weighted by area", all(0 <= r["568_labelled"] <= 100 for r in tot_lab if "568_labelled" in r))

opts_a = A.MeasureOptions(**{**opts.__dict__, "positive_auto": True})
rows_a = A.measure_items(items[:1], atlas, opts_a)
r_a = [r for r in rows_a if r.get("cells")]
check("measured with it: each row says the threshold and whether the data set it",
      r_a and all("pos_568_threshold" in r and r["pos_568_separated"] in (0, 1) for r in r_a))

print("")
if FAILURES:
    print(f"{len(FAILURES)} FAILED: " + "; ".join(FAILURES))
    sys.exit(1)
print("all passed")
