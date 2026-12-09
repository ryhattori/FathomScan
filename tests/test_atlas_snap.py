"""Snapping the atlas's outline to the tissue (atlas.snap_to_tissue) and the warp split at the hemispheres' gap.

  - a section whose tissue is the atlas's brain shrunk (placed at the unshrunk size): snapped, the atlas then
    covers the tissue far better, and its inside follows (the core's center stays near the tissue's core)
  - its hemispheres cut apart and set apart on the slide: the midline found split, each hemisphere's inner edge
    taken by its own side's warp, the gap between them left empty of the atlas
  - a hemisphere's surface sloping down to the fissure: the slope not taken for the fissure's edge, the tissue in
    the corner covered
  - a section squeezed flat (its top and bottom further in than one snap reaches): taken on again (refine), the atlas
    then on the tissue; a thin band left at an uneven edge emptied (_trim_slivers) - next to none of it over the glass
  - the atlas over the glass round a section, however far out (beside a fissure's pocket too): emptied; the atlas
    over the tissue all kept; emptied again, nothing more
  - the atlas stretched past the scan's edge: emptied where glass lies between the tissue and that edge, kept beside
    tissue the edge cuts off
  - the olfactory bulbs' halves (_bulb_halves): two touching on the grid by a bridge taken apart, each its own; one
    whole section, or one beside a crumb, not taken for two
  - safeguards: a section whose tissue is torn away on one side is left alone there (its outline not dragged
    into the tear); a placement far off is not snapped (no clean edges, or no better)
  - a snapped placement written and read back: the same labels; its landmarks editable as any
  - Placement.warp_grid with a divide: the same as the exact warp
  - a piece torn partly off and swung open (cracks from above and below, joined between): the tissue left as it
    lies, the piece's atlas fitted to it by itself - its regions where the piece's own are, the cracks left empty
    - and beside an island of tissue lying apart (found first, fitting nowhere): still the torn piece fitted
  - a torn piece's tissue its own atlas leaves bare (Placement.fill): a band between two of its regions filled from
    either side, nearest, the emptied glass left so; a sliver along the atlas's edge filled, a flap lying off to one
    side left bare, nothing over the glass; written and read back the same
  - a torn piece cut at another depth (Placement.piece_ap): its labels and atlas points those of the plane moved
    along AP by as much, the rest's its own; written and read back the same; the series' spacing carried to the snap
  - a torn piece laid flat (_piece_stretch): 1.5x as thick as its atlas, squeezed across it to about 1/1.5 and not
    along it; one its atlas's own shape not stretched

    python tests/test_atlas_snap.py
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

import atlas_synthetic as S  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


TMP = Path(tempfile.mkdtemp(prefix="fathomscan_snap_"))
os.environ["BRAINGLOBE_DIR"] = str(TMP / "brainglobe")
S.make_atlas(TMP / "brainglobe")
from fathomscan import atlas as A  # noqa: E402
atlas = A.Atlas.load(S.NAME)
BOX = (520, 700)
TRUE = A.Placement(3000.0, S.CENTRE[1], S.CENTRE[2], source="truth")


def write(folder: Path, img: np.ndarray) -> A.Slide:
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    v = img + rng.normal(0, 15, img.shape).astype(np.float32)
    for ch in ("385", "473"):
        tifffile.imwrite(str(folder / f"stitched_ch{ch}.tif"), np.clip(v, 0, 65535).astype(np.uint16),
                         resolution=(1e4 / S.UM_PX, 1e4 / S.UM_PX), resolutionunit="CENTIMETER")
    return A.Slide.from_folder(folder)


def item_on(slide: A.Slide, placement: A.Placement) -> A.Item:
    """The section in a box round all the slide's tissue (both hemispheres, set apart), the placement given."""
    H, W = slide.shape
    sec = A.Section(1, (90, 90, H - 90, W - 90))
    sec.placement = A.Placement.from_dict(placement.to_dict())
    return A.Item(slide, sec, 1, 1)


def tissue_and_labels(it, um=20.0):
    tissue, xs, ys, half, _p, _o, _i = A._snap_grid(it.slide, it.section, "385", um)
    lab, _h = A.plane_labels(it.section.placement, atlas, xs, ys, half)
    h, w = min(tissue.shape[0], lab.shape[0]), min(tissue.shape[1], lab.shape[1])
    return tissue[:h, :w], lab[:h, :w]


def dice(t, lab):
    b = lab > 0
    return 2.0 * float((b & t).sum()) / float(b.sum() + t.sum())


print("== a shrunk section ==")
# the tissue as the atlas cut at 95 %: drawn from a placement whose atlas is 1/0.95 the size
shrunk = A.Placement.from_dict(TRUE.to_dict())
shrunk.scale_x, shrunk.scale_y = 1.0 / 0.95, 1.0 / 0.95
img, _d, _x = S.draw_section(shrunk, BOX)
view = np.full((BOX[0] + 200, BOX[1] + 200), S.GLASS, np.float32)
view[100:100 + BOX[0], 100:100 + BOX[1]] = img
it = item_on(write(TMP / "shrunk", view), TRUE)
t0, l0 = tissue_and_labels(it)
d_before = dice(t0, l0)
rep = A.snap_to_tissue(it, atlas, "385")
t1, l1 = tissue_and_labels(it)
d_after = dice(t1, l1)
check("snapped, the atlas then on the tissue", rep["snapped"] and d_after > d_before + 0.02 and d_after > 0.95,
      f"{rep} {d_before:.3f} -> {d_after:.3f}")
simg, _u = A.section_image(it.slide, it.section, "385", 20.0, margin_um=0.0)
tcore = np.abs(simg[:l1.shape[0], :l1.shape[1]] - S.VALUES[300]) < 250      # the tissue's own core
size0, size1, size_t = int((l0 == 300).sum()), int((l1 == 300).sum()), int(tcore.sum())
off0 = np.linalg.norm(np.argwhere(l0 == 300).mean(0) - np.argwhere(tcore).mean(0))
off1 = np.linalg.norm(np.argwhere(l1 == 300).mean(0) - np.argwhere(tcore).mean(0))
check("its inside follows: the atlas's core shrunk to the tissue's and nearer it",
      abs(size1 - size_t) < abs(size0 - size_t) and off1 < off0,
      f"sizes {size0} -> {size1} (tissue {size_t}), off {off0:.1f} -> {off1:.1f} px")

print("\n== the atlas smaller than the tissue ==")
grown = A.Placement.from_dict(TRUE.to_dict())
grown.scale_x = grown.scale_y = 0.93                       # the tissue 7 % larger than the atlas placed on it
img_g, _dg, _xg = S.draw_section(grown, BOX)
view_g = np.full((BOX[0] + 200, BOX[1] + 200), S.GLASS, np.float32)
view_g[100:100 + BOX[0], 100:100 + BOX[1]] = img_g
itg = item_on(write(TMP / "grown", view_g), TRUE)
tg0, lg0 = tissue_and_labels(itg)
repg = A.snap_to_tissue(itg, atlas, "385")
tg1, lg1 = tissue_and_labels(itg)
check("snapped outward too (beyond 0.2 mm), the atlas then on the tissue",
      repg["snapped"] and dice(tg1, lg1) > dice(tg0, lg0) + 0.02 and dice(tg1, lg1) > 0.97, str(repg))
gimg, _u = A.section_image(itg.slide, itg.section, "385", 20.0, margin_um=0.0)
gcore = np.abs(gimg[:lg1.shape[0], :lg1.shape[1]] - S.VALUES[300]) < 250
check("its inside grows with it", abs(int((lg1 == 300).sum()) - int(gcore.sum()))
      < abs(int((lg0 == 300).sum()) - int(gcore.sum())))

print("\n== hemispheres apart ==")
img, drawn, _x = S.draw_section(TRUE, BOX)
mid = BOX[1] // 2
gap = 40                                                    # 0.4 mm apart
view = np.full((BOX[0] + 200, BOX[1] + gap + 200), S.GLASS, np.float32)
view[100:100 + BOX[0], 100:100 + mid] = img[:, :mid]
view[100:100 + BOX[0], 100 + mid + gap:100 + BOX[1] + gap] = img[:, mid:]
pl_apart = A.Placement.from_dict(TRUE.to_dict())
pl_apart.scale_x = BOX[1] / (BOX[1] + gap)                  # placed as one section: the atlas stretched over both
it2 = item_on(write(TMP / "apart", view), pl_apart)
rep2 = A.snap_to_tissue(it2, atlas, "385")
pl2 = it2.section.placement
check("the gap found: split at a divide", rep2["snapped"] and rep2.get("gap_points", 0) >= 3 and pl2.divide
      and pl2.divide_left != 0, str(rep2))
t2, l2 = tissue_and_labels(it2)
rows = np.flatnonzero(t2.any(1))
r_mid = rows[len(rows) // 3]                                # a row through the upper half
cols_glass = np.flatnonzero(~t2[r_mid])
inner = [c for c in cols_glass if 0.3 * t2.shape[1] < c < 0.7 * t2.shape[1]]
check("the gap left empty of the atlas", inner and not (l2[r_mid, inner] > 0).any(),
      f"{(l2[r_mid, inner] > 0).sum() if inner else 'no gap'}")
check("each hemisphere covered", dice(t2, l2) > 0.93, f"{dice(t2, l2):.3f}")
xs = np.linspace(-3000, 3000, 31)
ys = np.linspace(-2000, 2000, 21)
gx, gy = np.meshgrid(xs, ys)
r0, c0, r1, c1 = it2.section.box
half = ((c1 - c0) * S.UM_PX / 2.0, (r1 - r0) * S.UM_PX / 2.0)
check("the split warp on a grid as exactly",
      np.abs(pl2.warp_grid(xs, ys, half) - pl2.warp(np.stack([gx, gy], -1), half)).max() < 1.0)

print("\n== a hemisphere's surface sloping down to the fissure ==")
# the hemispheres apart over their top half (a fissure), the left one's surface falling 0.45 mm over its last 1.2 mm
# to it: a line looking across the fissure's mouth meets that slope, not the fissure's wall. Taken as the gap's edge,
# it pulled the atlas's midline out over the slope and left the tissue in the corner uncovered (29 Oct brain)
img_f, _df, _xf = S.draw_section(TRUE, BOX)
mid, gap_f = BOX[1] // 2, 16
view_f = np.full((BOX[0] + 200, BOX[1] + gap_f + 200), S.GLASS, np.float32)
view_f[100:100 + BOX[0], 100:100 + mid] = img_f[:, :mid]
view_f[100:100 + BOX[0], 100 + mid + gap_f:100 + BOX[1] + gap_f] = img_f[:, mid:]
tis_f = view_f > S.GLASS + 500
rows_f = np.flatnonzero(tis_f.any(1))
join_r = rows_f[0] + int(0.45 * (rows_f[-1] - rows_f[0]))
view_f[join_r:, 100 + mid:100 + mid + gap_f] = view_f[join_r:, 100 + mid - 3:100 + mid - 2]   # joined below
inner_f, run_f, drop_f = 100 + mid, 120, 45
rr_f, cc_f = np.mgrid[0:view_f.shape[0], 0:view_f.shape[1]]
surf_f = np.array([np.flatnonzero(tis_f[:, c])[0] if tis_f[:, c].any() else 10 ** 5 for c in range(tis_f.shape[1])])
view_f[(cc_f < inner_f) & (cc_f > inner_f - run_f)
       & (rr_f < surf_f[None, :] + drop_f * (cc_f - (inner_f - run_f)) / run_f)] = S.GLASS
pl_f = A.Placement.from_dict(TRUE.to_dict())
pl_f.scale_x = BOX[1] / (BOX[1] + gap_f)
itf = item_on(write(TMP / "slope", view_f), pl_f)
repf = A.snap_to_tissue(itf, atlas, "385")
tf, lf = tissue_and_labels(itf)
Hf, Wf = view_f.shape
c_fis = int(round(((inner_f - 90) - (Wf - 180) / 2.0) * S.UM_PX / 20.0 + tf.shape[1] / 2.0))  # the fissure's column
rows_t = np.flatnonzero(tf.any(1))
corner = np.zeros_like(tf)
corner[rows_t[0]:(rows_t[0] + rows_t[-1]) // 2, max(0, c_fis - 25):c_fis] = True   # 0.5 mm left of it, top half
unc_f, all_f = int((tf & corner & ~(lf > 0)).sum()), int((tf & corner).sum())
check("split at the fissure, the tissue in the corner over the slope covered",
      repf["snapped"] and repf.get("gap_points", 0) >= 3 and all_f > 1000 and unc_f < 0.03 * all_f,
      f"{unc_f} of {all_f} uncovered, {repf}")

print("\n== a piece torn off and swung open ==")
img_t, drawn_t, _x = S.draw_section(TRUE, BOX)
Hb, Wb = BOX
cut_c, top_end, joint_end = int(Wb * 0.68), int(Hb * 0.55), int(Hb * 0.75)
rr_, cc_ = np.mgrid[0:Hb, 0:Wb]
tis = img_t > S.GLASS + 200
crack = ((rr_ < top_end) & (np.abs(cc_ - cut_c) <= 3)) | ((rr_ > joint_end) & (np.abs(cc_ - cut_c) <= 20))
piece = tis & (cc_ > cut_c) & ~crack
# swung open 8 degrees about the joint's lower end: its top away from the rest, its foot into the lower crack
hr, hc, t8 = float(joint_end), float(cut_c), np.radians(-8.0)
sr = hr + np.cos(t8) * (rr_ - hr) + np.sin(t8) * (cc_ - hc)        # each pixel's source in the piece
sc = hc - np.sin(t8) * (rr_ - hr) + np.cos(t8) * (cc_ - hc)
ir, ic = np.rint(sr).astype(int), np.rint(sc).astype(int)
inb = (ir >= 0) & (ir < Hb) & (ic >= 0) & (ic < Wb)
moved = np.zeros_like(piece)
moved[inb] = piece[ir[inb], ic[inb]]
moved &= cc_ > cut_c - 10
out_t = np.where(tis & ~crack & ~piece, img_t, S.GLASS).astype(np.float32)
exp_t = np.where(tis & ~crack & ~piece, drawn_t, 0)
out_t[moved] = img_t[ir[moved], ic[moved]]
exp_t[moved] = drawn_t[ir[moved], ic[moved]]
view_t = np.full((Hb + 200, Wb + 200), S.GLASS, np.float32)
view_t[100:100 + Hb, 100:100 + Wb] = out_t
slide_t = write(TMP / "torn_piece", view_t)


def piece_right(it_):
    lab_, _h, _u = A.section_labels(it_.slide, it_.section, atlas, S.UM_PX)
    lab_ = lab_[10:10 + Hb, 10:10 + Wb]                         # the box starts 10 px before the drawn section
    m_ = moved[:lab_.shape[0], :lab_.shape[1]]
    return float((lab_[m_] == exp_t[:lab_.shape[0], :lab_.shape[1]][m_]).mean()), lab_
itp = item_on(slide_t, TRUE)
A.snap_to_tissue(itp, atlas, "385", pieces=False)
right_plain, _lp = piece_right(itp)
itp = item_on(slide_t, TRUE)
repp = A.snap_to_tissue(itp, atlas, "385")
right_piece, lab_pc = piece_right(itp)
check("the torn piece fitted by itself", repp.get("piece") and itp.section.placement.pieces, str(repp))
check("its regions where the piece's own are, better than one snap over the whole",
      right_piece > right_plain + 0.005 and right_piece > 0.975, f"{right_plain:.3f} -> {right_piece:.3f}")
crack_now = (out_t <= S.GLASS + 1) & (rr_ < top_end) & (cc_ > cut_c - 2) & (cc_ < cut_c + 25) & (rr_ > 40)
check("the opened crack left empty", (lab_pc[:Hb, :Wb][crack_now[:lab_pc.shape[0], :lab_pc.shape[1]]] > 0).mean()
      < 0.2)
back_p = A.Placement.from_dict(itp.section.placement.to_dict())
la_p, _ = A.plane_labels(itp.section.placement, atlas, xs2 := np.linspace(-3000, 3000, 61),
                         ys2 := np.linspace(-2000, 2000, 41), half)
lb_p, _ = A.plane_labels(back_p, atlas, xs2, ys2, half)
check("its placement written and read back: the same labels", np.array_equal(la_p, lb_p))
# the same section with an island of tissue lying apart beside it (a crumb of cerebellum beside a hindbrain section):
# the island is found first and fits nowhere - the crack's piece is still the one fitted by itself (29 Oct brain,
# AP 9.7 mm: the piece beside it taken, the torn one left to the plain snap)
SIDE = 260
view_ti = np.full((Hb + 200, Wb + 200 + 2 * SIDE), S.GLASS, np.float32)
view_ti[:, SIDE:SIDE + Wb + 200] = view_t
ri_, ci_ = np.mgrid[0:view_ti.shape[0], 0:view_ti.shape[1]]
blob = ((ri_ - (Hb + 200) / 2.0) / 110.0) ** 2 + ((ci_ - SIDE / 2.0 - 20) / 80.0) ** 2 <= 1.0
view_ti[blob] = float(np.median(img_t[tis]))                 # ~2.8 mm2, 1 mm off the section
iti = item_on(write(TMP / "torn_piece_island", view_ti), TRUE)
repi = A.snap_to_tissue(iti, atlas, "385")
check("beside an island lying apart: the torn piece still fitted by itself",
      repi.get("piece") and iti.section.placement.pieces, str(repi))

print("\n== a torn piece's tissue its atlas leaves bare: filled from the atlas round it ==")
# _fill_labels: a bare band between two regions filled from either side, the glass emptied (gap) left so, nothing
# further than a cell of the snap's grid beyond the band touched
lab_f = np.zeros((30, 40), np.int64)
lab_f[5:25, 5:15], lab_f[5:25, 21:35] = 7, 9
hem_f = np.where(lab_f > 0, 1, 0).astype(np.int8)
xs_f, ys_f = np.arange(40) * A.SNAP_UM, np.arange(30) * A.SNAP_UM
band = np.zeros_like(lab_f, bool)
band[8:22, 15:21] = True
gap_f = A._mask_runs(np.pad(np.ones((3, 6), bool), ((15, 12), (15, 19))), xs_f, ys_f)   # rows 15-17 of the band
A._fill_labels(lab_f, hem_f, band, xs_f, ys_f, gap_f)
check("the band filled from either side, nearest", (lab_f[8:15, 15:18] == 7).all() and (lab_f[8:15, 18:21] == 9).all()
      and (hem_f[8:15, 15:21] == 1).all(), str(lab_f[8:15, 15:21]))
check("its emptied glass left so", (lab_f[15:18, 15:21] == 0).all())
check("nothing further out filled", (lab_f[:7, 15:21] == 0).all() and (lab_f[23:, 15:21] == 0).all())
# _fill_pieces: the whole section one piece, its atlas as drawn; tissue beyond the atlas's edge - a sliver 60 um
# wide along one side (filled) and a flap 0.5 mm out on the other (left bare: a quarter or less of its border on
# the atlas)
img_fl, _d, _x = S.draw_section(TRUE, BOX)
view_fl = np.full((BOX[0] + 200, BOX[1] + 200), S.GLASS, np.float32)
view_fl[100:100 + BOX[0], 100:100 + BOX[1]] = img_fl
on_fl = view_fl > S.GLASS + 500
level = float(np.median(view_fl[on_fl]))
mid_r = int(np.mean(np.flatnonzero(on_fl.any(1))))
for r_ in range(mid_r - 60, mid_r + 60):
    c_ = int(np.flatnonzero(on_fl[r_])[-1])
    view_fl[r_, c_ + 1:c_ + 7] = level                        # 60 um
c_l = int(np.flatnonzero(on_fl[mid_r])[0])
view_fl[mid_r - 20:mid_r + 20, c_l - 50:c_l + 2] = level      # 0.5 mm out, 0.4 mm wide
itf = item_on(write(TMP / "fill", view_fl), TRUE)
tf_, xsf, ysf, halff, pxf, _of, _if = A._snap_grid(itf.slide, itf.section, "385", A.SNAP_UM, A.SNAP_OUT_UM + 200.0)
itf.section.placement.pieces = [A._mask_runs(np.ones(tf_.shape, bool), xsf, ysf)]
lab_0 = A.plane_labels(itf.section.placement, atlas, xsf, ysf, halff)[0][:tf_.shape[0], :tf_.shape[1]]
area_f = A._fill_pieces(itf, atlas, "385")
lab_1 = A.plane_labels(itf.section.placement, atlas, xsf, ysf, halff)[0][:tf_.shape[0], :tf_.shape[1]]
bare0, bare1 = tf_ & (lab_0 == 0), tf_ & (lab_1 == 0)
gx_f = np.arange(tf_.shape[1])
right = bare0 & (gx_f[None, :] > tf_.shape[1] // 2)
left = bare0 & (gx_f[None, :] < tf_.shape[1] // 2)
check("the sliver along the atlas's edge filled", right.sum() >= 10 and (right & bare1).sum() <= 0.1 * right.sum(),
      f"{int((right & bare1).sum())} of {int(right.sum())} left bare")
check("the flap lying off to one side left bare", left.sum() >= 20 and (left & bare1).sum() >= 0.8 * left.sum(),
      f"{int((left & bare1).sum())} of {int(left.sum())} left bare")
check("nothing over the glass filled", ((lab_1 > 0) & ~tf_).sum() <= ((lab_0 > 0) & ~tf_).sum() + 0.02 * right.sum()
      + 5, f"{int(((lab_0 > 0) & ~tf_).sum())} -> {int(((lab_1 > 0) & ~tf_).sum())}")
back_f = A.Placement.from_dict(itf.section.placement.to_dict())
check("its fill written and read back: the same labels",
      np.array_equal(A.plane_labels(back_f, atlas, xsf, ysf, halff)[0][:tf_.shape[0], :tf_.shape[1]], lab_1))
check("taken off with the snap's other work (_unsnapped)", not A._unsnapped(itf.section.placement).fill)

print("\n== a torn piece cut at another depth: its atlas from another AP ==")
# Placement.piece_ap: the left half one piece, its atlas 300 um along AP from the plane's - its labels those of the
# plane moved so, the rest's the plane's own; its atlas points moved along AP by as much; written and read back the
# same, taken off with the snap's other work
pl_a = A.Placement.from_dict(TRUE.to_dict())
half_a = np.zeros(tf_.shape, bool)
half_a[:, :tf_.shape[1] // 2] = True
pl_a.pieces, pl_a.piece_ap = [A._mask_runs(half_a, xsf, ysf)], [300.0]
pl_m = A.Placement.from_dict(TRUE.to_dict())
pl_m.ap_um = TRUE.ap_um + 300.0
lab_p0 = A.plane_labels(TRUE, atlas, xsf, ysf, halff)[0][:tf_.shape[0], :tf_.shape[1]]
lab_pm = A.plane_labels(pl_m, atlas, xsf, ysf, halff)[0][:tf_.shape[0], :tf_.shape[1]]
lab_pa = A.plane_labels(pl_a, atlas, xsf, ysf, halff)[0][:tf_.shape[0], :tf_.shape[1]]
check("(the atlas 300 um on differs there)", (lab_p0[half_a] != lab_pm[half_a]).any())
check("the piece's labels the plane's 300 um on", np.array_equal(lab_pa[half_a], lab_pm[half_a]))
check("the rest's the plane's own", np.array_equal(lab_pa[~half_a], lab_p0[~half_a]))
gy_a, gx_a = np.nonzero(half_a)
pts_a = np.column_stack([xsf[gx_a[::50]], ysf[gy_a[::50]]])
d_a = pl_a.atlas_points(pts_a, halff) - A.Placement.from_dict(TRUE.to_dict()).atlas_points(pts_a, halff)
check("its atlas points 300 um on along AP", np.allclose(d_a[..., 0], 300.0) and np.allclose(d_a[..., 1:], 0.0),
      str(d_a[:2]))
back_a = A.Placement.from_dict(pl_a.to_dict())
check("written and read back: the same", back_a.piece_ap == [300.0] and np.array_equal(
    A.plane_labels(back_a, atlas, xsf, ysf, halff)[0][:tf_.shape[0], :tf_.shape[1]], lab_pa))
check("taken off with the snap's other work (_unsnapped)", not A._unsnapped(pl_a).piece_ap)
# the step along AP: the series' spacing where given (a snap's tasks carry it), else SNAP_PIECE_AP_SPACING_UM
check("the series' spacing where given", A._snap_spacing([], 200.0) == 200.0
      and A._snap_task_of(itf, atlas, "385", A.SNAP_MAX_UM, 200.0)["spacing_um"] == 200.0)

print("\n== a torn piece laid flat: stretched to its atlas's shape ==")
# _piece_stretch: the piece an ellipse 1.5x as thick as its atlas (turned 30 degrees, the same length), set onto it
# unturned and unshifted (S0 the identity): squeezed across its thickness to about 1/1.5 and not along its length,
# the overlap then clearly better; a piece the atlas's own shape: not stretched
rr_s, cc_s = np.mgrid[0:200, 0:200].astype(float)
th_s = np.radians(30.0)
u_s = (cc_s - 100) * np.cos(th_s) + (rr_s - 100) * np.sin(th_s)
v_s = -(cc_s - 100) * np.sin(th_s) + (rr_s - 100) * np.cos(th_s)
atl_s = (u_s / 70.0) ** 2 + (v_s / 20.0) ** 2 <= 1.0
fat_s = (u_s / 70.0) ** 2 + (v_s / 30.0) ** 2 <= 1.0
xs_s, ys_s = np.arange(200) * 20.0, np.arange(200) * 20.0
lab_s = np.where(atl_s, 5, 0)
got_s = A._piece_stretch(fat_s, atl_s, lab_s, lambda x, y: (x, y), xs_s, ys_s, 20.0)
if got_s is not None:
    M_s = got_s[0]
    across = float(np.linalg.norm(M_s @ np.array([-np.sin(th_s), np.cos(th_s)])))
    along = float(np.linalg.norm(M_s @ np.array([np.cos(th_s), np.sin(th_s)])))
check("a piece 1.5x as thick as its atlas: squeezed across it, not along it", got_s is not None
      and 0.58 < across < 0.76 and 0.85 < along < 1.15, "" if got_s is None else f"{across:.2f} x {along:.2f}")
check("a piece its atlas's own shape: not stretched",
      A._piece_stretch(atl_s, atl_s, lab_s, lambda x, y: (x, y), xs_s, ys_s, 20.0) is None)

print("\n== a section squeezed flat, and a thin band at its edge ==")
from scipy import ndimage as _ndi  # noqa: E402


def over_glass(tf_, lf_):
    """The share of the atlas lying on the glass outside the section."""
    lg_, _n = _ndi.label(np.pad(~tf_, 1, constant_values=True))
    out_ = np.isin(lg_, np.unique(np.concatenate([lg_[0], lg_[-1], lg_[:, 0], lg_[:, -1]])))[1:-1, 1:-1]
    return float(((lf_ > 0) & out_).sum()) / max(1, int((lf_ > 0).sum()))


squeezed = A.Placement.from_dict(TRUE.to_dict())
squeezed.scale_x, squeezed.scale_y = 1.0 / 0.97, 1.0 / 0.82    # cut and mounted flattened: 82 % of its height
img_q, _dq, _xq = S.draw_section(squeezed, BOX)
view_q = np.full((BOX[0] + 200, BOX[1] + 200), S.GLASS, np.float32)
view_q[100:100 + BOX[0], 100:100 + BOX[1]] = img_q
itq = item_on(write(TMP / "squeezed", view_q), TRUE)
tq0, lq0 = tissue_and_labels(itq)
repq = A.snap_to_tissue(itq, atlas, "385")
tq, lq = tissue_and_labels(itq)
check("squeezed flat: snapped, the atlas then on the tissue", repq["snapped"] and dice(tq, lq) > 0.95,
      f"{repq} {dice(tq0, lq0):.3f} -> {dice(tq, lq):.3f}")
check("squeezed flat: next to none of it over the glass", over_glass(tq, lq) < 0.02,
      f"{over_glass(tq0, lq0):.3f} -> {over_glass(tq, lq):.3f}")
shaved = view_q.copy()                                     # and its dorsal edge shaved 0.25 mm unevenly
top = int(np.flatnonzero((view_q > S.GLASS + 500).any(1))[0])
cols = np.arange(shaved.shape[1])
depth = (25 * (0.6 + 0.4 * np.sin(cols / 40.0))).astype(int)  # 15-25 px (150-250 um)
for c_, d_ in zip(cols, depth):
    shaved[top:top + d_ + 6, c_] = S.GLASS
its = item_on(write(TMP / "shaved", shaved), TRUE)
reps = A.snap_to_tissue(its, atlas, "385")
ts, ls = tissue_and_labels(its)
check("a thin band at the edge: next to none of the atlas left over the glass", reps["snapped"]
      and over_glass(ts, ls) < 0.02, f"{over_glass(ts, ls):.3f} {reps}")

print("\n== the atlas over the glass, however far out ==")
# the atlas placed 30 % too large over a whole section with a notch in its top (glass inside the tissue's hull, as
# the pocket a fissure opens into, left empty by the placement's gap): the atlas lies on the glass all round, 0.5 mm
# or more wide. All of it is emptied (the atlas cut to the tissue's outline) - no island beyond the notch, nothing
# of the atlas over the tissue lost
isl_img, _di, _xi = S.draw_section(TRUE, BOX)
view_i = np.full((BOX[0] + 400, BOX[1] + 400), S.GLASS, np.float32)
view_i[200:200 + BOX[0], 200:200 + BOX[1]] = isl_img
rr_i, cc_i = np.mgrid[0:view_i.shape[0], 0:view_i.shape[1]]
top_i = int(np.flatnonzero((view_i > S.GLASS + 500).any(1))[0])
mid_c = view_i.shape[1] // 2
notch = (rr_i >= top_i - 5) & (rr_i < top_i + 60) & (np.abs(cc_i - mid_c) < 90 - (rr_i - top_i) * 1.2)
view_i[notch] = S.GLASS                                     # 0.6 mm deep, 1.8 mm wide at the surface
big = A.Placement.from_dict(TRUE.to_dict())
big.scale_x = big.scale_y = 1.0 / 1.3
iti = item_on(write(TMP / "island", view_i), big)
ti, xsi, ysi, halfi, pxi, _oi, _ii = A._snap_grid(iti.slide, iti.section, "385", A.SNAP_UM, A.SNAP_TRIM_UM)
bi = A.plane_labels(iti.section.placement, atlas, xsi, ysi, halfi)[0][:ti.shape[0], :ti.shape[1]] > 0
ti = ti[:bi.shape[0], :bi.shape[1]]
hull_i = A._hull_mask(ti)
pocket_i, _npk = _ndi.label(bi & ~ti & hull_i)
pocket = pocket_i == 1 + int(np.argmax(np.bincount(pocket_i.ravel())[1:]))   # the notch: the largest such glass
iti.section.placement.gap = A._mask_runs(pocket, xsi[:bi.shape[1]], ysi[:bi.shape[0]])
glass_i = bi & ~ti & ~pocket
cut1 = A._trim_slivers(iti, atlas, "385")
bi2 = A.plane_labels(iti.section.placement, atlas, xsi, ysi, halfi)[0][:bi.shape[0], :bi.shape[1]] > 0
check("the atlas over the glass all round (0.5 mm and more of it): emptied", glass_i.sum() > 1000
      and (bi2 & glass_i).sum() < 0.02 * glass_i.sum(), f"{int((bi2 & glass_i).sum())} of {int(glass_i.sum())} left")
check("the atlas over the tissue: all kept", (bi2 & ti).sum() == (bi & ti).sum(),
      f"{int((bi2 & ti).sum())} of {int((bi & ti).sum())}")
cut2 = A._trim_slivers(iti, atlas, "385")
check("emptied again: nothing more", cut2 < 0.01 * max(cut1, 1e-6), f"{cut1:.3f} then {cut2:.3f} mm2")

print("\n== the atlas stretched to the scan's edge ==")
# the section 0.2 mm below the scan's top edge, the atlas placed 30 % too large: it reaches past that edge over the
# glass. With glass between the tissue and the edge nothing was cut off - emptied (a torn-away top, 29 Oct brain);
# the same section cut by the scan's edges (top and bottom 0.5 mm off the image): the atlas beside the cut kept
top_e, _de, _xe = S.draw_section(TRUE, BOX)
full_e = np.full((BOX[0] + 400, BOX[1] + 400), S.GLASS, np.float32)
full_e[200:200 + BOX[0], 200:200 + BOX[1]] = top_e
rows_e = np.flatnonzero((full_e > S.GLASS + 500).any(1))
mid_e = (rows_e[0] + rows_e[-1]) // 2                       # cropped about the tissue's middle: the box centered on it
half_g, half_c = (rows_e[-1] - rows_e[0]) // 2 + 20, (rows_e[-1] - rows_e[0]) // 2 - 50
view_e, cut_e = full_e[mid_e - half_g:mid_e + half_g], full_e[mid_e - half_c:mid_e + half_c]
big_e = A.Placement.from_dict(TRUE.to_dict())
big_e.scale_x = big_e.scale_y = 1.0 / 1.3


def edge_item(img, name):
    slide = write(TMP / name, img)
    sec = A.Section(1, (0, 90, img.shape[0], img.shape[1] - 90))      # centered on the tissue, as placed
    sec.placement = A.Placement.from_dict(big_e.to_dict())
    return A.Item(slide, sec, 1, 1)


def top_glass(it_):
    t_, xs_, ys_, half_, _p, off_, _i = A._snap_grid(it_.slide, it_.section, "385", A.SNAP_UM, A.SNAP_TRIM_UM)
    b_ = A.plane_labels(it_.section.placement, atlas, xs_, ys_, half_)[0][:t_.shape[0], :t_.shape[1]] > 0
    t_, off_ = t_[:b_.shape[0], :b_.shape[1]], off_[:b_.shape[0], :b_.shape[1]]
    near = _ndi.binary_dilation(off_, iterations=3)
    return int((b_ & ~t_ & ~off_ & near).sum())               # the atlas over the glass next to the scan's edge


ite = edge_item(view_e, "edge_glass")
g0 = top_glass(ite)
A._trim_slivers(ite, atlas, "385")
g1 = top_glass(ite)
check("glass between the tissue and the scan's edge: the atlas there emptied", g0 > 20 and g1 < 0.05 * g0,
      f"{g0} -> {g1} cells")
itc = edge_item(cut_e, "edge_cut")
c0 = top_glass(itc)
A._trim_slivers(itc, atlas, "385")
c1 = top_glass(itc)
check("the tissue cut by the scan's edge: the atlas beside it kept", c0 > 20 and c1 >= 0.9 * c0, f"{c0} -> {c1} cells")

print("\n== the olfactory bulbs' halves ==")
yy_, xx_ = np.mgrid[0:120, 0:200]
left_ = (yy_ - 60) ** 2 / 40.0 ** 2 + (xx_ - 55) ** 2 / 30.0 ** 2 <= 1.0
right_ = (yy_ - 55) ** 2 / 36.0 ** 2 + (xx_ - 140) ** 2 / 34.0 ** 2 <= 1.0
bridge_ = (np.abs(yy_ - 58) <= 3) & (xx_ >= 80) & (xx_ <= 110)        # haze joining them on the grid
two_ = left_ | right_ | bridge_
got_ = A._bulb_halves(two_, 20.0)
check("two halves joined by a bridge: taken apart, each its own", got_ is not None
      and (got_[0] & right_).sum() > 0.95 * right_.sum() and (got_[1] & left_).sum() > 0.95 * left_.sum()
      and not (got_[0] & got_[1]).any() and ((got_[0] | got_[1]) == two_).all())
one_ = (yy_ - 60) ** 2 / 50.0 ** 2 + (xx_ - 100) ** 2 / 80.0 ** 2 <= 1.0
check("one whole section: not taken for two halves", A._bulb_halves(one_, 20.0) is None)
small_ = left_ | ((yy_ - 60) ** 2 + (xx_ - 150) ** 2 <= 8 ** 2)
check("a section and a crumb beside it: not two halves", A._bulb_halves(small_, 20.0) is None)

print("\n== safeguards ==")
torn = view.copy()
torn[100:100 + BOX[0] // 2, 100:100 + 150] = S.GLASS        # its upper left corner torn away
it3 = item_on(write(TMP / "torn", torn), pl_apart)
rep3 = A.snap_to_tissue(it3, atlas, "385")
if rep3["snapped"]:
    # the warp itself, not the drawing: the atlas over the torn-away glass is left empty (_trim_slivers), the
    # question is whether the outline was pulled in there
    it3.section.placement.gap = []
    t3, l3 = tissue_and_labels(it3)
    sub_t, sub_l = t3[: t3.shape[0] // 3, : t3.shape[1] // 6], l3[: t3.shape[0] // 3, : t3.shape[1] // 6]
    torn_ok = (sub_l > 0).sum() >= 0.5 * (l2[: t3.shape[0] // 3, : t3.shape[1] // 6] > 0).sum()
else:
    torn_ok = True
check("a tear: the outline not dragged into it", torn_ok, str(rep3))
far = A.Placement.from_dict(TRUE.to_dict())
far.dv_um += 1500.0
far.ml_um += 900.0
it4 = item_on(write(TMP / "shrunk2", np.where(view > 0, view, 0)), far)
rep4 = A.snap_to_tissue(it4, atlas, "385")
check("a placement far off: not snapped", not rep4["snapped"], str(rep4))

print("\n== written and read back ==")
back = A.Placement.from_dict(pl2.to_dict())
xs2, ys2 = np.linspace(-3000, 3000, 61), np.linspace(-2000, 2000, 41)
la, _ = A.plane_labels(pl2, atlas, xs2, ys2, half)
lb, _ = A.plane_labels(back, atlas, xs2, ys2, half)
check("the same labels from the saved placement", np.array_equal(la, lb))
sw = pl2.swapped_sides(atlas.midline_ml_um)
check("turned over: its divide kept, its sides swapped", sw.divide == pl2.divide and sw.divide_left == -pl2.divide_left
      and sw.landmarks == pl2.landmarks)
old = A.Placement.from_dict({k: v for k, v in TRUE.to_dict().items() if k not in ("divide", "divide_left", "gap")})
check("a placement written before: no divide", old.divide == [] and old.divide_left == 0 and old.gap == [])

print("")
if FAILURES:
    print(f"{len(FAILURES)} FAILED: " + "; ".join(FAILURES))
    sys.exit(1)
print("all passed")
