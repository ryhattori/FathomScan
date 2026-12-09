"""A series of slides registered as one, and the brain rebuilt from it in 3-D.

With the synthetic atlas of atlas_synthetic.py and slides cut from it at known places:

  - a section's frame for each cutting plane (coronal, sagittal, horizontal) points where it says, and a
    placement survives being described in another plane's terms
  - sections are numbered on from slide to slide; a series is saved, found again when its folders move,
    measured as one (a slide column, and totals with each region's volume from the spacing), and the
    spacing is read off the placements
  - the rebuilt volume holds, in every voxel a section reaches, what that section shows where the voxel
    projects onto it - tilted or bent by landmarks too - filling up to halfway to the next section, half a
    spacing past the ends, never across a hole of lost sections; blended, the two sections either side mix
    by distance; a series cut sagittally stacks the other way, and the built-in search places it
  - the volume is written for Fiji and napari, with the atlas's labels on its grid
  - the explorer shows the original sections in their own plane and slices of the volume in the other two,
    follows a click from one view to the others, names and picks out regions, and finds one by name
  - the registration window takes a second slide, numbers through both, steps across them, keeps the
    placements when the plane is changed, exports the series, and opens it again from either slide

    python tests/test_atlas3d.py
"""

import csv
import json
import os
import shutil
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

import atlas_synthetic as S  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


TMP = Path(tempfile.mkdtemp(prefix="fathomscan_atlas3d_test_"))
os.environ["BRAINGLOBE_DIR"] = str(TMP / "brainglobe")
from fathomscan import atlas as A  # noqa: E402

S.make_atlas(TMP / "brainglobe")
atlas = A.Atlas.load(S.NAME)

print("== a section's frame, for each plane it can be cut in ==")
names = {(0, 1): "posterior", (1, 1): "ventral", (2, 1): "left", (0, -1): "anterior", (1, -1): "dorsal",
         (2, -1): "right"}
want = {"coronal": ("left", "ventral", 0), "sagittal": ("posterior", "ventral", 2),
        "horizontal": ("left", "posterior", 1)}
for plane, (wx, wy, wn) in want.items():
    ux, uy = A.Placement(4000, 2500, 3500, plane=plane).axes()
    gx = names[(int(np.argmax(np.abs(ux))), int(np.sign(ux[np.argmax(np.abs(ux))])))]
    gy = names[(int(np.argmax(np.abs(uy))), int(np.sign(uy[np.argmax(np.abs(uy))])))]
    check(f"{plane}: screen right is the animal's {wx}, screen down is {wy}, the series runs along axis {wn}",
          gx == wx and gy == wy and A.normal_axis(plane) == wn, f"{gx}, {gy}")
rng = np.random.default_rng(2)
worst = 0.0
for plane in A.PLANES:
    for i in range(60):
        p = A.Placement(*rng.uniform(1500, 6000, 3), *rng.uniform(-15, 15, 2), rng.uniform(-170, 170),
                        *rng.uniform(0.8, 1.3, 2), bool(i % 2), [], "x", plane)
        xy = rng.uniform(-3000, 3000, (12, 2))
        for other in A.PLANES:
            q = p.in_plane(other)
            worst = max(worst, float(np.abs(q.plane_points(xy) - p.plane_points(xy)).max()))
        ux, uy = p.axes()
        r = A.placement_from_quicknii(A.placement_to_quicknii(p, 700, 500, 9.0), 700, 500, 9.0, plane=plane)
        worst = max(worst, float(np.abs(r.plane_points(xy) - p.plane_points(xy)).max()))
check("described in any other plane's terms, or as QuickNII, a placement cuts the same plane", worst < 1e-6,
      f"{worst:.2e} um")
check("a placement's normal points along its series", all(
    A.Placement(1, 2, 3, *rng.uniform(-20, 20, 2), rng.uniform(-90, 90), plane=pl).normal()[A.normal_axis(pl)] > 0.85
    for pl in A.PLANES for _ in range(20)))
pl = A.Placement(3000, 2500, 3500, 0, 0, 0, 1, 1, False, [[400.0, 300.0, 250.0, 380.0]], "x")
half = (3000.0, 2000.0)
pts = rng.uniform(-2500, 2500, (200, 2))
back = pl.warp(pl.unwarp(pts, half), half)
check("unwarp() undoes warp(), to a hundredth of a micrometer",
      np.allclose(pl.unwarp(np.array([[250.0, 380.0]]), half), [[400.0, 300.0]], atol=0.01)
      and np.abs(back - pts).max() < 0.01, f"{np.abs(back - pts).max():.4f} um")

print("\n== a series of slides ==")
BOX = (480, 680)
APS = [1500.0, 2100.0, 2700.0, 3300.0, 3900.0, 4500.0]


def truth(ap, **kw):
    return A.Placement(ap, S.CENTRE[1], S.CENTRE[2], source="truth", **kw)


plA = [truth(APS[0]), truth(APS[1], tilt_dv_deg=6.0), truth(APS[2])]
plB = [truth(APS[3]), truth(APS[4]), truth(APS[5])]
plB[1].landmarks = [[400.0, 300.0, 250.0, 380.0]]
slideA_dir, slideB_dir = TMP / "scanA" / "area1", TMP / "scanB" / "area1"
boxesA = S.make_slide(slideA_dir, plA, BOX)
boxesB = S.make_slide(slideB_dir, plB, BOX)
eA = A.SlideEntry(slideA_dir, A.Slide.from_folder(slideA_dir),
                  [A.Section(i + 1, b, placement=A.Placement.from_dict(p.to_dict())) for i, (b, p) in enumerate(zip(boxesA, plA))])
eB = A.SlideEntry(slideB_dir, A.Slide.from_folder(slideB_dir),
                  [A.Section(i + 1, b, placement=A.Placement.from_dict(p.to_dict())) for i, (b, p) in enumerate(zip(boxesB, plB))])
items = A.series_items([eA, eB])
check("numbered on from slide to slide", [it.number for it in items] == [1, 2, 3, 4, 5, 6]
      and [it.slide_index for it in items] == [1, 1, 1, 2, 2, 2])
eB.sections[0].enabled = False
check("a section left out keeps its number", [it.number for it in A.series_items([eA, eB])] == [1, 2, 3, 5, 6])
eB.sections[0].enabled = True
check("the spacing, read off the placements", abs(A.estimate_spacing(items) - 600.0) < 1e-6,
      str(A.estimate_spacing(items)))
sp = A.save_series(TMP / "scanA" / "area1" / A.SERIES_FILE, [slideA_dir, slideB_dir], {"plane": "coronal"}, items)
folders, cfg = A.load_series(sp)
check("a series saved and loaded: its slides in order, its settings",
      [Path(f) for f in folders] == [slideA_dir.resolve(), slideB_dir.resolve()] and cfg["plane"] == "coronal")
quint = json.loads(sp.with_name(sp.stem + "_quicknii.json").read_text())
check("and its placements for QuickNII, numbered through the series", [s_["nr"] for s_ in quint["slices"]] == [1, 2, 3, 4, 5, 6])
moved = TMP / "moved"
shutil.copytree(TMP / "scanA", moved / "scanA")
shutil.copytree(TMP / "scanB", moved / "scanB")
doc = json.loads((moved / "scanA" / "area1" / A.SERIES_FILE).read_text())
for d in doc["slides"]:
    d["folder"] = str(TMP / "gone" / Path(d["folder"]).name)
(moved / "scanA" / "area1" / A.SERIES_FILE).write_text(json.dumps(doc))
folders, _ = A.load_series(moved / "scanA" / "area1" / A.SERIES_FILE)
check("moved together, the slides are found where they sit relative to the file",
      [Path(f) for f in folders] == [(moved / "scanA" / "area1").resolve(), (moved / "scanB" / "area1").resolve()])
opts = A.MeasureOptions(area=True, intensity=("mean",), channels=("385",), hemispheres=False, label_um=S.UM_PX)
rows = A.measure_items(items, atlas, opts)
check("measured as one: a slide column, sections numbered through",
      sorted({(r["slide"], r["section"]) for r in rows}) == [(1, 1), (1, 2), (1, 3), (2, 4), (2, 5), (2, 6)])
tot = A.series_totals(rows, 600.0)
d_rows = [r for r in rows if r["region_id"] == 100]
d_tot = [r for r in tot if r["region_id"] == 100][0]
check("totals: areas summed, the volume from the spacing, means weighted by area",
      abs(d_tot["area_mm2_summed"] - sum(r["area_mm2"] for r in d_rows)) < 1e-9
      and abs(d_tot["volume_mm3"] - d_tot["area_mm2_summed"] * 0.6) < 1e-9 and d_tot["sections"] == 6
      and abs(d_tot["385_mean"] - 1000.0) < 30)

print("\n== a placement's signature (the caches' key) ==")
_pl = A.Placement(ap_um=5000.0, dv_um=3000.0, ml_um=5700.0, landmarks=[[1.0, 2.0, 3.0, 4.0, 0, 0, 0]],
                  pieces=[[[1, 2, 3, 0.5]], [[4, 5, 6, 0.0], [7, 8, 9, 1.0]]])
_sig = _pl.signature()
check("the same placement: the same signature", A.Placement.from_dict(_pl.to_dict()).signature() == _sig)
_pl2 = A.Placement.from_dict(_pl.to_dict())
_pl2.landmarks[0][2] = 3.5
check("a landmark moved: another", _pl2.signature() != _sig)
_pl3 = A.Placement.from_dict(_pl.to_dict())
_pl3.tilt_ml_deg = 0.1
check("a tilt changed: another", _pl3.signature() != _sig)
_pl4 = A.Placement.from_dict(_pl.to_dict())
_pl4.pieces[1][1][3] = 2.0
check("a piece's run changed: another", _pl4.signature() != _sig)

print("\n== the brain rebuilt: nearest section ==")
vol = A.reconstruct(items, atlas, ["385", "473"], voxel_um=50.0, fill="nearest")
# memory short for the grid asked (19 Oct 2026: 1.1 GB needed, 1.3 GB free): the next coarser grid that fits, not an
# error; and an error only when none does
_was_mem = A.available_memory
_need50 = int(np.prod(vol.shape)) * (2 * 2 + 2)
A.available_memory = lambda: _need50 * 0.6                # room for 80-um voxels, not for 50
coarse = A.reconstruct(items, atlas, ["385", "473"], voxel_um=50.0, fill="nearest")
check("short of memory: rebuilt on a coarser grid", coarse.voxel_um > 50.0, f"{coarse.voxel_um}")
A.available_memory = lambda: 1.0
try:
    A.reconstruct(items, atlas, ["385", "473"], voxel_um=50.0, fill="nearest")
    check("no grid fits: MemoryError", False)
except MemoryError:
    check("no grid fits: MemoryError", True)
A.available_memory = _was_mem
src = vol.source
k_c = vol.centres(0)
Y, Z = np.meshgrid(vol.centres(1), vol.centres(2), indexing="ij")
check("the grid covers the series, half a spacing past each end", vol.origin_um[0] <= APS[0] - 300
      and vol.origin_um[0] + vol.shape[0] * 50 >= APS[-1] + 300 and abs(vol.spacing_um - 600) < 1e-6)
geo = [(it.section.placement, it) for it in vol.items]


def dist_to(i, X):
    """Distance from points X to section i's plane, and whether they project onto its box."""
    p_, it = geo[i]
    du, dw = p_.dual()
    r0, c0, r1, c1 = it.section.box
    hx, hy = (c1 - c0) * S.UM_PX / 2, (r1 - r0) * S.UM_PX / 2
    D = X - p_.centre
    return np.abs(D @ p_.normal()), (np.abs(D @ du) <= hx) & (np.abs(D @ dw) <= hy)


ok_src, ok_val, n_val = True, 0, 0
for k in range(vol.shape[0]):
    filled = src[k] >= 0
    for i in np.unique(src[k][filled]):
        p_, it = geo[i]
        m = src[k] == i
        X = np.stack([np.full(Y.shape, k_c[k]), Y, Z], -1)[m]
        d = (X - p_.centre) @ p_.normal()
        for j in range(len(geo)):                         # no other section that reaches is nearer
            dj, on = dist_to(j, X)
            ok_src &= bool(np.all(~on | (dj >= np.abs(d) - 1e-6)))
        ok_src &= bool(np.all(np.abs(d) <= 600 + 1e-6))
        proj = X - d[:, None] * p_.normal()[None, :]
        # where the shapes are the same a voxel away all round, the value is the region's own
        lab = S.atlas_labels(proj)
        same = np.ones(len(proj), bool)
        for off in ((60, 0, 0), (-60, 0, 0), (0, 60, 0), (0, -60, 0), (0, 0, 60), (0, 0, -60)):
            same &= S.atlas_labels(proj + np.array(off)) == lab
        got = vol.channels["385"][k][m]
        sel = same & (lab > 0)
        ok_val += int(np.sum(np.abs(got[sel] - S.values_of(lab[sel])) <= 25))
        n_val += int(sel.sum())
check("each voxel filled from the nearest section (so neighbors meet halfway), never beyond a spacing", ok_src)
check("a voxel holds what its section shows where it projects onto it (tilted and bent sections too)",
      ok_val / max(n_val, 1) > 0.995, f"{ok_val}/{n_val}")
check("the second channel on its own scale", abs(np.median(vol.channels["473"][src >= 0].astype(float) /
                                                       np.maximum(vol.channels["385"][src >= 0], 1)) - 0.5) < 0.02)
inside = atlas.sample(np.stack([np.full(Y.shape, 3000.0), Y, Z], -1)) > 0
k3000 = int((3000.0 - vol.origin_um[0]) // 50)
check("between two sections every voxel of brain is filled (the nearer section wins)",
      np.all(src[k3000][inside & (vol.channels["385"][k3000] > 0)] >= 0) and
      np.mean(src[k3000][inside] >= 0) > 0.97, f"{np.mean(src[k3000][inside] >= 0):.3f}")
for it in items:
    if it.number in (4, 5):
        it.section.enabled = False
holey = A.reconstruct(A.series_items([eA, eB]), atlas, ["385"], voxel_um=50.0, fill="nearest")
k3600 = int((3600.0 - holey.origin_um[0]) // 50)
k3200 = int((3200.0 - holey.origin_um[0]) // 50)
check("a hole of two lost sections stays empty in its middle, filled a spacing from either side",
      np.all(holey.source[k3600] < 0) and np.mean(holey.source[k3200][inside] >= 0) > 0.9)
for it in items:
    it.section.enabled = True
front = items[0].section.placement
was = front.ap_um
front.ap_um = -400.0                                  # in front of the atlas's box (a bulb tip)
ahead = A.reconstruct(items, atlas, ["385"], voxel_um=50.0, fill="nearest")
k_front = int((-400.0 - ahead.origin_um[0]) // 50)
check("a section in front of the atlas's box is rebuilt there too",
      ahead.origin_um[0] < -400.0 and np.any(ahead.source[k_front] == 0), str(ahead.origin_um))
front.ap_um = was

print("\n== blended between sections ==")
lin = A.reconstruct(items, atlas, ["385"], voxel_um=50.0, fill="linear")
k = int((1800.0 - lin.origin_um[0]) // 50)
z = lin.centres(0)[k]
Y, Z = np.meshgrid(lin.centres(1), lin.centres(2), indexing="ij")
pts = np.stack([np.full(Y.shape, z), Y, Z], -1)
a_ = A.Placement(1500.0, S.CENTRE[1], S.CENTRE[2])
la = S.atlas_labels(pts - (z - 1500.0) * np.array([1.0, 0, 0]))
p2 = vol.items[1].section.placement                       # tilted: project along its own normal
d2 = (pts - p2.centre) @ p2.normal()
lb = S.atlas_labels(pts - d2[..., None] * p2.normal())
wa, wb = np.abs(d2) / (np.abs(d2) + (z - 1500.0)), (z - 1500.0) / (np.abs(d2) + (z - 1500.0))
expect = wa * S.values_of(la) + wb * S.values_of(lb)
same = np.ones(Y.shape, bool)
for off in ((0, 60, 0), (0, -60, 0), (0, 0, 60), (0, 0, -60), (60, 0, 0), (-60, 0, 0)):
    same &= (S.atlas_labels(pts - (z - 1500.0) * np.array([1.0, 0, 0]) + np.array(off)) == la)
    same &= (S.atlas_labels(pts - d2[..., None] * p2.normal() + np.array(off)) == lb)
sel = same & (la > 0) & (lb > 0)
diff = np.abs(lin.channels["385"][k].astype(float) - expect)[sel]
check("between two sections, their values mixed by distance", sel.sum() > 1000 and np.mean(diff <= 30) > 0.99,
      f"{np.mean(diff <= 30):.3f} of {int(sel.sum())}")
check("and where they differ, the blend lies between them",
      np.any(sel & (la != lb)) and np.mean(diff[(la != lb)[sel]] <= 30) > 0.98)

print("\n== a series cut sagittally ==")
SBOX = (480, 800)
MLS = [4200.0, 4800.0, 5400.0, 6000.0]
plS = [A.Placement(S.CENTRE[0], S.CENTRE[1], ml, source="truth", plane="sagittal") for ml in MLS]
sag_dir = TMP / "scanS" / "area1"
boxesS = S.make_slide(sag_dir, plS, SBOX)
eS = A.SlideEntry(sag_dir, A.Slide.from_folder(sag_dir),
                  [A.Section(i + 1, b, placement=A.Placement.from_dict(p.to_dict())) for i, (b, p) in enumerate(zip(boxesS, plS))])
sitems = A.series_items([eS])
sv = A.reconstruct(sitems, atlas, ["385"], voxel_um=50.0)
i_mid = int((4500.0 - sv.origin_um[2]) // 50)
check("stacked along the left-right axis, spaced as placed", sv.plane == "sagittal" and abs(sv.spacing_um - 600) < 1e-6
      and sv.origin_um[2] <= MLS[0] - 300 and sv.origin_um[2] + sv.shape[2] * 50 >= MLS[-1] + 300)
AA, YY = np.meshgrid(sv.centres(0), sv.centres(1), indexing="ij")
lab = S.atlas_labels(np.stack([AA, YY, np.full(AA.shape, 4200.0)], -1))
got = sv.channels["385"][:, :, int((4300.0 - sv.origin_um[2]) // 50)].astype(float)
same = np.ones(lab.shape, bool)
for off in ((60, 0, 0), (-60, 0, 0), (0, 60, 0), (0, -60, 0)):
    same &= S.atlas_labels(np.stack([AA + off[0], YY + off[1], np.full(AA.shape, 4200.0)], -1)) == lab
sel = same & (lab > 0)
check("a voxel near a sagittal section holds what the section shows", np.mean(np.abs(got[sel] - S.values_of(lab[sel])) <= 25)
      > 0.99, f"{np.mean(np.abs(got[sel] - S.values_of(lab[sel])) <= 25):.3f}")
guess = [A.Section(i + 1, b) for i, b in enumerate(boxesS)]
n = A.place_items_builtin(A.slide_items(eS.slide, guess), "385", atlas, "sagittal", 100.0)
mls = [g.placement.ml_um if g.placement else np.nan for g in guess]
check("the built-in search places sagittal sections: in order, within 250 um", n == 4 and all(np.diff(mls) > 0)
      and np.nanmax(np.abs(np.array(mls) - MLS)) <= 250 and all(g.placement.plane == "sagittal" for g in guess),
      str([round(m) for m in mls]))

print("\n== written for Fiji and napari ==")
out = TMP / "volume_out"
files = A.export_volume(vol, out, atlas, {"385": (0, 255, 255), "473": (0, 255, 0)}, "brain")
names_ = sorted(p.name for p in files)
check("a stack per channel, the atlas's labels, volume.json, open_in_napari.py",
      names_ == sorted(["brain_ch385.tif", "brain_ch473.tif", "brain_atlas_labels.tif", "volume.json", "open_in_napari.py"]),
      str(names_))
with tifffile.TiffFile(str(out / "brain_ch385.tif")) as tf:
    ij = tf.imagej_metadata or {}
    arr = tf.asarray()
check("16-bit stacks, front to back, with the voxel size", arr.dtype == np.uint16 and arr.shape == vol.shape
      and abs(float(ij.get("spacing", 0)) - 50.0) < 1e-6 and ij.get("unit") in ("um", "micron", "µm"))
labels_vol = tifffile.imread(str(out / "brain_atlas_labels.tif"))
k = vol.shape[0] // 2
check("the labels on the same grid", labels_vol.shape == vol.shape and
      np.array_equal(labels_vol[k], vol.labels_slice(atlas, 0, k).astype(labels_vol.dtype)))
meta = json.loads((out / "volume.json").read_text())
check("volume.json says where the grid sits in the atlas", meta["voxel_um"] == 50.0 and
      np.allclose(meta["origin_um"], vol.origin_um) and meta["labels"] == "brain_atlas_labels.tif"
      and meta["channels"][0]["colormap"] == "cyan" and "300" in meta["label_names"])
compile((out / "open_in_napari.py").read_text(), "open_in_napari.py", "exec")
check("the napari script is valid Python", True)

print("\n== exploring ==")
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402
app = QApplication.instance() or QApplication([])
A.ATLASES[S.NAME] = "Synthetic test atlas, 50 µm"
from fathomscan import atlas3d as X3  # noqa: E402
ex = X3.BrainExplorer(items, atlas, ["385", "473"], {"385": (0, 255, 255), "473": (0, 255, 0)}, voxel_um=50.0,
                      name="test", auto_build=False)
ex.show()
ex.rebuild(wait=True)
app.processEvents()
check("three views drawn", all(not p.view.pixmap().isNull() for p in ex.panels.values()))
first_vol = ex.volume
ex2 = X3.BrainExplorer(items, atlas, ["385", "473"], {"385": (0, 255, 255), "473": (0, 255, 0)}, voxel_um=50.0,
                       name="test", auto_build=False)
ex2.rebuild(wait=True)
check("opened again with nothing changed: the same brain, not rebuilt", ex2.volume is first_vol)
moved = items[1].section.placement
was_ap = moved.ap_um
moved.ap_um += 100.0
ex2.rebuild(wait=True)
check("a placement changed: rebuilt", ex2.volume is not first_vol)
moved.ap_um = was_ap
ex2.close()
check("the coronal view shows an original section, the others slices of the volume",
      ex.panels["coronal"].native and not ex.panels["sagittal"].native and not ex.panels["horizontal"].native)
from PySide6.QtGui import QGuiApplication  # noqa: E402
if QGuiApplication.platformName() in ("offscreen", "minimal"):
    check("3D: no screen here, so a note instead (and nothing broken)", not ex.view3d.available)
else:                                   # on a screen: the 3-D view itself, and Python exits cleanly after it
    check("3D: drawn by the graphics card", ex.view3d.available and ex.view3d.graph is not None)
ps = ex.panels["sagittal"]
h, w = ps.labels.shape
before = ex.cursor.copy()
ex._clicked("sagittal", w * 0.8, h * 0.3)
check("a click in the sagittal view moves the crosshair there", abs(ex.cursor[0] - (vol.origin_um[0] + w * 0.8 * 50)) < 1
      and abs(ex.cursor[1] - (vol.origin_um[1] + h * 0.3 * 50)) < 1 and ex.cursor[2] == before[2])
k_now = ex._native_k
check("and the coronal view follows to the nearest section", ex._order[k_now].section.placement.ap_um ==
      min(APS, key=lambda a: abs(a - ex.cursor[0])))
pc = ex.panels["coronal"]
ex._slider("coronal", 0)
app.processEvents()
ex.render_all()
check("the coronal slider steps through the sections", ex._native_k == 0 and abs(ex.cursor[0] - APS[0]) < 1e-6)
import time as _time  # noqa: E402
with ex._nat_lock:
    ex._nat_cache.clear()                     # none read yet
pc.slider.setSliderDown(True)                 # dragged
ex._slider("coronal", 2)
ex._render_timer.stop()
ex.render_all()
check("dragged to a section not read yet: the rebuilt slice at once, not a wait for the original",
      not pc.native and "being read" in pc.title.text(), pc.title.text())
end = _time.monotonic() + 30
while not ex._native_cached(2) and _time.monotonic() < end:
    app.processEvents()
    _time.sleep(0.02)
pc.slider.setSliderDown(False)
ex.render_all()
check("and the original once it is read", pc.native and ex._native_k == 2, pc.title.text())
check("the nearest section, from arrays, is the loop's answer",
      all(ex._nearest_k(np.array([a, S.CENTRE[1], S.CENTRE[2]])) ==
          min(range(len(ex._order)), key=lambda k: abs(ex._order[k].section.placement.ap_um - a)) for a in APS))
ex.sld_ch["385"].setValue(90)
ex.auto_brightness()
vals = np.concatenate([np.asarray(p.values["385"]).ravel() for p in ex.panels.values() if not p.native])
vals = vals[vals > 0]
want = tuple(np.percentile(vals[::max(1, vals.size // 400_000)], [0.5, 99.5]))
check("Auto brightness: the range from the tissue the slices show, the slider back to the middle",
      ex.sld_ch["385"].value() == 50 and np.allclose(ex._ranges["385"], want), f"{ex._ranges['385']} vs {want}")
ex._slider("coronal", 0)
ex.render_all()
hh, ww = pc.labels.shape
ex._hover("coronal", ww / 2, hh * 0.25)
check("hovering names the region, reads the channels, says which section", "Dorsal" in ex.readout.text()
      and "385" in ex.readout.text() and "section 1" in ex.readout.text(), ex.readout.text())
ex._right_clicked("coronal", ww / 2, hh * 0.25)
check("a right-click picks the region out", ex._selected == 100 and ex._sel_ids == {100})
idx = ex.cmb_region.findText("C  -  Core")
ex._region_chosen(idx)
check("found by name: picked out, and the crosshair moved into it", ex._selected == 300 and
      S.atlas_labels(ex.cursor[None, :])[0] == 300, str(ex.cursor))
one = ex.rgba()
ex._slider("coronal", 0)
ex.render_all()
ex.chk_several.setChecked(True)                                  # several regions picked out as one area
ex._right_clicked("coronal", ww / 2, hh * 0.25)
check("Pick several: a right-click adds a region to those picked out", ex._picked == [300, 100]
      and {100, 300} <= ex._sel_ids and ex.lst_picked.count() == 2 and not ex.lst_picked.isHidden(), str(ex._picked))
m, ring = ex._region_mask()
parts = ex._region_parts()
check("their voxels together, the ring round them all, each one's own", m is not None and len(parts) == 2
      and np.array_equal(m, parts[0][1] | parts[1][1]) and not (ring & ~m).any(), str(len(parts)))
two = ex.rgba()
c100 = np.asarray(X3.PICK_COLOURS[1], np.float32)
r100 = parts[1][1] & ring
check("in 3-D each in its own color: the added one's ring drawn in its color",
      r100.any() and np.allclose(two[r100][:, :3], np.clip(c100, 0, 255).astype(np.uint8), atol=1)
      and not np.array_equal(one, two))
ex._right_clicked("coronal", ww / 2, hh * 0.25)
check("a right-click on one picked takes it back out", ex._picked == [300] and ex.lst_picked.isHidden())
ex._select(100, add=True)
ex.lst_picked.item(1).setSelected(True)
ex._take_out()
check("Take out drops the ones selected in the list", ex._picked == [300])
ex.chk_several.setChecked(False)
ex._right_clicked("coronal", ww / 2, hh * 0.25)
check("without it, a right-click picks out that one alone", ex._picked == [100])
ex._select(None)
check("Let go: none picked out", ex._picked == [] and ex._sel_ids is None and ex._selected is None)
# the views as projections along their axes (12 Nov 2026)
ex.cmb_view.setCurrentIndex(ex.cmb_view.findData("mean"))
ex.render_all()
app.processEvents()
pc_ = ex.panels["coronal"]
vol_ = ex.volume
filled = vol_.source >= 0
want_ = np.where(filled.sum(0) > 0, np.where(filled, vol_.channels["385"], 0).sum(0, dtype=np.float64)
                 / np.maximum(filled.sum(0), 1), 0)
check("Views, mean along the axis: the coronal view is every coronal slice's mean (the filled voxels only)",
      not pc_.native and "mean along AP" in pc_.title.text() and np.allclose(pc_.values["385"], want_, atol=1e-3),
      pc_.title.text())
check("the projections' box shown with the projections, the whole volume by default",
      not ex.box_w.isHidden() and ex._box() == tuple((0, n) for n in vol_.shape), str(ex._box()))
_o, _v = vol_.origin_um, vol_.voxel_um
_i0, _i1 = vol_.shape[0] // 4, vol_.shape[0] // 2               # an AP range: a quarter to a half of the volume
ex.spn_box[0][0].setValue((_o[0] + _i0 * _v) / 1000.0)
ex.spn_box[0][1].setValue((_o[0] + _i1 * _v) / 1000.0)
ex.render_all()
_sl = filled[_i0:_i1]
_want = np.where(_sl.sum(0) > 0, np.where(_sl, vol_.channels["385"][_i0:_i1], 0).sum(0, dtype=np.float64)
                 / np.maximum(_sl.sum(0), 1), 0)
check("an AP range: the coronal mean over those slices alone", ex._box()[0] == (_i0, _i1)
      and np.allclose(ex.panels["coronal"].values["385"], _want, atol=1e-3), str(ex._box()))
_sag = ex.panels["sagittal"].values["385"]
check("and the other views draw nothing outside it (the sagittal mean's columns before and after it empty)",
      not np.any(_sag[:, :_i0]) and not np.any(_sag[:, _i1:]) and np.any(_sag[:, _i0:_i1]))
ex._box_full()
check("Whole brain: the ranges back to the whole volume", ex._box() == tuple((0, n) for n in vol_.shape))
ex.cmb_view.setCurrentIndex(ex.cmb_view.findData("max"))
ex.render_all()
ps_ = ex.panels["sagittal"]
mx_ = vol_.channels["385"].max(axis=2)
check("brightest along the axis: the sagittal view is the brightest along ML",
      "brightest along ML" in ps_.title.text() and np.array_equal(ps_.values["385"], mx_.T if ps_.values["385"].shape != mx_.shape else mx_))
check("its outline: the brain's, through the whole axis", ps_.labels is not None and (ps_.labels > 0).any())
ex.cmb_view.setCurrentIndex(ex.cmb_view.findData("slice"))
ex.render_all()
check("back to a slice through the crosshair", ex.panels["coronal"].native or "AP" in ex.panels["coronal"].title.text())
ex._region_chosen(idx)
ex.chk_names.setChecked(True)
app.processEvents()
ex.render_all()
check("names written over the regions", len(ex.panels["sagittal"].view.names.items) > 0)
rgba = ex.rgba()
check("the 3D picture: the region picked out stands out", rgba.shape[-1] == 4 and rgba[..., 3].max() > 0)
from PySide6.QtWidgets import QGraphicsItem  # noqa: E402
pic_ = ex.view_picture("sagittal")
_vw = ex.panels["sagittal"].view
_k = ex._save_scale() * _vw.devicePixelRatioF()
check("a view's Save: the view as shown, drawn again at the Image size (4x the screen by default)",
      pic_ is not None and not pic_.isNull() and pic_.width() == round(_vw.viewport().width() * _k),
      f"{pic_.width()} vs {_vw.viewport().width()} x {_k}")
_names_before = [(it, it.transform()) for it in _vw.scene().items() if it.flags() & QGraphicsItem.ItemIgnoresTransformations]
_vw.render_image(4.0)
check("and the view on screen left as it was (its names' sizes)",
      all(it.transform() == t for it, t in _names_before))
ex.cmb_view.setCurrentIndex(ex.cmb_view.findData("mean"))
ex.render_all()
vfiles = ex.save_views(TMP / "views_out")
names_ = [f.name for f in vfiles]
check("Save the views: each slice view as shown and its channels' values (the means) as TIFFs, and views.json",
      sum(n.endswith("_mean.png") for n in names_) == 3 and sum(n.endswith(".tif") for n in names_) == 6
      and "views.json" in names_, str(names_))
import tifffile as _tf  # noqa: E402
_m = _tf.imread(str(next(f for f in vfiles if f.name.endswith("coronal_mean_ch385.tif"))))
check("its values those the view shows", np.allclose(_m, ex.panels["coronal"].values["385"]))
ex.cmb_view.setCurrentIndex(ex.cmb_view.findData("slice"))
ex.render_all()
files = ex.export(TMP / "explorer_out")
check("the explorer saves the volume", (TMP / "explorer_out" / "brain_ch385.tif").exists() and len(files) == 5)
ex.close()

print("\n== the registration window with a second slide ==")
from fathomscan import atlaswindow as AW  # noqa: E402
AW._settings().setValue("atlas/name", S.NAME)

# the outlines' thickness and color (19 Oct 2026: adjustable in the 3D explorer too)
_lab = np.zeros((40, 40), np.int64)
_lab[10:30, 10:30] = 7
_was = (AW.LINE_RGB, AW.LINE_WIDTH)
AW.set_line_style(width=1)
_e1 = AW._edges(_lab)
AW.set_line_style(colour="#ff0000", width=3)
_e3 = AW._edges(_lab)
check("thicker outlines: the 1-px ones and more", (_e3 & _e1).sum() == _e1.sum() and _e3.sum() > 2 * _e1.sum())
check("the color set", AW.LINE_RGB == (255.0, 0.0, 0.0) and AW.line_colour_name() == "#ff0000")
AW.set_line_style(colour="#%02x%02x%02x" % tuple(int(v) for v in _was[0]), width=_was[1])
# on screen the outlines are lines over the picture (any width, below one pixel too): a square region's border is
# four straight lines along its pixels' edges; a skipped rectangle leaves its part out
from fathomscan.widgets import outline_path  # noqa: E402
_pth = outline_path(_lab)
_br = _pth.boundingRect()
check("outlines as lines: the square's border, four runs", _pth.elementCount() == 8
      and (_br.left(), _br.top(), _br.right(), _br.bottom()) == (10.0, 10.0, 30.0, 30.0), str(_br))
_half = outline_path(_lab, skip=(0, 0, 20, 40))
check("a rectangle skipped (a sharper picture there): its borders left out", _half.boundingRect().left() >= 20.0
      and _half.elementCount() < 8)
_sc = outline_path(_lab, 0.5, 0.5, 100.0, 200.0)
check("scaled and moved onto a detail patch", _sc.boundingRect().left() == 105.0 and _sc.boundingRect().top() == 205.0)
win_dirs = [TMP / "winA" / "area1", TMP / "winB" / "area1"]
S.make_slide(win_dirs[0], plA, BOX)
S.make_slide(win_dirs[1], plB, BOX)
w = AW.AtlasWindow(win_dirs[0])
w.show()
app.processEvents()
check("one slide: three sections, numbered 1-3", len(w.entries) == 1 and [w._number(s) for s in w.sections] == [1, 2, 3])
e2 = w.add_slide(win_dirs[1])
check("a second slide added: its sections numbered 4-6", e2 is not None and len(w.entries) == 2
      and [w._number(s, e2) for s in e2.sections] == [4, 5, 6] and w.entry is e2)
check("its list shows the series' numbers", w.list.item(0).text().strip().startswith("4"))


def place_like_truth(entry, truths, boxes):
    for s, tp, b in zip(entry.sections, truths, boxes):
        d = tp.to_dict()
        cy, cx = s.centre_px
        d["dv_um"] = tp.dv_um + (cy - (b[0] + b[2]) / 2) * S.UM_PX
        d["ml_um"] = tp.ml_um + (cx - (b[1] + b[3]) / 2) * S.UM_PX
        s.placement = A.Placement.from_dict(d)


place_like_truth(w.entries[0], plA, boxesA)
place_like_truth(w.entries[1], plB, boxesB)
w._select_entry(w.entries[0], w.entries[0].sections[-1])
w._step(1)
check("Page Down from slide 1's last section goes to slide 2's first", w.entry is w.entries[1]
      and w.current is w.entries[1].sections[0])
w._step(-1)
check("and Page Up comes back", w.entry is w.entries[0] and w.current is w.entries[0].sections[-1])
w._move_slide(1)
check("slides reordered: numbers follow", w.entries[1] is w.entries[1] and [w._number(s, w.entries[0]) for s in
                                                                         w.entries[0].sections] == [1, 2, 3]
      and w.entries[1].folder == win_dirs[0])
w._move_slide(-1)
check("and back", w.entries[0].folder == win_dirs[0])
ref = [s.placement.plane_points(np.array([[100.0, -50.0], [-900.0, 700.0]])) for e in w.entries for s in e.sections]
w._plane_changed("sagittal")
now = [s.placement.plane_points(np.array([[100.0, -50.0], [-900.0, 700.0]])) for e in w.entries for s in e.sections]
check("changing the plane keeps every placement where it is", all(np.allclose(a, b) for a, b in zip(ref, now))
      and all(s.placement.plane == "sagittal" for e in w.entries for s in e.sections))
w._plane_changed("coronal")
w._clicked(*[v / 2 for v in w._labels.shape[::-1]])
check("a click in the section view picks out the region under it", w._selected is not None and
      "Picked out" in w.lbl_selected.text(), w.lbl_selected.text())
w.chk_names.setChecked(True)
app.processEvents()
check("names over the section's regions", len(w.names.items) > 0)
ex2 = w._explore()
for _ in range(50):                                      # the rebuild starts once the window is up
    app.processEvents()
    if ex2._worker is not None:
        break
ex2._worker.wait(120000)
for _ in range(20):
    app.processEvents()
check("Explore in 3D: the brain rebuilt in the background, from every placed section of both slides",
      ex2.volume is not None and len(ex2._order) == 6 and not ex2.panels["coronal"].view.pixmap().isNull())
ex2.close()
out = TMP / "win_export"
files = w.export(out)
names_ = sorted(p.name for p in files)
table = list(csv.DictReader(open(out / "atlas_regions.csv", encoding="utf-8")))
check("the series exported: one table over both slides, and its totals",
      sorted({r["slide"] for r in table}) == ["1", "2"] and (out / "atlas_regions_totals.csv").exists()
      and "atlas_series.json" in names_ and "slide2_atlas_registration.json" in names_, str(names_))
w.close()
check("saved: the series beside the first slide, each slide's registration beside its images",
      (win_dirs[0] / A.SERIES_FILE).exists() and all((d / AW.REGISTRATION_FILE).exists() for d in win_dirs))
w2 = AW.AtlasWindow(win_dirs[0])
check("opened again from the first slide: the whole series", len(w2.entries) == 2 and
      all(s.placement is not None for e in w2.entries for s in e.sections))
w2.close()
answers = []
QMessageBox.question = staticmethod(lambda *a, **k: (answers.append(1), QMessageBox.Yes)[1])
w3 = AW.AtlasWindow(win_dirs[1])
check("opened from the second slide: asked, and the series opened", answers and len(w3.entries) == 2)
w3.close()
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.No)
w4 = AW.AtlasWindow(win_dirs[1])
check("or that slide alone, if wanted", len(w4.entries) == 1 and w4.entries[0].folder == win_dirs[1])
w4.close()

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)}")
    for f in FAILURES:
        print("  -", f)
    sys.exit(1)
print("all passed")
