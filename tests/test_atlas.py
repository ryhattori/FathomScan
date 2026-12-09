"""Registering brain sections to an atlas, and measuring by region.

A synthetic atlas (a BrainGlobe-format folder: an ellipsoid brain, dorsal and ventral halves and a core
whose size grows along the anterior-posterior axis) and a synthetic slide made from it: six coronal
sections cut at known places, drawn with one brightness per region, a few bright cells in the core,
stored on their side the way the stage sees them. Everything the feature reports can then be checked
against what was put there:

  - the slide's quarter turns are exact, and sections are numbered in reading order (rows from the top,
    left to right) however the rows are staggered; a bright strip along an edge is not a section
  - a placement survives its dictionary, its axes and the QuickNII coordinates
  - a landmark moves the atlas exactly where it was dragged, and the section's border stays put
  - areas, intensities and cell counts per region and hemisphere are the ones drawn, at every level
  - the built-in placement finds the sections' anterior-posterior positions, in order
  - the window opens on the slide, turns it upright, finds and numbers the sections, takes corrections,
    exports, and comes back as it was left

    python tests/test_atlas.py
"""

import csv
import json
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
from scipy import ndimage as ndi  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


TMP = Path(tempfile.mkdtemp(prefix="fathomscan_atlas_test_"))
os.environ["BRAINGLOBE_DIR"] = str(TMP / "brainglobe")

from fathomscan import atlas as A  # noqa: E402

# ------------------------------------------------------------------ a synthetic atlas
RES = 50.0                                     # um per voxel
SHAPE = (160, 100, 140)                        # ap, dv, ml: 8 x 5 x 7 mm
NAME = "test_mouse_50um"
CENTRE = np.array([4000.0, 2500.0, 3500.0])
SEMI = np.array([3600.0, 2100.0, 3000.0])
VALUES = {100: 1000.0, 200: 2000.0, 300: 3000.0}       # brightness drawn for each region
GLASS = 100.0


def core_radius(ap_um):
    return 300.0 + 0.12 * ap_um                 # the core grows from front to back, and sinks (below):


def core_depth(ap_um):                          # each plane differs, even fitted to the brain's outline
    return 1600.0 + 0.35 * ap_um


def atlas_labels(pts):
    """The synthetic atlas's label at asr points (um)."""
    pts = np.asarray(pts, float)
    inside = np.sum(((pts - CENTRE) / SEMI) ** 2, -1) <= 1.0
    lab = np.where(pts[..., 1] < CENTRE[1], 100, 200)
    r = np.hypot(pts[..., 1] - core_depth(pts[..., 0]), pts[..., 2] - CENTRE[2])
    lab = np.where(r <= core_radius(pts[..., 0]), 300, lab)
    return np.where(inside, lab, 0)


def make_atlas():
    folder = TMP / "brainglobe" / f"{NAME}_v1.0"
    folder.mkdir(parents=True)
    idx = np.stack(np.meshgrid(*[np.arange(n) for n in SHAPE], indexing="ij"), -1)
    lab = atlas_labels((idx + 0.5) * RES).astype(np.uint16)         # each voxel labeled at its center
    ref = np.vectorize(lambda v: VALUES.get(int(v), 0.0))(lab).astype(np.uint16)
    tifffile.imwrite(str(folder / "annotation.tiff"), lab)
    tifffile.imwrite(str(folder / "reference.tiff"), ref)
    structures = [
        {"id": 997, "acronym": "root", "name": "root", "structure_id_path": [997], "rgb_triplet": [255, 255, 255]},
        {"id": 8, "acronym": "grey", "name": "Gray matter", "structure_id_path": [997, 8], "rgb_triplet": [190, 190, 190]},
        {"id": 100, "acronym": "D", "name": "Dorsal", "structure_id_path": [997, 8, 100], "rgb_triplet": [80, 160, 220]},
        {"id": 200, "acronym": "V", "name": "Ventral", "structure_id_path": [997, 8, 200], "rgb_triplet": [220, 120, 80]},
        {"id": 300, "acronym": "C", "name": "Core", "structure_id_path": [997, 8, 200, 300], "rgb_triplet": [120, 220, 90]},
    ]
    (folder / "structures.json").write_text(json.dumps(structures))
    (folder / "metadata.json").write_text(json.dumps({
        "name": NAME, "citation": "synthetic", "atlas_link": "", "species": "Mus musculus", "symmetric": True,
        "resolution": [RES] * 3, "orientation": "asr", "version": "1.0", "shape": list(SHAPE)}))
    return folder


# ------------------------------------------------------------------ a synthetic slide
UM_PX = 10.0
ROWS = [(150, [150, 950, 1750]), (750, [200, 1000, 1800])]   # two staggered rows of three section boxes
BOX_H, BOX_W = 480, 680                                      # px: 4.8 x 6.8 mm
APS = [1500.0, 2200.0, 2900.0, 3600.0, 4300.0, 5000.0]       # cut positions, in reading order
rng = np.random.default_rng(3)
CELLS = 25                                                   # bright cells in each section's core


def truth_placement(ap):
    return A.Placement(ap, CENTRE[1], CENTRE[2], 0.0, 0.0, 0.0, 1.0, 1.0, False, [], "truth")


def make_slide(atlas):
    """Six sections cut at APS. Drawn from the smooth shapes - as tissue is: an atlas's voxels make
    staircases no tissue has - while the atlas's own labels at each pixel are kept for checking."""
    vh, vw = 1300, 2600
    view = np.full((vh, vw), GLASS, np.float32)
    boxes, truth_labels = [], []
    k = 0
    for r0, cols in ROWS:
        for c0 in cols:
            box = (r0, c0, r0 + BOX_H, c0 + BOX_W)
            pl = truth_placement(APS[k])
            yy, xx = np.mgrid[0:BOX_H, 0:BOX_W].astype(float)
            xy = np.stack([(xx + 0.5) * UM_PX - BOX_W * UM_PX / 2, (yy + 0.5) * UM_PX - BOX_H * UM_PX / 2], -1)
            lab = atlas.sample(pl.plane_points(xy))
            drawn = atlas_labels(pl.plane_points(xy))
            img = np.vectorize(lambda v: VALUES.get(int(v), GLASS))(drawn).astype(np.float32)
            core = np.argwhere(ndi.binary_erosion((lab == 300) & (drawn == 300), iterations=4))
            chosen = []
            for i in rng.permutation(len(core)):
                if all(np.hypot(*(core[i] - c)) >= 7 for c in chosen):
                    chosen.append(core[i])
                if len(chosen) == CELLS:
                    break
            spots = np.zeros_like(img)
            for (y, x) in chosen:
                spots[y, x] = 1.0
            img += 2000.0 * 2 * np.pi * ndi.gaussian_filter(spots, 1.0)
            view[r0:r0 + BOX_H, c0:c0 + BOX_W] = img
            boxes.append(box)
            truth_labels.append((lab, drawn))
            k += 1
    view[5:25, 100:2500] = 4000.0                            # a bright strip along the edge: not a section
    view += rng.normal(0, 20, view.shape).astype(np.float32)
    folder = TMP / "scan" / "area1"
    folder.mkdir(parents=True)
    for ch, gain in (("385", 1.0), ("473", 0.5)):
        file = np.rot90(np.clip(view * gain, 0, 65535), 1).astype(np.uint16)   # on its side, as on the stage
        tifffile.imwrite(str(folder / f"stitched_ch{ch}.tif"), file,
                         resolution=(1e4 / UM_PX, 1e4 / UM_PX), resolutionunit="CENTIMETER")
    return folder, view, boxes, truth_labels


atlas_folder = make_atlas()
atlas = A.Atlas.load(NAME)
slide_folder, VIEW, BOXES, TRUTH_LABELS = make_slide(atlas)

print("== the atlas is read as BrainGlobe writes it ==")
check("found in the BrainGlobe folder", A.installed_atlas(NAME) == atlas_folder)
check("shape, resolution and extent", list(atlas.shape) == list(SHAPE) and np.allclose(atlas.extent_um, np.array(SHAPE) * RES))
check("memory-mapped, not read whole", isinstance(atlas.annotation, np.memmap))
pts = np.array([[4000.0, 1200.0, 3500.0], [4000.0, 3000.0, 3500.0], [10.0, 10.0, 10.0], [-500.0, 0.0, 0.0]])
check("labels sampled at points (outside the volume = 0)", atlas.sample(pts).tolist() == [100, 300, 0, 0],
      str(atlas.sample(pts).tolist()))
check("ontology: acronym, name, depth, ancestor", atlas.acronym(300) == "C" and atlas.name_of(200) == "Ventral"
      and atlas.max_depth() == 4 and atlas.at_depth(300, 3) == 200 and atlas.at_depth(100, 9) == 100)

print("\n== the slide's quarter turns ==")
s0 = A.Slide.from_folder(slide_folder, turn=0)
full = np.asarray(s0.maps["385"], np.float32)
check("channels and pixel size read from the files", s0.channels == ["385", "473"] and abs(s0.um_per_px - UM_PX) < 1e-6)
ok = True
for turn in range(4):
    sl = A.Slide(s0.paths, turn=turn)
    want = np.rot90(full, -turn)
    for (r0, r1, c0, c1, step) in ((0, want.shape[0], 0, want.shape[1], 7), (13, 401, 29, 377, 1), (100, 900, 50, 333, 3)):
        got = sl.crop("385", r0, r1, c0, c1, step)
        ok &= got.shape == want[r0:r1:step, c0:c1:step].shape and np.array_equal(got, want[r0:r1:step, c0:c1:step])
    ok &= sl.shape == want.shape
check("crops of every turn equal the turned image, at every step", ok)
slide = A.Slide.from_folder(slide_folder, turn=1)
check("turned once, the view is the slide drawn upright", np.allclose(slide.crop("385", 0, 1300, 0, 2600), np.clip(VIEW, 0, 65535).astype(np.uint16)))

print("\n== sections found and numbered in reading order ==")
ov, step = slide.overview("385", 1200)
found = A.find_sections(ov, step, slide.um_per_px)
check("six sections; the bright edge strip is not one", len(found) == 6, f"{len(found)} found")
order_ok = len(found) == 6
for s, (r0, c0, r1, c1) in zip(found, BOXES):
    cy, cx = s.centre_px
    order_ok &= r0 <= cy <= r1 and c0 <= cx <= c1
check("numbered by rows from the top, left to right in a row", order_ok and [s.number for s in found] == [1, 2, 3, 4, 5, 6],
      str([(s.number, tuple(int(v) for v in s.centre_px)) for s in found]))
shuffled = [A.Section(0, b) for b in (BOXES[4], BOXES[0], BOXES[5], BOXES[2], BOXES[1], BOXES[3])]
check("reading order restored from any order", [s.box for s in A.order_sections(shuffled)] == BOXES)
area_true = [np.sum(drawn > 0) * (UM_PX / 1000) ** 2 for _lab, drawn in TRUTH_LABELS]
check("section areas measured", all(abs(s.area_mm2 - a) / a < 0.08 for s, a in zip(found, area_true)),
      str([(round(s.area_mm2, 1), round(a, 1)) for s, a in zip(found, area_true)]))

print("\n== a placement survives its forms ==")
rng2 = np.random.default_rng(11)
ok_vec, ok_q, ok_d = True, True, True
for i in range(40):
    p = A.Placement(rng2.uniform(1000, 7000), rng2.uniform(1000, 4000), rng2.uniform(2000, 5000),
                    rng2.uniform(-15, 15), rng2.uniform(-15, 15), rng2.uniform(-170, 170),
                    rng2.uniform(0.8, 1.3), rng2.uniform(0.8, 1.3), bool(i % 2), [], "x")
    q = A.Placement.from_vectors(p.plane_points(np.zeros(2)), *p.vectors())
    xy = rng2.uniform(-3000, 3000, (20, 2))
    ok_vec &= np.allclose(q.plane_points(xy), p.plane_points(xy), atol=1e-6) and q.mirrored == p.mirrored
    w, h, upx = 700, 500, 9.0
    anchoring = A.placement_to_quicknii(p, w, h, upx)
    r = A.placement_from_quicknii(anchoring, w, h, upx)
    ok_q &= np.allclose(r.plane_points(xy), p.plane_points(xy), atol=1e-6)
    ok_d &= A.Placement.from_dict(json.loads(json.dumps(p.to_dict()))) == p
check("the plane rebuilt from its two axes is the same plane (tilts, rotation, scale, mirror)", ok_vec)
check("to QuickNII and back: the same plane", ok_q)
check("to a dictionary (JSON) and back: the same placement", ok_d)
# QuickNII's frame: x toward the animal's right, y anterior, z dorsal, in 25-um voxels of a 456 x 528 x 320 volume.
# A plain coronal image seen from the front: its left edge at the animal's right, top at the dorsal edge.
p = A.placement_from_quicknii([456, 300, 320, -456, 0, 0, 0, 0, -320], 456, 320, 25.0)
check("a coronal QuickNII anchoring is coronal, upright and unmirrored here",
      np.allclose([p.ap_um, p.dv_um, p.ml_um], [5700, 4000, 5700]) and abs(p.tilt_dv_deg) < 1e-9
      and abs(p.tilt_ml_deg) < 1e-9 and abs(p.rotation_deg) < 1e-9 and not p.mirrored
      and np.allclose([p.scale_x, p.scale_y], [1, 1]), str(p))

print("\n== landmarks bend the atlas onto the tissue, locally ==")
p = truth_placement(3000.0)
half = (3400.0, 2400.0)
xy = np.array([[0.0, 0.0], [1000.0, -500.0]])
check("no landmarks: no warp", np.allclose(p.warp(xy, half), xy))
p.landmarks = [[400.0, 300.0, 250.0, 380.0]]
check("the atlas content from p is drawn at q", np.allclose(p.warp(np.array([[400.0, 300.0]]), half), [[250.0, 380.0]]))
edge = np.array([[-3910.0, 0.0], [0.0, 2760.0], [3910.0, -2760.0]])
check("the section's border (outside its box) stays put", np.allclose(p.warp(edge, half), edge, atol=1e-6))
far = p.warp(np.array([[-3000.0, -2000.0]]), half) - [[-3000.0, -2000.0]]
check("a landmark moves the far side of the section little", np.hypot(*far[0]) < 30.0, str(far))
xs, ys = np.linspace(-3400, 3400, 341), np.linspace(-2400, 2400, 241)
gx, gy = np.meshgrid(xs, ys)
check("the grid-interpolated warp matches the exact one (< 0.5 um)",
      np.abs(p.warp_grid(xs, ys, half) - p.warp(np.stack([gx, gy], -1), half)).max() < 0.5)
p.landmarks.append([400.0, 300.0, 260.0, 370.0])          # two on one point must not break the spline
check("two landmarks on one point are tolerated", np.all(np.isfinite(p.warp(xy, half))))
q = truth_placement(3000.0)
q.landmarks = [[400.0, 300.0, 250.0, 380.0], [-1500.0, 800.0, -1420.0, 700.0], [1800.0, -900.0, 1900.0, -820.0]]
gxs, gys = np.arange(-3000.0, 3000.0, 80.0), np.arange(-2000.0, 2000.0, 80.0)
mx, my = np.meshgrid(gxs, gys)
check("the inverse warp of a grid (through the warp's nodes) as the exact one, within a micrometer",
      np.abs(q.unwarp_grid(gxs, gys, half) - q.unwarp(np.stack([mx, my], -1), half)).max() < 1.0)
before = q.warp(xy, half).copy()
q.landmarks[0][2] += 50.0                                    # a landmark moved: its warp follows (the splines kept
check("the warp follows a landmark moved (its splines refitted)", not np.allclose(q.warp(xy, half), before))   # by key)

print("\n== the labels under each section are the ones it was cut from ==")
sections = [A.Section(i + 1, BOXES[i], placement=truth_placement(APS[i])) for i in range(6)]
lab, hemi, upx = A.section_labels(slide, sections[2], atlas, UM_PX)
check("label grid at the slide's pixels", lab.shape == (BOX_H, BOX_W) and abs(upx - UM_PX) < 1e-9)
check("labels are the atlas's own at each pixel", np.array_equal(lab, TRUTH_LABELS[2][0]))
agree = np.mean(lab == TRUTH_LABELS[2][1])
check("and agree with the shapes the section was cut from (atlas voxels are 50 um)", agree > 0.95, f"{agree:.3f}")
check("left hemisphere on screen right (seen from the front)", np.all(hemi[:, -5:] == 1) and np.all(hemi[:, :5] == -1))
mir = A.Section(3, BOXES[2], placement=A.Placement.from_dict({**truth_placement(APS[2]).to_dict(), "mirrored": True}))
check("mounted face down: the sides swap", np.all(A.section_labels(slide, mir, atlas, UM_PX)[1][:, :5] == 1))

print("\n== measuring: areas, intensities and cells per region and hemisphere ==")
opts = A.MeasureOptions(area=True, intensity=("mean", "median", "sum", "p95"), channels=("385", "473"),
                        cells=True, cell_channel="385", cell_method="spots", cell_threshold=4.0, hemispheres=True,
                        level="leaf", label_um=UM_PX,
                        tissue_only=True)
rows = A.measure(slide, sections, atlas, opts)
lab_true = [A.section_labels(slide, s, atlas, UM_PX) for s in sections]
ok_area, ok_mean, ok_med, ok_cells, ok_ch2 = True, True, True, True, True
detail = []
for s, (lab, hemi, _u) in zip(sections, lab_true):
    for rid in (100, 200, 300):
        for side, h in (("left", 1), ("right", -1)):
            want = np.sum((lab == rid) & (hemi == h)) * (UM_PX / 1000) ** 2
            got = [r for r in rows if r["section"] == s.number and r["region_id"] == rid and r["hemisphere"] == side]
            if want == 0:
                continue
            if not got:
                ok_area = False
                continue
            r = got[0]
            ok_area &= abs(r["area_mm2"] - want) / want < 0.03
            if abs(r["area_mm2"] - want) / want >= 0.03:
                detail.append((s.number, rid, side, round(r["area_mm2"], 3), round(want, 3)))
            if rid != 300:                      # the core's mean includes its cells
                # the mean takes in the few boundary pixels the voxel labels give another region
                ok_mean &= abs(r["385_mean"] - VALUES[rid]) / VALUES[rid] < 0.05
                ok_med &= abs(r["385_median"] - VALUES[rid]) < 15
                ok_ch2 &= abs(r["473_median"] - 0.5 * VALUES[rid]) < 10
    cells = sum(r["cells"] for r in rows if r["section"] == s.number and r["region_id"] == 300)
    elsewhere = sum(r["cells"] for r in rows if r["section"] == s.number and r["region_id"] != 300)
    ok_cells &= cells == CELLS and elsewhere <= 1
    if not (cells == CELLS and elsewhere <= 1):
        detail.append((s.number, "cells", cells, elsewhere))
check("areas per region and hemisphere", ok_area, str(detail[:6]))
check("mean and median intensity per region", ok_mean and ok_med)
check("a second channel measured on its own scale", ok_ch2)
check(f"cell counts: the {CELLS} cells drawn in each core, none elsewhere", ok_cells, str(detail[-6:]))
r = [r for r in rows if r["region_id"] == 100][0]
check("sum = mean x pixels; 95th percentile >= median",
      abs(r["385_sum"] - r["385_mean"] * r["area_mm2"] / (UM_PX / 1000) ** 2) / r["385_sum"] < 1e-6
      and r["385_p95"] >= r["385_median"])
check("each row says which section, where it was cut, which region",
      {"section", "section_ap_um", "region_id", "acronym", "region", "hemisphere"} <= set(rows[0]))
opts_all = A.MeasureOptions(**{**opts.__dict__, "level": "all", "intensity": ("mean",)})
rows_all = A.measure(slide, sections[:2], atlas, opts_all)
ok = True
for sn in (1, 2):
    for side in ("left", "right"):
        leaves = [r for r in rows if r["section"] == sn and r["hemisphere"] == side]
        root = [r for r in rows_all if r["section"] == sn and r["hemisphere"] == side and r["region_id"] == 997][0]
        v = [r for r in rows_all if r["section"] == sn and r["hemisphere"] == side and r["region_id"] == 200][0]
        v_leaf = sum(r["area_mm2"] for r in leaves if r["region_id"] in (200, 300))
        ok &= abs(root["area_mm2"] - sum(r["area_mm2"] for r in leaves)) < 1e-9 and abs(v["area_mm2"] - v_leaf) < 1e-9
        ok &= root["cells"] == sum(r["cells"] for r in leaves)
check("every structure: a region's numbers include its subregions'", ok)
rows_d = A.measure(slide, sections[:1], atlas, A.MeasureOptions(**{**opts.__dict__, "level": "depth:3", "cells": False}))
check("merged to a depth: the core counted in the ventral half", sorted({r["acronym"] for r in rows_d}) == ["D", "V"])
rows_n = A.measure(slide, sections[:1], atlas, A.MeasureOptions(area=True, intensity=(), channels=(),
                                                                 hemispheres=False, label_um=UM_PX))
check("hemispheres together, areas only", all("hemisphere" not in r and "385_mean" not in r for r in rows_n)
      and len(rows_n) == 3)
csv_path = A.write_csv(rows, TMP / "regions.csv")
back = list(csv.DictReader(open(csv_path, encoding="utf-8")))
check("written as a table", len(back) == len(rows) and back[0]["acronym"] == rows[0]["acronym"])

print("\n== tissue only: a tear inside the outline is not counted ==")
def dorsal_area(view, name, tissue_only=True):
    folder = TMP / name
    folder.mkdir()
    tifffile.imwrite(str(folder / "stitched_ch385.tif"), np.rot90(np.clip(view, 0, 65535), 1).astype(np.uint16),
                     resolution=(1e4 / UM_PX, 1e4 / UM_PX), resolutionunit="CENTIMETER")
    o = A.MeasureOptions(area=True, intensity=(), channels=(), hemispheres=False, label_um=UM_PX,
                         tissue_only=tissue_only)
    rows_ = A.measure(A.Slide.from_folder(folder, turn=1), sections[:1], atlas, o)
    return [r for r in rows_ if r["region_id"] == 100][0]["area_mm2"]


r0, c0, r1, c1 = BOXES[0]
torn, vessel = VIEW.copy(), VIEW.copy()
torn[r0 + 150:r0 + 230, c0 + 180:c0 + 260] = GLASS                # an 80 x 80-px tear in the dorsal half
vessel[r0 + 170:r0 + 179, c0 + 200:c0 + 209] = GLASS              # a 90 x 90-um vessel
whole = dorsal_area(VIEW, "whole")
check("the tear's 0.64 mm2 left out", abs((whole - dorsal_area(torn, "torn")) - 0.64) < 0.01,
      f"{whole - dorsal_area(torn, 'torn2'):.3f}")
check("a vessel-sized hole is still tissue", abs(dorsal_area(vessel, "vessel") - whole) < 1e-3)
check("everything inside the outline counted when asked", dorsal_area(torn, "torn3", tissue_only=False)
      >= np.sum(A.section_labels(slide, sections[0], atlas, UM_PX)[0] == 100) * 1e-4 - 1e-9)

print("\n== automatic placement by the built-in search ==")
guess = [A.Section(i + 1, BOXES[i]) for i in range(6)]
n = A.auto_place_builtin(slide, guess, "385", atlas, ap_step_um=100.0)
aps = [s.placement.ap_um if s.placement else np.nan for s in guess]
check("every section placed", n == 6)
check("positions in section order", all(np.diff(aps) > 0), str([round(a) for a in aps]))
check("each within 150 um of where it was cut", np.nanmax(np.abs(np.array(aps) - APS)) <= 150,
      str([round(a - b) for a, b in zip(aps, APS)]))

print("\n== saving and loading a registration ==")
reg = A.save_registration(TMP / "reg.json", slide, sections, NAME, {"note": 1})
sl2, secs2, name2, doc = A.load_registration(reg)
check("sections, placements, view and atlas come back", name2 == NAME and sl2.turn == 1 and
      [s.to_dict() for s in secs2] == [json.loads(json.dumps(s.to_dict())) for s in sections] and doc["note"] == 1)
quint = json.loads((TMP / "reg_quicknii.json").read_text())
check("a QuickNII/VisuAlign file beside it", len(quint["slices"]) == 6 and len(quint["slices"][0]["anchoring"]) == 9)
moved = TMP / "moved"
moved.mkdir()
for f in slide_folder.glob("stitched_ch*.tif"):
    (moved / f.name).write_bytes(f.read_bytes())
doc = json.loads(reg.read_text())
doc["images"] = {k: str(TMP / "gone" / Path(v).name) for k, v in doc["images"].items()}
(moved / "reg.json").write_text(json.dumps(doc))
sl3, _s, _n, _d = A.load_registration(moved / "reg.json")
check("a moved folder: the images are found beside the file", Path(sl3.paths["385"]).parent == moved)
(TMP / "maps").mkdir()
maps = A.export_label_maps(TMP / "maps", slide, sections[:1], atlas, 20.0)
lm = tifffile.TiffFile(str(maps[0]))
check("label maps: 32-bit structure ids with their pixel size",
      lm.pages[0].dtype == np.uint32 and abs(1e4 / lm.pages[0].tags["XResolution"].value[0] * lm.pages[0].tags["XResolution"].value[1] - 20.0) < 0.1
      and set(np.unique(lm.asarray()).tolist()) <= {0, 100, 200, 300})
lm.close()

print("\n== the window ==")
from PySide6.QtWidgets import QApplication  # noqa: E402
app = QApplication.instance() or QApplication([])
A.ATLASES[NAME] = "Synthetic test atlas, 50 µm"
from fathomscan import atlaswindow as AW  # noqa: E402
AW._settings().setValue("atlas/name", NAME)
w = AW.AtlasWindow(slide_folder)
w.show()
app.processEvents()
check("opens on the scan, the atlas loaded", w.atlas is not None and w.atlas.name == NAME)
check("turned so the sections stand upright", w.slide.turn == 1)
check("six sections, in reading order", len(w.sections) == 6 and all(
    BOXES[i][0] <= s.centre_px[0] <= BOXES[i][2] and BOXES[i][1] <= s.centre_px[1] <= BOXES[i][3]
    for i, s in enumerate(w.sections)))
check("listed, all ticked", w.list.count() == 6 and all(w.list.item(i).checkState() == AW.Qt.Checked for i in range(6)))
check("the first section shown, not yet placed", w.current is w.sections[0] and w.current.placement is None
      and w._labels is None)
w.sp_ap.setValue(APS[0])                 # typing a position places the section
app.processEvents()
check("typing a position places it", w.current.placement is not None and w.current.placement.ap_um == APS[0]
      and w.current.placement.source == "hand")
w._redraw_section()
check("the atlas drawn over it", w._labels is not None and set(np.unique(w._labels).tolist()) >= {100, 200, 300})
for i, s in enumerate(w.sections):
    s.placement = A.Placement.from_dict({**truth_placement(APS[i]).to_dict(),
                                         "dv_um": CENTRE[1] + (s.centre_px[0] - (BOXES[i][0] + BOXES[i][2]) / 2) * UM_PX,
                                         "ml_um": CENTRE[2] + (s.centre_px[1] - (BOXES[i][1] + BOXES[i][3]) / 2) * UM_PX})
w._select(w.sections[1])
w.wait_drawn()
gh, gw = w._labels.shape
w._hover(gw / 2, gh * 0.2)
check("hovering names the region and the side", "Dorsal" in w.lbl_region.text() and "AP" in w.lbl_region.text(),
      w.lbl_region.text())
w.chk_landmarks.setChecked(True)
w._dragged(gw * 0.5, gh * 0.55, gw * 0.5, gh * 0.60)
pl = w.current.placement
check("a drag adds a landmark", len(pl.landmarks) == 1 and pl.source == "hand")
w._dragged(gw * 0.5, gh * 0.60, gw * 0.52, gh * 0.62)
check("dragging the landmark moves it", len(pl.landmarks) == 1 and
      np.allclose(pl.landmarks[0][:2], w._px_to_um(gw * 0.52, gh * 0.62)))
w._remove_landmark(gw * 0.52, gh * 0.62)
check("right-clicking it removes it", pl.landmarks == [])
w.chk_landmarks.setChecked(False)
w.cmb_detail.addItem("20 µm pixels", 20.0)                # coarser than the slide's 10 um, so zooming in adds detail
w.cmb_detail.setCurrentIndex(w.cmb_detail.count() - 1)
w.cmb_cell_method.setCurrentIndex(w.cmb_cell_method.findData("spots"))   # the drawn cells are a few pixels
w.chk_show_cells.setChecked(True)
app.processEvents()
check("cells shown: the ones drawn in the section", len(w._cells()) == CELLS, str(len(w._cells())))
dh, dw = w._sec_cache[1].shape
w.view.fitInView(dw * 0.35, dh * 0.45, dw * 0.2, dh * 0.2, AW.Qt.KeepAspectRatio)
w._update_detail()
w.wait_drawn()
check("zoomed in: the part on screen drawn at full resolution", w.view.has_detail())
AW.DETAIL_MAX_PX = 50_000                                 # this section is small: shrink the budget below it
w.view.fit()
w._update_detail()
check("zoomed out past the budget: the whole section at the view's pixels", not w.view.has_detail())
AW.DETAIL_MAX_PX = 3.0e6
w.chk_show_cells.setChecked(False)
w.cmb_detail.setCurrentIndex(0)
w.list.item(5).setCheckState(AW.Qt.Unchecked)
check("unticking leaves a section out", w.sections[5].enabled is False)
from PySide6.QtCore import QModelIndex  # noqa: E402
first = w.sections[0]
w.list.model().moveRows(QModelIndex(), 0, 1, QModelIndex(), 3)
app.processEvents()
check("dragging in the list renumbers the series", w.sections[2] is first and [s.number for s in w.sections] == list(range(1, 7)))
w._reading_order()
check("'Reading order' puts it back", w.sections[0] is first and first.number == 1)
w._reverse_order()
check("'Reverse' numbers the other way round", w.sections[-1] is first and first.number == 6)
w._reading_order()
w.chk_cells.setChecked(True)
w.chk_out_labels.setChecked(True)
w.chk_pos["473"].setChecked(True)                            # 473 is 385 at half the brightness: every cell positive
w.chk_out_cells.setChecked(True)
check("the cells' own channel is not offered as a marker", not w.chk_pos["385"].isEnabled())
out = TMP / "export"
files = w.export(out)
names = sorted(p.name for p in files)
check("export: the table, label maps, overlays and the registration",
      "atlas_regions.csv" in names and "atlas_registration.json" in names and
      sum(n.endswith("_labels.tif") for n in names) == 5 and sum(n.endswith("_overlay.png") for n in names) == 5,
      str(names))
table = list(csv.DictReader(open(out / "atlas_regions.csv", encoding="utf-8")))
check("the table holds the five ticked sections", sorted({int(r["section"]) for r in table}) == [1, 2, 3, 4, 5])
core = [r for r in table if r["acronym"] == "C"]
check("with the cells counted", sum(int(r["cells"]) for r in core) == 5 * CELLS, str(sum(int(r["cells"]) for r in core)))
check("and those positive in 473: all of them, 100 %",
      sum(int(r["cells_pos_473"]) for r in core) == 5 * CELLS and all(float(r["pct_pos_473"]) == 100.0 for r in core
                                                                         if int(r["cells"])))
cells_tab = list(csv.DictReader(open(out / "atlas_cells.csv", encoding="utf-8")))
check("the cells' table: a row a cell, with its atlas point and its signal in 473",
      sum(r["acronym"] == "C" for r in cells_tab) == 5 * CELLS and {"atlas_ap_um", "473_signal", "473_positive"}
      <= set(cells_tab[0]), str(len(cells_tab)))
w.close()
check("saved beside the images on closing", (slide_folder / AW.REGISTRATION_FILE).exists())
w2 = AW.AtlasWindow(slide_folder)
check("reopens as it was left", len(w2.sections) == 6 and w2.sections[5].enabled is False and
      all(s.placement is not None for s in w2.sections) and w2.slide.turn == 1)
w2.close()
check("the window module finds a scan's one area folder", AW.stitched_folder(slide_folder.parent) == slide_folder)

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)}")
    for f in FAILURES:
        print("  -", f)
    sys.exit(1)
print("all passed")
