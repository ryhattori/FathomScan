"""The atlas's compiled loops (fathomscan/_atlas_kernel.py) held to the numpy code they stand in for, to the last
bit, with the synthetic atlas of atlas_synthetic.py and random arrays:

  - the atlas's labels on a placement's grid - flat, bent by landmarks (between warp nodes, and point by
    point) - and on any grid along the atlas's axes (a volume's slices, the explorer's 3-D texture), as
    atlas.sample() gives them
  - the atlas drawn over an image - gray, and the explorer's channels merged in their colors - in every mode,
    a region picked out or not, labels and image of different sizes
  - measuring: sums and counts by key, values grouped by key, the percentiles of each group and of unions of
    groups, the noise median of several parts; every statistic at every level with cells and hemispheres
  - the cell detector's opening and peak test against scipy's, on every small size; the cells themselves
  - a stitched file turned and cropped, and averaged in blocks straight off the file (every turn, step and
    block size; blocks summing past 2^24 taken the numpy way)
  - registering: scipy's map_coordinates replicated (orders 0 and 1, constant and nearest, the edges, NaN),
    images turned about their center, holes filled and closings against scipy's, the sections found, plane
    banks in each cutting plane (in the same memory layout too), mirror lines, rigid fits, how each section
    lies, sections face down, the built-in search
  - the brain rebuilt (nearest and blended, a tilted and a landmark-bent section among them); the explorer's
    views, its 3-D texture and picture
  - the warm-up compiling every loop for the arrays real use gives it, so that none compiles on first use

Without numba there is nothing to compare: the test says so and passes.

    python tests/test_atlas_fast.py
"""

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

import numpy as np  # noqa: E402
import tifffile  # noqa: E402
from scipy import ndimage  # noqa: E402

import atlas_synthetic as S  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


def same(a, b) -> bool:
    """Equal to the last bit: shape, kind, and every value (NaN where NaN)."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind == "f" or b.dtype.kind == "f":
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


TMP = Path(tempfile.mkdtemp(prefix="fathomscan_atlas_fast_test_"))
os.environ["BRAINGLOBE_DIR"] = str(TMP / "brainglobe")
from fathomscan import atlas as A  # noqa: E402

S.make_atlas(TMP / "brainglobe")
atlas = A.Atlas.load(S.NAME)


def both(fn):
    """fn() with the compiled loops, and with numpy alone."""
    A.KERNELS = True
    fast = fn()
    A.KERNELS = False
    try:
        plain = fn()
    finally:
        A.KERNELS = True
    return fast, plain


print("== the warm-up ==")
warmed = A.warm_kernels()
K = A._kernels()
if K is None:
    print("  numba is not installed here: numpy does all the work, and there is nothing to compare")
    print("\nall passed")
    sys.exit(0)
check("every loop compiled (or loaded) for the arrays it is given", warmed and A._kernel_ready)
before = {n: len(getattr(K, n).signatures) for n in dir(K) if hasattr(getattr(K, n), "signatures")}
rng = np.random.default_rng(11)

print("\n== the atlas's labels ==")
half = (3400.0, 2400.0)
xs = (np.arange(680) + 0.5) * 10.0 - half[0]
ys = (np.arange(480) + 0.5) * 10.0 - half[1]
cases = {
    "flat": A.Placement(3000.0, 2500.0, 3500.0, 4.0, -3.0, 12.0, 1.05, 0.95, False, [], "x"),
    "mirrored, tilted": A.Placement(4200.0, 2400.0, 3400.0, -6.0, 5.0, -30.0, 1.0, 1.1, True, [], "x"),
    "bent by landmarks": A.Placement(3000.0, 2500.0, 3500.0, 0.0, 0.0, 0.0, 1.0, 1.0, False,
                                     [[400.0, 300.0, 250.0, 380.0], [-900.0, -500.0, -820.0, -560.0]], "x"),
    "sagittal": A.Placement(3000.0, 2500.0, 2800.0, 3.0, 0.0, 8.0, 1.0, 1.0, False, [], "x", "sagittal"),
}
for name, pl in cases.items():
    want = atlas.sample(pl.plane_points(pl.warp_grid(xs, ys, half)))
    (lab_f, hemi_f), (lab_p, hemi_p) = both(lambda: A.plane_labels(pl, atlas, xs, ys, half))
    pts = pl.plane_points(pl.warp_grid(xs, ys, half))
    hemi_want = np.where(pts[..., 2] >= atlas.midline_ml_um, 1, -1)
    check(f"{name}: the labels and hemispheres atlas.sample() gives, compiled and not",
          same(lab_f, want) and same(lab_p, want) and same(hemi_f, hemi_want) and same(hemi_p, hemi_want)
          and lab_f.dtype == np.int64 and hemi_f.dtype == np.int8)
pl = cases["bent by landmarks"]
one_col = np.array([15.0])                                 # too narrow for warp nodes: the warp point by point
want = atlas.sample(pl.plane_points(pl.warp_grid(one_col, ys, half)))
(lab_f, _h), (lab_p, _h2) = both(lambda: A.plane_labels(pl, atlas, one_col, ys, half))
check("bent, one column: point by point", same(lab_f, want) and same(lab_p, want))
coords = {0: rng.uniform(-200, 8200, 7), 1: rng.uniform(-300, 5300, 40), 2: rng.uniform(-300, 7300, 50)}
grid = np.stack(np.meshgrid(coords[0], coords[1], coords[2], indexing="ij"), -1)
check("a grid along the atlas's axes, partly outside it, read straight off the volume",
      same(A._grid_labels(atlas, coords), atlas.sample(grid)))
vol = A.Volume({"385": np.zeros((9, 12, 14), np.uint16)}, np.array([800.0, 300.0, 600.0]), 330.0,
               np.full((9, 12, 14), -1, np.int16))
ok = True
for axis in range(3):
    for index in (0, 4, vol.shape[axis] - 1):
        other = [a for a in range(3) if a != axis]
        pts = np.zeros((vol.shape[other[0]], vol.shape[other[1]], 3))
        pts[..., axis] = vol.origin_um[axis] + (index + 0.5) * vol.voxel_um
        pts[..., other[0]] = vol.centres(other[0])[:, None]
        pts[..., other[1]] = vol.centres(other[1])[None, :]
        ok &= same(vol.labels_slice(atlas, axis, index), atlas.sample(pts))
check("a volume's slices along each axis", ok)

print("\n== the atlas drawn over an image ==")
from fathomscan import atlaswindow as AW  # noqa: E402

labels = A.plane_labels(cases["flat"], atlas, xs[::3], ys[::3], half)[0]
h, w = labels.shape
grey = rng.integers(0, 256, (h, w)).astype(np.uint8)
pick = int(labels[h // 2, w // 3])
picks = [None, {pick}, {100, 300, 400}, {999999}]
ok = True
for mode in ("Outlines", "Regions", "Off"):
    for strength in (0.7, 0.35):
        for sel in picks:
            for lab in (labels, labels[:-3, :-5], np.pad(labels, ((0, 4), (0, 2)))):     # equal, smaller, bigger
                want = np.clip(AW.overlay_rgb(grey, lab, atlas, mode, strength, sel), 0, 255).astype(np.uint8)
                cache = {}
                fast, plain = both(lambda: AW.overlay_rgb8(grey, lab, atlas, mode, strength, sel, cache))
                again = AW.overlay_rgb8(grey, lab, atlas, mode, strength, sel, cache)    # its cache kept
                ok &= same(fast, want) and same(plain, want) and same(again, want)
check("gray: every mode and strength, a region (or several, or none there) picked out, labels of any size",
      ok)
ok = True
colours = [(0, 120, 255), (0, 255, 0), (255, 0, 0)]
chans = [rng.integers(0, 4000, (h, w)).astype(np.uint16), rng.normal(900, 300, (h, w)).astype(np.float32),
         rng.integers(0, 65535, (h, w)).astype(np.uint16)]
ranges = [(100.0, 2900.0), (500.0, 1400.5), (0.0, 65535.0)]
for n in (0, 1, 3):
    for mode in ("Outlines", "Regions", "Off"):
        for sel in (None, {pick}):
            for lab in (labels, labels[:-3, :-5], np.pad(labels, ((0, 4), (0, 2))), None):
                rgb = AW.composite(chans[:n], colours[:n], ranges[:n])
                rgb = np.zeros((h, w, 3), np.float32) if rgb is None else rgb
                want = np.clip(AW.overlay(rgb, lab, atlas, mode, 0.6, sel), 0, 255).astype(np.uint8)
                fast, plain = both(lambda: AW.composite_rgb8(chans[:n], colours[:n], ranges[:n], lab, atlas, mode,
                                                             0.6, sel, {}, (h, w)))
                ok &= same(fast, want) and same(plain, want)
check("channels merged in their colors, then the atlas: none, one or three channels, 16-bit or float", ok)

print("\n== measuring ==")
keys = rng.integers(0, 40, 50000).astype(np.uint16)
vals = rng.normal(500, 200, 50000).astype(np.float32)
cnt, tot = np.zeros(41, np.int64), np.zeros(41)
K.key_sums(keys, vals, cnt, tot)
check("sums and counts by key: np.bincount's, to the last bit",
      same(cnt, np.bincount(keys, minlength=41)) and same(tot, np.bincount(keys, weights=vals, minlength=41)))
starts = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
grouped = np.empty(vals.size, np.float32)
K.group_values(keys, vals, starts, grouped)
check("values grouped by key: a stable sort's order", same(grouped, vals[np.argsort(keys, kind="stable")]))
qs = np.array([0.5, 0.95, 0.0, 1.0, 0.31])
pct = np.empty((41, len(qs)))
K.group_percentiles(grouped.copy(), starts, qs, pct)
want = np.array([[np.percentile(grouped[starts[k]:starts[k + 1]], 100 * q) if cnt[k] else np.nan for q in qs]
                 for k in range(41)])
check("each group's percentiles: np.percentile's (an empty group NaN)", same(pct, want))
ties = rng.integers(0, 300, 200000).astype(np.float32)                  # whole numbers, many ties
tkeys = rng.integers(0, 30, ties.size).astype(np.uint16)
tcnt = np.bincount(tkeys, minlength=30)
tst = np.concatenate([[0], np.cumsum(tcnt)]).astype(np.int64)
tg = np.empty(ties.size, np.float32)
K.group_values(tkeys, ties, tst, tg)
sorted_runs = tg.copy()
K.sort_runs_u16(sorted_runs, tst)
check("each group's run sorted in place (by counting, long; quicksort, short)",
      all(same(sorted_runs[tst[k]:tst[k + 1]], np.sort(tg[tst[k]:tst[k + 1]])) for k in range(30)))
unions = [list(rng.choice(30, int(rng.integers(1, 12)), replace=False)) for _ in range(25)] + [[]]
offs = np.concatenate([[0], np.cumsum([len(u) for u in unions])]).astype(np.int64)
flat_keys = np.array([k for u in unions for k in u], np.int64)
up = np.empty((len(unions), 3))
K.union_percentiles(sorted_runs, tst, flat_keys, offs, np.array([0.5, 0.95, 0.07]), up)
want = np.array([[np.percentile(np.concatenate([tg[tst[k]:tst[k + 1]] for k in u]), 100 * q) if u else np.nan
                  for q in (0.5, 0.95, 0.07)] for u in unions])
check("percentiles of unions of groups: np.percentile over them joined", same(up, want))
ok = True
for trial in range(200):
    parts = [np.abs(rng.normal(0, 30, int(rng.integers(0, 2000)))).astype(np.float32)
             for _ in range(int(rng.integers(1, 5)))]
    if trial % 3 == 0:
        parts = [np.round(p) for p in parts]                            # ties
    joined = np.concatenate(parts)
    if joined.size:
        ok &= A._median_parts(parts) == float(np.median(joined))
for odd in ([np.array([-1.0, 2.0, 3.0], np.float32)], [np.array([1.0, np.inf, 0.5, 0.25], np.float32)]):
    ok &= A._median_parts(odd) == float(np.median(np.concatenate(odd)))
check("the median of several parts: np.median's of them joined (the plain way for negatives, infinities)", ok)
key2 = rng.integers(0, 9, (13, 17)).astype(np.uint16)
out = np.empty((13 * 4 - 3, 17 * 4 - 1), np.uint16)
K.expand_blocks(key2, 4, out)
check("a grid's key at every full-resolution pixel",
      same(out, np.repeat(np.repeat(key2, 4, 0), 4, 1)[:out.shape[0], :out.shape[1]]))
ok = True
for trial in range(400):
    hh, ww = int(rng.integers(1, 30)), int(rng.integers(1, 30))
    x = (rng.integers(0, 4, (hh, ww)) if trial % 2 else rng.normal(0, 9, (hh, ww))).astype(np.float32)
    r = int(rng.integers(1, 6))
    o = np.empty_like(x)
    K.box_opening(x, r, o)
    ok &= same(o, ndimage.grey_opening(x, size=(2 * r + 1, 2 * r + 1)))
    r0 = int(rng.integers(0, hh))
    r1 = int(rng.integers(r0 + 1, hh + 1))
    pk = np.empty((r1 - r0, ww), bool)
    K.local_max3(x, r0, r1, pk)
    ok &= same(pk, (x == ndimage.maximum_filter(x, size=3))[r0:r1])
check("the cell detector's opening and 3 x 3 peaks: scipy's, every small size, with ties", ok)
spots = np.zeros((900, 700), np.float32)
spots[tuple(rng.integers(5, 695, (2, 400)))] = 1.0
img = (ndimage.gaussian_filter(spots, 1.2) * 4000 + rng.normal(300, 25, spots.shape)).astype(np.float32)
fast, plain = both(lambda: A.detect_cells(img, 4.0))
check("cells found in strips with the compiled morphology: the same cells", same(fast, plain) and len(fast) > 300,
      f"{len(fast)} vs {len(plain)}")
slide_dir = TMP / "slide" / "area1"
APS = [2000.0, 2600.0, 3200.0, 3800.0]
truths = [A.Placement(ap, S.CENTRE[1], S.CENTRE[2], source="truth") for ap in APS]
truths[1] = A.Placement(APS[1], S.CENTRE[1], S.CENTRE[2], tilt_dv_deg=5.0, source="truth")
truths[2].landmarks = [[400.0, 300.0, 250.0, 380.0]]
boxes = S.make_slide(slide_dir, truths, (480, 680), on_its_side=True)
slide = A.Slide.from_folder(slide_dir, turn=1)
sections = [A.Section(i + 1, b, placement=A.Placement.from_dict(p.to_dict()))
            for i, (b, p) in enumerate(zip(boxes, truths))]
items = A.slide_items(slide, sections)
ok = True
for level in ("leaf", "depth:3", "all"):
    opts = A.MeasureOptions(area=True, intensity=("mean", "median", "sum", "p95"), channels=("385", "473"),
                            cells=True, cell_channel="385", cell_threshold=3.0, hemispheres=True, level=level,
                            label_um=20.0)
    fast, plain = both(lambda: A.measure_items(items, atlas, opts))
    ok &= fast == plain and len(fast) > 0
check("every statistic at every level, cells and hemispheres: the same rows", ok)

print("\n== a stitched file, turned ==")
ok = True
for turn in range(4):
    sl = A.Slide(slide.paths, turn=turn)
    vh, vw = sl.shape
    for _ in range(25):
        r0, c0 = int(rng.integers(-50, vh - 20)), int(rng.integers(-50, vw - 20))
        r1, c1 = r0 + int(rng.integers(1, 400)), c0 + int(rng.integers(1, 400))
        step, f = int(rng.integers(1, 4)), int(rng.integers(2, 12))
        fast, plain = both(lambda: sl.crop("385", r0, r1, c0, c1, 1))
        ok &= same(fast, plain) and fast.flags["C_CONTIGUOUS"]
        want = A._block_mean(sl.crop("473", r0, r1, c0, c1, step), f)
        fast, plain = both(lambda: sl.crop_mean("473", r0, r1, c0, c1, step, f))
        ok &= same(fast, want) and same(plain, want) and fast.dtype == np.float32
check("every turn: crops, and block means summed straight off the file", ok)
bright = TMP / "bright" / "area1"
bright.mkdir(parents=True)
tifffile.imwrite(str(bright / "stitched_ch385.tif"), np.full((300, 200), 65000, np.uint16),
                 resolution=(1e3, 1e3), resolutionunit="CENTIMETER")
bs = A.Slide.from_folder(bright, turn=1)
want = A._block_mean(bs.crop("385", 0, 200, 0, 300, 1), 20)                    # 400 x 65000: past 2^24
check("blocks whose sums pass 2^24: taken the numpy way, the same",
      same(bs.crop_mean("385", 0, 200, 0, 300, 1, 20), want))

print("\n== registering ==")


def alike(x, y) -> bool:
    """same(), through lists, tuples and dicts, and for arrays the same memory layout too (a sum over a whole
    array runs in memory order)."""
    if isinstance(x, (list, tuple)):
        return isinstance(y, (list, tuple)) and len(x) == len(y) and all(alike(p, q) for p, q in zip(x, y))
    if isinstance(x, dict):
        return isinstance(y, dict) and x.keys() == y.keys() and all(alike(x[k], y[k]) for k in x)
    if isinstance(x, np.ndarray):
        return (isinstance(y, np.ndarray) and same(x, y) and x.dtype == y.dtype
                and x.flags["C_CONTIGUOUS"] == y.flags["C_CONTIGUOUS"] and x.flags["F_CONTIGUOUS"] == y.flags["F_CONTIGUOUS"])
    if isinstance(x, float) and np.isnan(x):
        return isinstance(y, float) and np.isnan(y)
    return x == y


ok = True
for trial in range(300):                                    # scipy's interpolation, replicated
    hh, ww = int(rng.integers(1, 12)), int(rng.integers(1, 12))
    img_ = rng.normal(0, 20, (hh, ww)).astype(np.float32 if trial % 2 else np.float64)
    r_ = np.concatenate([rng.uniform(-1.5, hh + 0.5, 20), rng.integers(-1, hh + 1, 6), [0.0, hh - 1.0, np.nan]])
    c_ = np.concatenate([rng.uniform(-1.5, ww + 0.5, 20), [ww - 1.0] * 6, [ww - 1.0, 0.0, 1.0]])
    for mode in ("constant", "nearest"):
        want = ndimage.map_coordinates(img_, [r_, c_], order=1, mode=mode, cval=0.0)
        got = np.array([K.interp1(img_, float(a_), float(b_), mode == "nearest", 0.0) for a_, b_ in zip(r_, c_)])
        ok &= same(got.astype(want.dtype), want)
    want = ndimage.map_coordinates(img_, [r_, c_], order=0, mode="constant", cval=0.0)
    ok &= same(np.array([K.interp0(img_, float(a_), float(b_), 0.0) for a_, b_ in zip(r_, c_)]).astype(want.dtype), want)
check("map_coordinates (orders 0 and 1, constant and nearest) replicated, edges and NaN included", ok)
pics = [rng.normal(0, 9, (int(rng.integers(1, 40)), int(rng.integers(1, 40)))).astype(np.float32) for _ in range(30)]
turns = np.concatenate([[0.0, 90.0, 180.0, 270.0, -90.0, 45.0], rng.uniform(-400, 400, 24)])
fast, plain = both(lambda: [A.rotate_image(im, float(d), o, cv) for im, d in zip(pics, turns)
                            for o in (0, 1) for cv in (0.0, 3.0)])
check("images turned about their center, at any angle, both orders", alike(fast, plain))
ok = True
for trial in range(600):
    hh, ww = int(rng.integers(1, 30)), int(rng.integers(1, 30))
    m_ = rng.random((hh, ww)) < [0.0, 1.0, 0.1, 0.5, 0.9][trial % 5]
    n_ = int(rng.integers(1, max(hh, ww) + 3))
    ok &= same(A._fill_holes(m_), ndimage.binary_fill_holes(m_))
    fast, plain = both(lambda: A._closing(m_, n_))
    ok &= same(fast, ndimage.binary_closing(m_, iterations=n_)) and same(plain, fast)
check("holes filled, and closings of n steps: scipy's, every small size and density", ok)
fast, plain = both(lambda: [s_.box for s_ in A.find_sections(*slide.overview("385", 900), slide.um_per_px)])
check("the slide's sections found: the same boxes", fast == plain and len(fast) == len(boxes), str(fast))
for plane, step_ in (("coronal", 200.0), ("sagittal", 300.0), ("horizontal", 300.0)):
    def bank_():
        A._BANKS.clear()
        return A._plane_bank(atlas, plane, step_)["planes"]
    fast, plain = both(bank_)
    check(f"a {plane} bank's planes: their references, masks and boxes", alike(fast, plain)
          and sum(e is not None for e in fast) > 5)
A._BANKS.clear()
views_ = [A.atlas_view(it, atlas, ["385", "473"], A.FACE_UM, "385") for it in items]
fast, plain = both(lambda: [A.view_sides(v) for v in views_])
check("each section's own mirror line, and its sides' differences", alike(fast, plain) and all(v is not None for v in fast))
fast, plain = both(lambda: [A._rigid_fit(views_[i][0]["385"], views_[i][1], views_[i + 1][0]["473"], views_[i + 1][1],
                                         d_, 1.0 + 0.1 * i, refine=r_)
                            for i in range(len(views_) - 1) for d_ in (0.0, 90.0, 200.0) for r_ in (False, True)])
check("rigid fits, rough and refined, from several turns", alike(fast, plain) and any(f_[0] > 0.3 for f_ in fast))
rp = np.random.default_rng(5)
pieced_ok = True
for trial in range(8):                                  # sections made of pieces, set into their frames at random
    pa, pb = boxes[trial % len(boxes)], boxes[(trial + 3) % len(boxes)]
    fh, fw = 700, 900
    pcs = [A.Piece(tuple(b_), float(rp.uniform(0, 360)), bool(rp.random() < 0.5),
                   (float(rp.uniform(250, 450)), float(rp.uniform(300, 600))), True, 1.0,
                   ((b_[0] + b_[2]) / 2.0, (b_[1] + b_[3]) / 2.0, float(rp.uniform(-1, 1)), 1.0)
                   if rp.random() < 0.4 else None) for b_ in (pa, pb)]
    psec = A.Section(trial + 1, tuple(pa), pieces=pcs, frame=(fh, fw))
    psl, pv = A.section_view(slide, psec)
    for ch_, um_ in (("385", A.DEPTH_UM), ("473", A.FACE_UM), ("385", 7.0)):
        fast, plain = both(lambda: A.section_cutout(*A.section_view(slide, psec), ch_, um_)[0])
        pieced_ok &= same(fast, plain) and fast.size > 0
    fast, plain = both(lambda: A.section_view(slide, psec)[0].crop("473", 0, fh, 0, fw, 1))
    pieced_ok &= same(fast, plain)
check("sections made of pieces drawn into their frames (turned, mirrored, cut)", pieced_ok)
ovs = TMP / "ov"
import shutil  # noqa: E402
shutil.copytree(slide_dir, ovs)
ov_slide = A.Slide.from_folder(ovs, turn=1)
made = ov_slide.overview("473", 300)
kept = A.Slide.from_folder(ovs, turn=1).overview("473", 300)
vh_, vw_ = ov_slide.shape
check("a slide's overview kept, and read back the same", same(made[0], kept[0]) and made[1] == kept[1]
      and same(made[0], ov_slide.crop("473", 0, vh_, 0, vw_, made[1]))
      and ov_slide._overview_file("473", made[1]).exists(),
      str([same(made[0], kept[0]), made[1], kept[1], same(made[0], ov_slide.crop("473", 0, vh_, 0, vw_, made[1])),
           made[0].dtype, kept[0].dtype, ov_slide._overview_file("473", made[1])]))
fast, plain = both(lambda: A.orient_items(items, "385", atlas, "coronal"))
check("how each section lies (orient_items)", fast == plain and len(fast) == len(items), str(fast))
fast, plain = both(lambda: [(f_.item.number, f_.flip, f_.evidence, f_.status)
                            for f_ in A.detect_face_down(items, atlas, ["385", "473"], mask_channel="385")])
check("sections face down (detect_face_down)", fast == plain and len(fast) == len(items), str(fast))


def placed(orient):
    fresh = [A.Section(i + 1, b) for i, b in enumerate(boxes)]
    A.place_items_builtin(A.slide_items(slide, fresh), "385", atlas, "coronal", 100.0, orient=orient)
    return [s_.placement.to_dict() if s_.placement else None for s_ in fresh]


A._BANKS.clear()
fast, plain = both(lambda: placed(False))
fast_o, plain_o = both(lambda: placed(True))
check("the built-in search, upright and stood up first", fast == plain and fast_o == plain_o
      and all(p_ is not None for p_ in fast))

print("\n== the brain in 3-D ==")
for fill in ("nearest", "linear"):
    fast, plain = both(lambda: A.reconstruct(items, atlas, ["385", "473"], voxel_um=50.0, fill=fill))
    check(f"rebuilt ({fill}), a tilted and a landmark-bent section among them: the same volume",
          all(same(fast.channels[c], plain.channels[c]) for c in ("385", "473")) and same(fast.source, plain.source)
          and int((fast.source >= 0).sum()) > 1000)
from PySide6.QtWidgets import QApplication  # noqa: E402
app = QApplication.instance() or QApplication([])
A.ATLASES[S.NAME] = "Synthetic test atlas, 50 µm"
from fathomscan import atlas3d as X3  # noqa: E402
data = rng.integers(0, 4000, (13, 11, 17)).astype(np.uint16)
ok = True
for f in (2, 3, 6):
    fast, plain = both(lambda: X3._block_mean3d(data, f))
    ok &= same(fast, plain)
check("a volume shrunk by block means: the same", ok)
ex = X3.BrainExplorer(items, atlas, ["385", "473"], {"385": (0, 255, 255), "473": (0, 255, 0)}, voxel_um=50.0,
                      name="fast", auto_build=False)
ex.show()
ex.rebuild(wait=True)
app.processEvents()
ex._right_clicked("sagittal", ex.panels["sagittal"].labels.shape[1] / 2, ex.panels["sagittal"].labels.shape[0] / 3)


def views():
    ex._tex = None
    for p in ex.panels.values():
        p.look = None
    ex.render_all()
    pix = [p.view.pixmap().toImage() for p in ex.panels.values()]
    return [pix, ex.rgba()]


ok = True
for mode in ("Outlines", "Regions"):
    ex.cmb_overlay.setCurrentText(mode)
    for shell in (True, False):
        ex.chk_shell.setChecked(shell)
        (pf, rf), (pp, rp) = both(views)
        ok &= all(a == b for a, b in zip(pf, pp)) and same(rf, rp)
check("the explorer's views and its 3-D picture (a region picked out, the outline or not): the same", ok
      and ex._selected is not None)
ex.close()
print("\n== landmark warps ==")
from scipy.interpolate import RBFInterpolator  # noqa: E402
rng_s = np.random.default_rng(5)
ok = True
for n_lm in (3, 40, 300):
    src = rng_s.uniform(-4000, 4000, (n_lm, 2))
    dsp = rng_s.normal(0, 150, (n_lm, 2))
    try:
        rbf = RBFInterpolator(src, dsp, kernel="thin_plate_spline", degree=1)
    except np.linalg.LinAlgError:
        rbf = RBFInterpolator(src, dsp, kernel="thin_plate_spline", degree=1, smoothing=1e-3)
    sp = A._Spline(rbf)
    pts = np.vstack([rng_s.uniform(-6000, 6000, (5000, 2)), src])  # on the landmarks too (r = 0)
    ok &= sp._parts is not None and float(np.abs(sp(pts) - rbf(pts)).max()) < 1e-6
check("thin-plate splines evaluated by the loop: scipy's values, to 1e-6 um", ok)

after = {n: len(getattr(K, n).signatures) for n in before}
called_here = {"interp0", "interp1", "_mirror_index"}       # the interpolation checked straight from Python above
new = {n: after[n] - before[n] for n in before if after[n] > before[n] and n not in called_here}
check("nothing compiled on first use: the warm-up had every kind of array", not new, str(new))

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)}")
    for f_ in FAILURES:
        print("  -", f_)
    sys.exit(1)
print("all passed")
