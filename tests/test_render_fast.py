"""The fast renderer draws exactly what the plain per-pixel definition draws.

render_planes was rebuilt for speed on 2026-09-29 (the end-of-scan stitch of a
108-field, three-channel slide took ~3 minutes): a field's channels share one
geometry; the blend ramp, the inside test and the seam warp are evaluated only
on the edge rows and columns where they are not flat; indices are flat and
unclipped except on the rim. Every one of those is an exactness argument, so
this holds the renderer to the straightforward per-tile, per-pixel algorithm
it replaced - kept here verbatim as the reference - on fields that exercise
every path at once: rotation, all four warp edges with sharpness and level
knots, a crop, flat and dark references, per-tile gains.

Since 2026-10-02 the definition reads the lamp and dark references
interpolated to the source frame (lampcal.grow) at the source pixel, instead
of the tile-slot pixel each output pixel falls in: the slot is ~21 source
pixels wide and that blocked lookup stepped by up to 6.8% between slot pixels
in this lamp's corners. A dark at the frame's own resolution is read at the
source pixel directly: the sensor's hot pixels come off where they are.

    python tests/test_render_fast.py
"""

import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import tifffile  # noqa: E402

from fathomscan import stitch  # noqa: E402
from fathomscan.lampcal import grow  # noqa: E402
from fathomscan.detail import (  # noqa: E402
    DetailPlan, DetailRenderer, TilePlacement, usable_mask,
)
from fathomscan.seamwarp import FieldWarp, field_of  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}"
          + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


def reference(plan, x0, y0, x1, y1, out_w, out_h, names, load):
    """The renderer as it was before 2026-09-29: per tile, per pixel."""
    tw, th = plan.tile_px
    twf, thf = plan.tile_pxf or (float(tw), float(th))
    mx = x0 + (np.arange(out_w) + 0.5) * (x1 - x0) / out_w
    my = y0 + (np.arange(out_h) + 0.5) * (y1 - y0) / out_h
    rad = np.radians(-plan.rotation_deg)
    cos_a, sin_a = float(np.cos(rad)), float(np.sin(rad))
    cx, cy = (twf - 1) / 2.0, (thf - 1) / 2.0
    acc = {n: np.zeros((out_h, out_w), np.float32) for n in names}
    wsum = {n: np.zeros((out_h, out_w), np.float32) for n in names}
    for tile in plan.tiles:
        if tile.channel not in acc:
            continue
        cols = np.nonzero((mx >= tile.left) & (mx < tile.left + twf))[0]
        rows = np.nonzero((my >= tile.top) & (my < tile.top + thf))[0]
        if cols.size == 0 or rows.size == 0:
            continue
        image = load(tile.source)
        sh, sw = image.shape
        lx = mx[cols] - tile.left
        ly = my[rows] - tile.top
        gx, gy = np.meshgrid(lx - cx, ly - cy)
        fw = (plan.warps or {}).get(field_of(tile.source))
        if fw is not None and fw.edges:
            dux, duy = fw.eval(lx, ly, twf, thf)
            gx = gx - dux
            gy = gy - duy
        if abs(plan.rotation_deg) > 1e-6:
            tx = cos_a * gx + sin_a * gy + cx
            ty = -sin_a * gx + cos_a * gy + cy
        else:
            tx, ty = gx + cx, gy + cy
        inside = (tx >= 0) & (tx <= twf - 1) & (ty >= 0) & (ty <= thf - 1)
        if not inside.any():
            continue
        sx = np.clip((tx * (sw / twf)).astype(np.intp), 0, sw - 1)
        sy = np.clip((ty * (sh / thf)).astype(np.intp), 0, sh - 1)
        patch = image[sy, sx].astype(np.float32)
        ax = np.clip((tx * (tw / twf)).astype(np.intp), 0, tw - 1)
        ay = np.clip((ty * (th / thf)).astype(np.intp), 0, th - 1)
        profile = plan.profiles.get(tile.channel)
        if profile is not None and profile.shape == (th, tw):
            dark = plan.darks.get(tile.channel) if plan.darks else None
            if dark is not None and dark.shape == (sh, sw):
                patch = patch - dark[sy, sx]
            elif dark is not None and dark.shape == (th, tw):
                patch = patch - grow(dark, (sh, sw))[sy, sx]
            patch = patch / grow(profile, (sh, sw))[sy, sx]
        if tile.gain != 1.0:
            patch = patch * tile.gain
        if fw is not None and fw.edges:
            lg = fw.gain(lx, ly, twf, thf)
            if lg is not None:
                patch = patch * lg
        if plan.blend:
            fx = np.clip(np.minimum(tx + 1.0, twf - tx) / max(2.0, plan.ramp_px[0]), 0, 1)
            fy = np.clip(np.minimum(ty + 1.0, thf - ty) / max(2.0, plan.ramp_px[1]), 0, 1)
            w = np.maximum((0.5 - 0.5 * np.cos(np.pi * fx))
                           * (0.5 - 0.5 * np.cos(np.pi * fy)), 0.02).astype(np.float32)
            if plan.usable_fraction < 1.0:
                w = w * usable_mask((th, tw), plan.usable_fraction)[ay, ax]
            if fw is not None and fw.edges:
                s = fw.weight(lx, ly, twf, thf)
                if s is not None:
                    w = w * s
            w = w * tile.sharp_scale
        else:
            w = np.ones(patch.shape, np.float32)
        w = np.where(inside, w, 0.0).astype(np.float32)
        block = np.ix_(rows, cols)
        acc[tile.channel][block] += patch * w
        wsum[tile.channel][block] += w
    out = {}
    for n in names:
        grey = np.zeros_like(acc[n])
        np.divide(acc[n], wsum[n], out=grey, where=wsum[n] > 0)
        out[n] = grey
    return out


tmp = Path(tempfile.mkdtemp(prefix="fathomscan_render_fast_"))
rng = np.random.default_rng(29)
SRC_W, SRC_H = 240, 180                     # source frame
TW, TH = 60, 45                             # thumbnail-sized slot arrays
TWF, THF = 59.37, 45.21                     # the slot's exact extent
STEP = (51.2, 38.9)
CHANNELS = ["385", "473", "568"]
tiles, frames = [], {}
for r in range(2):
    for c in range(3):
        for ch in CHANNELS:
            src = tmp / f"r{r:03d}_c{c:03d}_ch{ch}.tif"
            img = (2000 + 1500 * rng.random((SRC_H, SRC_W))).astype(np.uint16)
            tifffile.imwrite(src, img)
            frames[str(src)] = img
            tiles.append(TilePlacement(
                channel=ch, source=str(src), left=10.0 + c * STEP[0],
                top=7.0 + r * STEP[1], tile_w=TW, tile_h=TH,
                sharp_scale=1.0, gain=float(0.9 + 0.2 * rng.random())))


def smooth(lo, hi):
    yy, xx = np.mgrid[0:TH, 0:TW]
    return (lo + (hi - lo) * (0.5 + 0.5 * np.cos(xx / 9.0) * np.sin(yy / 7.0))
            ).astype(np.float32)


def warp(*edges):
    fw = FieldWarp()
    for e in edges:
        frac = np.array([0.1, 0.5, 0.9])
        fw.edges[e] = (frac, rng.normal(0, 0.6, 3), rng.normal(0, 0.6, 3),
                       9.0 if e in "lr" else 7.0,
                       np.array([0.7, 1.3, 1.1]), np.array([0.97, 1.04, 1.0]))
    return fw


warps = {"r000_c000": warp("r", "b"), "r000_c001": warp("l", "r", "b"),
         "r000_c002": warp("l", "b"), "r001_c000": warp("t", "r"),
         "r001_c001": warp("l", "t", "r"), "r001_c002": warp("t", "l")}


def frame_dark():
    """A frame-size dark, as the camera's: a smooth pedestal and hot pixels."""
    d = grow(smooth(200.0, 260.0), (SRC_H, SRC_W))
    hot = rng.choice(SRC_H * SRC_W, 60, replace=False)
    d.ravel()[hot] += rng.uniform(100.0, 3000.0, 60).astype(np.float32)
    return d


FRAME_DARKS = {c: frame_dark() for c in CHANNELS}


def plan_with(rotation, use_warps=True, crop=1.0, sharp=None, frame_darks=False):
    for t in tiles:
        t.sharp_scale = 1.0 if sharp is None else sharp(t)
    return DetailPlan(
        tiles=list(tiles), tile_px=(TW, TH), tile_pxf=(TWF, THF),
        rotation_deg=rotation, ramp_px=(8.0, 6.0), usable_fraction=crop,
        blend=True, channels={c: {} for c in CHANNELS},
        profiles={c: smooth(0.4, 1.3) for c in CHANNELS},
        darks=(dict(FRAME_DARKS) if frame_darks
               else {c: smooth(200.0, 260.0) for c in CHANNELS}),
        warps=warps if use_warps else None)


def compare(label, plan, exact=True, box=(4.0, 3.0, 170.0, 90.0), size=(700, 330)):
    ren = DetailRenderer()
    got = ren.render_planes(plan, *box, *size, CHANNELS)
    want = reference(plan, *box, *size, CHANNELS, frames.get)
    worst = max(float(np.abs(got[c] - want[c]).max()) for c in CHANNELS)
    if exact:
        same = all(np.array_equal(got[c], want[c]) for c in CHANNELS)
        check(f"{label}: identical to the per-pixel definition", same,
              f"worst difference {worst:.3g}")
    else:
        level = max(float(np.abs(want[c]).max()) for c in CHANNELS)
        check(f"{label}: agrees to float32 rounding", worst <= 2e-6 * level,
              f"worst difference {worst:.3g} of {level:.0f}")


print("== bit-for-bit where the arithmetic is the same ==")
compare("no rotation, no warp", plan_with(0.0, use_warps=False))
compare("rotated, no warp", plan_with(-0.9, use_warps=False))
compare("rotated, every warp edge", plan_with(-0.9))
compare("rotated the other way, warped", plan_with(1.3))
compare("unrotated, warped", plan_with(0.0))
compare("a crop on top", plan_with(-0.9, crop=0.85))
compare("frame-size darks, hot pixels and all", plan_with(-0.9, frame_darks=True))
compare("zoomed out (several tiles per pixel)", plan_with(-0.9),
        size=(90, 40))
compare("a corner of one field only", plan_with(-0.9),
        box=(12.0, 9.0, 30.0, 20.0), size=(300, 180))

print("\n== the compiled loop and the numpy path draw the same image ==")
import fathomscan.detail as _detail  # noqa: E402

if _detail._compiled() is None:
    print("  (numba not installed here - the numpy path is the only one)")
else:
    for label, plan_ in (("rotated, every warp edge", plan_with(-0.9)),
                         ("unrotated, warped, crop", plan_with(0.0, crop=0.85)),
                         ("frame-size darks", plan_with(-0.9, frame_darks=True)),
                         ("unequal sharp scales", plan_with(
                             1.3, sharp=lambda t: 0.5 + rng.random()))):
        drawn = {}
        for compiled in (True, False):
            _detail.COMPILED = compiled
            drawn[compiled] = DetailRenderer().render_planes(
                plan_, 4.0, 3.0, 170.0, 90.0, 700, 330, CHANNELS)
        _detail.COMPILED = True
        check(f"{label}: compiled == numpy, bit for bit",
              all(np.array_equal(drawn[True][c], drawn[False][c]) for c in CHANNELS))

print("\n== per-channel sharpness weights: the same to rounding ==")
compare("unequal sharp scales", plan_with(-0.9, sharp=lambda t: 0.5 + rng.random()),
        exact=False)

print("\n== the lamp is interpolated, not blocked ==")
# A frame that is exactly the lamp, unrotated and unblended, one tile: what
# comes out is frame / profile, and it must be flat - no step at the slot-pixel
# edges (every 4 source pixels here).
lamp = smooth(0.5, 1.2)
flat_plan = DetailPlan(
    tiles=[TilePlacement(channel="385", source="lamp", left=0.0, top=0.0,
                         tile_w=TW, tile_h=TH)],
    tile_px=(TW, TH), tile_pxf=(float(TW), float(TH)), rotation_deg=0.0,
    ramp_px=(8.0, 6.0), usable_fraction=1.0, blend=False,
    channels={"385": {}}, profiles={"385": lamp}, darks=None)
lit = np.round(20000.0 * grow(lamp, (SRC_H, SRC_W))).astype(np.uint16)
for compiled in (True, False):
    _detail.COMPILED = compiled
    out = DetailRenderer(loader=lambda _p: lit).render_planes(
        flat_plan, 0.0, 0.0, float(TW), float(TH), SRC_W, SRC_H, ["385"])["385"]
    _detail.COMPILED = True
    # (the last source column and row lie past the tile's inside test)
    rel = np.abs(out[:-4, :-4] / 20000.0 - 1.0).max()
    check(f"{'compiled' if compiled else 'numpy'}: the lamp divides out to "
          "the frame's integer rounding", rel < 1e-4, f"worst {rel:.2%}")
# The old blocked lookup on the same frame, for scale.
blocked = lamp[np.ix_((np.arange(SRC_H) * TH) // SRC_H,
                      (np.arange(SRC_W) * TW) // SRC_W)]
old = float(np.abs(lit / blocked / 20000.0 - 1.0).max())
check("where the blocked lookup was off by percent", old > 0.02, f"{old:.2%}")

print("\n== a dark of any other size is averaged to the slot, never picked ==")
# Neither frame- nor slot-sized (a frame of another size): averaged onto the
# slot, then interpolated like a slot-size dark.
odd = np.full((SRC_H + 12, SRC_W + 16), 300.0, np.float32)
odd_plan = DetailPlan(
    tiles=flat_plan.tiles, tile_px=(TW, TH), tile_pxf=(float(TW), float(TH)),
    rotation_deg=0.0, ramp_px=(8.0, 6.0), usable_fraction=1.0, blend=False,
    channels={"385": {}}, profiles={"385": lamp}, darks={"385": odd})
lit_dark = (lit + 300).astype(np.uint16)


def odd_error():
    out = DetailRenderer(loader=lambda _p: lit_dark).render_planes(
        odd_plan, 0.0, 0.0, float(TW), float(TH), SRC_W, SRC_H, ["385"])["385"]
    return np.abs(out[:-4, :-4] - lit[:-4, :-4] / grow(lamp, (SRC_H, SRC_W))[:-4, :-4])


even = float(odd_error().max())
check("an even one comes off at its level", even < 0.05, f"worst {even:.3f} counts")
odd[37, 101] += 3000.0                        # one hot pixel in it
_detail._SLOT_MEANS.clear()                   # (same array, changed in place)
hot_err = float(odd_error().max())
check("a hot pixel in it costs its share of a slot, not a hole the size of one",
      50.0 < hot_err < 400.0, f"worst {hot_err:.0f} counts")

print("\n== the stitch: threads change nothing ==")
plan = plan_with(-0.9)
job = stitch.StitchJob(folder=tmp / "one", plan=plan, channels=CHANNELS,
                       x0=10.0, y0=7.0, x1=10.0 + 2 * STEP[0] + TWF,
                       y1=7.0 + STEP[1] + THF, kx=SRC_W / TWF, ky=SRC_H / THF,
                       um_per_px=1.0)
job.folder.mkdir()
saved_rows = stitch.BAND_ROWS
stitch.BAND_ROWS = 16                  # many bands, so threads interleave
try:
    stitch.write_job(job, warp=False, workers=1)
    serial = {c: tifffile.imread(job.path_for(c)) for c in CHANNELS}
    job.folder = tmp / "three"
    job.folder.mkdir()
    stitch.write_job(job, warp=False, workers=3)
    threaded = {c: tifffile.imread(job.path_for(c)) for c in CHANNELS}
finally:
    stitch.BAND_ROWS = saved_rows
check("three threads write the same files as one",
      all(np.array_equal(serial[c], threaded[c]) for c in CHANNELS))
check("and the files hold the image",
      all(float(serial[c].std()) > 50 for c in CHANNELS))
W, H = job.size
bands = {c: [] for c in CHANNELS}
for y in range(0, H, 16):                   # the writer's own bands
    rows = min(16, H - y)
    ref = reference(plan, job.x0, job.y0 + y / job.ky, job.x1,
                    job.y0 + (y + rows) / job.ky, W, rows, CHANNELS, frames.get)
    for c in CHANNELS:
        bands[c].append(np.clip(ref[c], 0, 65535).astype(np.uint16))
check("which is the per-pixel definition, band after band",
      all(np.array_equal(serial[c], np.concatenate(bands[c])) for c in CHANNELS))
check("no partial files are left behind",
      not list(tmp.rglob("*.part.tif")))

print("\n== one frame, many threads: read once ==")
reads = []


def slow_loader(path):
    reads.append(path)
    time.sleep(0.05)
    return frames[path]


ren = DetailRenderer(loader=slow_loader)
path = tiles[0].source
got = []
threads = [threading.Thread(target=lambda: got.append(ren.load(path)))
           for _ in range(6)]
for t in threads:
    t.start()
for t in threads:
    t.join()
check("six simultaneous requests read the file once", len(reads) == 1,
      f"{len(reads)} reads")
check("and all six got the frame",
      len(got) == 6 and all(g is not None and g.shape == (SRC_H, SRC_W) for g in got))
check("counted as one load and five hits", ren.loads == 1 and ren.hits == 5,
      f"loads {ren.loads}, hits {ren.hits}")
bad = DetailRenderer(loader=lambda p: (_ for _ in ()).throw(OSError("gone")))
check("a failing read still returns None", bad.load("missing.tif") is None)

for f in sorted(tmp.rglob("*"), reverse=True):
    try:
        f.unlink() if f.is_file() else f.rmdir()
    except OSError:
        pass
try:
    tmp.rmdir()
except OSError:
    pass

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All fast-renderer checks passed.")
