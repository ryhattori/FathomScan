"""Stitched images written from the mosaic's placements, and the save choices.

A run can leave the individual tiles, the stitched images, or both - never
neither. The stitched image per channel is the zoomed view written to disk at
the camera's resolution, so it must agree with that view pixel for pixel, and
the tiles may only ever be removed once it is safely on disk.

    python tests/test_stitch.py
"""

import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _isolate  # noqa: E402,F401  (tests never touch the user's settings)
import numpy as np  # noqa: E402
import tifffile  # noqa: E402

from synthetic import gaussian_blur  # noqa: E402
from fathomscan import stitch  # noqa: E402
from fathomscan.acquisition import ScanConfig  # noqa: E402
from fathomscan.detail import DetailRenderer, plan_from_mosaic  # noqa: E402
from fathomscan.hardware import ChannelSpec  # noqa: E402
from fathomscan.mosaic import Mosaic  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


FOV = (2826.24, 2070.0)
COLS, ROWS = 3, 2
STEP_UM = (FOV[0] * 0.7, FOV[1] * 0.7)
POS = [(c * STEP_UM[0], r * STEP_UM[1]) for r in range(ROWS) for c in range(COLS)]
SRC_W, SRC_H = 640, 480
CHANS = ["385", "473"]
rng = np.random.default_rng(5)


def frame(seed, gain):
    coarse = gaussian_blur(np.random.default_rng(seed).random((SRC_H, SRC_W)).astype(np.float32), 10.0)
    fine = rng.random((SRC_H, SRC_W)).astype(np.float32)
    return np.clip(2000 + gain * (20000 * coarse + 5000 * fine), 0, 65535).astype(np.uint16)


def make_run(folder):
    """A small run on disk: tiles, sidecars and a Fiji tile configuration."""
    paths = {}
    for i, (x, y) in enumerate(POS):
        for ch in CHANS:
            p = folder / f"r{i // COLS:03d}_c{i % COLS:03d}_ch{ch}.tif"
            tifffile.imwrite(str(p), frame(100 + i, 1.0 if ch == "385" else 0.6))
            paths[(i, ch)] = str(p)
    (folder / "records.jsonl").write_text("{}\n", encoding="utf-8")
    (folder / "acquisition.json").write_text("{}", encoding="utf-8")
    for ch in CHANS:
        (folder / f"TileConfiguration_ch{ch}.txt").write_text("dim = 2\n", encoding="utf-8")
    return paths


def build(folder, paths, rotation=2.0, flatten=False, blend=True):
    m = Mosaic(POS, FOV, CHANS, align=True, flatten=flatten, blend=blend,
               rotation_deg=rotation, reference_channel="385", max_px=260)
    for i, (x, y) in enumerate(POS):
        for ch in CHANS:
            fr = tifffile.imread(paths[(i, ch)])
            thumb, fine = m.prepare(fr)
            m.add(ch, x, y, thumb, source=paths[(i, ch)], fine=fine)
    m.finalise()
    for ch in CHANS:
        m.auto_levels(ch)
    return m


print("== one job per run folder, covering exactly its tiles ==")
with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp) / "scan_x"
    folder.mkdir()
    paths = make_run(folder)
    m = build(folder, paths)
    jobs = stitch.stitch_jobs(m)
    check("one job for the one folder", len(jobs) == 1, str(len(jobs)))
    job = jobs[0]
    check("it names both channels", job.channels == CHANS, str(job.channels))
    check("it lists every tile file", len(job.tile_files) == len(POS) * len(CHANS),
          str(len(job.tile_files)))
    # The exact extent (Mosaic.tile_pxf), not the rounded slot: the camera
    # pixel is what an output pixel must be.
    tw, th = m.tile_pxf()
    w, h = job.size
    check("the output is the tiles' extent at camera resolution",
          abs(w - (max(t.left for t in job.plan.tiles) + tw - job.x0) * SRC_W / tw) < 1.5
          and abs(h - (max(t.top for t in job.plan.tiles) + th - job.y0) * SRC_H / th) < 1.5,
          f"{w} x {h}")
    # (The synthetic frames are not the camera's aspect, so the two axes give
    # slightly different pitches here; the job takes their mean.)
    cam_px = (FOV[0] / SRC_W + FOV[1] / SRC_H) / 2.0
    check("the pixel size is the camera's",
          abs(job.um_per_px - cam_px) / cam_px < 1e-6,
          f"{job.um_per_px:.4f} vs {cam_px:.4f} um")
    print(f"  {job.describe()}")

    print("\n== the stitched image is the zoomed view, written down ==")
    progress = []
    t0 = time.perf_counter()
    sources = stitch.write_job(job, progress=lambda f, msg: progress.append((f, msg)))
    dt = time.perf_counter() - t0
    print(f"  wrote {len(sources)} image(s) in {dt:.1f} s")
    check("one file per channel", [s.channel for s in sources] == CHANS,
          str([s.channel for s in sources]))
    check("named stitched_ch<channel>.tif in the run folder",
          all(Path(s.path) == folder / f"stitched_ch{s.channel}.tif" for s in sources))
    check("progress was reported and reached 100%",
          progress and abs(progress[-1][0] - 1.0) < 1e-9, str(progress[-1:]))
    check("no partial file was left behind", not list(folder.glob("*.part.tif")))
    with tifffile.TiffFile(sources[0].path) as tf:
        page = tf.pages[0]
        shape, dtype = page.shape, page.dtype
        xres = page.tags["XResolution"].value
        unit = page.tags["ResolutionUnit"].value
        desc = page.description
        big = tf.is_bigtiff
    check("the size matches the job", tuple(shape) == (h, w), str(shape))
    check("16-bit BigTIFF", dtype == np.uint16 and big, f"{dtype} bigtiff={big}")
    px_per_cm = xres[0] / xres[1]
    check("the pixel size is in the TIFF resolution tags (per cm)",
          abs(px_per_cm - 1e4 / job.um_per_px) / (1e4 / job.um_per_px) < 1e-3
          and int(unit) == 3, f"{px_per_cm:.1f} px/cm, unit {unit}")
    meta = json.loads(desc)["fathomscan"]
    check("and in the description, with the stage rectangle",
          abs(meta["um_per_px"] - job.um_per_px) < 1e-9 and len(meta["stage_rect_um"]) == 4)

    # The same rectangle through the live renderer must be identical.
    image = tifffile.imread(sources[0].path)
    oy, ox = h // 3, w // 3
    win = 200
    my0, my1 = job.y0 + oy / job.ky, job.y0 + (oy + win) / job.ky
    mx0, mx1 = job.x0 + ox / job.kx, job.x0 + (ox + win) / job.kx
    live = DetailRenderer().render_planes(job.plan, mx0, my0, mx1, my1, win, win, ["385"])
    live_u = np.clip(live["385"], 0, 65535).astype(np.uint16)
    check("a window of the file equals the live render of the same window",
          np.array_equal(live_u, image[oy:oy + win, ox:ox + win]),
          f"{(live_u != image[oy:oy + win, ox:ox + win]).mean() * 100:.2f}% of pixels differ")
    check("the second channel is its own picture, not a copy",
          not np.array_equal(image, tifffile.imread(sources[1].path)))

    print("\n== once written, the zoomed view reads the stitched image ==")
    m.stitched = list(sources)
    plan = plan_from_mosaic(m)
    check("the plan carries the stitched sources", len(plan.stitched) == len(CHANS),
          str(len(plan.stitched)))
    r = DetailRenderer()
    via_file = r.render_planes(plan, mx0, my0, mx1, my1, win, win, ["385"])["385"]
    check("and renders the same pixels from it",
          np.array_equal(via_file.astype(np.uint16), image[oy:oy + win, ox:ox + win]))
    check("without touching a tile", r.loads == 0, f"{r.loads} tile(s) loaded")
    m.set_blend(not m.blend)
    check("a paint change sets the stitched image aside until it matches again",
          not plan_from_mosaic(m).stitched)
    m.set_blend(not m.blend)
    check("and brings it back", len(plan_from_mosaic(m).stitched) == len(CHANS))
    m.set_rotation(m.rotation_deg + 0.5)
    check("a placement change drops it - the file no longer describes the layout",
          not m.stitched)

    print("\n== tiles are removed only after the stitched images exist ==")
    m2 = build(folder, paths)
    job2 = stitch.stitch_jobs(m2)[0]
    Path(job2.path_for("473")).unlink()           # pretend one channel is missing
    try:
        stitch.remove_tiles(job2)
        refused = False
    except RuntimeError:
        refused = True
    check("removal is refused while a stitched image is missing", refused)
    check("and nothing was deleted", all(Path(p).exists() for p in paths.values()))
    stitch.write_job(job2)
    n = stitch.remove_tiles(job2)
    check("every tile image was removed once the stitch was complete",
          n == len(paths) and not any(Path(p).exists() for p in paths.values()),
          f"{n} removed")
    check("the Fiji tile configurations went with them",
          not list(folder.glob("TileConfiguration_ch*.txt")))
    check("the run's records and configuration stay",
          (folder / "records.jsonl").exists() and (folder / "acquisition.json").exists())
    check("the stitched images stay", all(job2.path_for(c).exists() for c in CHANS))
    check("removing again is harmless", stitch.remove_tiles(job2) == 0)

print("\n== the configuration forbids saving nothing ==")
cfg = ScanConfig(corner_a=(0.0, 0.0), corner_b=(3000.0, 0.0), fov_um=FOV,
                 channels=[ChannelSpec("385", 1, 1)], output_dir=Path("."),
                 save_tiles=False, save_stitched=False)
try:
    cfg.validate()
    rejected = False
except ValueError:
    rejected = True
check("tiles off and stitched off is rejected", rejected)
check("the choices are recorded with the run",
      "save_tiles" in ScanConfig.__dataclass_fields__ and "save_stitched" in ScanConfig.__dataclass_fields__)

print("\n== the Acquisition tab offers both, and keeps at least one ==")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
from fathomscan.gui import MainWindow  # noqa: E402

w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
check("both options exist; stitched on and tiles off by default",
      not w.chk_save_tiles.isChecked() and w.chk_save_stitched.isChecked(),
      f"tiles {w.chk_save_tiles.isChecked()} stitched {w.chk_save_stitched.isChecked()}")
w.chk_save_tiles.setChecked(True)
w.chk_save_stitched.setChecked(False)
check("stitched can be turned off once tiles are on", w.chk_save_tiles.isChecked()
      and not w.chk_save_stitched.isChecked())
w.chk_save_tiles.setChecked(False)
app.processEvents()
check("turning the last one off turns the other back on",
      w.chk_save_stitched.isChecked() and not w.chk_save_tiles.isChecked(),
      f"tiles {w.chk_save_tiles.isChecked()} stitched {w.chk_save_stitched.isChecked()}")
w.chk_save_tiles.setChecked(True)
cfg_dict = w._config_dict()
check("the choice is persisted", cfg_dict["save_tiles"] is True and cfg_dict["save_stitched"] is True)
w2 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w2._apply_config(dict(cfg_dict))
check("and restored", w2.chk_save_tiles.isChecked() and w2.chk_save_stitched.isChecked())
w2._apply_config({**cfg_dict, "save_tiles": False, "save_stitched": False})
check("a saved config with neither falls back to stitched", w2.chk_save_stitched.isChecked())
w2._apply_config({**cfg_dict, "config_version": 7, "save_tiles": True, "save_stitched": True})
check("a config from before the default changed does not carry the old default over",
      not w2.chk_save_tiles.isChecked() and w2.chk_save_stitched.isChecked())

print("\n== after a run, the stitch is written off-thread and the viewer told ==")
with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp) / "scan_y"
    folder.mkdir()
    paths = make_run(folder)
    w.mosaic = build(folder, paths)
    w._view_mode = "mosaic"
    w.chk_save_tiles.setChecked(True)
    w.chk_save_stitched.setChecked(True)
    w._start_stitching(delete_tiles=True)
    deadline = time.time() + 120
    while w._stitcher is not None and time.time() < deadline:
        app.processEvents()
        time.sleep(0.02)
    check("the stitch worker finished", w._stitcher is None)
    check("the mosaic now points at the stitched images",
          [s.channel for s in w.mosaic.stitched] == CHANS,
          str([s.channel for s in w.mosaic.stitched]))
    check("the files are there", all((folder / f"stitched_ch{c}.tif").exists() for c in CHANS))
    check("the tiles were removed, as asked", not any(Path(p).exists() for p in paths.values()))
    check("the status bar says so", "Stitched images written" in w.statusBar().currentMessage(),
          w.statusBar().currentMessage())
w.close()
w2.close()

print("\n== the tile step is the stage step in camera pixels, at any mosaic scale ==")
# A tile spans a FRACTIONAL number of mosaic px. kx built on the rounded slot
# (tile_px) scaled every tile step by the rounding: -0.23% in X and +0.44% in
# Y on scan_20260929_160445 (99 x 72 for 98.77 x 72.32), 4-6 px of doubled
# seam per step at full resolution - beyond what the seam warp may bend.
with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp) / "scan_slide"
    folder.mkdir()
    paths = make_run(folder)
    m = build(folder, paths, rotation=0.0)
    job = stitch.stitch_jobs(m)[0]
    twf, thf = m.tile_pxf()
    tw, th = m.tile_px()
    check("the fixture's tile is really fractional (else this proves nothing)",
          abs(twf - tw) > 0.05 and abs(thf - th) > 0.05, f"{twf:.3f} x {thf:.3f}")
    lefts = sorted({t.left for t in job.plan.tiles})
    tops = sorted({t.top for t in job.plan.tiles})
    step_x = (lefts[1] - lefts[0]) * job.kx
    step_y = (tops[1] - tops[0]) * job.ky
    want_x = STEP_UM[0] * SRC_W / FOV[0]
    want_y = STEP_UM[1] * SRC_H / FOV[1]
    check("X step in output px = stage step / camera pixel",
          abs(step_x - want_x) < 0.01, f"{step_x:.3f} vs {want_x:.3f}")
    check("Y step in output px = stage step / camera pixel",
          abs(step_y - want_y) < 0.01, f"{step_y:.3f} vs {want_y:.3f}")

print("== a wide scan's bands read every frame once (stitch.band_cache) ==")
# A row of 40 fields x 3 channels is 120 frames - more than the fixed 72 the
# writer used to keep, which on a 20x row of 33 fields re-read every frame for
# every band (2026-10-08). Frames ~1,000 rows tall, as at 20x, so one 512-row
# band touches one or two rows of fields.
with tempfile.TemporaryDirectory() as tmp:
    run = Path(tmp) / "wide"
    run.mkdir()
    WCOLS, WROWS, WW, WH = 40, 3, 48, 1000
    wfov = (float(WW), float(WH))                    # 1 um per frame pixel
    wpos = [(c * WW * 0.9, r * WH * 0.9) for r in range(WROWS) for c in range(WCOLS)]
    wch = ["385", "473", "568"]
    m = Mosaic(wpos, wfov, wch, align=False, flatten=False, blend=True, flip_x=False, flip_y=True)
    wrng = np.random.default_rng(8)
    for i, (x, y) in enumerate(wpos):
        for ch in wch:
            p = run / f"r{i // WCOLS:03d}_c{i % WCOLS:03d}_ch{ch}.tif"
            fr = wrng.integers(1000, 3000, size=(WH, WW), dtype=np.uint16)
            tifffile.imwrite(str(p), fr)
            m.add(ch, x, y, m.thumbnail(fr), source=str(p))
    m.flush()
    job = stitch.stitch_jobs(m)[0]
    width, height = job.size
    frames, nbytes = stitch.band_cache(job, 1)
    check("the cache holds two rows of fields across the image",
          frames >= 2 * WCOLS * len(wch), f"{frames} frames")

    def read_count(renderer):
        for y in sorted(range(0, height, stitch.BAND_ROWS), reverse=True):   # the scan fills it from the bottom
            rows = min(stitch.BAND_ROWS, height - y)
            renderer.render_planes(job.plan, job.x0, job.y0 + y / job.ky, job.x1,
                                   job.y0 + (y + rows) / job.ky, width, rows, wch)
        return renderer.loads
    n_frames = WCOLS * WROWS * len(wch)
    sized = read_count(DetailRenderer(cache_size=frames, cache_bytes=nbytes))
    fixed = read_count(DetailRenderer(cache_size=72, cache_bytes=576 * 1024 * 1024))
    check("every frame read once with it", sized == n_frames, f"{sized} reads of {n_frames} frames")
    check("the fixed 72-frame cache re-read them (what it replaces)", fixed > n_frames,
          f"{fixed} reads of {n_frames} frames")
    nm = Mosaic(wpos[:3], wfov, wch, align=False, flatten=False, blend=True, flip_x=False, flip_y=True)
    for i, (x, y) in enumerate(wpos[:3]):
        for ch in wch:
            nm.add(ch, x, y, nm.thumbnail(np.zeros((WH, WW), np.uint16)),
                   source=str(run / f"r000_c{i:03d}_ch{ch}.tif"))
    nm.flush()
    check("a narrow scan keeps the fixed defaults",
          stitch.band_cache(stitch.stitch_jobs(nm)[0], 1) == (72, 576 * 1024 * 1024),
          str(stitch.band_cache(stitch.stitch_jobs(nm)[0], 1)))

print("== a sparse output reads back what was written, zeros elsewhere (stitch.make_sparse) ==")
with tempfile.TemporaryDirectory() as tmp:
    sp = Path(tmp) / "sparse.tif"
    img = tifffile.memmap(str(sp), shape=(3000, 800), dtype=np.uint16, bigtiff=True)
    marked = stitch.make_sparse(sp)
    if sys.platform == "win32":
        check("marked sparse on Windows", marked)
    patch = np.arange(512 * 800, dtype=np.uint16).reshape(512, 800)
    img[2400:2912, :] = patch                            # a bottom band first, as a streamed write does
    stitch.flush_rows(img, 2400, 512)
    del img
    back = tifffile.imread(str(sp))
    check("the written band reads back exactly", np.array_equal(back[2400:2912], patch))
    check("the rows never written read as zeros", not back[:2400].any() and not back[2912:].any())

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All stitch checks passed.")
