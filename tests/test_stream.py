"""Writing the stitch during a scan must change WHEN, never WHAT.

A streamed write and an end-of-scan write of the same fields have to agree
pixel for pixel; the whole point of the design (fixed canvas from the
planned grid, lattice placement, a stored lamp reference, seam knots
measured identically either way) is that they can. This drives both paths
over the same synthetic run and compares the files.

    python tests/test_stream.py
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
from scipy.ndimage import gaussian_filter  # noqa: E402

from fathomscan.detail import TilePlacement, plan_from_mosaic  # noqa: E402
from fathomscan.mosaic import Mosaic  # noqa: E402
from fathomscan.seamwarp import SeamWarpStore  # noqa: E402
from fathomscan.stitch import (StitchJob, frame_shape, stitch_jobs,  # noqa: E402
                               write_job)
from fathomscan.stream import BandGate, canvas_rect, planned_corners  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}"
          + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


TMP = Path(tempfile.mkdtemp(prefix="fathomscan_stream_"))
RUN = TMP / "area1"
RUN.mkdir()

# A 4 x 3 grid of overlapping fields cut from one texture, so the seams hold
# real shared structure and the warp measurement has something to do.
FW, FH = 320, 240
STEP_X, STEP_Y = 260, 190
COLS, ROWS = 4, 3
rng = np.random.default_rng(11)
big = gaussian_filter(rng.normal(0, 1, (STEP_Y * ROWS + FH, STEP_X * COLS + FW)), 2.0)
big += 0.4 * gaussian_filter(rng.normal(0, 1, big.shape), 0.7)
tex = (4000 + 1200 * big / big.std())

FOV = (640.0, 480.0)             # um; 2 um per frame pixel
UM_PX = FOV[0] / FW
positions, sources = [], []
for r in range(ROWS):
    order = range(COLS) if r % 2 == 0 else reversed(range(COLS))
    for c in order:
        x_um = c * STEP_X * UM_PX
        y_um = r * STEP_Y * UM_PX
        frame = tex[r * STEP_Y:r * STEP_Y + FH, c * STEP_X:c * STEP_X + FW]
        path = RUN / f"r{r:03d}_c{c:03d}_ch385.tif"
        tifffile.imwrite(path, np.clip(frame, 0, 65535).astype(np.uint16))
        positions.append((x_um, y_um))
        sources.append(str(path))

REFERENCE = np.clip(1.0 - 0.25 * gaussian_filter(
    np.pad(np.ones((FH // 2, FW // 2)), ((FH // 4, FH // 4), (FW // 4, FW // 4))),
    40.0), 0.3, 1.4).astype(np.float32)


def build_mosaic():
    m = Mosaic(positions, FOV, ["385"], align=False, flatten=True, blend=True,
               flip_x=False, flip_y=True)
    m.set_reference_profile("385", REFERENCE)
    return m


print("== the planned canvas equals the one the fields produce ==")
m_all = build_mosaic()
for (x, y), src in zip(positions, sources):
    m_all.add("385", x, y, m_all.thumbnail(tifffile.imread(src)), source=src)
m_all.flush()
job_after = stitch_jobs(m_all)[0]
# The claim under test is that writing band-by-band DURING a scan gives the
# same pixels as writing after it. Field levelling exists only in the
# end-of-scan path (it needs the finished run), so both sides are written
# without it - otherwise this would be comparing two different pictures.
job_after.equalise = False
corners = planned_corners(m_all, positions)
fh, fw = frame_shape(sources[0])
# The EXACT tile extent, as the GUI passes it (Mosaic.tile_pxf): the rounded
# one scaled the streamed canvas against the end-of-scan one.
x0, y0, x1, y1, kx, ky, width, height = canvas_rect(corners, m_all.tile_pxf(),
                                                   (fh, fw))
check("width and height match the end-of-scan job",
      (width, height) == job_after.size,
      f"planned {(width, height)} vs {job_after.size}")
check("origin matches", abs(x0 - job_after.x0) < 1e-6
      and abs(y0 - job_after.y0) < 1e-6, f"{x0},{y0} vs {job_after.x0},{job_after.y0}")

print("\n== end-of-scan write ==")
after_store = SeamWarpStore()
t0 = time.time()
write_job(job_after, warp_store=after_store)
plain = tifffile.imread(RUN / "stitched_ch385.tif")
(RUN / "stitched_ch385.tif").rename(RUN / "after.tif")
print(f"   wrote {plain.shape} in {time.time() - t0:.1f} s, "
      f"{len(after_store)} seam(s) measured")
check("it has content", float(plain.std()) > 50)

print("\n== streamed write, fields arriving one by one ==")
m_live = build_mosaic()
gate = BandGate(corners, m_live.tile_pxf(), n_channels=1, store=after_store)
plan = plan_from_mosaic(m_live, only_visible=False)
plan.tiles = []
plan.blend = True
ax, ay = m_live.stage_from_px(x0, y0)
bx, by = m_live.stage_from_px(x1, y1)
job_live = StitchJob(folder=RUN, plan=plan, channels=["385"], x0=x0, y0=y0,
                     x1=x1, y1=y1, kx=kx, ky=ky,
                     um_per_px=job_after.um_per_px,
                     stage_rect_um=(min(ax, bx), min(ay, by),
                                    max(ax, bx), max(ay, by)),
                     flatten=job_after.flatten)
tw, th = m_live.tile_px()


def feed():
    """The scan: place each field, then hand it to the gate."""
    for (x, y), src in zip(positions, sources):
        m_live.add("385", x, y, m_live.thumbnail(tifffile.imread(src)), source=src)
        m_live.flush()
        left, top = m_live._corner_pxf(x, y)
        entry = next((p for p in reversed(m_live._placed)
                      if p.get("source") == src), None)
        gate.arrived(gate.index_for(left, top), TilePlacement(
            channel="385", source=src, left=left, top=top,
            tile_w=tw, tile_h=th,
            sharp_scale=float(entry.get("sharp_scale", 1.0)),
            gain=float(entry.get("gain", 1.0))))
        time.sleep(0.02)
    # Long enough for the writer to finish every band while the "scan" is
    # still open: this run tests the per-band path, the next the tail's.
    time.sleep(1.0)
    gate.close()


t0 = time.time()
feeder = threading.Thread(target=feed, daemon=True)
feeder.start()
import fathomscan.stitch as _stitch  # noqa: E402
writes = []
_band_write = _stitch.BandFile.write


def _recording_write(self, y, band):
    writes.append((int(y), int(band.shape[0])))
    return _band_write(self, y, band)


_stitch.BandFile.write = _recording_write
try:
    write_job(job_live, gate=gate, warp_store=after_store)
finally:
    _stitch.BandFile.write = _band_write
feeder.join(10)
streamed = tifffile.imread(RUN / "stitched_ch385.tif")
print(f"   wrote {streamed.shape} in {time.time() - t0:.1f} s")

check("the streamed file has the same shape", streamed.shape == plain.shape,
      f"{streamed.shape} vs {plain.shape}")
if streamed.shape == plain.shape:
    diff = np.abs(streamed.astype(np.int32) - plain.astype(np.int32))
    lit = plain > 0
    check("it is pixel-identical to the end-of-scan write",
          int(diff.max()) == 0,
          f"max |diff| {int(diff.max())}, {int((diff > 0).sum())} px differ "
          f"of {lit.sum()} lit")

from fathomscan.stitch import BAND_ROWS  # noqa: E402
n_bands = -(-streamed.shape[0] // BAND_ROWS)
check("each band goes to the file as it is drawn, each once",
      sorted(y for y, _r in writes) == list(range(0, streamed.shape[0], BAND_ROWS)),
      f"{len(writes)} writes for {n_bands} band(s): {writes}")

# And without holding the interpreter lock: a write that kept it stalled the
# acquisition thread (capture 0.19 -> 0.23-0.32 s per field, 2026-10-02).
probe = _stitch.BandFile(TMP / "write_probe.tif", (16384, 8192))
probe_band = np.full((16384, 8192), 7, np.uint16)             # 256 MB to write
ticks = []
stop = threading.Event()


def ticker():
    while not stop.is_set():                 # runs whenever it may hold the lock
        ticks.append(time.perf_counter())


tk = threading.Thread(target=ticker, daemon=True)
tk.start()
t_flush = time.perf_counter()
probe.write(0, probe_band)
t_flush = time.perf_counter() - t_flush
stop.set()
tk.join(1)
probe.close()
gaps = np.diff(ticks) if len(ticks) > 1 else np.array([0.0])
check("a band's write lets other threads run while it goes out",
      t_flush < 0.03 or float(gaps.max()) < 0.5 * t_flush,
      f"write {1000 * t_flush:.0f} ms, longest gap in another thread {1000 * gaps.max():.0f} ms")
check("and what it wrote reads back", bool((tifffile.imread(TMP / "write_probe.tif")[::4096, ::4096] == 7).all()))
del probe_band

print("\n== the last bands, once the scan has ended ==")
# What the window waits for after the last field: the bands the scan's last
# row completes, then the final flush. The bands are drawn together on the
# stitch threads, each NOT flushed on its own, and the final flush goes
# through flush_rows - numpy's memmap.flush holds the interpreter lock for
# the whole write, which froze the window thread for 10-16 s at the end of
# runs on 2 Oct 2026. Pixels must not change.
from fathomscan.detail import DetailRenderer  # noqa: E402

m_tail = build_mosaic()
gate_t = BandGate(corners, m_tail.tile_pxf(), n_channels=1, store=after_store)
for (x, y), src in zip(positions, sources):
    m_tail.add("385", x, y, m_tail.thumbnail(tifffile.imread(src)), source=src)
    m_tail.flush()
    left, top = m_tail._corner_pxf(x, y)
    entry = next((p for p in reversed(m_tail._placed) if p.get("source") == src), None)
    gate_t.arrived(gate_t.index_for(left, top), TilePlacement(       # as the GUI hands them over
        channel="385", source=src, left=left, top=top, tile_w=tw, tile_h=th,
        sharp_scale=float(entry.get("sharp_scale", 1.0)), gain=float(entry.get("gain", 1.0))))
gate_t.close()                       # before the write starts: every band is the tail's
check("closing the gate records when the scan ended", gate_t.closed_at is not None)
plan_t = plan_from_mosaic(m_tail, only_visible=False)
plan_t.tiles = []
plan_t.blend = True
job_tail = StitchJob(folder=RUN, plan=plan_t, channels=["385"], x0=x0, y0=y0,
                     x1=x1, y1=y1, kx=kx, ky=ky, um_per_px=job_after.um_per_px,
                     stage_rect_um=job_live.stage_rect_um, flatten=job_after.flatten)

writes, mm_flushes, render_threads = [], [], set()
_mm_flush = np.memmap.flush
_render = DetailRenderer.render_planes


def _counting_render(self, *a, **k):
    render_threads.add(threading.current_thread().name)
    return _render(self, *a, **k)


_stitch.BandFile.write = _recording_write
np.memmap.flush = lambda self: (mm_flushes.append(1), _mm_flush(self))[1]
DetailRenderer.render_planes = _counting_render
try:
    write_job(job_tail, gate=gate_t, warp_store=after_store, tail_workers=4)
    tail = tifffile.imread(RUN / "stitched_ch385.tif")
    (RUN / "stitched_ch385.tif").unlink()
    tail_writes, tail_mm, tail_threads = list(writes), list(mm_flushes), set(render_threads)
    writes.clear()
    mm_flushes.clear()
    write_job(job_after, warp_store=after_store, workers=2)
    after_writes, after_mm = list(writes), list(mm_flushes)
finally:
    _stitch.BandFile.write = _band_write
    np.memmap.flush = _mm_flush
    DetailRenderer.render_planes = _render
check("the last bands match the end-of-scan write pixel for pixel",
      tail.shape == plain.shape and np.array_equal(tail, plain),
      f"shape {tail.shape} vs {plain.shape}, max |diff| "
      f"{int(np.abs(tail.astype(np.int32) - plain.astype(np.int32)).max()) if tail.shape == plain.shape else '-'}")
check("they are drawn on the stitch threads together, not one after another on the writer's",
      tail_threads and all(n.startswith("zs-stitch") for n in tail_threads), str(sorted(tail_threads)))
check("each of them is written once",
      sorted(y for y, _r in tail_writes) == list(range(0, tail.shape[0], BAND_ROWS)), str(tail_writes))
check("nothing goes through numpy's memmap.flush, which holds the interpreter lock",
      not tail_mm and not after_mm, f"{len(tail_mm) + len(after_mm)} memmap.flush call(s)")
check("an end-of-scan write writes each band once too",
      sorted(y for y, _r in after_writes) == list(range(0, plain.shape[0], BAND_ROWS)), str(after_writes))

print("\n== the scan ending while bands are still to draw ==")
# The usual end: some bands written while the scan ran, the rest - those the
# last row of fields completes - drawn together after it. Smaller bands give
# this little canvas several, and the "scan" ends as the first goes to disk.
m_mix = build_mosaic()
gate_m = BandGate(corners, m_mix.tile_pxf(), n_channels=1, store=after_store)
for (x, y), src in zip(positions, sources):
    m_mix.add("385", x, y, m_mix.thumbnail(tifffile.imread(src)), source=src)
    m_mix.flush()
    left, top = m_mix._corner_pxf(x, y)
    entry = next((p for p in reversed(m_mix._placed) if p.get("source") == src), None)
    gate_m.arrived(gate_m.index_for(left, top), TilePlacement(
        channel="385", source=src, left=left, top=top, tile_w=tw, tile_h=th,
        sharp_scale=float(entry.get("sharp_scale", 1.0)), gain=float(entry.get("gain", 1.0))))
plan_m = plan_from_mosaic(m_mix, only_visible=False)
plan_m.tiles = []
plan_m.blend = True
job_mix = StitchJob(folder=RUN, plan=plan_m, channels=["385"], x0=x0, y0=y0, x1=x1, y1=y1, kx=kx, ky=ky,
                    um_per_px=job_after.um_per_px, stage_rect_um=job_live.stage_rect_um,
                    flatten=job_after.flatten)
SMALL = 128
by_thread = []


def _closing_write(self, y, band):
    writes.append((int(y), int(band.shape[0])))
    gate_m.close()
    return _band_write(self, y, band)


def _noting_render(self, *a, **k):
    by_thread.append(threading.current_thread().name)
    return _render(self, *a, **k)


writes.clear()
_band_rows = _stitch.BAND_ROWS
_stitch.BAND_ROWS = SMALL
_stitch.BandFile.write = _closing_write
DetailRenderer.render_planes = _noting_render
try:
    write_job(job_mix, gate=gate_m, warp_store=after_store, tail_workers=3)
    mixed = tifffile.imread(RUN / "stitched_ch385.tif")
    (RUN / "stitched_ch385.tif").unlink()
finally:
    _stitch.BAND_ROWS = _band_rows
    _stitch.BandFile.write = _band_write
    DetailRenderer.render_planes = _render
live = [n for n in by_thread if not n.startswith("zs-stitch")]
together = [n for n in by_thread if n.startswith("zs-stitch")]
check("ending mid-write: the band before drawn on its own, the rest together",
      len(live) == 1 and len(together) == -(-plain.shape[0] // SMALL) - 1,
      f"{len(live)} on their own, {len(together)} together")
check("and the picture is the same, pixel for pixel",
      mixed.shape == plain.shape and np.array_equal(mixed, plain),
      f"max |diff| {int(np.abs(mixed.astype(np.int32) - plain.astype(np.int32)).max()) if mixed.shape == plain.shape else '-'}")
check("every band went to the file once, the one before first",
      writes and writes[0][1] <= SMALL
      and sorted(y for y, _r in writes) == list(range(0, plain.shape[0], SMALL)), str(writes))

print("\n== the gate follows the scan, not the canvas ==")
g2 = BandGate(corners, (tw, th), n_channels=1)
first_rank = g2.rank(y0, y0 + 2)
last_rank = g2.rank(y1 - 2, y1)
check("the band the scan finishes first is ranked first",
      first_rank != last_rank and min(first_rank, last_rank) >= 0,
      f"top {first_rank}, bottom {last_rank}")
check("a band with no fields is ranked ahead of everything",
      g2.rank(y1 + 500, y1 + 600) == -1)

g3 = BandGate(corners, (tw, th), n_channels=1)
done = []
waiter = threading.Thread(target=lambda: done.append(g3.wait_for(y0, y0 + 2)),
                          daemon=True)
waiter.start()
time.sleep(0.2)
check("a band waits while its fields are missing", not done)
g3.close()
waiter.join(5)
check("closing the gate releases it", done == [True], str(done))

g4 = BandGate(corners, (tw, th), n_channels=1)
g4.abort()
check("an aborted gate refuses to write", g4.wait_for(y0, y0 + 2) is False)

print("")
print("== the stored frame tilt reaches a streamed write ==")
# The tilt is a stored constant, not something solved from a finished run,
# which is the whole reason it can apply to a file written DURING the scan.
from fathomscan.stitch import seam_tilt, tilted_profiles  # noqa: E402

flat = {"385": np.ones((th, tw), np.float32)}
tilted = tilted_profiles(flat, (tw, th), (STEP_X, STEP_Y), {"x": 1.02})
prof = tilted["385"]
check("the tilt slopes across the frame and averages to 1",
      prof[:, -1].mean() > prof[:, 0].mean()
      and abs(float(prof.mean()) - 1.0) < 1e-3,
      "left %.4f right %.4f mean %.4f" % (prof[:, 0].mean(),
                                          prof[:, -1].mean(), prof.mean()))
check("no tilt leaves the profile untouched",
      np.array_equal(tilted_profiles(flat, (tw, th), (STEP_X, STEP_Y),
                                     {})["385"], flat["385"]))
check("a missing profile stays missing",
      tilted_profiles({"385": None}, (tw, th), (STEP_X, STEP_Y),
                      {"x": 1.02})["385"] is None)
_r = {("a", "b"): 1.02, ("b", "c"): 1.03, ("c", "d"): 1.01}
check("too few seams measure no tilt",
      seam_tilt(_r, {k: "x" for k in _r}) is None)
_many = {("f%d" % i, "f%d" % (i + 1)): 1.02 for i in range(30)}
check("enough seams give the median",
      abs(seam_tilt(_many, {k: "x" for k in _many})["x"] - 1.02) < 1e-6)

print("\n== two regions each get their own gate ==")
# Regions are scanned one after another and written to separate files, so a
# field must reach its own region's gate and nobody else's.
half = len(corners) // 2
g_a = BandGate(corners[:half], (tw, th), n_channels=1)
g_b = BandGate(corners[half:], (tw, th), n_channels=1)
check("a field of region A is unknown to region B",
      g_a.index_for(*corners[0]) == 0 and g_b.index_for(*corners[0]) is None)
check("a field of region B is unknown to region A",
      g_b.index_for(*corners[half]) == 0
      and g_a.index_for(*corners[half]) is None)
# Region A finishing does not wait on region B: its bands only ever ask for
# its own fields.
for i, c in enumerate(corners[:half]):
    g_a.arrived(i, TilePlacement(channel="385", source=sources[i],
                                 left=c[0], top=c[1], tile_w=tw, tile_h=th))
a_tops = [t for _, t in corners[:half]]
check("region A's bands are ready while region B has nothing",
      g_a.wait_for(min(a_tops), min(a_tops) + 2) is True
      and len(g_b.tiles()) == 0)

for f in sorted(TMP.rglob("*"), reverse=True):
    try:
        f.unlink()
    except (IsADirectoryError, PermissionError, OSError):
        pass

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All streaming-stitch checks passed.")
