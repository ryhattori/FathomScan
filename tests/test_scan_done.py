"""The end of a scan must always reach the stitch.

On 2026-08-23 a scan completed ("timing learned" logged) and then nothing:
no seam-scout line, no stitch, no Scan-complete dialog - an exception was
escaping _on_scan_done into the Qt event loop, visible only on the console.
This drives the REAL _on_scan_done on a real window, mosaic and tiles, and
requires the stitched images to appear.

    python tests/test_scan_done.py
"""

import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Before any MainWindow: keeps the test off the real
# settings.ini and calibration.json.
import _isolate  # noqa: F401,E402

import numpy as np  # noqa: E402
import tifffile  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))

from fathomscan.acquisition import RunSummary  # noqa: E402
from fathomscan.gui import MainWindow, SeamScout  # noqa: E402
from fathomscan.mosaic import Mosaic  # noqa: E402
from fathomscan.seamwarp import SeamWarpStore  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}"
          + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


app = QApplication.instance() or QApplication([])
# auto_camera/auto_stage OFF: a test that opens the real camera and
# COM3 fights the running application for them. Three of mine did,
# on 2026-08-24, and froze the user's session mid-experiment.
w = MainWindow(restore=False, auto_camera=False,
                auto_stage=False)

tmp = Path(tempfile.mkdtemp(prefix="fathomscan_scan_done_"))
run = tmp / "area1"
run.mkdir()
(run / "records.jsonl").write_text("")

rng = np.random.default_rng(2)
FOV = (1200.0, 900.0)
POS = [(x * 1000.0, y * 750.0) for y in range(2) for x in range(3)]
m = Mosaic(POS, FOV, ["385"], align=False, flatten=False, blend=True)
for i, (x, y) in enumerate(POS):
    full = (2000 + 500 * rng.standard_normal((450, 600))).astype(np.uint16)
    src = run / f"r{i // 3:03d}_c{i % 3:03d}_ch385.tif"
    tifffile.imwrite(src, full)
    m.add("385", x, y, full[::4, ::4].copy(), source=str(src))
m.flush()
w.mosaic = m
w.chk_save_stitched.setChecked(True)
w.chk_save_tiles.setChecked(True)
w.chk_align.setChecked(False)          # no geometry worker on synthetic tiles

# A live scout, as a real scan leaves behind.
w._seam_store = SeamWarpStore()
w._seam_scout = SeamScout(w._seam_store, m.tile_px(), 0.0,
                          m.blend_ramps_px(m.tile_px()[::-1]),
                          scale=1.0, um_per_out_px=2.0)
w._seam_scout.start()

print("== arming the streaming stitch against a REAL grid ==")
# The first version of _arm_stream unpacked the grid as tuples; a grid
# yields Tile objects, so it raised "'Tile' object is not subscriptable" and
# every scan quietly fell back to stitching at the end (2026-08-24). The
# machinery was tested, the wiring was not.
from fathomscan.tiling import compute_grid  # noqa: E402


class _Chan:
    name = "385"


class _Cfg:
    def active_channels(self):
        return [_Chan()]


class _Acq:
    def __init__(self, grid):
        self.grid = grid


grid = compute_grid((0.0, 0.0), (3000.0, 2000.0), FOV, 0.15, True)
m.set_reference_profile("385", np.ones((32, 40), np.float32))
w._seam_store = SeamWarpStore()
w.chk_save_stitched.setChecked(True)
w._arm_stream([_Acq(grid)], m, _Cfg())
check("a real grid arms the streaming writer", len(w._streams) == 1,
      f"{len(w._streams)} stream(s)")
if w._streams:
    check("it planned one corner per field",
          len(w._streams[0]["corners"]) == len(grid),
          f"{len(w._streams[0]['corners'])} of {len(grid)}")
    check("the corners are real coordinates",
          all(np.isfinite(c).all() for c in w._streams[0]["corners"]))
# Two regions must arm two independent writers.
w._arm_stream([_Acq(grid), _Acq(grid)], m, _Cfg())
check("two regions arm two writers", len(w._streams) == 2,
      f"{len(w._streams)} stream(s)")
# With flat-fielding ON and no stored reference the profile would still be
# being learned while bands are written, so it must refuse rather than guess.
m.set_reference_profile("385", None)
m.set_flatten(True)
w._arm_stream([_Acq(grid)], m, _Cfg())
check("flat-fielding without a stored reference means no streaming",
      not w._streams, f"{len(w._streams)} stream(s)")
# With flat-fielding off there is no profile to drift, so streaming is fine.
m.set_flatten(False)
w._arm_stream([_Acq(grid)], m, _Cfg())
check("no flat-fielding at all still streams", len(w._streams) == 1)
w._streams = []

print("")
print("== every field reaches the writer, not just the first ==")
# 2026-08-24: _stream_first_tile stored the run folder as a Path while
# _stream_for compared it against a str, so from the SECOND field on nothing
# matched and the stitched file held one tile and 224 empty bands. The gate
# was well tested; the routing into it was not. This drives the real
# _stream_tile, which is where the mismatch lived.
w._streams = []
w._streamed_folders = set()
w._stream_unrouted = 0
probe = tmp / "stream_probe"          # its own folder: this writes tiles
probe.mkdir(exist_ok=True)
m.set_flatten(False)
w._arm_stream([_Acq(grid)], m, _Cfg())
routed = w._streams[0]["gate"] if w._streams else None
sent = 0
for _t in grid:
    _src = str(probe / ("r%03d_c%03d_ch385.tif" % (_t.row, _t.col)))
    if not Path(_src).exists():
        tifffile.imwrite(_src, np.full((45, 60), 1200, np.uint16))
    w._stream_tile("385", _t.x_um, _t.y_um, _src)
    sent += 1
check("every field routed to the writer",
      routed is not None and len(routed.tiles()) == sent,
      "%d of %d" % (0 if routed is None else len(routed.tiles()), sent))
check("none went unrouted", w._stream_unrouted == 0,
      "%d unrouted" % w._stream_unrouted)
if w._streams and w._streams[0].get("worker") is not None:
    w._streams[0]["gate"].abort()
    w._streams[0]["worker"].abort()
    w._streams[0]["worker"].wait(3000)
w._streams = []
w._streamed_folders = set()

print("\n== the end of a scan reaches the stitch ==")
summary = RunSummary(output_dir=str(run))
summary.n_tiles = len(POS)
summary.n_images = len(POS)
summary.elapsed_s = 12.0

print("== _on_scan_done runs to completion ==")
# The clock a real Start would have set: the total must come out of the
# REAL end-of-scan path, once the real writer has finished.
w._scan_clock_start(1)
try:
    w._on_scan_done(summary)
    check("no exception escaped _on_scan_done", True)
except Exception as exc:  # noqa: BLE001
    import traceback
    traceback.print_exc()
    check("no exception escaped _on_scan_done", False, f"{type(exc).__name__}: {exc}")

check("the seam scout was stopped and cleared",
      getattr(w, "_seam_scout", "unset") is None)
check("a stitch worker was started", w._stitcher is not None)

deadline = time.monotonic() + 60
while w._stitcher is not None and time.monotonic() < deadline:
    app.processEvents()
    time.sleep(0.02)
check("the stitch finished", w._stitcher is None)
app.processEvents()
check("the scan clock stopped when the stitch finished",
      w._scan_t0 is None and not w._scan_clock.isActive())
check("and shows the total, scan + stitch",
      "took" in w.chip_scan.text() and "+ stitch" in w.chip_scan.text(),
      w.chip_scan.text())
stitched = run / "stitched_ch385.tif"
check("stitched_ch385.tif exists", stitched.exists())
if stitched.exists():
    img = tifffile.imread(stitched)
    check("it has real content", float(img.std()) > 50, f"std {img.std():.1f}")
check("the tiles were kept, as configured",
      len(list(run.glob("r0*_ch385.tif"))) == len(POS))

w.close()
for f in sorted(tmp.rglob("*"), reverse=True):
    try:
        f.unlink()
    except (IsADirectoryError, PermissionError, OSError):
        pass

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All scan-done checks passed.")
