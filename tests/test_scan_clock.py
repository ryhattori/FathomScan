"""The scan's clock: elapsed while it runs, the total once it is all done.

Requested 2026-09-29: "The GUI should print the time since scan has
started, and print the total time it took at the end of scan." An elapsed
time already existed - inside the status MESSAGE, which the streaming
stitch's progress lines overwrote for the whole scan, and which only moved
when an image landed. So the clock is a permanent status-bar chip on its
own timer, and the total counts through the stitch the user waits for.

    python tests/test_scan_clock.py
"""

import logging
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _isolate  # noqa: F401,E402

from PySide6.QtWidgets import QApplication  # noqa: E402

from fathomscan.acquisition import Progress, RunSummary, format_duration  # noqa: E402
from fathomscan.gui import MainWindow, StitchWorker  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}"
          + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


print("== durations read as a person says them ==")
for secs, want in ((0, "0 s"), (45.4, "45 s"), (139, "2 min 19 s"),
                   (600, "10 min 00 s"), (3725, "1 h 02 min")):
    check(f"{secs} s -> {want!r}", format_duration(secs) == want,
          repr(format_duration(secs)))
check("the run summary says minutes AND seconds",
      "in 2 min 19 s" in RunSummary(output_dir=Path("."), n_tiles=108,
                                    n_images=324, elapsed_s=139.2).describe())


class _Lines(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


class _HeldStitch(StitchWorker):
    """A stitch writer that runs until released - what a real one does."""

    def __init__(self):
        super().__init__([], delete_tiles=False)
        self.release = threading.Event()

    def run(self):
        self.release.wait(10.0)


app = QApplication.instance() or QApplication([])
w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
lines = _Lines()
logging.getLogger().addHandler(lines)

print("\n== while the scan runs ==")
check("no chip before any scan", not w.chip_scan.isVisibleTo(w))
w._scan_clock_start(1)
check("the chip appears at Start", w.chip_scan.isVisibleTo(w))
check("its timer ticks by itself", w._scan_clock.isActive())
w._scan_t0 -= 83.2                       # as if 1:23 had passed
w._tick_scan_clock()
check("it shows the time since Start", "1:23 elapsed" in w.chip_scan.text(),
      w.chip_scan.text())
w._on_progress(Progress(10, 108, 30, 324, 80.0, 58.0, "r000_c009 ch385"))
w._tick_scan_clock()
check("and the estimate from the last progress", "~0:58 left" in w.chip_scan.text(),
      w.chip_scan.text())
w._scan_eta = (58.0, time.monotonic() - 20.0)
w._tick_scan_clock()
check("which counts down between fields", "~0:38 left" in w.chip_scan.text(),
      w.chip_scan.text())
w.statusBar().showMessage("Writing stitched images... band 3 of 40")
check("a status message cannot hide it", "elapsed" in w.chip_scan.text()
      and w.chip_scan.isVisibleTo(w))
w._scan_regions = 2
w._tick_scan_clock()
check("several areas: no whole-scan estimate it cannot make",
      "left" not in w.chip_scan.text(), w.chip_scan.text())
w._scan_regions = 1

print("\n== the scan ends, the stitch goes on ==")
w._scan_t0 -= 56.0                       # 2:19 in all
w._scan_clock_scanned()
check("the scan's own time is fixed at the last field",
      w._scan_took_s is not None and abs(w._scan_took_s - 139.2) < 1.0,
      str(w._scan_took_s))
held = _HeldStitch()
w._tasks.append(held)
held.start()
w._scan_clock_await_stitch()
check("the stitch writer is waited for", held in w._scan_stitch_pending)
w._scan_t0 -= 30.0
w._tick_scan_clock()
check("the chip says it is stitching now",
      "scanned in 2:19, stitching 0:30" in w.chip_scan.text(), w.chip_scan.text())
check("and nothing claims a total yet",
      not any(ln.startswith("total ") for ln in lines.lines))
held.release.set()
held.wait(3000)
w._tasks.remove(held)
w._scan_clock_stitch_done(held)
total = [ln for ln in lines.lines if ln.startswith("total ")]
check("one total, when the last writer finishes", len(total) == 1, str(total))
if total:
    check("the total covers scan and stitch",
          total[0].startswith("total 2 min 49 s from Start: scanning 2 min 19 s, "
                              "then 30 s"), total[0])
check("the chip keeps the total", w.chip_scan.text().strip().startswith(
    "Scan: took 2:49 (scan 2:19 + stitch 0:30)"), w.chip_scan.text())
check("and the timer has stopped", not w._scan_clock.isActive())
w._scan_clock_stitch_done(held)
check("a late signal adds nothing", len([ln for ln in lines.lines
                                         if ln.startswith("total ")]) == 1)

print("\n== no stitch to wait for ==")
lines.lines.clear()
w._scan_clock_start(1)
w._scan_t0 -= 65.0
w._scan_clock_scanned()
w._scan_clock_await_stitch()
check("the total is said at once",
      [ln for ln in lines.lines if ln.startswith("total ")] == ["total 1 min 05 s from Start"],
      str(lines.lines))
check("and shown", "took 1:05" in w.chip_scan.text(), w.chip_scan.text())

print("\n== what waits for the stitch runs after it, once ==")
ran = []
w._scan_clock_start(1)
w._scan_clock_scanned()
held = _HeldStitch()
w._tasks.append(held)
held.start()
w._after_scan_stitch.append(("flat refinement", lambda: ran.append("flat")))
w._after_scan_stitch.append(("auto-rotation", lambda: ran.append("rotation")))
w._scan_clock_await_stitch()
check("nothing runs while the stitch is being written", ran == [], str(ran))
held.release.set()
held.wait(3000)
w._tasks.remove(held)
w._scan_clock_stitch_done(held)
check("both run, in order, when it is written", ran == ["flat", "rotation"],
      str(ran))
w._scan_clock_stitch_done(held)
check("and never twice", ran == ["flat", "rotation"], str(ran))
ran.clear()
w._after_scan_stitch.append(("flat refinement", lambda: ran.append("flat")))
w._scan_clock_start(1)
check("a new scan drops what the last one's stitch never reached",
      ran == [] and w._after_scan_stitch == [], str(ran))
w._scan_clock_failed()
w._after_scan_stitch.append(("boom", lambda: 1 / 0))
w._after_scan_stitch.append(("after", lambda: ran.append("after")))
w._scan_clock_await_stitch()
check("one failing step does not stop the next", ran == ["after"], str(ran))

print("\n== a scan that fails ==")
w._scan_clock_start(1)
w._scan_t0 -= 12.0
w._scan_clock_failed()
check("the chip says how long it ran before failing",
      "failed after 0:12" in w.chip_scan.text(), w.chip_scan.text())
check("and stops", not w._scan_clock.isActive() and w._scan_t0 is None)

logging.getLogger().removeHandler(lines)
w.close()
print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All scan-clock checks passed.")
