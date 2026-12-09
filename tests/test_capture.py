"""The Capture button above the image saves what the preview is showing.

The trap this guards: the live worker EMITS an 8-bit downscaled preview and
keeps nothing else, so the obvious implementation saves the thumbnail on
screen rather than the frame. A capture has to be the full-resolution
16-bit image or it is not data.

    python tests/test_capture.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Before any MainWindow: keeps the test off the real settings.ini and
# calibration.json (tests/_isolate.py).
import _isolate  # noqa: F401,E402

import tifffile  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

WARNED = []
for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n,
            staticmethod(lambda *a, **k: (WARNED.append(a), QMessageBox.Yes)[1]))

from fathomscan.gui import LiveWorker, MainWindow  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


app = QApplication.instance() or QApplication([])
w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
out = Path(_isolate._data) / "capture-out"          # noqa: SLF001
out.mkdir(parents=True, exist_ok=True)
w.out_dir.setText(str(out))

print("== the button is there, above the image ==")
check("a Capture button exists", hasattr(w, "btn_capture"))
check("it sits in the strip above the image",
      w.btn_capture in w.illum_bar.findChildren(type(w.btn_capture)))
check("and it is disabled with no camera", not w.btn_capture.isEnabled())

print("")
print("== it follows the preview, so it can never be a button that only warns ==")


class FakeCam:
    pass


w.camera = FakeCam()
w._sync_live_buttons(running=False)
check("with the camera on but no preview, still disabled",
      not w.btn_capture.isEnabled())
w._sync_live_buttons(running=True)
check("once the preview runs, enabled", w.btn_capture.isEnabled())
w.camera = None
w._sync_live_buttons(running=True)
check("and never without a camera", not w.btn_capture.isEnabled())

print("")
print("== pressing it with nothing to save says so, and does not crash ==")
WARNED.clear()
w.btn_capture.setEnabled(True)
w._capture_frame()
check("it warns rather than writing an empty file", bool(WARNED))
check("and wrote nothing", not list(out.glob("captures/*.tif")))

print("")
print("== a capture is the FULL frame, not the preview ==")


class FakeLive:
    """Stands in for the running worker, holding one full-resolution frame."""

    def __init__(self, frame):
        self.last_full = frame


rng = np.random.default_rng(0)
full = (rng.random((3000, 4096)) * 60000).astype(np.uint16)
w.live = FakeLive(full)
w._capture_frame()
w.live = None
files = sorted(out.glob("captures/*.tif"))
check("one file was written", len(files) == 1, f"{len(files)} files")
if files:
    saved = tifffile.imread(str(files[0]))
    check("at the camera's full resolution", saved.shape == full.shape,
          f"{saved.shape} vs {full.shape}")
    check("at 16 bits, not 8", saved.dtype == np.uint16, str(saved.dtype))
    check("pixel for pixel what the worker held", np.array_equal(saved, full))
    check("named for the time and the lamp",
          files[0].name.startswith("capture_") and "_ch" in files[0].name,
          files[0].name)
    with tifffile.TiffFile(str(files[0])) as tf:
        desc = tf.pages[0].description
        tags = {t.name: t.value for t in tf.pages[0].tags}
    try:
        rec = json.loads(desc)
    except Exception:  # noqa: BLE001
        rec = {}
    check("it records what took it", {"channel", "objective", "binning"} <= set(rec),
          str(sorted(rec))[:90])
    check("and carries a pixel size so it opens with a scale",
          "XResolution" in tags, str(sorted(tags))[:90])

print("")
print("== the worker keeps the full frame, which is what makes this possible ==")
lw = LiveWorker.__new__(LiveWorker)
check("a fresh worker starts with nothing captured",
      getattr(lw, "last_full", "missing") in (None, "missing"))
src = Path(__file__).resolve().parent.parent / "fathomscan" / "gui.py"
body = src.read_text(encoding="utf-8")
i = body.index("small, stats = prepare_preview(frame)")
check("and it stores the frame BEFORE reducing it to a preview",
      "self.last_full = frame" in body[max(0, i - 200):i],
      "the full frame must be kept, not the 8-bit preview")

print("")
print(f"FINAL: {'all passed' if not FAILURES else 'FAILED: ' + ', '.join(FAILURES)}")
sys.exit(1 if FAILURES else 0)
