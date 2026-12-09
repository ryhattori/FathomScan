"""An exposure box only retimes the preview when its own lamp is the lit one.

The strip above the image carries an intensity and an exposure box per
wavelength. The intensity box has always checked that its row's lamp is the
one held on before touching the hardware; the exposure box did not, so editing
the exposure of a DARK channel changed the live camera exposure anyway. The
picture on screen then belonged to one channel and its exposure to another,
which reads as the preview mysteriously darkening while you edit a row you are
not looking at.

Both boxes still write their value into the channel table either way - that is
the setting a scan uses, and it is edited whether or not a lamp is on. Only
the immediate hardware write is gated.

    python tests/test_strip_exposure.py
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Before any MainWindow: keeps the test off the real
# settings.ini and calibration.json.
import _isolate  # noqa: F401,E402

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))

from fathomscan.gui import CH_EXPOSURE, MainWindow  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}"
          + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


class FakeInfo:
    """Enough for the summary's field-of-view sanity check to run."""
    width = 4096
    height = 3000
    gain_db = 0.0
    sensor_px_um = 3.45


class FakeCamera:
    """Records what the window asks of it, and nothing else."""

    def __init__(self):
        self.info = FakeInfo()
        self.exposure_us = 0.0
        self.calls = 0

    def set_exposure(self, value):
        self.exposure_us = float(value)
        self.calls += 1


app = QApplication.instance() or QApplication([])
w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w.sections["acquisition"].set_expanded(True)
app.processEvents()

# A preview that is running, without any hardware behind it.
w.camera = FakeCamera()
w.live = object()

lit, dark = 0, 1
w._led_buttons[lit].setChecked(True)
w._led_buttons[dark].setChecked(False)

print("Editing a DARK channel's exposure leaves the preview alone")
w.camera.exposure_us = 111_000.0
w.camera.calls = 0
w._on_led_exposure(dark, 222_000.0)
check("the camera was not retimed",
      w.camera.exposure_us == 111_000.0 and w.camera.calls == 0,
      f"exposure now {w.camera.exposure_us}, {w.camera.calls} call(s)")
check("but the table took the new value",
      float(w.tbl.cellWidget(dark, CH_EXPOSURE).value()) == 222_000.0,
      str(w.tbl.cellWidget(dark, CH_EXPOSURE).value()))

print()
print("Editing the LIT channel's exposure still retimes it at once")
w._on_led_exposure(lit, 333_000.0)
check("the camera followed",
      w.camera.exposure_us == 333_000.0,
      f"exposure is {w.camera.exposure_us}")
check("and the table agrees",
      float(w.tbl.cellWidget(lit, CH_EXPOSURE).value()) == 333_000.0,
      str(w.tbl.cellWidget(lit, CH_EXPOSURE).value()))

print()
print("With no lamp lit, nothing is retimed")
w._led_buttons[lit].setChecked(False)
w.camera.calls = 0
w._on_led_exposure(lit, 444_000.0)
check("the camera was left alone", w.camera.calls == 0,
      f"{w.camera.calls} call(s)")
check("the table still followed",
      float(w.tbl.cellWidget(lit, CH_EXPOSURE).value()) == 444_000.0,
      str(w.tbl.cellWidget(lit, CH_EXPOSURE).value()))

w.camera = None
w.live = None
w.close()

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All strip exposure checks passed.")
