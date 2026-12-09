"""Usability faults found on 2026-09-30, each pinned so it stays fixed.

1. A camera-wide gain box read 3 dB while every saved image was taken at the
   channels' 0 dB, and "Take dark reference" filed a 3 dB map no scan used.
   Now one gain per channel: kept across a stage connect and a restart, and
   one dark reference per gain the channels use.
2. The calibration panel described the objective the window opened with
   (5x), not the one restored from the settings (4x).
3. Every connect told the user to redo three calibrations, because the HL04
   forgets the magnification it is sent and the app puts it back.
4. Exposures were typed and read in microseconds ("15000.00 us").
5. The illumination panel explained only the uniform-slide route, not the
   walk that cannot mistake the specimen for the lamp.

    python tests/test_gui_usability.py
"""

import logging
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))

from fathomscan.gui import CH_EXPOSURE, CH_GAIN, CH_HEADERS, MainWindow  # noqa: E402
from fathomscan.hardware import LedInfo  # noqa: E402
from fathomscan.widgets import MsSpinBox  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


app = QApplication.instance() or QApplication([])


def window():
    return MainWindow(restore=False, auto_camera=False, auto_stage=False)


def gains(w):
    return [c.gain_db for c in w._read_channels()]


print("== 1. one gain per channel, and nothing camera-wide ==")
w = window()
check("there is no camera-wide gain box", not hasattr(w, "gain_spin"))
w._table_spin(2, CH_GAIN).setValue(12.0)
w._populate_channels([LedInfo(channel=1, peak_nm=385.0),
                      LedInfo(channel=2, peak_nm=473.0),
                      LedInfo(channel=3, peak_nm=568.0)], 1)
check("a stage connect keeps each channel's gain", gains(w) == [0.0, 0.0, 12.0],
      str(gains(w)))
w2 = window()
w2._apply_config(w._config_dict())
check("and so does a restart", gains(w2) == [0.0, 0.0, 12.0], str(gains(w2)))
w2.close()


class StubCamera:
    """What the dark capture asks of a camera, recording the gains."""

    def __init__(self):
        self.configured = []

    def configure(self, exposure_us=0.0, gain_db=0.0, pixel_format="Mono16",
                  trigger=None, trigger_line="Line0"):
        self.configured.append((float(exposure_us), float(gain_db)))

    def set_binning(self, factor):
        pass

    def start(self):
        pass

    def stop(self):
        pass

    def grab(self, timeout_ms=10_000, software_trigger=True):
        return np.full((60, 80), 16.0, np.float32)


refs = Path(tempfile.mkdtemp(prefix="fathomscan_usability_"))
w.camera = StubCamera()
w._flat_ref_dir = lambda: refs
w._take_dark_reference()
deadline = time.monotonic() + 30
while w._tasks and time.monotonic() < deadline:
    app.processEvents()
    time.sleep(0.02)
app.processEvents()
check("the dark capture runs at the gains the channels use",
      sorted({g for _e, g in w.camera.configured}) == [0.0, 12.0],
      str(w.camera.configured))
check("and stores one reference per gain, where scans look them up",
      w.dark_reference_path(0.0).exists() and w.dark_reference_path(12.0).exists(),
      str(sorted(p.name for p in refs.iterdir())))
w.close()

print("\n== 2. the calibration panel describes the objective in use ==")
w = window()
cfg = w._config_dict()
cfg["objective_mag"] = 4.0
w._apply_config(cfg)
text = w.lbl_flat_ref.text()
check("after the settings restore 4x, the panel says 4x",
      w._objective_tag() == "4x" and text.startswith("<b>Objective 4x"), text[:40])

print("\n== 3. no 'redo your calibrations' at every connect ==")


class HL04:
    """Reports 5x whatever it was sent, as the real one does."""

    def __init__(self):
        self.sent = []
        self.info = type("I", (), {"x_limits_um": (0.0, 1.0),
                                   "y_limits_um": (0.0, 1.0)})()

    def objective_magnification(self):
        return 5.0

    def set_objective_magnification(self, mag):
        self.sent.append(mag)
        return f"objective 1 set to {mag:g}x"


class Catch(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


catch = Catch()
logging.getLogger().addHandler(catch)
logging.getLogger().setLevel(logging.INFO)
w.scope = HL04()
w._sync_objective_to_hl04(announce=False)
connect_lines = [ln for ln in catch.lines if "HL04" in ln or "objective" in ln]
check("a connect still puts the objective back on the HL04", w.scope.sent == [4.0],
      str(w.scope.sent))
check("but says nothing about redoing calibrations",
      not any("reference" in ln or "Check geometry" in ln for ln in connect_lines),
      str(connect_lines))
catch.lines.clear()
w._sync_objective_to_hl04()                     # the user's own edit
said = " | ".join(catch.lines)
check("a change the user makes says what that objective still needs",
      "still to do here" in said or "already calibrated" in said, said)
logging.getLogger().removeHandler(catch)
w.scope = None
w.close()

print("\n== 4. exposures in milliseconds ==")
w = window()
check("the table says ms", CH_HEADERS[CH_EXPOSURE] == "Exp. (ms)", CH_HEADERS[CH_EXPOSURE])
cell = w._table_spin(0, CH_EXPOSURE)
cell.setValue(4000.0)
check("a table exposure shows ms and holds microseconds",
      isinstance(cell, MsSpinBox) and cell.text() == "4 ms"
      and w._read_channels()[0].exposure_us == 4000.0,
      f"{type(cell).__name__} {cell.text()!r}")
w.fine_exp.setValue(15_000.0)
check("so does the focus exposure", w.fine_exp.text() == "15 ms", w.fine_exp.text())
check("and the exposures above the image",
      all(isinstance(b, MsSpinBox) for b in w._led_exposure)
      and w._led_exposure[0].text() == "4 ms",
      str([b.text() for b in w._led_exposure]))

print("\n== 5. the illumination panel leads with the uniform slide, then the walk ==")
# The uniform slide leads since 2026-10-02: on this rig the walk's references
# left each tile's top and bottom 9-25% apart, the uniform-slide routine 0.4-2%.
how = next(lb.text() for lb in w.findChildren(type(w.lbl_flat_ref))
           if "uneven field" in lb.text())
check("the text gives dark, then the uniform slide, then the walk, then storing a scan",
      how.index("Take dark reference") < how.index("Measure on a")
      < how.index("Measure illumination") < how.index("Store from this scan"), how[:120])
body = w.btn_dark_ref.parentWidget().layout()
order = [body.indexOf(b) for b in (w.btn_dark_ref, w.btn_uniform_cal, w.btn_shift_cal,
                                   w.btn_flat_ref.parentWidget())]
check("and the buttons stand in that order", order == sorted(order) and -1 not in order,
      str(order))
check("the walk says what it does", bool(w.btn_shift_cal.toolTip()))
check("so does the uniform slide", "uniform" in w.btn_uniform_cal.toolTip())
w.close()

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All usability checks passed.")
