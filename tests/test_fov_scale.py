"""fov_scale: survives the app's own writes, lives in calibration.json.

Two eras of bug behind this file. First (2026-08-21): _reset_fov_scale hung
off valueChanged, which fires for setValue() as well as typing, so the field
computed from the camera at every connect looked like a hand edit and threw
the measured scale away - every scan ever run had stitched at nominal scale.
Second (2026-08-22, release review): the measured value itself was a CODE
CONSTANT from one development rig, silently wrong on any other machine. It
now lives per objective in calibration.json; absent means UNCALIBRATED
(scale 1.0, said out loud), and a legacy config migrates in once.

    python tests/test_fov_scale.py
"""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings and data, never real

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))

from fathomscan.gui import FOV_SCALE_Y_RATIO, MainWindow  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


app = QApplication.instance() or QApplication([])
w = MainWindow(restore=False, auto_camera=False, auto_stage=False)

print("== a fresh machine is uncalibrated, and says so ==")
w._load_objective_calibration()
check("scale starts at 1.0, not a development-rig constant",
      w._fov_scale == 1.0, str(w._fov_scale))
check("the ratio too", w._fov_scale_y_ratio == 1.0)
check("and the state is flagged", not w._geometry_calibrated)

print("\n== the app writing the boxes is not a hand edit ==")
w._fov_scale = 0.984
w._set_fov_boxes(2826.24, 2070.0)
check("fov_scale survives a programmatic write",
      abs(w._fov_scale - 0.984) < 1e-9, f"{w._fov_scale}")
check("and the boxes actually took the value",
      abs(w.fov_x.value() - 2826.24) < 0.01 and abs(w.fov_y.value() - 2070.0) < 0.01,
      f"{w.fov_x.value()} x {w.fov_y.value()}")
w._fov_scale = 0.984
w._set_fov_boxes(1689.0, 1413.0)          # the camera-derived field
check("fov_scale survives the camera-derived field",
      abs(w._fov_scale - 0.984) < 1e-9, f"{w._fov_scale}")

print("\n== but a real hand edit resets AND uncalibrates ==")
tag = w._objective_tag()
w.calibration.set_value(tag, "fov_scale", 0.984)
w._load_objective_calibration()
check("the stored scale loaded", abs(w._fov_scale - 0.984) < 1e-9)
w.fov_x.setValue(2867.2)                  # as if typed
check("typing into the box resets the live scale",
      abs(w._fov_scale - 1.0) < 1e-9, f"{w._fov_scale}")
check("and clears the stored calibration - the old multiplier is",
      w.calibration.get(tag).fov_scale is None,
      str(w.calibration.get(tag).fov_scale))

print("\n== a restore is not a hand edit either ==")
w._fov_scale = 0.984
w._in_config_restore = True
try:
    w.fov_x.setValue(2700.0)
finally:
    w._in_config_restore = False
check("restoring settings keeps the live scale",
      abs(w._fov_scale - 0.984) < 1e-9, f"{w._fov_scale}")

print("\n== the legacy config migrates into the file, once ==")
w2 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w2.calibration.forget(w2._objective_tag())
for t in list(w2.calibration.objectives()):
    w2.calibration.forget(t)
w2.settings.setValue("config/last", json.dumps(
    {"fov_scale": 0.9846, "tile_rotation_deg": 0.20}))
w2._migrate_legacy_calibration()
cal = w2.calibration.get(w2._objective_tag())
check("the legacy scale landed in the file",
      cal.fov_scale is not None and abs(cal.fov_scale - 0.9846) < 1e-9,
      str(cal.fov_scale))
check("the code-constant ratio rode along for this machine",
      cal.fov_scale_y_ratio is not None
      and abs(cal.fov_scale_y_ratio - FOV_SCALE_Y_RATIO) < 1e-12)
check("and the rotation", abs(cal.rotation_deg - 0.20) < 1e-9)
w2._load_objective_calibration()
check("the window now runs calibrated", w2._geometry_calibrated
      and abs(w2._fov_scale - 0.9846) < 1e-9)
# Second run must not overwrite real measurements with the old config.
w2.calibration.set_value(w2._objective_tag(), "fov_scale", 0.9700)
w2._migrate_legacy_calibration()
check("migration never runs twice",
      abs(w2.calibration.get(w2._objective_tag()).fov_scale - 0.9700) < 1e-9,
      str(w2.calibration.get(w2._objective_tag()).fov_scale))
w2.close()

print("\n== calibration is per objective ==")
w3 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w3.obj_mag.setValue(5.0)
w3.calibration.set_value(w3._objective_tag(), "fov_scale", 0.9846)
w3.obj_mag.setValue(20.0)
w3._load_objective_calibration()
check("the 20x is uncalibrated even though the 5x is not",
      w3._fov_scale == 1.0 and not w3._geometry_calibrated,
      str(w3._fov_scale))
w3.obj_mag.setValue(5.0)
w3._load_objective_calibration()
check("switching back reloads the 5x calibration",
      abs(w3._fov_scale - 0.9846) < 1e-9, str(w3._fov_scale))
w3.close()

w.close()

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All fov_scale checks passed.")
