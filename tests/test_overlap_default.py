"""The default minimum overlap is 5 %, and an install saved at the old default moves to it.

5 % is the default, not a floor: less is the user's call, down to fields that
just meet (acquisition.MIN_USED_OVERLAP). Settings are restored on launch, so a
changed default only reaches a machine that has run the app before through
CONFIG_VERSION; a value saved under the current version is the user's own
choice and is kept.

    python tests/test_overlap_default.py
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))

from fathomscan.acquisition import MIN_USED_OVERLAP, Acquisition, ScanConfig  # noqa: E402
from fathomscan.gui import CONFIG_VERSION, DEFAULT_OVERLAP_PCT, MainWindow  # noqa: E402
from fathomscan.hardware import ChannelSpec  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


print("== the default ==")
check("the default minimum overlap is 5 %", DEFAULT_OVERLAP_PCT == 5.0, str(DEFAULT_OVERLAP_PCT))
check("and is not below what a scan allows", DEFAULT_OVERLAP_PCT >= 100 * MIN_USED_OVERLAP)

app = QApplication.instance() or QApplication([])
w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
check("a fresh window shows it", abs(w.overlap_spin.value() - 5.0) < 1e-9, str(w.overlap_spin.value()))

print("\n== settings saved before the change ==")
old = w._config_dict()
old["config_version"] = 15          # the last version whose default was 10 %
old["overlap_pct"] = 10.0
w2 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w2._apply_config(old)
check("a version-15 config at the old 10 % default takes the new one",
      abs(w2.overlap_spin.value() - 5.0) < 1e-9, str(w2.overlap_spin.value()))

current = w._config_dict()
check("configs are now written as version 16 or later", current["config_version"] == CONFIG_VERSION >= 16)
current["overlap_pct"] = 10.0
w3 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w3._apply_config(current)
check("but 10 % saved under the current version is a choice, and is kept",
      abs(w3.overlap_spin.value() - 10.0) < 1e-9, str(w3.overlap_spin.value()))

print("\n== a scan at the default ==")
NOMINAL = (3532.8, 2587.5)
A, B = (8461.45, 30200.88), (23709.30, 69718.25)
cfg = ScanConfig(corner_a=A, corner_b=B, fov_um=NOMINAL, channels=[ChannelSpec("385", 1, 1)],
                 output_dir=Path("."), min_overlap=DEFAULT_OVERLAP_PCT / 100.0,
                 pixel_scale_x=0.9795, pixel_scale_y=0.9793)
grid = Acquisition(None, None, cfg).grid
field = cfg.field_um()
ov = (1 - grid.step_x_um / field[0], 1 - grid.step_y_um / field[1])
check("its fields really overlap by at least 5 % on both axes",
      min(ov) >= 0.05 - 1e-9, f"{ov[0]:.4f} x {ov[1]:.4f}")
at10 = Acquisition(None, None, ScanConfig(
    corner_a=A, corner_b=B, fov_um=NOMINAL, channels=[ChannelSpec("385", 1, 1)],
    output_dir=Path("."), min_overlap=0.10, pixel_scale_x=0.9795, pixel_scale_y=0.9793)).grid
check("and it needs fewer fields than 10 % does", len(grid) < len(at10), f"{len(grid)} vs {len(at10)}")

print("\n== less than the default is the user's call ==")
# The tissue-fitted area of 2026-10-03 (edges 5479,27358 - 27071,72092 um) is
# 17.6 fields tall: 19 rows at 5 %, 18 at 2 %. Until then a 2 % request was
# quietly raised to 5 %.
EDGE = (5479.0, 27358.0, 27071.0, 72092.0)
CA = (EDGE[0] + field[0] / 2, EDGE[1] + field[1] / 2)
CB = (EDGE[2] - field[0] / 2, EDGE[3] - field[1] / 2)


def grid_at(pct, usable=1.0):
    return Acquisition(None, None, ScanConfig(
        corner_a=CA, corner_b=CB, fov_um=NOMINAL, channels=[ChannelSpec("385", 1, 1)],
        output_dir=Path("."), min_overlap=pct / 100.0, usable_fraction=usable,
        pixel_scale_x=0.9795, pixel_scale_y=0.9793)).grid


g5, g2, g0 = grid_at(5.0), grid_at(2.0), grid_at(0.0)
ov2 = 1 - g2.step_y_um / field[1]
check("a 2 % scan is not raised to 5 %", 0.02 - 1e-9 <= ov2 < 0.05, f"{100 * ov2:.2f} % in y")
check("and drops the row 5 % needs", (g5.n_rows, g2.n_rows) == (19, 18),
      f"{g5.n_rows} vs {g2.n_rows} rows")
check("0 % is allowed, and the fields still meet",
      g0.step_x_um <= field[0] + 1e-6 and g0.step_y_um <= field[1] + 1e-6,
      f"step {g0.step_x_um:.1f} x {g0.step_y_um:.1f} vs field {field[0]:.1f} x {field[1]:.1f}")
gc = grid_at(2.0, usable=0.9)
check("a crop that would pull the used areas apart is tightened until they meet",
      gc.step_x_um <= 0.9 * field[0] + 1e-6 and gc.step_y_um <= 0.9 * field[1] + 1e-6,
      f"step {gc.step_x_um:.1f} x {gc.step_y_um:.1f} vs used "
      f"{0.9 * field[0]:.1f} x {0.9 * field[1]:.1f}")

for win in (w, w2, w3):
    win.close()

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All overlap-default checks passed.")
