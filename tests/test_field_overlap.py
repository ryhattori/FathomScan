"""The overlap asked for is the overlap the frames get.

The grid used to be spaced by the NOMINAL field of view while the measured
scale (fov_scale, ~0.98 on the 4x objective) said each frame really covers
2 % less. A 10 % minimum overlap then came out as 8.3 % in Y on the real
slide (scan_20260929_160445) - and Check geometry, whose correlator ignored
shifts under 10 % overlap, could not measure those seams at all: every Y pair
came back pinned at the bound.

    python tests/test_field_overlap.py
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

import numpy as np  # noqa: E402

from fathomscan.acquisition import Acquisition, ScanConfig  # noqa: E402
from fathomscan.hardware import ChannelSpec  # noqa: E402
from fathomscan.regions import Region  # noqa: E402
from fathomscan.stitchcheck import measure_pair, overlap_floor  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


NOMINAL = (3532.8, 2587.5)                 # 4x, 2x2 binned, as the boxes hold it
SCALE_X, SCALE_Y = 0.9795, 0.9793          # measured on that objective
A, B = (8461.45, 30200.88), (23709.30, 69718.25)   # the example slide's corners


def config(scale_x=1.0, scale_y=1.0, overlap=0.10, usable=1.0):
    return ScanConfig(corner_a=A, corner_b=B, fov_um=NOMINAL,
                      channels=[ChannelSpec("385", 1, 1)], output_dir=Path("."),
                      min_overlap=overlap, usable_fraction=usable,
                      pixel_scale_x=scale_x, pixel_scale_y=scale_y)


def real_overlap(grid, field):
    return (1 - grid.step_x_um / field[0] if grid.n_cols > 1 else 1.0,
            1 - grid.step_y_um / field[1] if grid.n_rows > 1 else 1.0)


print("== the scan tiles with the field it really has ==")
cfg = config(SCALE_X, SCALE_Y)
field = cfg.field_um()
check("field_um is the nominal field times the measured scale",
      abs(field[0] - NOMINAL[0] * SCALE_X) < 1e-9 and abs(field[1] - NOMINAL[1] * SCALE_Y) < 1e-9,
      str(field))
grid = Acquisition(None, None, cfg).grid
ov = real_overlap(grid, field)
check("every seam overlaps at least the minimum asked for, on the real field",
      min(ov) >= 0.10 - 1e-9, f"overlap {100 * ov[0]:.1f}% x {100 * ov[1]:.1f}%")
check("and the grid records the field it was spaced by",
      abs(grid.fov_x_um - field[0]) < 1e-6 and abs(grid.fov_y_um - field[1]) < 1e-6,
      f"{grid.fov_x_um:.1f} x {grid.fov_y_um:.1f}")
old = Acquisition(None, None, config()).grid
old_ov = real_overlap(old, field)
check("(spacing by the nominal field is what left Y at 8.3 %)",
      abs(old_ov[1] - 0.083) < 0.002, f"{100 * old_ov[1]:.2f}%")
check("without a calibration, nothing changes",
      Acquisition(None, None, config()).grid.step_y_um == old.step_y_um
      and config().field_um() == NOMINAL)

print("\n== a crop still tiles the used part of the real field ==")
cfg_crop = config(SCALE_X, SCALE_Y, overlap=0.20, usable=0.9)
g = Acquisition(None, None, cfg_crop).grid
used = (field[0] * 0.9, field[1] * 0.9)
ov_used = real_overlap(g, used)
check("the used part of each frame still overlaps its neighbor",
      min(ov_used) > 0.0, f"{100 * ov_used[0]:.1f}% x {100 * ov_used[1]:.1f}%")

print("\n== an area is inset by half the REAL field ==")
region = Region(name="area1", x0_um=6000.0, y0_um=28000.0, x1_um=26000.0, y1_um=72000.0)
a_real, _ = region.corners(field)
a_nom, _ = region.corners(NOMINAL)
check("the first field center sits half a real field inside the drawn edge",
      abs((a_real[0] - 6000.0) - field[0] / 2) < 1e-6, f"{a_real[0] - 6000.0:.1f} um")
check("(half a nominal field would sit it ~36 um further in)",
      abs((a_nom[0] - a_real[0]) - (NOMINAL[0] - field[0]) / 2) < 1e-6)

print("\n== the window sizes scans with the same field and overlap ==")
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402
for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))
from fathomscan.gui import MainWindow  # noqa: E402

app = QApplication.instance() or QApplication([])
w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w.fov_x.setValue(NOMINAL[0])
w.fov_y.setValue(NOMINAL[1])
w._fov_scale = SCALE_X
w._fov_scale_y_ratio = SCALE_Y / SCALE_X
w.overlap_spin.setValue(10.0)
w.corner_a, w.corner_b = A, B
w._update_summary()
summary = w.lbl_summary.text()
n_fields = len(grid)
check("the summary counts the fields the scan will take",
      f"({n_fields} positions)" in summary, summary.splitlines()[0] if summary else "")
w.regions = [region]
text = w._describe_region(region)
from fathomscan.tiling import compute_grid  # noqa: E402
ra, rb = region.corners(w._field_um())
expected = len(compute_grid(ra, rb, w._field_um(), 0.10))
check("an area's line uses the scan's overlap, not a fixed 20 %",
      f"{expected} tiles" in text, text)
w.close()

print("\n== Check geometry measures seams under 10 % overlap ==")
rng = np.random.default_rng(930)
big = rng.random((700, 900)).astype(np.float32)
for _ in range(2):
    big = (big + np.roll(big, 1, 0) + np.roll(big, 1, 1) + np.roll(big, -1, 0)) / 4
big = (8000 + 20000 * (big - big.min()) / np.ptp(big)).astype(np.uint16)
H, W = 300, 400
shift = int(round(H * (1 - 0.083)))                 # 8.3 % overlap along Y
top = big[100:100 + H, 200:200 + W]
bottom = big[100 + shift:100 + shift + H, 200:200 + W]
along_def, _, _ = measure_pair(top, bottom, "Y", downsample=2)
check("with the old fixed 10 % floor the true shift is out of reach",
      abs(abs(along_def) - shift) > 2, f"measured {along_def}, true {shift}")
floor = overlap_floor(H * 1.0, shift * 1.0)
along, across, peak = measure_pair(top, bottom, "Y", downsample=2, min_overlap=floor)
check("with the floor set from the expected overlap it is measured",
      abs(abs(along) - shift) <= 1.0 and abs(across) <= 1.0,
      f"measured {along:.1f}, {across:.1f}; true {shift}, 0 (floor {floor:.3f})")
check("the floor never rises above 10 % or drops below 3 %",
      overlap_floor(1000, 500) == 0.10 and overlap_floor(1000, 990) == 0.03
      and abs(overlap_floor(1000, 900) - 0.05) < 1e-9)

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All field-overlap checks passed.")
