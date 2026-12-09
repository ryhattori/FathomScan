"""The objective bar: choosing the objective after a lens swap brings its whole set (20 Oct 2026).

  - the bar lists the lab's objectives and every one calibrated, and follows the objective in force
  - choosing one: the field of view follows (its own as last used, else scaled from the previous one's), the
    objective's calibrated scale is kept, and the channels' exposures come back as last used with it
  - above 5x, nothing that moves the focus by itself runs until the objective has a closest focus
  - reach limits per objective: the stage's XY travel narrowed to them (moves raise past them, jogs stop at them,
    homing X/Y refused), a scan with a field outside them refused
  - a frame tilt is not kept from a run whose field of view did not match the objective
  - all of it survives a restart (lens_profiles in the settings)
  - "Saturation in red" (on at the start) draws the live view's saturated pixels red, or not

    python tests/test_objective_bar.py
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings and data, never the user's

from PySide6.QtWidgets import QApplication, QComboBox, QMessageBox  # noqa: E402

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))
from fathomscan import gui as G  # noqa: E402
from fathomscan.gui import MainWindow  # noqa: E402
from fathomscan.hardware import Scope, ScopeError, ScopeInfo  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


app = QApplication.instance() or QApplication([])


def exposures(w):
    return {c.name: c.exposure_us for c in w._read_channels()}


def set_exposure(w, name, us):
    for r in range(w.tbl.rowCount()):
        item = w.tbl.item(r, G.CH_NAME) if hasattr(G, "CH_NAME") else None
        nm = item.text() if item is not None else w._read_channels()[r].name
        if nm == name:
            w._table_spin(r, G.CH_EXPOSURE).setValue(us)
            return
    raise KeyError(name)


print("== the bar ==")
w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w.obj_mag.setValue(4.0)
w._refresh_objective_bar()
items = [w.cmb_objective.itemText(i) for i in range(w.cmb_objective.count())]
check("the lab's objectives offered, and Other...", items[:3] == ["4x", "10x", "20x"] and items[-1] == "Other...",
      str(items))
check("it shows the objective in force", w.cmb_objective.currentText() == "4x", w.cmb_objective.currentText())
w.calibration.set_value("40x", "fov_scale", 0.99)
w._refresh_objective_bar()
check("and any objective calibrated", "40x" in [w.cmb_objective.itemText(i) for i in range(w.cmb_objective.count())])
w.calibration.forget("40x")
w.obj_mag.setValue(20.0)
check("it follows a change made elsewhere", w.cmb_objective.currentText() == "20x", w.cmb_objective.currentText())
w.obj_mag.setValue(4.0)

print("\n== choosing an objective brings its set ==")
w.calibration.set_value("10x", "fov_scale", 0.983242)
w.calibration.set_value("10x", "rotation_deg", -0.084)
w._set_fov_boxes(3532.8, 2587.5)                       # the 4x's, as on the rig
set_exposure(w, "473", 100000.0)
w._select_objective(10.0)
check("the objective in force", w.obj_mag.value() == 10.0 and w._objective_tag() == "10x")
check("its field of view: the 4x's scaled by 4/10 (no camera here)",
      abs(w.fov_x.value() - 1413.12) < 0.5 and abs(w.fov_y.value() - 1035.0) < 0.5,
      f"{w.fov_x.value():.1f} x {w.fov_y.value():.1f}")
check("its calibrated scale kept (the field written as a restore, not a hand edit)",
      abs(w._fov_scale - 0.983242) < 1e-9 and w.calibration.get("10x").fov_scale == 0.983242, str(w._fov_scale))
check("the bar says what it still needs: a closest focus", "closest focus" in w._lens_needs(), str(w._lens_needs()))
check("... in its line", "closest focus" in w.lbl_lens.text(), w.lbl_lens.text())
set_exposure(w, "473", 10000.0)
w._set_fov_boxes(1400.0, 1030.0)                       # measured by hand at 10x
w._select_objective(4.0)
check("back to the 4x: its field of view as last used", abs(w.fov_x.value() - 3532.8) < 0.01, str(w.fov_x.value()))
check("... and its channels as last used with it", exposures(w)["473"] == 100000.0, str(exposures(w)))
check("the 4x needs no closest focus", "closest focus" not in w._lens_needs())
w._select_objective(10.0)
check("the 10x again: the field measured with it", abs(w.fov_x.value() - 1400.0) < 0.01, str(w.fov_x.value()))
check("... and its own exposures", exposures(w)["473"] == 10000.0, str(exposures(w)))

print("\n== above 5x, nothing moves the focus by itself without a closest focus ==")
warned = []
w._warn = lambda title, text: warned.append(title)
ran = []
w.scope = None
check("auto focus refused at 10x with no closest focus", not w._lens_ready("Auto focus") and warned == ["Auto focus"])
warned.clear()
w._auto_focus_now()
check("... the button too, before anything else", warned == ["Auto focus"], str(warned))
warned.clear()
w._start_scan(ask=False)
check("a scan too", warned == ["Start scan"], str(warned))
w._focus_caps["10x"] = 24150.0
warned.clear()
check("with one, allowed", w._lens_ready("Auto focus") and not warned)
w._refresh_objective_bar()
check("and the bar says so", "closest focus 24150" in w.lbl_lens.text(), w.lbl_lens.text())
w._select_objective(4.0)
check("the 4x never needed one", w._lens_ready("Auto focus"))


print("\n== reach limits ==")


class Axis:
    def __init__(self, p):
        self.p = p

    def get_position(self, unit=None):
        return self.p

    def move_absolute(self, v, unit=None, wait_until_idle=True, **kw):
        self.p = v

    def move_relative(self, d, unit=None, wait_until_idle=True, **kw):
        self.p += d

    def wait_until_idle(self):
        pass

    def home(self, wait_until_idle=True):
        self.p = 0.0


class Micro:
    def __init__(self):
        self.x_axis, self.y_axis, self.focus_axis = Axis(20000.0), Axis(60000.0), Axis(24000.0)


sc = Scope.__new__(Scope)
sc.scope = Micro()
sc.info = ScopeInfo(x_limits_um=(0.0, 150000.0), y_limits_um=(0.0, 75000.0), focus_limits_um=(0.0, 25000.0))
sc._focus_target = None
xl, yl = sc.set_reach(None, (None, 68422.64))
check("the stage's Y travel narrowed to the limit", yl == (0.0, 68422.64) and xl == (0.0, 150000.0), f"{xl} {yl}")
try:
    sc.move_xy(20000.0, 69000.0)
    moved = True
except ScopeError:
    moved = False
check("a move past it refused", not moved and sc.scope.y_axis.p == 60000.0)
sc.move_xy(20000.0, 68000.0)
check("one inside it made", sc.scope.y_axis.p == 68000.0)
sc.jog(dy_um=2000.0)
check("a jog stops at it", abs(sc.scope.y_axis.p - 68422.64) < 1e-6, str(sc.scope.y_axis.p))
sc.jog(dx_um=500.0)
check("and X jogs as before", sc.scope.x_axis.p == 20500.0)
try:
    sc.home(x=True, y=True)
    homed = True
except ScopeError:
    homed = False
check("homing X/Y refused while it is set", not homed and sc.scope.y_axis.p != 0.0)
xl, yl = sc.set_reach(None, None)
check("cleared: the whole travel again", yl == (0.0, 75000.0))
check("never wider than the axis", sc.set_reach((-5000.0, 200000.0), None)[0] == (0.0, 150000.0))
sc.set_reach(None, None)


class ReachScope:
    def __init__(self):
        self.reach = None
        self.info = ScopeInfo()
        self.mag = None

    def set_reach(self, x, y):
        self.reach = (x, y)
        return ((0.0, 1.0), (0.0, 1.0))

    def position_um(self):
        return (20000.0, 60000.0, 24000.0)

    def focus_um(self):
        return 24000.0

    def objective_magnification(self):
        return self.mag

    def set_objective_magnification(self, mag):
        self.mag = mag
        return f"objective {mag}x"

    def __getattr__(self, name):                             # the rest of a stage the window asks after: nothing
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a, **k: None


rs = ReachScope()
w.scope = rs
w._select_objective(20.0)
w._set_reach({"y": [None, 68422.64]})
check("kept for the objective, and applied", rs.reach == (None, [None, 68422.64]), str(rs.reach))
check("the bar shows it", "reach Y <= 68.4 mm" in w.lbl_lens.text(), w.lbl_lens.text())
check("fields outside it found", w._outside_reach([(1.0, 68000.0), (1.0, 69000.0)]) == [(1.0, 69000.0)])
w._select_objective(4.0)
check("another objective: its own (none)", rs.reach == (None, None), str(rs.reach))
w._select_objective(20.0)
check("back again: the 20x's", rs.reach == (None, [None, 68422.64]), str(rs.reach))
w.scope = None

print("\n== the frame tilt is kept only from a run that made sense ==")


class Job:
    measured_tilt = {"x": 1.0, "y": 0.9882}


w._select_objective(10.0)
w._seam_tilt = {}
w.calibration.set_value("10x", "seam_tilt_y", None)
w._fov_sanity = lambda: (False, "the field of view is 2.5x too large")
w._note_seam_tilt(Job())
check("not from a run with the field of view wrong for the objective",
      w.calibration.get("10x").seam_tilt_y is None, str(w.calibration.get("10x").seam_tilt_y))
w._fov_sanity = lambda: (True, "")
w._note_seam_tilt(Job())
check("from one with it right", w.calibration.get("10x").seam_tilt_y == 0.9882)
w.calibration.set_value("10x", "seam_tilt_y", None)
del w._fov_sanity

print("\n== kept over a restart ==")
cfg = w._config_dict()
prof = cfg.get("lens_profiles", {})
check("the profiles saved: each objective's channels, field and reach",
      prof.get("4x", {}).get("channels") and prof.get("20x", {}).get("reach") and prof.get("10x", {}).get("fov_um"),
      str(sorted(prof)))
w2 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w2._apply_config(cfg)
check("restored", w2._lens_profiles.get("20x", {}).get("reach") == {"y": [None, 68422.64]}
      and w2.obj_mag.value() == w.obj_mag.value(), str(w2._lens_profiles.get("20x")))
w2._select_objective(4.0)
check("and choosing the 4x brings its exposures", exposures(w2)["473"] == 100000.0, str(exposures(w2)))

print("\n== saturation in red ==")
import numpy as np  # noqa: E402
frame = np.full((40, 40), 1000, np.uint16)
frame[:5, :5] = 65535
btn = w2.btn_show_saturated
check("on by default", btn.isCheckable() and btn.isChecked() and G.SHOW_SATURATED)
check("on: the saturated pixels red", G.prepare_preview(frame)[0].ndim == 3)
btn.setChecked(False)
small, _ = G.prepare_preview(frame)
check("off: the live view plain gray", small.ndim == 2 and not G.SHOW_SATURATED)
btn.setChecked(True)
check("and back on", G.prepare_preview(frame)[0].ndim == 3)

print("")
print("== the live view's Display (picture only) ==")
# 6 Nov 2026: at 20x the cells were hard to see over the section's bright background. A field of dim 'cells'
# (10 um, +8 % of a bright, sloping background) with one hot pixel: full range grays them out; background removed
# puts the background black and the cells near white.
rng = np.random.default_rng(6)
yy, xx = np.mgrid[0:500, 0:700].astype(np.float32)
bg = 20000.0 + 15.0 * xx
cells = np.zeros_like(bg)
for cy, cx in rng.uniform((20, 20), (480, 680), size=(60, 2)):
    cells += 1600.0 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 5.0 ** 2))
img = (bg + cells + rng.normal(0, 60, bg.shape)).astype(np.float32)
img[10, 10] = 65000.0
on = cells > 800.0
off = cells < 20.0
def spread(d8):
    return float(d8[on].mean()) - float(d8[off].mean())
full = G.display_8bit(img, {"mode": "full"})
pct = G.display_8bit(img, {"mode": "percentile", "black_pct": 1.0, "white_pct": 99.5})
bgr = G.display_8bit(img, {"mode": "background", "white_pct": 99.5, "bg_um": 30.0, "fov_um": 700.0})
check("full range: cells barely above the background (one hot pixel sets white)", spread(full) < 15, f"{spread(full):.1f}")
check("percentiles: better", spread(pct) > 2 * spread(full), f"{spread(pct):.1f}")
check("background removed: background near black, cells far above it",
      float(np.median(bgr[off])) < 30 and spread(bgr) > 100, f"bg {np.median(bgr[off]):.0f}, spread {spread(bgr):.1f}")
check("the slope across the field is gone (left and right background alike)",
      abs(float(np.median(bgr[:, 50:150][off[:, 50:150]])) - float(np.median(bgr[:, 550:650][off[:, 550:650]]))) < 10)
cmb = w.findChild(QComboBox, "liveDisplayCombo")
check("the bar has the Display choice", cmb is not None and cmb.count() == 3)
cmb.setCurrentIndex(cmb.findData("background"))
check("choosing it sets the live view's display", G.LIVE_DISPLAY["mode"] == "background")
check("and prepare_preview draws that way", G.prepare_preview(img.astype(np.uint16))[0].ndim in (2, 3))
cmb.setCurrentIndex(cmb.findData("full"))
check("back to full range", G.LIVE_DISPLAY["mode"] == "full")

print("")
if FAILURES:
    print(f"{len(FAILURES)} FAILED: " + "; ".join(FAILURES))
    sys.exit(1)
print("all passed")
