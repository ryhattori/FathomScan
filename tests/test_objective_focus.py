"""Focus memory and a closest-focus limit, per objective.

The objectives on this rig are not parfocal - the tissue sits near 24,300 um with the 4x, 23,982 with the 10x and
23,941 with the 20x - so:

  - heights the image confirmed with one objective are not proposed for another (the focus history, the scans'
    lock-to-tissue distances, Auto focus's lock deltas), and come back when that objective does; the per-
    objective lock deltas survive a restart, and the single one older settings kept is not guessed at
  - a closest focus kept per objective narrows the focus limits every move is clipped to - moves, jogs - pulls
    the HL04's tracking band in, never widens the limits it started from, and follows the Objective box

    python tests/test_objective_focus.py
"""

import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))
from fathomscan.gui import MainWindow  # noqa: E402
from fathomscan.hardware import Scope, ScopeInfo  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


app = QApplication.instance() or QApplication([])


class PosScope:
    """Just a position, for the history's XY gate."""
    def __init__(self, x=10000.0, y=20000.0, z=24300.0):
        self.x, self.y, self.z = x, y, z

    def position_um(self):
        return (self.x, self.y, self.z)


print("== the focus history is per objective ==")
w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w.scope = PosScope()
w.obj_mag.setValue(4.0)
w._history_seeded = True
for i in range(12):
    w._note_verified_focus(24300.0 + i % 3)
hist4 = w._recent_verified_focus()
check("4x heights proposed with the 4x", hist4 is not None and abs(hist4["z"] - 24301.0) < 2, str(hist4))
w.obj_mag.setValue(20.0)
check("not with the 20x (300+ um nearer the slide for it)", w._recent_verified_focus() is None)
for i in range(12):
    w._note_verified_focus(23941.0)
check("the 20x's own heights once it has some", (w._recent_verified_focus() or {}).get("z") == 23941.0)
w.obj_mag.setValue(4.0)
check("and back to the 4x's with the 4x", abs((w._recent_verified_focus() or {}).get("z", 0) - 24301.0) < 2)

print("")
print("== the Auto focus / Fine focus buttons judge an empty field as a scan does at the objective ==")
# 6 Nov 2026: at 20x every button sweep read solid tissue as 'nothing to focus on' (1.00x) - the buttons
# went without the scan's pixel averaging of the empty-field test (specimen_bin)
bins, held = {}, w.scope
w.scope = None                  # (the params read the travel off a real scope)
for mag in (4.0, 10.0, 20.0):
    w.obj_mag.setValue(mag)
    bins[mag] = w._fine_focus_params().get("specimen_bin")
check("buttons: no averaging at 4x, 2x2 at 10x, 4x4 at 20x", bins == {4.0: 1, 10.0: 2, 20.0: 4}, str(bins))
w.obj_mag.setValue(4.0)
w.scope = held

print("")
print("== a scan's records count for the objective it was taken with ==")
with tempfile.TemporaryDirectory() as tmp:
    run = Path(tmp) / "scan_20261012_000000" / "area1"
    run.mkdir(parents=True)
    lines = [json.dumps({"tile": f"r{i}", "fine_focus_mode": "verify", "actual_x_um": 10000.0,
                         "actual_y_um": 20000.0, "actual_z_um": 23982.0, "laser_lock_z_um": 23982.0 - 380.0})
             for i in range(12)]
    (run / "records.jsonl").write_text("\n".join(lines))
    (run / "acquisition.json").write_text(json.dumps({"config": {"objective_mag": 10.0}}))
    w2 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
    w2.scope = PosScope()
    w2._history_seeded = True
    w2._harvest_scan_focus(run)
    w2.obj_mag.setValue(4.0)
    check("a 10x scan's heights are not the 4x's", w2._recent_verified_focus() is None)
    check("nor its lock distances", w2._recent_scan_lock_offset() is None)
    w2.obj_mag.setValue(10.0)
    check("they are the 10x's", (w2._recent_verified_focus() or {}).get("z") == 23982.0)
    check("lock distances too", w2._recent_scan_lock_offset() == 380.0, str(w2._recent_scan_lock_offset()))
    bare = Path(tmp) / "scan_20261012_000001" / "area1"
    bare.mkdir(parents=True)
    (bare / "records.jsonl").write_text("\n".join(lines))
    n = len(w2._focus_log())
    w2._harvest_scan_focus(bare)
    check("a run that does not say its objective is not evidence", len(w2._focus_log()) == n)

print("")
print("== Auto focus's lock deltas, per objective, kept across a restart ==")
w.obj_mag.setValue(4.0)
for d in (210.0, 215.0, 220.0):
    w._note_lock_delta(d)
w.obj_mag.setValue(20.0)
check("not the 4x's delta for the 20x", w._recent_lock_delta() is None)
w._note_lock_delta(95.0)
cfg = w._config_dict()
check("saved per objective", set(cfg.get("lock_delta_by_objective", {})) == {"4x", "20x"},
      str(cfg.get("lock_delta_by_objective")))
w3 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w3._apply_config(cfg)
w3.obj_mag.setValue(4.0)
check("restored: 4x", w3._recent_lock_delta() == 215.0, str(w3._recent_lock_delta()))
w3.obj_mag.setValue(20.0)
check("restored: 20x", w3._recent_lock_delta() == 95.0, str(w3._recent_lock_delta()))
old = dict(cfg)
old.pop("lock_delta_by_objective")
old.update(lock_delta_um=215.0, lock_delta_t=time.time())
w4 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w4._apply_config(old)
check("the single delta of older settings is not guessed to be any objective's",
      w4._recent_lock_delta() is None and not w4._lock_delta_log())

print("")
print("== the closest focus ==")


class Axis:
    def __init__(self, z):
        self.z = z
        self.moves = []

    def get_position(self, unit=None):
        return self.z

    def move_absolute(self, z, unit=None, wait_until_idle=True, **k):
        self.z = z
        self.moves.append(z)

    def move_relative(self, dz, unit=None, wait_until_idle=True, **k):
        raise AssertionError("a relative focus move could step past the closest focus")

    def wait_until_idle(self):
        pass


class AF:
    def __init__(self, lo, hi):
        self.lo, self.hi = lo, hi

    def get_limit_min(self, unit=None):
        return self.lo

    def get_limit_max(self, unit=None):
        return self.hi

    def set_limit_max(self, v, unit=None):
        self.hi = v

    def set_limit_min(self, v, unit=None):
        self.lo = v


class Micro:
    def __init__(self):
        self.focus_axis = Axis(24300.0)
        self.x_axis = Axis(0.0)
        self.y_axis = Axis(0.0)
        self.autofocus = AF(23800.0, 24800.0)


sc = Scope.__new__(Scope)
sc.scope = Micro()
sc.info = ScopeInfo(autofocus=True, focus_limits_um=(0.0, 25000.0))
sc._focus_target = None
lim = sc.set_focus_cap(24250.0, toward_slide=1)
check("the limits narrowed on the slide's side", lim == (0.0, 24250.0), str(lim))
check("move_focus clipped to it", sc.move_focus(24600.0) == 24250.0)
sc.scope.focus_axis.z = 24200.0
sc.jog(dz_um=200.0)
check("a jog stops at it", sc.scope.focus_axis.z == 24250.0, str(sc.scope.focus_axis.z))
sc.jog(dz_um=-300.0)
check("and goes the other way freely", sc.scope.focus_axis.z == 23950.0)
check("the laser's tracking band pulled in", sc.scope.autofocus.hi == 24250.0, str(sc.scope.autofocus.hi))
check("its other edge left alone", sc.scope.autofocus.lo == 23800.0)
lim = sc.set_focus_cap(26000.0, toward_slide=1)
check("never past the limits it started from", lim == (0.0, 25000.0), str(lim))
lim = sc.set_focus_cap(None)
check("none: the limits it started from", lim == (0.0, 25000.0))
sc2 = Scope.__new__(Scope)
sc2.scope = Micro()
sc2.info = ScopeInfo(autofocus=False, focus_limits_um=(20000.0, 26000.0))
check("toward the slide the other way, a floor instead", sc2.set_focus_cap(21000.0, toward_slide=-1) ==
      (21000.0, 26000.0))

print("")
print("== in the window: kept per objective, applied on a change ==")


class CapScope(PosScope):
    def __init__(self):
        super().__init__()
        self.caps = []
        self.info = ScopeInfo()

    def set_focus_cap(self, z, toward_slide=1):
        self.caps.append((z, toward_slide))
        return (0.0, z if z is not None else 25000.0)

    def focus_um(self):
        return self.z


w5 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w5.scope = CapScope()
w5.obj_mag.setValue(20.0)
w5.scope.z = 23941.0
w5._focus_cap_here()
check("'Here + 300 um': 300 um nearer the slide than the focus", w5._focus_caps.get("20x") == 24241.0,
      str(w5._focus_caps))
check("applied, toward the slide as +Z", w5.scope.caps[-1] == (24241.0, 1), str(w5.scope.caps[-1:]))
w5.obj_mag.setValue(4.0)
check("the 4x has none", w5.scope.caps[-1][0] is None and w5.spin_focus_cap.value() == 0.0)
w5.obj_mag.setValue(20.0)
check("back to the 20x: its own again", w5.scope.caps[-1][0] == 24241.0 and w5.spin_focus_cap.value() == 24241.0)
cfg5 = w5._config_dict()
w6 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w6._apply_config(cfg5)                         # settings first, the stage after - as at start-up
w6.scope = CapScope()
w6.obj_mag.setValue(20.0)
w6._apply_focus_cap()
check("kept in the settings", w6._focus_caps == {"20x": 24241.0} and w6.scope.caps[-1][0] == 24241.0)
w6.spin_focus_cap.setValue(0.0)
w6._focus_cap_edited()
check("'no limit' clears it", "20x" not in w6._focus_caps and w6.scope.caps[-1][0] is None)

print("")
if FAILURES:
    print(f"{len(FAILURES)} FAILED: " + "; ".join(FAILURES))
    sys.exit(1)
print("all passed")
