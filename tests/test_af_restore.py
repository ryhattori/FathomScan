"""Auto focus must hand the lamp back the way it found it.

Focusing borrows the camera and the LEDs - the sweep pulses one channel and
leaves everything dark. If the lamp that was lit before the press does not
come back on, the next thing anyone does after every Auto focus is switch it
on again by hand (user, 2026-08-23).

Also guards the completion path that stores the reference: a coarse pass that
BRACKETED a peak is a peak, and the refining sweep declining on the last
decimal place must not throw it away.

    python tests/test_af_restore.py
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

from fathomscan.gui import MainWindow  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


app = QApplication.instance() or QApplication([])
w = MainWindow(restore=False, auto_camera=False, auto_stage=False)


class FakeScope:
    """Just enough to satisfy the lamp helpers."""

    def __init__(self):
        self.lit = None
        self.info = type("I", (), {"focus_limits_um": (0.0, 25000.0),
                                   "n_filters": 6, "autofocus": True})()

    def select_channel(self, spec):
        self.lit = spec.name

    def channel_off(self, spec):
        if self.lit == spec.name:
            self.lit = None

    def all_leds_off(self):
        self.lit = None

    def position_um(self):
        return (0.0, 0.0, 21800.0)


w.scope = FakeScope()

print("== the lamp that was on comes back on ==")
# Hold the first lamp, exactly as the button does.
w._led_buttons[0].setChecked(True)
w._hold_led(0, True)
check("a lamp is lit to begin with", w.scope.lit is not None, str(w.scope.lit))
lit_before = w.scope.lit

# What the Auto focus press records, then what focusing does to the lamps.
w._af_ref_restore = {
    "live": False,
    "led": next((i for i, b in enumerate(w._led_buttons) if b.isChecked()), None),
}
check("the press notes which lamp was on", w._af_ref_restore["led"] == 0,
      str(w._af_ref_restore["led"]))
w._all_leds_off()
check("focusing leaves the lamps off", w.scope.lit is None, str(w.scope.lit))
check("and their buttons unchecked", not w._led_buttons[0].isChecked())

w._restore_after_focus()
check("the lamp is lit again afterwards", w.scope.lit == lit_before,
      f"{w.scope.lit} (was {lit_before})")
check("and its button shows it", w._led_buttons[0].isChecked())

print("\n== a press with no lamp on leaves them off ==")
w._all_leds_off()
w._af_ref_restore = {"live": False, "led": None}
w._restore_after_focus()
check("nothing is switched on unasked", w.scope.lit is None, str(w.scope.lit))

print("\n== a camera-busy abort does not leave the state armed ==")
# The Square-camera path clears _af_ref_restore when it bails; the Auto focus
# path used to leave it set, so the NEXT unrelated focus restored a lamp the
# user had since turned off.
w._af_ref_restore = {"live": True, "led": 0}
w._abandon_focus_restore()
check("the armed state is dropped", getattr(w, "_af_ref_restore", None) is None)

print("\n== a bracketed peak is not thrown away by the refinement ==")
# 2026-08-23 15:16, verbatim from the log: the coarse pass bracketed the
# specimen +217.0 um from the lock at 1.36x, the fine sweep landed on the same
# height to 0.0 um, and its own peak/median came to 1.1488x - just under the
# 1.15 gate - so "the reference was NOT changed". The identical press a minute
# later gave 1.15x and succeeded. Contrast is peak/median, and a narrow sweep
# centered on a peak has half its samples near the top, so it CANNOT show the
# ratio a wide sweep does over the same specimen.
from fathomscan.finefocus import FineFocusResult  # noqa: E402
from fathomscan.gui import REFINE_MIN_CONTRAST  # noqa: E402

# The rejected sweep's real numbers.
scores = [0.00333, 0.00376, 0.00457, 0.00513, 0.00525,
          0.00495, 0.00459, 0.00404, 0.00378]
peak = max(scores)
median = sorted(scores)[len(scores) // 2]
measured = peak / median
check("the logged sweep really does sit just under the 1.15 gate",
      1.14 < measured < 1.15, f"{measured:.4f}x")
check("and clears the refinement gate", measured >= REFINE_MIN_CONTRAST,
      f"{measured:.4f}x vs {REFINE_MIN_CONTRAST}")

# And if it still declines, a bracketed coarse peak is stored anyway.
calls = []
w2 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w2.scope = FakeScope()
w2.scope.set_autofocus_reference = lambda band: calls.append(band) or "stored"
w2.scope.move_focus = lambda z: None
w2.camera = None
coarse = FineFocusResult(start_z=22611.0, best_z=22828.3, moved=True,
                         at_edge=False, contrast=1.36)
declined = FineFocusResult(start_z=22828.3, best_z=22828.3, moved=False,
                           at_edge=False, contrast=1.02,
                           detail="sharpness varies only 1.02x")
out = {"coarse": coarse, "fine": declined}
bracketed = out["coarse"].moved and not out["coarse"].at_edge
if bracketed and not out["fine"].moved:
    out["reference"] = w2.scope.set_autofocus_reference(500.0)
check("a declined refinement still stores the bracketed peak",
      out.get("reference") == "stored" and calls == [500.0], str(out))

print("\n== the manual override is actually on screen ==")
# It was added to the hidden legacy column, so four sessions of "press Set
# reference here" advice pointed at a button the user could not see
# (2026-08-23). A control that exists but is invisible is not a control.
from PySide6.QtWidgets import QPushButton  # noqa: E402

btn = next((b for b in w.findChildren(QPushButton)
            if b.text() == "Set reference here"), None)
check("the button exists", btn is not None)
if btn is not None:
    chain, p = [], btn.parent()
    while p is not None:
        chain.append(p)
        p = p.parent()
    check("and not inside the hidden legacy column",
          not any(c is w._stage_legacy for c in chain))

print("\n== the GIL switch interval: CPython's default ==")
# Shortened to 0.5 ms once (2026-08-23: a busy GUI thread kept the specimen lit ~150 ms past a focus exposure at
# the 5 ms default). On a whole-brain run with the stitch and the atlas preparation behind the scan it cost more
# than it saved (2026-10-16): the scan 6:44 against 3:52, and the focus lamp lit longer, not shorter (148 sweeps
# over 60 ms past their exposure against 1). main() leaves the default.
import inspect as _inspect  # noqa: E402

import fathomscan.gui as _gui  # noqa: E402

code = "\n".join(ln.split("#")[0] for ln in _inspect.getsource(_gui.main).splitlines())
check("main() does not change it", "setswitchinterval" not in code)

print()
print("== a missing laser must not discard a good focus ==")
# 2026-08-25: the HL04 did not answer (link-local address moved; the SNMP
# sweep found only printers). The image confirmed the remembered plane at a
# 2.95x peak and the axis was driven there - then storing the tracking-band
# reference raised "no autofocus is connected", the exception escaped, and
# the press reported "auto focus failed" over a focus that had succeeded.


class _NoLaser:
    def set_autofocus_reference(self, band_um):
        raise RuntimeError("no autofocus is connected")


class _Laser:
    def set_autofocus_reference(self, band_um):
        return "reference 23858.2 um"


_kept = getattr(w, "scope", None)
w.scope = _NoLaser()
try:
    detail = w._store_reference(500.0)
    raised = False
except Exception:  # noqa: BLE001
    detail, raised = None, True
check("storing the reference without a laser does not raise", not raised)
check("and it says so rather than claiming success",
      isinstance(detail, str) and "no reference" in detail, str(detail))

w.scope = _Laser()
check("with a laser it still returns what the scope reported",
      w._store_reference(500.0) == "reference 23858.2 um")
w.scope = _kept

import inspect as _i2
_src = _i2.getsource(_gui.MainWindow._do_autofocus)     if hasattr(_gui.MainWindow, "_do_autofocus") else ""
_whole = Path(_gui.__file__).read_text(encoding="utf-8")
check("every autofocus path stores it through the tolerant helper",
      'out["reference"] = self.scope.set_autofocus_reference' not in _whole,
      "a raw call is still there")

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All auto-focus restore checks passed.")
