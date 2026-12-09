"""The Stage pad's arrows and the arrow keys move the stage the way they point.

On this rig a +X move takes the stage left and +Y takes it down (the user,
9 Oct 2026: the right arrow moved the stage left, the up arrow moved it
down), and focus position grows toward the slide. This drives the real
window's buttons and shortcuts, with the stage replaced by a recorder.

    python tests/test_jog_direction.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Before any MainWindow: keeps the test off the real
# settings.ini and calibration.json.
import _isolate  # noqa: F401,E402
from PySide6.QtWidgets import QApplication, QPushButton  # noqa: E402

from fathomscan.gui import JOG_RIGHT_SIGN, JOG_UP_SIGN, MainWindow  # noqa: E402

FAILURES = []
NAME = {"▶": "right", "◀": "left", "▲": "up", "▼": "down"}


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


app = QApplication.instance() or QApplication([])
# auto_camera/auto_stage OFF: never the real camera or COM3.
w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w.scope = object()                      # anything not None: the pad is live
moves = []


def record():
    moves.append(tuple(w._pending_jog))
    w._pending_jog[:] = [0.0, 0.0, 0.0]


w._start_pending_jog = record
step = w.step_spin.value()
buttons = {b.text(): b for b in w.findChildren(QPushButton)}

print("== the pad's arrows ==")
want = {"▶": (JOG_RIGHT_SIGN * step, 0.0), "◀": (-JOG_RIGHT_SIGN * step, 0.0),
        "▲": (0.0, JOG_UP_SIGN * step), "▼": (0.0, -JOG_UP_SIGN * step)}
for text, (dx, dy) in want.items():
    moves.clear()
    buttons[text].click()
    check(f"{NAME[text]} arrow moves X {dx:+.0f}, Y {dy:+.0f} um", moves == [(dx, dy, 0.0)], str(moves))
check("right is a -X move and up a -Y move on this rig", JOG_RIGHT_SIGN == -1 and JOG_UP_SIGN == -1)

print("\n== the arrow keys do what the buttons do ==")
from PySide6.QtGui import QShortcut  # noqa: E402

keys = {sc.key().toString(): sc for sc in w.findChildren(QShortcut)}
for key, text in (("Right", "▶"), ("Left", "◀"), ("Up", "▲"), ("Down", "▼")):
    moves.clear()
    keys[key].activated.emit()
    dx, dy = want[text]
    check(f"{key} key = the {NAME[text]} arrow", moves == [(dx, dy, 0.0)], str(moves))

w.scope = None
w.close()
print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All jog-direction checks passed.")
