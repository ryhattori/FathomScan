"""The Filter combo tracks the turret, including moves this app did not make.

The X-JOY3 can drive the filter turret directly. Before this, the GUI only
read the position on connect, so a cube changed on the joystick left the
combo showing the old slot - and worse, left Microscope._filter_pos stale,
which is what select_channel compares against before deciding whether to
move. A scan started after a joystick cube change would therefore skip the
move and image through the wrong cube.

    python tests/test_filter_sync.py
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

from PySide6.QtWidgets import (  # noqa: E402
    QApplication, QMessageBox, QTableWidgetItem,
)

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))

from fathomscan.gui import CH_FILTER, MainWindow  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


class FakeInfo:
    n_filters = 6
    devices = []
    leds = []
    autofocus = False


class FakeScope:
    """Just enough Microscope for the poll: a position and a cache."""

    def __init__(self, pos):
        self.info = FakeInfo()
        self._filter_pos = pos
        self._reported = pos
        self.reads = 0

    def current_filter(self):
        self.reads += 1
        return self._reported


app = QApplication.instance() or QApplication([])
w = MainWindow(restore=False, auto_camera=False, auto_stage=False)

print("== the joystick moves the turret ==")
w.scope = FakeScope(3)
w._refill_filter_combo(3)
w._set_filter_column(3)

w.scope._reported = 5          # somebody turned the turret elsewhere
w._refresh_filter()

check("combo follows the turret", w.filter_combo.currentData() == 5,
      f"combo shows {w.filter_combo.currentData()}")
check("the cache select_channel trusts is updated too", w.scope._filter_pos == 5,
      f"_filter_pos {w.scope._filter_pos}")
check("the channel column follows",
      all(w.tbl.item(r, CH_FILTER).text() == "5" for r in range(w.tbl.rowCount())),
      str([w.tbl.item(r, CH_FILTER).text() for r in range(w.tbl.rowCount())]))

print("\n== adopting must not command a move back ==")
# Updating the combo has to block signals: _on_filter_selected would fire a
# turret change, and the app would fight the joystick for the turret.
moves = []
w._run_async = lambda fn, done, *a: moves.append(a)
w.scope._reported = 2
w._refresh_filter()
check("no turret command was issued", not moves, str(moves))
check("combo still followed", w.filter_combo.currentData() == 2)

print("\n== an unknown position is not adopted ==")
# 0 / None is what the changer reports before homing. Adopting it would
# point every channel at a slot that does not exist.
for bogus in (0, None):
    w.scope._reported = bogus
    w._refresh_filter()
    check(f"position {bogus!r} ignored", w.filter_combo.currentData() == 2,
          f"combo shows {w.filter_combo.currentData()}")

print("\n== the poll stays off the wire while something else owns it ==")
w.scope._reported = 4
before = w.scope.reads
w.scan = object()
w._refresh_filter()
check("no read while a scan is running", w.scope.reads == before,
      f"{w.scope.reads - before} read(s)")
w.scan = None
w._tasks = [object()]
w._refresh_filter()
check("no read while a task holds the connection", w.scope.reads == before,
      f"{w.scope.reads - before} read(s)")
w._tasks = []
w._refresh_filter()
check("reads again once idle", w.filter_combo.currentData() == 4,
      f"combo shows {w.filter_combo.currentData()}")

print("\n== a steady turret costs nothing but the read ==")
seen = []
w._set_filter_column = lambda p: seen.append(p)
for _ in range(3):
    w._refresh_filter()
check("no redundant updates when it has not moved", not seen, str(seen))

w.scope = None
w.close()

print("\n== the saved configuration survives a connect ==")
# 2026-08-21: the cube lives in slot 5, the turret came up reading 1, and the
# connect overwrote every channel with 1 - so Auto focus swept through the
# wrong cube and found nothing at any height. Where the turret sits at
# connect is a starting state, not a preference.
w2 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w2._set_filter_column(5)                       # what _restore_settings leaves
check("the configured position is readable before the table is rebuilt",
      w2._configured_filter() == 5, str(w2._configured_filter()))

w2._set_filter_column(1)
check("and follows the table", w2._configured_filter() == 1)

# Rows disagreeing means there is no single position to defend.
w2.tbl.blockSignals(True)
w2.tbl.setItem(0, CH_FILTER, QTableWidgetItem("3"))
w2.tbl.blockSignals(False)
check("mixed rows report nothing configured", w2._configured_filter() is None,
      str(w2._configured_filter()))
w2.close()

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All filter sync checks passed.")
