"""GUI regression tests. No hardware needed.

Guards the bug where the On column was a checkable QTableWidgetItem: its
checkbox only toggled when a click landed on the small indicator square, so
clicks elsewhere in the cell silently changed the selected row instead - and
"test selected channel" then fired whichever row the last click landed on.

Also covers the collapsible sections and the latching LED hold buttons.

    python tests/test_gui_channels.py
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QCheckBox, QMessageBox, QPushButton  # noqa: E402

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))

from fathomscan.gui import CH_ON, MainWindow  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


app = QApplication.instance() or QApplication([])
w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w.show()
app.processEvents()

boxes = []
for r in range(w.tbl.rowCount()):
    holder = w.tbl.cellWidget(r, CH_ON)
    boxes.append(holder.findChild(QCheckBox) if holder else None)

print("== structure ==")
check("every row has a real QCheckBox (not an item checkbox)", all(b is not None for b in boxes))
check("no per-row Test button - the lamp buttons above the image do that",
      w.tbl.columnCount() == 7, str(w.tbl.columnCount()))
check("all rows start enabled", all(w._row_enabled(r) for r in range(w.tbl.rowCount())))

print("\n== the two calibrations are grouped, and still fold separately ==")
# User request 2026-08-23: Field of view and Illumination reference are the
# things measured ONCE per objective, so they belong under one heading and
# out of the way - but each is long enough that it must fold on its own.
cal = w.sections.get("calibration")
check("there is a Calibration section", cal is not None)
if cal is not None:
    for key in ("fov", "flatref"):
        sub = w.sections.get(key)
        chain, p = [], (sub.parent() if sub else None)
        while p is not None:
            chain.append(p)
            p = p.parent()
        check(f"{key} is nested inside it", any(c is cal.body for c in chain))
    check("it sits directly after the stage connection box",
          list(w.sections).index("calibration")
          == list(w.sections).index("connection") + 1, str(list(w.sections)))
    cal.set_expanded(True)
    w.sections["fov"].set_expanded(True)
    check("opening one sub-section leaves the other folded",
          w.sections["fov"].is_expanded()
          and not w.sections["flatref"].is_expanded())
    # Put every section back as found - the next block checks that they all
    # start collapsed, and a probe must not be what breaks it.
    w.sections["fov"].set_expanded(False)
    cal.set_expanded(False)

print("\n== sections start folded and toggle ==")
check("at least 5 sections", len(w.sections) >= 5, str(len(w.sections)))
check("all start collapsed", all(not s.is_expanded() for s in w.sections.values()))
sec = w.sections["acquisition"]
QTest.mouseClick(sec.header, Qt.LeftButton)
app.processEvents()
check("clicking the header expands it", sec.is_expanded())
check("its body is visible", sec.body.isVisible())
QTest.mouseClick(sec.header, Qt.LeftButton)
app.processEvents()
check("clicking again collapses it", not sec.is_expanded())
w._set_all_sections(True)
check("expand all works", all(s.is_expanded() for s in w.sections.values()))
app.processEvents()

print("\n== a single click toggles, and only that row ==")
selection_before = w.tbl.currentRow()
QTest.mouseClick(boxes[1], Qt.LeftButton)
app.processEvents()
check("clicked row toggles off", not boxes[1].isChecked())
check("_row_enabled agrees", not w._row_enabled(1))
check("other rows untouched", boxes[0].isChecked() and boxes[2].isChecked())
check("selection not hijacked", w.tbl.currentRow() == selection_before)
check("_read_channels reflects it",
      [s.enabled for s in w._read_channels()] == [True, False, True])

print("\n== toggling is repeatable ==")
reliable = True
for i in range(12):
    QTest.mouseClick(boxes[2], Qt.LeftButton)
    app.processEvents()
    if boxes[2].isChecked() != (i % 2 == 1):
        reliable = False
check("12 consecutive clicks all registered", reliable)

print("\n== lamp buttons are per row, independent of selection ==")
check("disabled before connecting", not w._led_buttons[0].isEnabled())

fired, offed = [], []
w.scope = type("FakeScope", (), {
    "select_channel": lambda self, spec: fired.append(spec),
    "channel_off": lambda self, spec: offed.append(spec),
    "all_leds_off": lambda self: offed.append("all"),
})()
w._set_test_buttons_enabled(True)
app.processEvents()

# Firing a lamp is the job of the buttons above the image, and each is bound to
# its own row rather than to whatever the table has selected.
for r in range(w.tbl.rowCount()):
    w.tbl.setCurrentCell(0, 1)          # selection deliberately parked on row 0
    app.processEvents()
    w._hold_led(r, True)
    app.processEvents()
check("each lamp button fired exactly its own row",
      [s.led_channel for s in fired] == [1, 2, 3], str([s.led_channel for s in fired]))

print("\n== LED hold buttons latch, and only one at a time ==")
# Every entry is a lamp: the trailing "All off" button was removed, so any
# code still slicing it off with [:-1] would silently drop the last channel.
led_btns = w._led_buttons
check("one hold button per channel", len(led_btns) == w.tbl.rowCount(), str(len(led_btns)))
check("no 'All off' button remains", not any(b.text() == "All off" for b in led_btns),
      str([b.text() for b in led_btns]))
check("hold buttons are checkable", all(b.isCheckable() for b in led_btns))

fired.clear()
QTest.mouseClick(led_btns[0], Qt.LeftButton)
app.processEvents()
check("holding row 0 latches on", led_btns[0].isChecked())
check("it switched that channel on", fired and fired[-1].led_channel == 1)

QTest.mouseClick(led_btns[2], Qt.LeftButton)
app.processEvents()
check("holding another one releases the first", not led_btns[0].isChecked())
check("second one is on", led_btns[2].isChecked())
check("it switched channel 3 on", fired[-1].led_channel == 3)

offed.clear()
w._all_leds_off()
app.processEvents()
check("switching all off releases every hold button",
      not any(b.isChecked() for b in led_btns),
      str([(b.text(), b.isChecked()) for b in led_btns]))
check("and reaches the hardware", "all" in offed)

# The last lamp in particular: it used to be excluded by a [:-1] slice that
# assumed "All off" sat at the end of the list.
QTest.mouseClick(led_btns[-1], Qt.LeftButton)
app.processEvents()
check("the last lamp latches on", led_btns[-1].isChecked())
w._all_leds_off()
app.processEvents()
check("and is released with the rest", not led_btns[-1].isChecked())

print("\n== illumination strip sits above the image, not in the channels box ==")
right = w.centralWidget().widget(1)
def _stripped(item):
    """The strip inside its scroller.

    Both control strips sit in a horizontal QScrollArea so the window can be
    narrower than they are - on a 1280 px Remote Desktop screen they alone
    demanded 1877 px and the window could not maximise (2026-08-24).
    """
    widget = item.widget() if item is not None else None
    inner = getattr(widget, "widget", None)
    return inner() if callable(inner) else widget


check("first widget above the preview is the illumination bar",
      _stripped(right.layout().itemAt(0)) is w.illum_bar)
check("preview comes next", right.layout().itemAt(1).widget() is w.view)
check("one intensity box per channel", len(w._led_intensity) == w.tbl.rowCount())
check("one exposure box per channel", len(w._led_exposure) == w.tbl.rowCount())

print("\n== the boxes and the table stay in step ==")
from PySide6.QtWidgets import QDoubleSpinBox  # noqa: E402
from fathomscan.gui import CH_EXPOSURE, CH_GAIN, CH_INTENSITY  # noqa: E402

# The numeric cells are spin boxes, so the mouse wheel edits them in place.
check("intensity, exposure and gain cells are spin boxes",
      all(isinstance(w.tbl.cellWidget(r, c), QDoubleSpinBox)
          for r in range(w.tbl.rowCount()) for c in (CH_INTENSITY, CH_EXPOSURE, CH_GAIN)))
check("gain starts at 0 dB", all(c.gain_db == 0.0 for c in w._read_channels()))
w._led_intensity[1].setValue(0.42)
app.processEvents()
check("spin -> table", abs(w.tbl.cellWidget(1, CH_INTENSITY).value() - 0.42) < 1e-9,
      str(w.tbl.cellWidget(1, CH_INTENSITY).value()))
check("spin -> _read_channels", abs(w._read_channels()[1].intensity - 0.42) < 1e-9)
w._led_exposure[2].setValue(77_000)
app.processEvents()
check("exposure spin -> table", w.tbl.cellWidget(2, CH_EXPOSURE).value() == 77_000,
      str(w.tbl.cellWidget(2, CH_EXPOSURE).value()))
w.tbl.cellWidget(1, CH_INTENSITY).setValue(0.35)
app.processEvents()
check("table -> spin", abs(w._led_intensity[1].value() - 0.35) < 1e-6,
      str(w._led_intensity[1].value()))
check("both controls hold the same value to the same precision",
      w._led_intensity[1].decimals() == w.tbl.cellWidget(1, CH_INTENSITY).decimals())
w.tbl.cellWidget(0, CH_GAIN).setValue(6.0)
app.processEvents()
check("gain reaches the channel spec", w._read_channels()[0].gain_db == 6.0,
      str(w._read_channels()[0].gain_db))
check("and not the others", w._read_channels()[1].gain_db == 0.0)
# Scrolling a cell used to step it, matching Qt's default. That default is
# a hazard, not a feature: Qt delivers the wheel to whatever spin box is
# under the cursor, so scrolling a panel edits controls in passing. On
# 2026-08-22 it walked the Rotate box to -20.00 - its own floor - and
# ruined a stitch. The application filter now requires focus first, here as
# everywhere: click the cell, then scroll.
from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QWheelEvent  # noqa: E402
cell = w.tbl.cellWidget(2, CH_GAIN)
before = cell.value()
ev = QWheelEvent(QPointF(5, 5), QPointF(cell.mapToGlobal(QPoint(5, 5))), QPoint(0, 0),
                 QPoint(0, 120), Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
app.sendEvent(cell, ev)
check("scrolling an unfocused cell leaves it alone", cell.value() == before,
      f"{before} -> {cell.value()}")
check("and the filter says it swallowed the event",
      w.eventFilter(cell, ev) is True)

print("\n== filter selector ==")
check("filter combo exists with positions", w.filter_combo.count() >= 6)
w.filter_combo.setCurrentIndex(w.filter_combo.findData(5))
app.processEvents()
check("selecting a filter updates every channel row",
      [w.tbl.item(r, 3).text() for r in range(w.tbl.rowCount())] == ["5", "5", "5"])

print("\n== home control ==")
check("home button present", w.btn_home.text().startswith("Home"))
check("home-focus is opt-in (off by default)", not w.chk_home_focus.isChecked())

print("\n== filter column stays uniform (shared multiband cube) ==")
w._set_filter_column(5)
check("every row updated", [s.filter_position for s in w._read_channels()] == [5, 5, 5],
      str([s.filter_position for s in w._read_channels()]))

print("\n== settings round-trip ==")
w.corner_a, w.corner_b = (100.0, 200.0), (5000.0, 4000.0)
w.fov_x.setValue(1234.0)
w.overlap_spin.setValue(25.0)
cfg = w._config_dict()
w2 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w2._apply_config(cfg)
check("corners restored", w2.corner_a == (100.0, 200.0) and w2.corner_b == (5000.0, 4000.0))
check("fov restored", abs(w2.fov_x.value() - 1234.0) < 0.01)
check("overlap restored", abs(w2.overlap_spin.value() - 25.0) < 0.01)
check("channels restored",
      [c.led_channel for c in w2._read_channels()] == [1, 2, 3],
      str([c.led_channel for c in w2._read_channels()]))
w2.close()

w.scope = None
w.close()


print("\n== the log and the image controls are selectable tabs ==")
# Stacked (pre-2026-08-21), the controls appearing at scan start squeezed
# the log out with no way back. As tabs, the scan surfaces the controls
# ONCE and the user's choice wins from then on.
wt = MainWindow(restore=False, auto_camera=False, auto_stage=False)
check("two tabs", wt.bottom_tabs.count() == 2,
      str([wt.bottom_tabs.tabText(i) for i in range(wt.bottom_tabs.count())]))
check("Log is the default", wt.bottom_tabs.currentIndex() == 0
      and wt.bottom_tabs.tabText(0) == "Log", wt.bottom_tabs.tabText(0))
check("controls disabled before any mosaic",
      not wt.bottom_tabs.isTabEnabled(1))
check("the log widget lives in its tab", wt.bottom_tabs.widget(0) is wt.log_box)
_tab = wt.bottom_tabs.widget(1)
check("the mosaic bar lives in the other",
      _tab is wt.mosaic_bar
      or (hasattr(_tab, "widget") and _tab.widget() is wt.mosaic_bar))

# What _start_mosaic does when the scan begins:
wt.bottom_tabs.setTabEnabled(1, True)
wt.bottom_tabs.setCurrentIndex(1)
check("scan start can surface the controls", wt.bottom_tabs.currentIndex() == 1)
wt.bottom_tabs.setCurrentIndex(0)
check("and the user can switch back to the log",
      wt.bottom_tabs.currentIndex() == 0)
wt.close()

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All GUI checks passed.")
