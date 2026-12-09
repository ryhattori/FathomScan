"""No channel-table column may clip what is in it.

A 300000 us exposure rendered as "30000" in the window and in the README
screenshot (2026-08-29). Nothing was wrong with the number - the table and the
strip above the image agreed - but a user reading a wrong exposure off the
screen has no way to know that.

Two Qt behaviors combine to cause it, and both have to stay fixed:

  * the numeric cells hold real QDoubleSpinBoxes, and a column sized by
    ResizeToContents measures the ITEMS, never a cell widget - so the widget's
    own width is invisible to it;
  * Stretch divides the leftover space EQUALLY, so the widest widget is always
    the one that gets squeezed, however wide the panel is.

Three attempts to fix it by changing resize modes alone each just moved the
clipping to another column, because at the panel width of the day the columns
genuinely did not fit: they needed 366 px of a 351 px viewport.

WHY THIS TEST FORCES A WIDTH INSTEAD OF READING THE REAL ONE. The offscreen Qt
platform has no font database, so every spin box reports the same placeholder
size hint and the original symptom cannot occur there at all - a first version
of this test passed happily against the broken code. So it plants a width that
no font could produce and checks the column follows it, which exercises the
mechanism on any platform.

    python tests/test_channel_columns.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Before any MainWindow: keeps the test off the real
# settings.ini and calibration.json.
import _isolate  # noqa: F401,E402

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))

from fathomscan.gui import CH_EXPOSURE, MainWindow  # noqa: E402

WIDE = 200  # px: past anything Stretch would hand out at this window size

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}"
          + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


def needs(tbl, header, col):
    """The width this column has to have for nothing in it to be cut off."""
    want = header.sectionSizeHint(col)
    for row in range(tbl.rowCount()):
        widget = tbl.cellWidget(row, col)
        if widget is not None:
            want = max(want, widget.sizeHint().width())
    return want


app = QApplication.instance() or QApplication([])
w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w.resize(1280, 860)
w.show()
app.processEvents()
w.sections["acquisition"].set_expanded(True)
app.processEvents()
w._refit_panel()
app.processEvents()

tbl = w.tbl
header = tbl.horizontalHeader()
headers = [tbl.horizontalHeaderItem(c).text() for c in range(tbl.columnCount())]

print("Every column is wide enough for what it holds")
for col in range(tbl.columnCount()):
    check(f"{headers[col]!r}",
          tbl.columnWidth(col) >= needs(tbl, header, col),
          f"column is {tbl.columnWidth(col)} px, needs {needs(tbl, header, col)}")

print()
print("The columns fit in the table, so nothing is pushed out of sight")
total = sum(tbl.columnWidth(c) for c in range(tbl.columnCount()))
check("no horizontal scrollbar is needed",
      total <= tbl.viewport().width(),
      f"columns total {total} px in a {tbl.viewport().width()} px viewport")

print()
print("A cell that needs an unusual amount of room gets it")
# What a six-digit exposure did in a real font, made explicit so it shows up
# on a platform with no fonts at all.
spin = tbl.cellWidget(0, CH_EXPOSURE)
check("the exposure cell is a widget, not a plain item", spin is not None)
check("the table sizes its own columns",
      hasattr(w, "_size_table_columns"),
      "no _size_table_columns - the columns are left to Qt's resize modes, "
      "which cannot see a cell widget's width")
if spin is not None and hasattr(w, "_size_table_columns"):
    spin.setMinimumWidth(WIDE)
    w._size_table_columns()
    app.processEvents()
    w._refit_panel()
    app.processEvents()
    check("the exposure column grew to fit it",
          tbl.columnWidth(CH_EXPOSURE) >= WIDE,
          f"column is {tbl.columnWidth(CH_EXPOSURE)} px, needs {WIDE}")
    check("the table asks the panel for the room",
          tbl.minimumWidth() >= WIDE,
          f"table minimum width is {tbl.minimumWidth()} px")
    check("and the other columns were not squeezed to pay for it",
          all(tbl.columnWidth(c) >= needs(tbl, header, c)
              for c in range(tbl.columnCount())),
          str([(headers[c], tbl.columnWidth(c), needs(tbl, header, c))
               for c in range(tbl.columnCount())
               if tbl.columnWidth(c) < needs(tbl, header, c)]))

print()
print("Widening the window must not undo any of it")
w.resize(1700, 860)
app.processEvents()
w._refit_panel()
app.processEvents()
for col in range(tbl.columnCount()):
    check(f"{headers[col]!r} still fits",
          tbl.columnWidth(col) >= needs(tbl, header, col),
          f"column is {tbl.columnWidth(col)} px, needs {needs(tbl, header, col)}")

w.close()

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All channel-column checks passed.")
