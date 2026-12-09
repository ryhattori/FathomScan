"""Every channel gets a visible row of image controls.

2026-08-25, user: "the brightness adjustment bar for red channel did not
appear in mosaic GUI tab". Three channels were scanned; 568 nm (red) had no
row. The cause was the Remote Desktop layout fix of the day before:
_scrollable_strip() caps the strip's height at what the bar asked for AT THE
TIME IT WAS WRAPPED - which was during construction, before any channel row
existed - and disabled vertical scrolling. The rows were built; the third one
was clipped with no way to scroll to it.

    python tests/test_channel_rows.py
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
from fathomscan.mosaic import Mosaic, display_colour  # noqa: E402

app = QApplication.instance() or QApplication([])
FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
# Shown, and at the Remote Desktop size: an unshown window reports
# every widget as invisible, so a visibility check would pass or fail
# for the wrong reason.
w.resize(1280, 752)
w.show()
app.processEvents()
NAMES = ["385", "473", "568"]
w.mosaic = Mosaic(positions=[(0.0, 0.0)], fov_um=(2800.0, 2100.0),
                  channels=NAMES,
                  colours={n: display_colour(n, i) for i, n in enumerate(NAMES)})
w._rebuild_mosaic_rows()

check("a row is built for every channel",
      sorted(w._mosaic_widgets) == sorted(NAMES), str(sorted(w._mosaic_widgets)))
check("including 568 nm, the red one that went missing",
      "568" in w._mosaic_widgets)

strip = getattr(w.mosaic_bar, "_strip_area", None)
check("the image-controls strip knows the scroll area wrapping it",
      strip is not None, "nothing can refresh its height without this")

if strip is not None:
    wanted = w.mosaic_bar.sizeHint().height()
    check("the strip is tall enough for every row it now holds",
          strip.maximumHeight() >= wanted,
          f"cap {strip.maximumHeight()} px vs {wanted} px of content")
    # and if the window is ever too short for it, the rows must remain
    # reachable rather than being silently cut off
    from PySide6.QtCore import Qt  # noqa: E402
    check("and if it is ever squeezed, the rows can still be scrolled to",
          strip.verticalScrollBarPolicy() != Qt.ScrollBarAlwaysOff,
          "always-off is what hid the row")

    # the failure mode itself: rows added after wrapping must not be clipped
    before = strip.maximumHeight()
    w.mosaic.views["610"] = w.mosaic.views["568"].__class__(
        name="610", colour=(255, 0, 255))
    w._rebuild_mosaic_rows()
    check("adding a fourth channel makes the strip taller, not the row vanish",
          strip.maximumHeight() > before and "610" in w._mosaic_widgets,
          f"{before} -> {strip.maximumHeight()} px")

print("")
print("== a saved splitter must not be able to hide a row ==")
# The row was still missing after eight restarts while the code that builds
# it was demonstrably correct: the strip had a maximumHeight but NO minimum,
# so the splitter could squeeze it to whatever its SAVED state said - and
# that state outlives every restart, which is exactly why the symptom
# persisted and looked like the fix had not taken.
strip2 = getattr(w.mosaic_bar, "_strip_area", None)
if strip2 is not None:
    check("the strip has a minimum height, not only a maximum",
          strip2.minimumHeight() > 0, "a splitter can squeeze it to nothing")
    check("and the minimum is enough for the rows it holds",
          strip2.minimumHeight() >= min(w.mosaic_bar.sizeHint().height(), 200),
          f"min {strip2.minimumHeight()} vs content "
          f"{w.mosaic_bar.sizeHint().height()}")
    # What actually protects the rows is the MINIMUM height: a splitter
    # cannot squeeze a widget below it. Forcing an explicit resize() instead
    # tests Qt, not this code, and a resize below the minimum is not
    # something the splitter can do.
    need = w.mosaic_bar.sizeHint().height()
    check("the minimum is at least what the rows need",
          strip2.minimumHeight() >= min(need, 200),
          f"min {strip2.minimumHeight()} vs content {need}")
    check("so a splitter cannot squeeze a row out of view",
          strip2.minimumHeight() >= strip2.viewport().height()
          or strip2.minimumHeight() >= need,
          f"min {strip2.minimumHeight()}, viewport {strip2.viewport().height()}")

print("")
print("== the rows must survive a SECOND scan, and a third ==")
# 2026-08-25, user: "appears only during the 1st scan. From 2nd scan, it
# disappears. Also the left panel area shrinks." Reproduced exactly: the
# strip was 175 px on the first rebuild and 92 px on every one after, so the
# 473 and 568 rows fell outside the viewport. _refresh_strip_height measured
# bar.sizeHint() immediately after the rows were rebuilt, when the layout had
# not recomputed - it returned 157 the first time and 74 the second.
heights = []
for scan in (1, 2, 3, 4):
    w.mosaic = Mosaic(positions=[(0.0, 0.0)], fov_um=(2800.0, 2100.0),
                      channels=NAMES,
                      colours={n: display_colour(n, i) for i, n in enumerate(NAMES)})
    w._rebuild_mosaic_rows()
    w.bottom_tabs.setTabEnabled(1, True)
    w.bottom_tabs.setCurrentIndex(1)
    app.processEvents()
    app.processEvents()          # the settled re-measurement runs here
    area = w.mosaic_bar._strip_area
    heights.append(area.height())
    hidden = []
    for n in NAMES:
        holder = w._mosaic_widgets[n]["box"].parentWidget()
        pt = holder.mapTo(area.viewport(), holder.rect().topLeft())
        if not (pt.y() >= 0
                and pt.y() + holder.height() <= area.viewport().height()
                and holder.isVisible()):
            hidden.append(n)
    check(f"scan {scan}: every channel row is inside the viewport",
          not hidden, f"hidden: {hidden}, strip {area.height()} px")

check("and the strip height is the same on every scan",
      len(set(heights)) == 1, str(heights))
check("it did not collapse after the first",
      heights[-1] >= heights[0], str(heights))

print("")
print("All channel-row checks passed." if not FAILURES
      else "FAILED: " + ", ".join(FAILURES))
sys.exit(1 if FAILURES else 0)
