"""The mouse wheel must not change a value it is only passing over.

Qt hands the wheel to spin boxes and combo boxes whether or not they have
focus, so scrolling down the control panel silently rewrites whatever is
under the pointer. On this instrument that is a real hazard: the value that
changed is the one the next scan uses, and nothing announces it. The tile
rotation lives in the image-controls tab, and a stray scroll over it
rewrites the camera angle every later scan is placed with.

    python tests/test_wheel_guard.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Before any MainWindow: keeps the test off the real settings.ini and
# calibration.json (tests/_isolate.py).
import _isolate  # noqa: F401,E402

from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QWheelEvent  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QAbstractSpinBox, QApplication, QComboBox, QMessageBox, QSlider,
)

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))

from fathomscan.gui import MainWindow  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


def spin(widget, degrees=-120):
    """Send one wheel notch to `widget`, the way a mouse does."""
    pos = QPointF(widget.rect().center())
    ev = QWheelEvent(pos, widget.mapToGlobal(QPoint(0, 0)) + QPoint(1, 1),
                     QPoint(0, degrees), QPoint(0, degrees),
                     Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
    QApplication.sendEvent(widget, ev)
    QApplication.processEvents()


def value_controls(root):
    out = []
    for kind in (QAbstractSpinBox, QComboBox, QSlider):
        out.extend(root.findChildren(kind))
    return out


app = QApplication.instance() or QApplication([])
w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w.resize(1280, 752)
w.show()
app.processEvents()

controls = value_controls(w)
print(f"== {len(controls)} value controls in the window ==")

print("")
print("== the wheel is refused unless the control has been clicked into ==")
moved = []
for c in controls:
    if not c.isEnabled():
        continue
    c.clearFocus()
    before = c.value() if hasattr(c, "value") else c.currentIndex()
    spin(c)
    after = c.value() if hasattr(c, "value") else c.currentIndex()
    if before != after:
        moved.append((type(c).__name__, c.toolTip()[:40].replace("\n", " "),
                      before, after))
check("no unfocused control changed value", not moved,
      "; ".join(f"{k} {t!r} {b}->{a}" for k, t, b, a in moved[:4]))

print("")
print("== the wheel reaches the panel behind the control ==")
# Protecting the value is only half of it. Swallowing the event outright
# left the wheel DEAD over most of the panel - 25 of its visible widgets
# are spin boxes - so it now goes to the scroll area instead.
for sec in w.sections.values():
    sec.set_expanded(True)
app.processEvents()
w._refit_panel()
app.processEvents()
scroll = w.splitter.widget(0)
bar = scroll.verticalScrollBar()
visible = [c for c in scroll.widget().findChildren(QAbstractSpinBox)
           if c.isVisible() and hasattr(c, "value")]
check("the panel is long enough to scroll", bar.maximum() > 0,
      f"range 0..{bar.maximum()}")
if visible and bar.maximum() > 0:
    target = visible[0]
    target.clearFocus()
    bar.setValue(0)
    app.processEvents()
    before = target.value()
    spin(target)
    check("the value under the pointer is untouched", target.value() == before,
          f"{before} -> {target.value()}")
    check("but the panel scrolled", bar.value() != 0,
          "the wheel is dead over every spin box in the panel")
    # In the settings panel a box clicked into is no exception: it keeps its
    # focus, and scrolling the panel past it again changed it (user, 12 Oct
    # 2026). The panel scrolls instead.
    target.setFocus(Qt.MouseFocusReason)
    app.processEvents()
    if target.hasFocus():
        was = target.value()
        bar.setValue(0)
        app.processEvents()
        spin(target)
        check("a control clicked into is not changed by the wheel either",
              target.value() == was, f"{was} -> {target.value()}")
        check("and the panel still scrolled", bar.value() != 0)
    combos = [c for c in scroll.widget().findChildren(QComboBox) if c.isVisible() and c.count() > 1]
    if combos:
        cb = combos[0]
        cb.setFocus(Qt.MouseFocusReason)
        app.processEvents()
        idx = cb.currentIndex()
        spin(cb)
        check("nor is a drop-down clicked into", cb.currentIndex() == idx, f"{idx} -> {cb.currentIndex()}")

# Note on what is NOT asserted here: the controls keep Qt's default
# WheelFocus policy, and that is fine. The filter refuses the event before
# Qt can deliver it, so a wheel can never hand a control focus and then
# start editing it - the checks above prove that directly, which is worth
# more than asserting a policy that only matters if the filter fails.

print("")
print("== the image view keeps its own wheel, which is how it zooms ==")
check("the preview is not caught by the guard",
      not isinstance(w.view, (QAbstractSpinBox, QComboBox, QSlider)))

print("")
print("== the rebuilt illumination strip is guarded again ==")
w._rebuild_led_bar(w._read_channels_quiet() or [])
app.processEvents()
strip = value_controls(w.illum_bar)
moved = []
for c in strip:
    if not c.isEnabled() or not hasattr(c, "value"):
        continue
    c.clearFocus()
    before = c.value()
    spin(c)
    if c.value() != before:
        moved.append(c.toolTip()[:40])
check("exposure and intensity survive a scroll after a rebuild", not moved,
      "; ".join(moved[:3]))

print("")
print(f"FINAL: {'all passed' if not FAILURES else 'FAILED: ' + ', '.join(FAILURES)}")
sys.exit(1 if FAILURES else 0)
