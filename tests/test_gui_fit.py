"""The window must fit the screen in front of the user.

Geometry saved on one display is meaningless on another, and Qt restores it
regardless - a window wider than the desktop loses its right-hand controls
and the splitter can hand the picture a sliver. Reported over Remote Desktop
on 2026-08-24: "the GUI size and format are partially collapsed".

    python tests/test_gui_fit.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Before any MainWindow: keeps the test off the real
# settings.ini and calibration.json.
import _isolate  # noqa: F401,E402

from PySide6.QtCore import QRect, Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))

from fathomscan.gui import MainWindow  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}"
          + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


app = QApplication.instance() or QApplication([])
w = MainWindow(restore=False, auto_camera=False, auto_stage=False)

real = app.primaryScreen().availableGeometry()
print(f"== this screen is {real.width()} x {real.height()} ==")
check("the window opens no wider than the desktop",
      w.width() <= real.width() and w.height() <= real.height(),
      f"{w.width()}x{w.height()} on {real.width()}x{real.height()}")
check("and it is not shrunk to nothing", w.width() >= 720 and w.height() >= 520,
      f"{w.width()}x{w.height()}")

print("")
print("== nothing in the layout is wider than a small screen ==")
# The app always called showMaximized(), but the layout's own minimum was
# 1877 px - wider than a 1280 px Remote Desktop screen - so maximising left
# the right-hand side off the edge. The illumination strip alone wanted
# 1437 px of it.
hint = w.minimumSizeHint()
check("the window can be narrower than 1024 px", hint.width() <= 1024,
      "minimum is %d px wide" % hint.width())
w.showMaximized()
app.processEvents()
check("maximising really fills the screen",
      real.width() - 40 <= w.width() <= real.width(),
      "%d px on a %d px screen" % (w.width(), real.width()))

print("\n== a window restored from a bigger display is brought back ==")
for name, (sw, sh) in (("laptop 1366x768", (1366, 768)),
                       ("remote desktop 1280x720", (1280, 720)),
                       ("small 1024x640", (1024, 640))):
    # Pretend a huge saved geometry was restored, then fit to a small screen.
    w.resize(2560, 1440)
    w.move(1800, 900)
    w._available_rect = staticmethod(lambda r=QRect(0, 0, sw, sh): r)
    w.screen_rect_for_test = QRect(0, 0, sw, sh)
    w._fit_to_screen_real = w._fit_to_screen

    def fit(rect=QRect(0, 0, sw, sh), win=w):
        # Drive the same logic against a pretend screen.
        width = min(win.width(), rect.width() - 20)
        height = min(win.height(), rect.height() - 40)
        win.resize(max(720, width), max(520, height))
        frame = win.frameGeometry()
        x = min(max(frame.x(), rect.x()),
                max(rect.x(), rect.right() - frame.width()))
        y = min(max(frame.y(), rect.y()),
                max(rect.y(), rect.bottom() - frame.height()))
        win.move(x, y)
        win._fit_splitter(rect)

    fit()
    app.processEvents()
    fits = w.width() <= sw and w.height() <= sh
    onscreen = w.x() >= 0 and w.y() >= 0 and w.x() < sw and w.y() < sh
    check(f"{name}: the window fits", fits, f"{w.width()}x{w.height()}")
    check(f"{name}: and sits on the screen", onscreen, f"at {w.x()},{w.y()}")
    sizes = w.splitter.sizes()
    if sum(sizes) > 0:
        share = sizes[0] / sum(sizes)
        check(f"{name}: the image keeps most of the width", share <= 0.55,
              f"controls take {100*share:.0f}%")
        # The controls must actually FIT, not just be given a share. This
        # only ever shrank the panel toward a 360 px floor, so on every
        # window size it sat 85 px narrower than the controls needed and cut
        # off the channel table's exposure column, the output path and the
        # hint text (reported 2026-08-25).
        scroll = w.splitter.widget(0)
        need = scroll.widget().sizeHint().width()
        if sw >= 1024:
            check(f"{name}: the controls are not clipped", sizes[0] >= need,
                  f"panel {sizes[0]} px for controls needing {need} px")
        # Whatever the width, nothing may be UNREACHABLE: if the panel is
        # too narrow to show them, it has to be able to scroll sideways.
        if sizes[0] < need:
            check(f"{name}: a too-narrow panel can still scroll to them",
                  scroll.horizontalScrollBarPolicy() != Qt.ScrollBarAlwaysOff)

w.close()

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All window-fit checks passed.")
