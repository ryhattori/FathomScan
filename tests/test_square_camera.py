"""The Square camera window must guide a turn, not just report a number.

The measurement gives a MAGNITUDE and not a sign (stitchcheck.py: the sign
flips between the X and Y pairs and again on a mirrored axis), so the only way
to find which way to turn is to turn and look again. That makes the
better/worse verdict the actual feature, and this covers it - plus the patch
geometry, which has to stay a 3x3 or measure_geometry has no neighbors to
correlate along one of the axes.

    python tests/test_square_camera.py
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from fathomscan.gui import MainWindow, SquareCameraDialog  # noqa: E402
from fathomscan.tiling import compute_grid  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


def reading(rot, scale=0.984, pairs=(6, 6), signed=None, advantage=None,
            current=None):
    return {"rotation_deg": rot, "fov_scale": scale, "pairs": pairs,
            "rotation_signed": signed, "sign_advantage": advantage,
            "current_rotation": current, "lines": []}


def test_signed_display():
    """The user typed the magnitude into Rotate, watched the stitch get worse,
    and flipped the sign by hand (0.22 shown, -0.22 needed). When the sign was
    resolved on the patch, the dialog must say the number TO TYPE."""
    print("a resolved sign is shown as the number to type")
    d = SquareCameraDialog()
    # advantage is a ratio of mean seam-correlation peaks: 1.024 = 2.4%
    # better, which at seam resolution is a decisive, visible win.
    d.show_reading(reading(0.22, signed=-0.22, advantage=1.024))
    check("the Rotate value is spelled out with its sign",
          "-0.22" in d.reading.text(), d.reading.text())
    check("square-enough advice uses the signed value, not 0.00",
          "-0.22" in d.verdict.text() and "0.00" not in d.verdict.text(),
          d.verdict.text())
    check("the evidence is shown as a percentage",
          "2.4% better" in d.detail.text(), d.detail.text())

    d2 = SquareCameraDialog()
    d2.show_reading(reading(0.22))                 # sign could not be resolved
    check("an unresolved sign says so instead of pretending",
          "undecided" in d2.detail.text(), d2.detail.text())
    check("and the apply button stays disarmed", not d2.btn_apply.isEnabled())
    d.deleteLater()
    d2.deleteLater()


def test_apply_button():
    """The dialog's own button: armed when a sign was resolved, spelling out
    what it will write. (DECISIVE resolutions are additionally auto-applied
    by the done handler - see test_decisive_sign_is_auto_applied - but the
    dialog itself never writes settings; it emits, the window decides.)"""
    print("the dialog emits the signed value on a click, and never writes")
    d = SquareCameraDialog()
    got = []
    d.apply_requested.connect(got.append)
    check("disarmed before any reading", not d.btn_apply.isEnabled())

    d.show_reading(reading(0.22, signed=-0.22, advantage=1.02))
    check("armed once a sign is resolved", d.btn_apply.isEnabled())
    check("the button says what it will do", "-0.22" in d.btn_apply.text(),
          d.btn_apply.text())
    d.btn_apply.click()
    check("clicking emits the signed value", got == [-0.22], str(got))

    # A weak advantage (under ~0.8%) is a suggestion, never a command: the
    # button says "Try", the detail says either sign works.
    d.show_reading(reading(0.22, signed=0.22, advantage=1.004))
    check("a weak sign is offered as a try, not an instruction",
          "Try" in d.btn_apply.text() and "either sign" in d.btn_apply.text(),
          d.btn_apply.text())
    check("and the detail says either sign works",
          "either sign works" in d.detail.text(), d.detail.text())

    # The 12:4x incident: user holds -0.22, patch weakly says +0.23 - three
    # UI elements commanded the flip while the small print admitted noise.
    # A weak sign now DEFERS to a standing setting of the right magnitude.
    d.show_reading(reading(0.23, signed=0.23, advantage=1.007, current=-0.22))
    check("a weak sign defers to the setting in force",
          "your -0.22 is fine" in d.reading.text(), d.reading.text())
    check("the verdict says there is nothing to change",
          "nothing" in d.verdict.text() and "-0.22" in d.verdict.text(),
          d.verdict.text())
    check("and the apply button is disarmed", not d.btn_apply.isEnabled(),
          d.btn_apply.text())
    check("the detail names the churn as the enemy",
          "keep -0.22" in d.detail.text(), d.detail.text())

    d.show_error("nope")
    check("an error disarms it again", not d.btn_apply.isEnabled())
    d.deleteLater()


def test_verdicts():
    print("verdicts guide the turn")
    d = SquareCameraDialog()

    d.show_reading(reading(3.73))
    check("first reading says the direction is unknown",
          "either way" in d.verdict.text(), d.verdict.text())
    check("the angle is shown", "3.73" in d.reading.text(), d.reading.text())

    d.show_reading(reading(2.10))
    check("a fall says keep going",
          "BETTER" in d.verdict.text() and "same way" in d.verdict.text(),
          d.verdict.text())

    d.show_reading(reading(3.40))
    check("a rise says turn back",
          "WORSE" in d.verdict.text() and "OTHER way" in d.verdict.text(),
          d.verdict.text())

    # The whole point of the noise band: 0.05 deg is not evidence of anything,
    # and calling it BETTER would send someone turning the wrong way.
    d.show_reading(reading(3.36))
    check("a change inside the noise is not called an improvement",
          "No real change" in d.verdict.text(), d.verdict.text())

    d.show_reading(reading(0.31))
    check("square enough stops the loop and says what to do next",
          "Square enough" in d.verdict.text()
          and "either sign" in d.verdict.text(),
          d.verdict.text())

    check("history keeps every reading", d.history_view.toPlainText().count("\n") == 4,
          repr(d.history_view.toPlainText()))
    d.deleteLater()


def test_unmeasurable():
    print("a featureless patch is reported, not silently accepted")
    d = SquareCameraDialog()
    d.show_reading(reading(None))
    check("no pairs says so plainly", "no specimen" in d.verdict.text(),
          d.verdict.text())
    check("no angle is claimed", "deg" not in d.reading.text(), d.reading.text())
    d.deleteLater()


def test_patch_is_three_by_three():
    print("the patch has neighbors along both axes")
    fov = (2826.0, 2070.0)
    half = (fov[0] * MainWindow.SQUARE_PATCH_FIELDS / 2.0,
            fov[1] * MainWindow.SQUARE_PATCH_FIELDS / 2.0)
    x, y = 20000.0, 40000.0
    grid = compute_grid((x - half[0], y - half[1]), (x + half[0], y + half[1]),
                        fov, MainWindow.SQUARE_OVERLAP)
    check("3 columns", grid.n_cols == 3, f"{grid.n_cols}")
    check("3 rows", grid.n_rows == 3, f"{grid.n_rows}")
    check("overlap is generous enough to correlate",
          grid.overlap_x >= 0.20 and grid.overlap_y >= 0.20,
          f"{grid.overlap_x:.2f} x {grid.overlap_y:.2f}")


def test_decisive_sign_is_auto_applied():
    """A DECISIVE resolution (>=0.8% margin) that changes the MAGNITUDE is
    applied by the done handler without a click; a weak one only arms the
    button; and the geometry controls lock during a run.

    A same-magnitude SIGN FLIP is the exception, added 2026-08-22 after the
    box flipped +0.22 <-> -0.22 ten times in one session - each scan
    resolving -0.22, each restart reloading the stored +0.20 - while a
    direct measurement (rotating tiles with Mosaic._rotate and correlating:
    +0.20 -> dy 0, -0.20 -> dy -28 px) showed the POSITIVE value is the
    correct one for the render. Two measurement paths disagree on sign, so
    a flip is not something to apply behind the user's back."""
    print("a decisive sign is applied; a weak one waits for the button")
    for _n in ("warning", "information", "question", "critical"):
        setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))
    w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
    w.rot_spin.setValue(0.22)

    w._square_camera_done("", {"rotation_deg": 0.22, "rotation_signed": -0.22,
                               "sign_advantage": 1.016, "fov_scale": None,
                               "pairs": (3, 6), "lines": [], "report": None})
    check("a decisive same-magnitude FLIP is refused, not applied",
          abs(w.rot_spin.value() - 0.22) < 1e-9, f"{w.rot_spin.value():+.2f}")

    # A modest, decisive change of magnitude still lands without a click.
    w._square_camera_done("", {"rotation_deg": 1.20, "rotation_signed": 1.20,
                               "sign_advantage": 1.016, "fov_scale": None,
                               "pairs": (3, 6), "lines": [], "report": None})
    check("a decisive change of magnitude still applies",
          abs(w.rot_spin.value() - 1.20) < 1e-9, f"{w.rot_spin.value():+.2f}")

    # But a wild jump does not. 2026-08-22: -3.70 auto-applied four times
    # over a camera squared to 0.22, and the post-scan pass took 51.34,
    # 59.37 and 16.51 deg. A mount that really moved is a deliberate act -
    # the dialog's Apply button is armed and names the number.
    w.rot_spin.setValue(0.20)
    w._square_camera_done("", {"rotation_deg": 3.70, "rotation_signed": -3.70,
                               "sign_advantage": 1.016, "fov_scale": None,
                               "pairs": (3, 6), "lines": [], "report": None})
    check("a wild jump is NOT auto-applied",
          abs(w.rot_spin.value() - 0.20) < 1e-9, f"{w.rot_spin.value():+.2f}")

    w.rot_spin.setValue(0.22)
    w._square_camera_done("", {"rotation_deg": 0.22, "rotation_signed": -0.22,
                               "sign_advantage": 1.004, "fov_scale": None,
                               "pairs": (3, 6), "lines": [], "report": None})
    check("a weak resolution leaves the setting alone",
          abs(w.rot_spin.value() - 0.22) < 1e-9, f"{w.rot_spin.value():+.2f}")

    # The controls live in the "Image controls" tab, disabled until a scan
    # gives them a mosaic (2026-08-22) - a child of a disabled tab reports
    # disabled regardless of its own flag. Busy-locking only ever matters
    # during a run, which is exactly when the tab is enabled; enter that
    # state as _start_mosaic does.
    w.bottom_tabs.setTabEnabled(1, True)
    w._busy(True)
    check("the Rotate box locks while the hardware is busy",
          not w.rot_spin.isEnabled())
    check("so do the flips", not w.chk_flip_x.isEnabled()
          and not w.chk_flip_y.isEnabled())
    w._busy(False)
    check("and unlock after", w.rot_spin.isEnabled())
    w.close()


def test_button_is_reachable_before_a_scan():
    """It first shipped in the stitch bar, which is hidden until a mosaic
    exists - so the one control you need BEFORE scanning could only be reached
    after starting a scan. It belongs with the camera, being a property of how
    the camera sits in its mount."""
    print("the button is reachable before any scan has run")
    for _n in ("warning", "information", "question", "critical"):
        setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))
    w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
    w.show()
    check("the stitch bar is still hidden before a scan", not w.mosaic_bar.isVisible())
    check("the button is NOT in the stitch bar",
          not w.mosaic_bar.isAncestorOf(w.btn_square))
    check("the button is in the Camera box",
          w.sections["camera"].isAncestorOf(w.btn_square))
    w.sections["camera"].set_expanded(True)
    check("and is visible once that box is open", w.btn_square.isVisible())

    # A measurement drives the stage and the camera; starting one during a
    # scan would fight the scan for both.
    w._busy(True)
    check("disabled while something else owns the hardware",
          not w.btn_square.isEnabled())
    w._busy(False)
    check("enabled again afterwards", w.btn_square.isEnabled())
    w.close()



def test_wheel_cannot_edit_an_unfocused_box():
    """Rotate reached -20.00 - its own floor - between scans on 2026-08-22.

    Qt delivers wheel events to whatever spin box sits under the cursor,
    focused or not, so scrolling the settings panel walks every control it
    passes. A geometry value silently at its limit ruins a stitch and looks
    like a software fault.
    """
    print("the wheel cannot edit an unfocused spin box")
    from PySide6.QtCore import QPoint, QPointF
    from PySide6.QtGui import QWheelEvent

    w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
    w.rot_spin.setValue(0.20)
    w.rot_spin.clearFocus()
    ev = QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(0, 0),
                     QPoint(0, -120), Qt.NoButton, Qt.NoModifier,
                     Qt.ScrollUpdate, False)
    QApplication.instance().sendEvent(w.rot_spin, ev)
    check("scrolling over an unfocused Rotate box changes nothing",
          abs(w.rot_spin.value() - 0.20) < 1e-9, f"{w.rot_spin.value():+.2f}")
    check("the filter reports it swallowed the event",
          w.eventFilter(w.rot_spin, ev) is True)

    # The guard must not make spin boxes unusable: a box clicked into keeps
    # its wheel. Offscreen Qt will not grant focus without an active window,
    # so show it first - and if the platform still refuses, say so rather
    # than assert something the run never exercised.
    w.show()
    w.rot_spin.setFocus()
    QApplication.instance().processEvents()
    if w.rot_spin.hasFocus():
        check("a box clicked into still accepts the wheel",
              w.eventFilter(w.rot_spin, ev) is False)
    else:
        print("       (focus not grantable on this platform - "
              "focused-wheel path not exercised)")
    w.close()


def main():
    app = QApplication.instance() or QApplication([])
    test_verdicts()
    test_signed_display()
    test_apply_button()
    test_unmeasurable()
    test_patch_is_three_by_three()
    test_decisive_sign_is_auto_applied()
    test_button_is_reachable_before_a_scan()
    test_wheel_cannot_edit_an_unfocused_box()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {', '.join(FAILURES)}")
        return 1
    print("all square-camera checks passed")
    del app
    return 0


if __name__ == "__main__":
    sys.exit(main())
