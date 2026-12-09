"""The Bleed-through dialog, the same in the scan window, the image window and the atlas window (unmix.py)."""

from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLabel, QPushButton,
)

from .widgets import row

INTRO = ("A fluorophore that also shows in another channel shows there as a fixed fraction of its own\n"
         "channel's signal above the tissue at large - tdTomato in the 473 channel through this microscope's\n"
         "multiband filter. That fraction is taken off the channel it shows in. The stitched files are not\n"
         "changed: the rule is kept beside them (bleedthrough.json), and the scan window, the image window\n"
         "and the atlas window all show the corrected channel.")

MEASURE_TIP = ("How far the target channel rises with the source's brightest 0.5 % (against the tissue at\n"
               "large). Right only where the source's fluorophore is the one bright thing in the target\n"
               "channel there - a single-label brain (tdTomato alone). Where a real label shows in both\n"
               "channels in the same cells, type the fraction measured on a single-label slide.")


def guess_pair(channels: list) -> tuple:
    """(target, source) to offer first: the second-longest wavelength under the longest (473 under 568)."""
    def nm(c):
        try:
            return float(c)
        except ValueError:
            return 0.0
    by = sorted(channels, key=nm)
    return (by[-2], by[-1]) if len(by) >= 2 else (by[0], by[0])


def ask_rule(parent, channels: list, now: Optional[dict], measure: Optional[Callable[[str, str], tuple]] = None,
             what: str = "", check_text: str = "", check_value: bool = False) -> Optional[tuple]:
    """Ask which channel to correct, from which, by how much. `now` the rule in force ({target: {source:
    fraction}}); `measure(target, source)` -> (fraction, note) for 'Measure'; `what` a line on what it applies to;
    `check_text` an extra tick box (with `check_value`). Returns (rule - {} for none, the tick) or None if
    canceled."""
    channels = [str(c) for c in channels]
    now = now or {}
    dlg = QDialog(parent)
    dlg.setWindowTitle("Bleed-through")
    form = QFormLayout(dlg)
    intro = QLabel(INTRO + (f"\n\n{what}" if what else ""))
    intro.setObjectName("hint")
    form.addRow(intro)
    cmb_t, cmb_s = QComboBox(), QComboBox()
    cmb_t.addItems(channels)
    cmb_s.addItems(channels)
    t0 = next(iter(now), None)
    s0 = next(iter(now[t0]), None) if t0 else None
    if t0 is None:
        t0, s0 = guess_pair(channels)
    cmb_t.setCurrentText(t0)
    cmb_s.setCurrentText(s0)
    spn = QDoubleSpinBox()
    spn.setRange(0.0, 500.0)
    spn.setDecimals(2)
    spn.setSingleStep(0.5)
    spn.setSuffix(" %")
    spn.setKeyboardTracking(False)
    spn.setToolTip("The fraction of the source channel's signal (above its tissue at large) taken off the target\n"
                   "channel. 0 takes nothing off.")
    spn.setValue(100.0 * now.get(t0, {}).get(s0, 0.0))
    note = QLabel("")
    note.setObjectName("hint")
    note.setWordWrap(True)
    widgets = [spn]
    if measure is not None:
        btn = QPushButton("Measure")
        btn.setToolTip(MEASURE_TIP)

        def go():
            t, s = cmb_t.currentText(), cmb_s.currentText()
            if t == s:
                note.setText("Choose two channels.")
                return
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                frac, text = measure(t, s)
            except Exception as exc:                            # noqa: BLE001
                frac, text = 0.0, f"Not measured: {exc}"
            finally:
                QApplication.restoreOverrideCursor()
            if frac > 0:
                spn.setValue(100.0 * frac)
            note.setText(text)
        btn.clicked.connect(go)
        widgets.append(btn)
    form.addRow("Take off", cmb_t)
    form.addRow("a fraction of", cmb_s)
    form.addRow("Fraction", row(*widgets, stretch_last=False))
    form.addRow(note)
    chk = None
    if check_text:
        chk = QCheckBox(check_text)
        chk.setChecked(bool(check_value))
        form.addRow(chk)
    bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.Reset)
    bb.button(QDialogButtonBox.Ok).setText("Apply")
    bb.button(QDialogButtonBox.Reset).setText("No correction")
    bb.button(QDialogButtonBox.Reset).clicked.connect(lambda: (spn.setValue(0.0), dlg.accept()))
    bb.accepted.connect(dlg.accept)
    bb.rejected.connect(dlg.reject)
    form.addRow(bb)
    if dlg.exec() != QDialog.Accepted:
        return None
    t, s, k = cmb_t.currentText(), cmb_s.currentText(), spn.value() / 100.0
    return ({t: {s: k}} if (k > 0 and t != s) else {}), (chk.isChecked() if chk is not None else False)
