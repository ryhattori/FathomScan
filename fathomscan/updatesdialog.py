"""The Updates button and its window (updates.py does the checking and the installing).

The button reads "Updates"; once a day, when the program starts, it looks for a newer version in the background
and reads "Update available" when there is one. A click shows what is installed and what is new, and offers
"Update and restart": the program closes, the update runs in a console window of its own, and the program
starts again. Both programs keep this file to the letter.
"""
from __future__ import annotations

import html
import logging
import os
import time
from typing import Callable, Optional

from PySide6.QtCore import QSettings, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QApplication, QDialog, QDialogButtonBox, QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

from . import updates

log = logging.getLogger(__name__)

CHECK_EVERY_S = 24 * 3600
KEY_LAST = "updates/last_check"


class _Check(QThread):
    """The check, off the window's thread (git fetch and GitHub can take seconds)."""
    done = Signal(list)

    def __init__(self, names, parent=None) -> None:
        super().__init__(parent)
        self.names = list(names)

    def run(self) -> None:  # noqa: D102 - Qt's
        try:
            states = updates.check_all(self.names)
        except Exception as exc:                               # noqa: BLE001 - a check must never take the program down
            log.warning("update check: %s", exc)
            states = []
        self.done.emit(states)


def describe(states) -> str:
    """What is installed and what is new, as rich text."""
    if not states:
        return "Nothing to check."
    parts = []
    for s in states:
        have = " ".join(x for x in (s.version, f"({s.commit[:7]})" if s.commit else "") if x)
        how = {"git": "a clone, updated with git", "package": "installed with pip"}.get(s.source, "")
        head = f"<b>{html.escape(s.program.name)}</b> {html.escape(have)}"
        if how:
            head += f" <span style='color:gray'>- {how}</span>"
        if s.update:
            n = s.behind or len(s.news)
            body = f"<b>{n} new change{'s' if n != 1 else ''}:</b>" if n else "<b>A newer version:</b>"
            shown = s.news[:12]
            body += "<ul style='margin-top:2px'>" + "".join(f"<li>{html.escape(x)}</li>" for x in shown)
            if len(s.news) > len(shown) or (s.behind and s.behind > len(shown)):
                body += f"<li>... and {max(s.behind, len(s.news)) - len(shown)} more</li>"
            body += "</ul>"
            if not s.can_update:
                body += f"<i>{html.escape(s.note[:1].upper() + s.note[1:])}.</i>"
        elif s.note:
            body = f"<i>{html.escape(s.note[:1].upper() + s.note[1:])}.</i>"
        else:
            body = "Up to date."
        parts.append(f"<p>{head}<br>{body}</p>")
    return "".join(parts)


class UpdatesDialog(QDialog):
    def __init__(self, button: "UpdatesButton") -> None:
        super().__init__(button.window())
        self.button = button
        self.setWindowTitle("Updates")
        self.setMinimumWidth(520)
        self.text = QLabel()
        self.text.setTextFormat(Qt.RichText)
        self.text.setWordWrap(True)
        self.text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Close)
        self.b_check = self.buttons.addButton("Check again", QDialogButtonBox.ActionRole)
        self.b_update = self.buttons.addButton("Update and restart", QDialogButtonBox.AcceptRole)
        self.b_update.setDefault(True)
        self.b_check.clicked.connect(self.check)
        self.b_update.clicked.connect(self.install)
        self.buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(self.text)
        lay.addWidget(self.buttons)
        button.checked.connect(self.show_states)
        if button.states is None:
            self.check()
        else:
            self.show_states(button.states)

    def check(self) -> None:
        self.text.setText("Checking...")
        self.b_check.setEnabled(False)
        self.b_update.setEnabled(False)
        self.button.check_now()

    def show_states(self, states) -> None:
        self.text.setText(describe(states))
        self.b_check.setEnabled(True)
        self.b_update.setEnabled(any(s.can_update for s in states))

    def install(self) -> None:
        if self.button.install():
            self.accept()


class UpdatesButton(QPushButton):
    """"Updates": names are the programs to keep up to date (keys of updates.PROGRAMS), the first one this program;
    settings() gives the QSettings to remember the last check in; busy() says why the program cannot close now
    (a scan is running), or ''."""
    checked = Signal(list)

    def __init__(self, names, settings: Callable[[], QSettings], busy: Optional[Callable[[], str]] = None,
                 parent: Optional[QWidget] = None) -> None:
        super().__init__("Updates", parent)
        self.setObjectName("updatesButton")
        self.names = list(names)
        self._settings = settings
        self._busy = busy or (lambda: "")
        self.states: Optional[list] = None
        self._thread: Optional[_Check] = None
        self._plain_tip = f"Check for a newer {self.names[0]} and install it"
        self.setToolTip(self._plain_tip)
        bold = self.font()
        bold.setBold(True)                                      # room for its longer, bold text from the start:
        from PySide6.QtGui import QFontMetrics                  # noqa: PLC0415 - a corner widget is not laid out again
        self.setMinimumWidth(QFontMetrics(bold).horizontalAdvance("Update available") + 36)
        self.clicked.connect(self.open)

    # ---- checking
    def schedule_check(self) -> None:
        """Look for an update in the background, at most once a day. Called when the program starts."""
        try:
            last = float(self._settings().value(KEY_LAST, 0) or 0)
        except (TypeError, ValueError):
            last = 0.0
        if time.time() - last >= CHECK_EVERY_S:
            self.check_now()

    def check_now(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            return
        self._thread = _Check(self.names, self)
        self._thread.done.connect(self._found)
        self._thread.start()

    def _found(self, states) -> None:
        self.set_states(states)
        if any(not s.note or s.update for s in states):         # an answer, not only "could not be checked"
            s = self._settings()
            s.setValue(KEY_LAST, time.time())
            s.sync()

    def set_states(self, states) -> None:
        self.states = list(states)
        news = [s for s in self.states if s.update]
        self.setText("Update available" if news else "Updates")
        self.setProperty("news", bool(news))                    # the stylesheet draws it bold (widgets.py)
        self.style().unpolish(self)
        self.style().polish(self)
        self.setToolTip("; ".join(s.summary for s in news) + ". Click to see it and install it." if news else self._plain_tip)
        self.checked.emit(self.states)

    # ---- the window, and installing
    def open(self) -> None:
        UpdatesDialog(self).exec()

    def restart_command(self) -> list:
        return [updates.python(), "-m", updates.PROGRAMS[self.names[0]].start]

    def install(self) -> bool:
        """Close the program, update, start again. False when nothing was started."""
        commands = updates.steps(self.states or [])
        if not commands:
            return False
        why = self._busy()
        if why:
            QMessageBox.information(self, "Updates", f"{why}\n\nUpdate when it has finished.")
            return False
        name = self.names[0]
        try:
            helper = updates.launch(commands, self.restart_command(), name, os.getpid())
        except OSError as exc:
            QMessageBox.warning(self, "Updates", f"The update could not be started:\n{exc}")
            return False
        for w in QApplication.topLevelWidgets():                # every window gets its say (unsaved work)
            if w.isVisible() and not isinstance(w, QDialog) and not w.close():
                helper.kill()
                QMessageBox.information(self, "Updates", f"{name} was not closed, so nothing was updated.")
                return False
        QApplication.quit()
        return True

