"""The Updates button and its window (updates.py does the checking and the installing).

The button reads "Updates"; once a day, when the program starts, it looks for a newer version in the background
and reads "Update available" when there is one. A click shows what is installed and what is new, and offers
"Update and restart": the program closes, the update runs in a window of its own (updates.launch), and the program
starts again. The window draws itself in its own colors (STYLE), whichever program shows it.
"""
from __future__ import annotations

import html
import logging
import os
import time
from typing import Callable, Optional

from PySide6.QtCore import QSettings, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QApplication, QDialog, QFrame, QHBoxLayout, QLabel, QMessageBox, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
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


#: the window's own look (dark, like the programs'): cards per program, a badge for its state, the update button blue
STYLE = """
QDialog#updatesDialog { background: #16191d; color: #e6edf3; }
QLabel { color: #e6edf3; background: transparent; }
QLabel#updTitle { font-size: 18px; font-weight: 600; }
QLabel#updSub, QLabel#updDim { color: #8b949e; }
QFrame#updCard { background: #1b1f24; border: 1px solid #30363d; border-radius: 8px; }
QLabel#updName { font-size: 14px; font-weight: 600; }
QLabel#updBadge { border-radius: 9px; padding: 2px 10px; font-weight: 600; }
QLabel#updBadge[kind="news"] { background: #1f3a5c; color: #79b8ff; }
QLabel#updBadge[kind="ok"] { background: #1c3324; color: #3fb950; }
QLabel#updBadge[kind="warn"] { background: #3a2e14; color: #d29922; }
QLabel#updBadge[kind="busy"] { background: #262c33; color: #8b949e; }
QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; border: none; }
QPushButton { background: #21262d; border: 1px solid #3d444d; border-radius: 6px; padding: 7px 16px; color: #e6edf3; }
QPushButton:hover:!disabled { background: #2b3138; border-color: #4a9eff; }
QPushButton:disabled { color: #596270; background: #1b1f24; border-color: #30363d; }
QPushButton#updInstall { background: #4a9eff; border-color: #4a9eff; color: #0d1117; font-weight: 600; }
QPushButton#updInstall:hover:!disabled { background: #5fb0ff; }
QPushButton#updInstall:disabled { background: #26333f; border-color: #30363d; color: #596270; }
"""


def _sentence(text: str) -> str:
    return (text[:1].upper() + text[1:]).rstrip(".") + "." if text else ""


def _card(s) -> QFrame:
    """One program: its name and version, how it was installed, a badge for its state, and what is new."""
    card = QFrame()
    card.setObjectName("updCard")
    v = QVBoxLayout(card)
    v.setContentsMargins(16, 12, 16, 14)
    v.setSpacing(6)
    top = QHBoxLayout()
    name = QLabel(s.program.name)
    name.setObjectName("updName")
    have = " ".join(x for x in (s.version, f"({s.commit[:7]})" if s.commit else "") if x)
    ver = QLabel(have)
    ver.setObjectName("updDim")
    if s.update:
        n = s.behind or len(s.news)
        kind, badge = "news", (f"{n} new change{'s' if n != 1 else ''}" if n else "Update available")
    elif s.note:
        kind, badge = "warn", "Not checked"
    else:
        kind, badge = "ok", "Up to date"
    pill = QLabel(badge)
    pill.setObjectName("updBadge")
    pill.setProperty("kind", kind)
    pill.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
    top.addWidget(name)
    top.addWidget(ver)
    top.addStretch(1)
    top.addWidget(pill)
    v.addLayout(top)
    how = {"git": "A clone, updated with git", "package": "Installed with pip"}.get(s.source, "")
    if how:
        h = QLabel(how)
        h.setObjectName("updDim")
        v.addWidget(h)
    if s.update and s.news:
        shown = s.news[:12]
        more = max(s.behind, len(s.news)) - len(shown)
        items = "".join(f"<li style='margin-bottom:3px'>{html.escape(x)}</li>" for x in shown)
        if more > 0:
            items += f"<li style='color:#8b949e'>... and {more} more</li>"
        news = QLabel(f"<div style='color:#8b949e; margin-top:4px'>What's new</div>"
                      f"<ul style='margin-left:-20px; margin-top:4px'>{items}</ul>")
        news.setTextFormat(Qt.RichText)
        news.setWordWrap(True)
        news.setTextInteractionFlags(Qt.TextSelectableByMouse)
        v.addWidget(news)
    note = s.note if (s.note and (not s.update or not s.can_update)) else ""
    if note:
        t = QLabel(_sentence(note))
        t.setObjectName("updDim")
        t.setWordWrap(True)
        t.setTextInteractionFlags(Qt.TextSelectableByMouse)
        v.addWidget(t)
    return card


class UpdatesDialog(QDialog):
    def __init__(self, button: "UpdatesButton") -> None:
        super().__init__(button.window())
        self.button = button
        self.setObjectName("updatesDialog")
        self.setWindowTitle("Updates")
        self.setStyleSheet(STYLE)
        self.setMinimumSize(560, 380)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 20, 22, 18)
        lay.setSpacing(14)
        head = QHBoxLayout()
        head.setSpacing(14)
        icon = QLabel()
        pm = QApplication.windowIcon().pixmap(48, 48) if not QApplication.windowIcon().isNull() else None
        if pm is not None and not pm.isNull():
            icon.setPixmap(pm)
            head.addWidget(icon, 0, Qt.AlignTop)
        words = QVBoxLayout()
        words.setSpacing(2)
        title = QLabel(f"{button.names[0]} updates")
        title.setObjectName("updTitle")
        self.sub = QLabel("")
        self.sub.setObjectName("updSub")
        self.sub.setWordWrap(True)
        words.addWidget(title)
        words.addWidget(self.sub)
        head.addLayout(words, 1)
        lay.addLayout(head)
        self.cards = QVBoxLayout()
        self.cards.setSpacing(10)
        holder = QWidget()
        hv = QVBoxLayout(holder)
        hv.setContentsMargins(0, 0, 0, 0)
        hv.addLayout(self.cards)
        hv.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(holder)
        lay.addWidget(scroll, 1)
        row = QHBoxLayout()
        self.b_check = QPushButton("Check again")
        self.b_update = QPushButton("Update and restart")
        self.b_update.setObjectName("updInstall")
        self.b_update.setDefault(True)
        close = QPushButton("Close")
        row.addWidget(self.b_check)
        row.addStretch(1)
        row.addWidget(close)
        row.addWidget(self.b_update)
        lay.addLayout(row)
        self.b_check.clicked.connect(self.check)
        self.b_update.clicked.connect(self.install)
        close.clicked.connect(self.reject)
        self.text = self.sub                                    # (what describe() says, for scripts)
        button.checked.connect(self.show_states)
        if button.states is None:
            self.check()
        else:
            self.show_states(button.states)

    def _clear(self) -> None:
        while self.cards.count():
            w = self.cards.takeAt(0).widget()
            if w is not None:
                w.deleteLater()

    def check(self) -> None:
        self.sub.setText("Checking for updates...")
        self.b_check.setEnabled(False)
        self.b_update.setEnabled(False)
        for i in range(self.cards.count()):
            pill = self.cards.itemAt(i).widget().findChild(QLabel, "updBadge")
            if pill is not None:
                pill.setText("Checking...")
                pill.setProperty("kind", "busy")
                pill.style().unpolish(pill)
                pill.style().polish(pill)
        self.button.check_now()

    def show_states(self, states) -> None:
        self._clear()
        for s in states:
            self.cards.addWidget(_card(s))
        news = [s for s in states if s.update]
        if not states:
            self.sub.setText("Nothing to check.")
        elif news:
            self.sub.setText("A newer version is ready to install. " + self.button.names[0] +
                             " closes, updates in a window of its own, and starts again.")
        elif any(s.note for s in states):
            self.sub.setText("Some of it could not be checked.")
        else:
            self.sub.setText(f"Checked {time.strftime('%H:%M')}: everything is up to date.")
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
        """The program started again after its update, windowless (pythonw.exe): with python.exe each of its worker
        processes opened a console window (17 Dec 2026)."""
        exe = updates.python()
        windowless = os.path.join(os.path.dirname(exe), "pythonw.exe")
        return [windowless if os.name == "nt" and os.path.isfile(windowless) else exe, "-m",
                updates.PROGRAMS[self.names[0]].start]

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

