"""PySpin added from FathomScan's own window: the camera's Python package (Teledyne FLIR's spinnaker_python wheel,
which cannot be redistributed) installed into the Python FathomScan runs in, for a user who left the installer's
PySpin page empty or installed the Spinnaker SDK later.

- find_wheel(): a wheel for this Python in Downloads (as unzipped from the Spinnaker download, or still in its zip);
- check_wheel(): why a file is not one this Python can install, or "";
- install_command(): pip, held to the installer's pinned versions when FathomScan was installed by its installer;
- PySpinDialog: the window - the SDK's and the wheel's steps, a file field, Install, its output, and Restart.

PySpin is read when FathomScan starts (camera.py), so FathomScan starts again to use it.
"""
from __future__ import annotations

import os
import queue
import subprocess
import sys
import tempfile
import threading
import zipfile
from pathlib import Path

from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit,
                               QProgressBar, QPushButton, QVBoxLayout)

from . import updates

SPINNAKER_PAGE = "https://www.teledynevisionsolutions.com/products/spinnaker-sdk/"
LAUNCHER_PAGE = "https://www.zaber.com/zaber-launcher#download"


def pyspin_installed() -> bool:
    """Whether PySpin was found when FathomScan started."""
    from . import camera
    return camera.PySpin is not None


def python_tag() -> str:
    """This Python's tag in wheel names: cp310 for Python 3.10."""
    return f"cp{sys.version_info.major}{sys.version_info.minor}"


def check_wheel(path) -> str:
    """Why `path` is not a PySpin wheel (or its zip) this Python can install, or ""."""
    p = Path(str(path).strip().strip('"'))
    if not str(path).strip():
        return "Choose the PySpin wheel (spinnaker_python-...whl) or the zip it came in."
    if not p.is_file():
        return f"No file at {p}"
    name = p.name.lower()
    if p.suffix.lower() not in (".whl", ".zip"):
        return f"{p.name} is not a wheel (.whl) or a zip file."
    if not name.startswith("spinnaker_python"):
        return f"{p.name} is not the PySpin wheel (its name starts with spinnaker_python)."
    if python_tag() not in name:
        return (f"{p.name} is not for this Python ({sys.version_info.major}.{sys.version_info.minor}): "
                f"take the one whose name contains {python_tag()}.")
    if os.name == "nt" and "win_amd64" not in name:
        return f"{p.name} is not for 64-bit Windows (its name should contain win_amd64)."
    return ""


def find_wheel(folder=None) -> str:
    """A PySpin wheel for this Python in `folder` (Downloads): the .whl itself, one in a folder of the same name (as
    unzipped from the Spinnaker download), or the zip; the newest; "" when there is none."""
    folder = Path(folder) if folder else Path.home() / "Downloads"
    pattern = f"spinnaker_python-*-{python_tag()}-*"
    found = []
    try:
        for p in folder.glob(pattern):
            if p.is_file() and p.suffix.lower() in (".whl", ".zip"):
                found.append(p)
            elif p.is_dir():
                found += [q for q in p.glob(f"{pattern}.whl") if q.is_file()]
    except OSError:
        return ""
    good = [p for p in found if not check_wheel(p)]
    good.sort(key=lambda p: (p.suffix.lower() == ".whl", p.stat().st_mtime), reverse=True)
    return str(good[0]) if good else ""


def wheel_from(path) -> Path:
    """The .whl itself, or the one taken out of its zip (into a temporary folder)."""
    p = Path(str(path).strip().strip('"'))
    if p.suffix.lower() != ".zip":
        return p
    with zipfile.ZipFile(p) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".whl") and "spinnaker_python" in n.lower()]
        if not names:
            raise ValueError(f"{p.name} holds no PySpin wheel.")
        out = Path(tempfile.mkdtemp(prefix="fathomscan-pyspin-"))
        target = out / Path(names[0]).name
        target.write_bytes(z.read(names[0]))
        return target


def constraints() -> "Path | None":
    """The installer's pinned versions (setup\\requirements.txt beside the env folder), so PySpin's numpy and the
    rest stay at the versions FathomScan is tested with; None when FathomScan was not installed by the installer."""
    f = Path(sys.prefix).parent / "setup" / "requirements.txt"
    return f if f.is_file() else None


def install_command(wheel) -> list:
    """pip installing `wheel` into this Python."""
    cmd = [updates.python(), "-m", "pip", "install", "--disable-pip-version-check", "--no-input", str(wheel)]
    c = constraints()
    if c is not None:
        cmd += ["--constraint", str(c)]
    return cmd


def restart_command() -> list:
    """FathomScan started again, windowless."""
    exe = updates.python()
    windowless = os.path.join(os.path.dirname(exe), "pythonw.exe")
    return [windowless if os.name == "nt" and os.path.isfile(windowless) else exe, "-m",
            updates.PROGRAMS["FathomScan"].start]


class PySpinDialog(QDialog):
    """Install PySpin into FathomScan's Python. `restart`: called (with no arguments) by Restart FathomScan."""

    def __init__(self, parent=None, restart=None, reason: str = ""):
        super().__init__(parent)
        self.setWindowTitle("Install PySpin")
        self.setMinimumWidth(620)
        self._restart = restart
        self._proc = None
        self._lines: "queue.Queue[str | None]" = queue.Queue()
        self.installed = False

        lay = QVBoxLayout(self)
        intro = QLabel(
            (f"{reason}\n\n" if reason else "")
            + "FathomScan drives the camera through Teledyne FLIR's Spinnaker, which cannot be included with it. "
              "Two pieces from Teledyne FLIR's download (a free account is needed):\n\n"
              "  1.  The Spinnaker SDK: install it (it includes the camera's driver).\n"
              f"  2.  The PySpin wheel for Python {sys.version_info.major}.{sys.version_info.minor} "
              f"(spinnaker_python-...-{python_tag()}-...whl, in a zip file in the same download): "
              "choose it below and press Install.")
        intro.setWordWrap(True)
        lay.addWidget(intro)

        links = QHBoxLayout()
        self.btn_page = QPushButton("Get the Spinnaker SDK...")
        self.btn_page.setToolTip(SPINNAKER_PAGE)
        self.btn_page.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(SPINNAKER_PAGE)))
        links.addWidget(self.btn_page)
        links.addStretch(1)
        lay.addLayout(links)

        row = QHBoxLayout()
        row.addWidget(QLabel("PySpin wheel:"))
        self.path = QLineEdit(find_wheel())
        self.path.setPlaceholderText(f"spinnaker_python-...-{python_tag()}-...-win_amd64.whl (or its .zip)")
        self.path.textChanged.connect(self._check)
        row.addWidget(self.path, 1)
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        row.addWidget(browse)
        lay.addLayout(row)

        self.status = QLabel()
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)                                  # busy while pip runs
        self.bar.setVisible(False)
        lay.addWidget(self.bar)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2000)
        self.log.setMinimumHeight(140)
        self.log.setVisible(False)
        lay.addWidget(self.log)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.btn_install = QPushButton("Install")
        self.btn_install.setProperty("accent", True)
        self.btn_install.setDefault(True)
        self.btn_install.clicked.connect(self._install)
        buttons.addWidget(self.btn_install)
        self.btn_restart = QPushButton("Restart FathomScan")
        self.btn_restart.setProperty("accent", True)
        self.btn_restart.setVisible(False)
        self.btn_restart.clicked.connect(self._do_restart)
        buttons.addWidget(self.btn_restart)
        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.reject)
        buttons.addWidget(self.btn_close)
        lay.addLayout(buttons)

        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._poll)
        self._check()

    # ---- choosing the wheel
    def _browse(self) -> None:
        start = self.path.text().strip() or str(Path.home() / "Downloads")
        got, _ = QFileDialog.getOpenFileName(self, "The PySpin wheel", start,
                                             "PySpin wheel or its zip (*.whl *.zip);;All files (*)")
        if got:
            self.path.setText(got)

    def _check(self) -> bool:
        why = check_wheel(self.path.text())
        if self.path.text().strip() == "":
            why = (f"No PySpin wheel found in Downloads. Download it with the Spinnaker SDK, then choose it with "
                   "Browse...")
        self.status.setText(why or "Ready to install.")
        self.btn_install.setEnabled(not why and self._proc is None and not self.installed)
        return not why

    # ---- installing
    def _install(self) -> None:
        if not self._check():
            return
        try:
            wheel = wheel_from(self.path.text())
        except Exception as exc:  # noqa: BLE001
            self.status.setText(f"Could not take the wheel out of the zip: {exc}")
            return
        cmd = install_command(wheel)
        self.log.setVisible(True)
        self.log.appendPlainText("> " + " ".join(cmd))
        self.status.setText("Installing PySpin into FathomScan's Python...")
        self.bar.setVisible(True)
        self.btn_install.setEnabled(False)
        self.path.setEnabled(False)
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PIP_PROGRESS_BAR": "off", "PIP_NO_COLOR": "1"}
        try:
            self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                          text=True, encoding="utf-8", errors="replace", env=env,
                                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as exc:
            self._finish(False, f"pip could not be started: {exc}")
            return

        def read(proc=self._proc, out=self._lines):
            for line in proc.stdout:
                out.put(line.rstrip())
            out.put(None)
        threading.Thread(target=read, name="pyspin-install", daemon=True).start()
        self._timer.start()

    def _poll(self) -> None:
        while True:
            try:
                line = self._lines.get_nowait()
            except queue.Empty:
                return
            if line is None:
                code = self._proc.wait()
                self._finish(code == 0, "" if code == 0 else f"pip stopped with exit code {code}: the output above says why.")
                return
            if line:
                self.log.appendPlainText(line)

    def _finish(self, ok: bool, why: str = "") -> None:
        self._timer.stop()
        self._proc = None
        self.bar.setVisible(False)
        if ok:
            self.installed = True
            self.status.setText("PySpin is installed. FathomScan reads it when it starts: restart FathomScan to use "
                                "the camera (with the Spinnaker SDK installed and the camera plugged in).")
            self.btn_install.setVisible(False)
            self.btn_restart.setVisible(self._restart is not None)
            self.btn_close.setText("Later")
        else:
            self.path.setEnabled(True)
            self._check()                                       # (Install offered again)
            self.status.setText(why)                            # and the failure, not "Ready to install."

    def _do_restart(self) -> None:
        self.accept()
        if self._restart is not None:
            self._restart()

    def reject(self) -> None:
        if self._proc is not None:                             # not while pip writes into the environment
            self.status.setText("Please wait: PySpin is being installed.")
            return
        super().reject()

    def closeEvent(self, e) -> None:  # noqa: N802 - Qt's name
        if self._proc is not None:
            e.ignore()
            return
        super().closeEvent(e)
