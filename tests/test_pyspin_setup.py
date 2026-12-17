"""PySpin added from FathomScan's window (fathomscan/pyspin_setup.py): the wheel found in Downloads (as a .whl, in its
unzipped folder, or in its zip) and checked against this Python; pip held to the installer's pins; the install window
running pip on a stand-in wheel; and, without PySpin, the camera box saying so with its Install PySpin... button, and
the stage's failure offering Zaber Launcher's page. Touches no camera or stage.

Installs and removes a stand-in package (fathomscan_pyspin_standin) in the Python that runs it: run it in a throwaway
environment, not in an installed FathomScan whose PySpin matters.
"""
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from fathomscan import pyspin_setup as P  # noqa: E402

FAILED = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail if not ok else ''}")
    if not ok:
        FAILED.append(name)


app = QApplication.instance() or QApplication([])
tmp = Path(tempfile.mkdtemp(prefix="fathomscan_pyspin_test_"))
tag = P.python_tag()
plat = "win_amd64" if os.name == "nt" else "linux_x86_64"


def stand_in_wheel(folder: Path, version: str = "9.9.9") -> Path:
    """A wheel named as Teledyne FLIR's, holding a one-line package instead of PySpin."""
    name = f"spinnaker_python-{version}-{tag}-{tag}-{plat}.whl"
    dist = f"spinnaker_python-{version}.dist-info"
    files = {
        "fathomscan_pyspin_standin/__init__.py": "STANDIN = True\n",
        f"{dist}/METADATA": f"Metadata-Version: 2.1\nName: spinnaker-python\nVersion: {version}\n",
        f"{dist}/WHEEL": f"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: false\nTag: {tag}-{tag}-{plat}\n",
    }
    record = "".join(f"{n},,\n" for n in files) + f"{dist}/RECORD,,\n"
    path = folder / name
    with zipfile.ZipFile(path, "w") as z:
        for n, text in files.items():
            z.writestr(n, text)
        z.writestr(f"{dist}/RECORD", record)
    return path


print("== the wheel: checked and found ==")
real = stand_in_wheel(tmp)
check("a wheel for this Python passes", P.check_wheel(real) == "", P.check_wheel(real))
check("nothing chosen: says what to choose", "Choose" in P.check_wheel(""))
check("a missing file", P.check_wheel(tmp / "nope.whl").startswith("No file"))
other = tmp / f"spinnaker_python-4.0-cp39-cp39-{plat}.whl"
other.write_bytes(b"x")
check("another Python's wheel is refused, naming this one's tag", tag in P.check_wheel(other), P.check_wheel(other))
wrong = tmp / f"numpy-1.0-{tag}-{tag}-{plat}.whl"
wrong.write_bytes(b"x")
check("another package's wheel is refused", "spinnaker_python" in P.check_wheel(wrong))

downloads = tmp / "Downloads"
downloads.mkdir()
check("an empty Downloads: none found", P.find_wheel(downloads) == "")
zipped = downloads / f"spinnaker_python-4.2.0-{tag}-{tag}-{plat}.zip"
with zipfile.ZipFile(zipped, "w") as z:
    z.write(real, f"spinnaker_python-4.2.0-{tag}-{tag}-{plat}/{real.name}")
check("the zip as downloaded is found", P.find_wheel(downloads) == str(zipped), P.find_wheel(downloads))
unz = downloads / f"spinnaker_python-4.2.0-{tag}-{tag}-{plat}"
unz.mkdir()
inner = unz / f"spinnaker_python-4.2.0-{tag}-{tag}-{plat}.whl"
inner.write_bytes(real.read_bytes())
check("unzipped, the wheel in its folder is taken before the zip", P.find_wheel(downloads) == str(inner), P.find_wheel(downloads))
(downloads / f"spinnaker_python-4.2.0-cp39-cp39-{plat}.whl").write_bytes(b"x")
check("another Python's wheel beside it is passed over", P.find_wheel(downloads) == str(inner))
got = P.wheel_from(zipped)
check("the wheel taken out of the zip", got.suffix == ".whl" and got.read_bytes() == real.read_bytes(), str(got))

print("\n== pip, held to the installer's versions ==")
cmd = P.install_command(real)
check("pip in this Python, the wheel named", cmd[1:4] == ["-m", "pip", "install"] and str(real) in cmd, str(cmd))
check("the console Python, not pythonw", not Path(cmd[0]).name.lower().startswith("pythonw"), cmd[0])
prefix = sys.prefix
try:
    fake = tmp / "app"
    (fake / "env").mkdir(parents=True)
    (fake / "setup").mkdir()
    (fake / "setup" / "requirements.txt").write_text("numpy==1.26.4\n")
    sys.prefix = str(fake / "env")
    c = P.install_command(real)
    check("installed by the installer: --constraint its requirements.txt",
          c[-2:] == ["--constraint", str(fake / "setup" / "requirements.txt")], str(c[-2:]))
finally:
    sys.prefix = prefix
restart = P.restart_command()
check("started again windowless, as FathomScan", restart[-2:] == ["-m", "fathomscan"]
      and (os.name != "nt" or Path(restart[0]).name.lower() in ("pythonw.exe", "python.exe")), str(restart))


def wait(cond, seconds: float = 180.0) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.05)
    return False


print("\n== the window installs it ==")
restarted = []
dlg = P.PySpinDialog(restart=lambda: restarted.append(1), reason="PySpin is not installed.")
dlg.path.setText(str(zipped))
check("a wheel chosen: Install enabled", dlg.btn_install.isEnabled(), dlg.status.text())
dlg.path.setText(str(other))
check("another Python's wheel: Install disabled, the reason shown", not dlg.btn_install.isEnabled() and tag in dlg.status.text())
dlg.path.setText(str(zipped))
dlg.show()
dlg.btn_install.click()
check("pip runs: busy, the field locked", dlg.bar.isVisible() and not dlg.path.isEnabled())
dlg.reject()
check("not closed while pip runs", dlg.isVisible())
check("finished", wait(lambda: dlg._proc is None), dlg.log.toPlainText()[-400:])
check("installed: Restart offered, the status says to restart",
      dlg.installed and dlg.btn_restart.isVisible() and "restart" in dlg.status.text().lower(), dlg.status.text())
r = subprocess.run([sys.executable, "-c", "import fathomscan_pyspin_standin as m; print(m.STANDIN)"],
                   capture_output=True, text=True)
check("the package is in this Python", r.stdout.strip() == "True", r.stderr[-300:])
dlg.btn_restart.click()
check("Restart FathomScan calls the window's restart", restarted == [1] and not dlg.isVisible())
subprocess.run([P.updates.python(), "-m", "pip", "uninstall", "-y", "-q", "spinnaker-python"], capture_output=True)

bad = P.PySpinDialog()
broken = tmp / "broken"
broken.mkdir()
b = stand_in_wheel(broken)
b.write_bytes(b"not a zip")                                   # pip refuses it
bad.path.setText(str(b))
bad.btn_install.click()
check("a failure: pip's exit code shown, Install offered again", wait(lambda: bad._proc is None)
      and not bad.installed and "exit code" in bad.status.text() and bad.btn_install.isEnabled(), bad.status.text())
bad.close()

print("\n== the main window without PySpin ==")
for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Ok))
from fathomscan import camera  # noqa: E402
from fathomscan.gui import NO_PYSPIN_TEXT, MainWindow  # noqa: E402

if camera.PySpin is not None:
    print("  (PySpin is installed here: the window's no-PySpin checks are skipped)")
else:
    w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
    check("Install PySpin... shown under the camera", not w.btn_pyspin.isHidden())
    opened = []
    w._install_pyspin = lambda reason="": opened.append(reason)
    w._open_camera()
    check("Connect camera opens the install window, with why", opened and "PySpin" in opened[0], str(opened))
    check("the camera box says PySpin is missing, not to check the USB cable",
          w.lbl_camera.text() == NO_PYSPIN_TEXT, w.lbl_camera.text())
    shown = []
    orig_exec = QMessageBox.exec
    QMessageBox.exec = lambda self: shown.append((self.text(), [x.text() for x in self.buttons()])) or 0
    try:
        w._warn_stage("could not open COM9")
    finally:
        QMessageBox.exec = orig_exec
    check("the stage's failure: the reason, and Zaber Launcher's page a click away",
          shown and "COM9" in shown[0][0] and "Get Zaber Launcher..." in shown[0][1], str(shown))
    w._restore_enabled = False
    w.close()

print()
print("FAILED: " + ", ".join(FAILED) if FAILED else "all passed")
sys.exit(1 if FAILED else 0)
