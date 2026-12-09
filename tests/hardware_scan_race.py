"""Reproduce the crash: live preview running, then start a scan with autofocus on."""
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))

from fathomscan.gui import CH_EXPOSURE, MainWindow  # noqa: E402

app = QApplication([])
# auto_camera/auto_stage OFF: a test that opens the real camera and
# COM3 fights the running application for them. Three of mine did,
# on 2026-08-24, and froze the user's session mid-experiment.
w = MainWindow(restore=False, auto_camera=False,
                auto_stage=False)
w.resize(1400, 900)
w.show()

print("waiting for both devices...", flush=True)
deadline = time.time() + 30
while (w.camera is None or w.scope is None) and time.time() < deadline:
    app.processEvents()
    time.sleep(0.05)
print(f"camera={w.camera is not None} scope={w.scope is not None}", flush=True)
if w.camera is None or w.scope is None:
    sys.exit("hardware not available")

print("\n-- stress: start/stop live 5 times --", flush=True)
for i in range(5):
    w.btn_live.setChecked(True)
    w._start_live()
    for _ in range(12):
        app.processEvents()
        time.sleep(0.02)
    ok = w._stop_live()
    print(f"   cycle {i}: stopped cleanly = {ok}, live obj = {w.live}", flush=True)

print("\n-- the real scenario: live running, then Start scan --", flush=True)
w.tbl.cellWidget(0, CH_EXPOSURE).setValue(20_000)
w.btn_live.setChecked(True)
w._start_live()
for _ in range(20):
    app.processEvents()
    time.sleep(0.02)
print(f"   live running: {w.live is not None}", flush=True)

x, y, _ = w.scope.position_um()
w.corner_a = (x, y)
w.corner_b = (x + 1400.0, y)
w._refresh_corner_label()
w.out_dir.setText(tempfile.mkdtemp(prefix="racetest_"))
w.laser_mode.setCurrentIndex(w.laser_mode.findData("every"))   # the option that crashed
for r in range(1, w.tbl.rowCount()):
    holder = w.tbl.cellWidget(r, 0)
    from PySide6.QtWidgets import QCheckBox
    holder.findChild(QCheckBox).setChecked(False)   # one channel only, keep it quick
w._update_summary()
print(f"   {w.lbl_summary.text().splitlines()[0]}", flush=True)

w._start_scan()
print(f"   scan started: {w.scan is not None}", flush=True)

deadline = time.time() + 180
while w.scan is not None and time.time() < deadline:
    app.processEvents()
    time.sleep(0.05)

print(f"\n   scan object cleared: {w.scan is None}", flush=True)
out = Path(w.out_dir.text())
folders = sorted(out.glob("scan_*"))
if folders:
    files = sorted(folders[-1].iterdir())
    print(f"   output {folders[-1].name}: {len(files)} files", flush=True)
    print(f"   sidecars written: {'acquisition.json' in [f.name for f in files]}", flush=True)

print("\n-- closing cleanly --", flush=True)
w.close()
app.processEvents()
print("SURVIVED - no crash", flush=True)
