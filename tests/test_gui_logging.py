"""Log records from worker threads must never touch the widget directly.

Writing to a QWidget from a non-GUI thread is undefined behavior and crashed
the application mid-scan: the acquisition worker logs a warning for every
autofocus miss, and each one reached QPlainTextEdit.appendPlainText from the
wrong thread.

    python tests/test_gui_logging.py
"""

import logging
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

from PySide6.QtCore import QThread  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))

from fathomscan.gui import LogBridge, MainWindow, QtLogHandler  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


app = QApplication.instance() or QApplication([])
w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w.show()
app.processEvents()

print("== the handler goes through a signal, not the widget ==")
handler = next((h for h in logging.getLogger().handlers if isinstance(h, QtLogHandler)), None)
check("a QtLogHandler is installed", handler is not None)
check("it holds a LogBridge, not a direct widget callback",
      handler is not None and isinstance(handler._bridge, LogBridge))
check("the bridge lives in the GUI thread (so emissions queue)",
      handler._bridge.thread() is app.thread())

print("\n== logging from a worker thread reaches the pane safely ==")
recorded = []


class NoisyWorker(QThread):
    """Stands in for the acquisition worker, which logs on every autofocus miss."""

    def run(self) -> None:
        for i in range(200):
            logging.getLogger("fathomscan.test").warning("tile r%03d autofocus: miss", i)


before = w.log_box.blockCount()
worker = NoisyWorker()
worker.start()

deadline = time.time() + 20
while (worker.isRunning() or w.log_box.blockCount() < before + 200) and time.time() < deadline:
    app.processEvents()
    time.sleep(0.005)
worker.wait(5000)
app.processEvents()

check("worker finished", not worker.isRunning())
check("process survived 200 cross-thread log records", True)
check("the messages actually arrived in the pane",
      w.log_box.blockCount() >= before + 200,
      f"{w.log_box.blockCount() - before} of 200")
check("pane text contains the worker's messages",
      "autofocus: miss" in w.log_box.toPlainText())

print("\n== plain threads (not QThread) are handled too ==")
before = w.log_box.blockCount()
done = threading.Event()


def noisy():
    for i in range(50):
        logging.getLogger("fathomscan.test").info("plain thread %d", i)
    done.set()


threading.Thread(target=noisy, daemon=True).start()
deadline = time.time() + 15
while not (done.is_set() and w.log_box.blockCount() >= before + 50) and time.time() < deadline:
    app.processEvents()
    time.sleep(0.005)
check("records from a plain thread arrive too",
      w.log_box.blockCount() >= before + 50,
      f"{w.log_box.blockCount() - before} of 50")

w.close()
print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All GUI logging checks passed.")
