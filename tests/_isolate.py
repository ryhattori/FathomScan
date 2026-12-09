"""Keep the test suites away from the user's real settings.

Imported at the top of every test that builds a MainWindow. Every window then
reads and writes a scratch ini file, so a test that saves from a blank window
cannot erase the corners, the AF band, or the measured pixel scale that the
user set on the real instrument - which is exactly what happened before this
existed.
"""

import atexit
import os
import tempfile
from pathlib import Path

# One folder per test process: with a shared one, a suite running in a second
# checkout wiped this one's calibration file mid-test (2026-10-02, test_roi_scan
# then read the default scale 1.0 now and then).
_root = Path(tempfile.gettempdir()) / "fathomscan-tests" / f"pid{os.getpid()}"
_scratch = _root / "settings.ini"
_scratch.parent.mkdir(parents=True, exist_ok=True)
if _scratch.exists():
    _scratch.unlink()
os.environ["FATHOMSCAN_SETTINGS_FILE"] = str(_scratch)

# Same isolation for calibration.json and the lamp references: a window
# built by a test resets/writes calibration entries, and without this it
# would edit the real instrument's Documents/FathomScan.
_data = _root / "data"
import shutil
shutil.rmtree(_data, ignore_errors=True)
_data.mkdir(parents=True, exist_ok=True)
os.environ["FATHOMSCAN_DATA_DIR"] = str(_data)
atexit.register(shutil.rmtree, _root, ignore_errors=True)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
