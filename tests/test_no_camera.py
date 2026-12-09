"""FathomScan must be usable on a machine with no camera SDK.

PySpin is Teledyne FLIR's, is not on PyPI, and cannot be redistributed. When
camera.py raised ImportError at import time, three things followed: the GUI
could not be imported at all without it, 36 of the 58 test files could not
run anywhere but this instrument (so no CI was possible), and nobody could
open FathomScan just to look at or re-stitch scans they already had.

The SDK is now optional to IMPORT and required to TOUCH HARDWARE. This test
runs with PySpin genuinely unimportable, which is the situation for everyone
who clones the repository without the SDK installed.

    python tests/test_no_camera.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


class _NoPySpin:
    """Make `import PySpin` fail, however it is reached."""

    def find_module(self, name, path=None):
        return self if name == "PySpin" else None

    def load_module(self, name):
        raise ImportError("No module named 'PySpin'")


# Must happen before fathomscan.camera is imported for the first time.
for _name in [n for n in sys.modules if n == "PySpin" or n.startswith("fathomscan")]:
    del sys.modules[_name]
sys.meta_path.insert(0, _NoPySpin())

print("== with no Spinnaker SDK on the machine ==")
import fathomscan.camera as camera  # noqa: E402

check("fathomscan.camera imports", camera.PySpin is None,
      f"PySpin is {camera.PySpin!r}, so the SDK was not actually hidden")

import fathomscan.gui as gui  # noqa: E402

check("fathomscan.gui imports - the window can still open", gui is not None)

import fathomscan.acquisition  # noqa: E402,F401

check("fathomscan.acquisition imports too", True)

print("")
print("== but anything that touches hardware says so, usefully ==")
for label, call in (("list_cameras()", camera.list_cameras),
                    ("Camera().open()", lambda: camera.Camera().open())):
    try:
        call()
    except camera.CameraError as exc:
        msg = str(exc)
        check(f"{label} raises CameraError", True)
        check(f"{label} names the Spinnaker SDK", "Spinnaker" in msg, msg[:70])
        check(f"{label} says what still works without it",
              "stitch" in msg.lower() or "scans" in msg.lower(), msg[:70])
    except Exception as exc:  # noqa: BLE001
        check(f"{label} raises CameraError", False,
              f"raised {type(exc).__name__} instead: {exc}")

print("")
print("== the offline half is genuinely usable ==")
# These are what somebody without a camera actually wants: open a scan, lay
# the tiles out, stitch them.
import fathomscan.mosaic  # noqa: E402,F401
import fathomscan.stitch  # noqa: E402,F401
import fathomscan.seamwarp  # noqa: E402,F401
import fathomscan.imagewindow  # noqa: E402,F401

check("mosaic, stitch, seamwarp and imagewindow all import", True)

print("")
print(f"FINAL: {'all passed' if not FAILURES else 'FAILED: ' + ', '.join(FAILURES)}")
sys.exit(1 if FAILURES else 0)
