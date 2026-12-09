"""The application has a mark, and Windows can tell whose it is.

Without an icon the taskbar shows a generic Python feather, groups the app
with any other Python window, and pins the interpreter instead of the
program. This checks the artwork ships, that every size Windows asks for is
really in the .ico (a single-image .ico silently resamples 256 down to 16,
which is mush), and that the mark still reads as a lattice with one lit
field once it is 16 pixels across.

    python tests/test_icon.py
"""

import os
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


app = QApplication.instance() or QApplication([])

from fathomscan.gui import app_icon  # noqa: E402

ASSETS = Path(__file__).resolve().parent.parent / "fathomscan" / "assets"
WANTED = (16, 20, 24, 32, 48, 64, 128, 256)

print("== the artwork ships ==")
svg = ASSETS / "fathomscan.svg"
ico = ASSETS / "fathomscan.ico"
check("the vector source is present", svg.exists(), str(svg))
check("the .ico is present", ico.exists(), str(ico))

print("\n== every size Windows asks for is really in the file ==")
raw = ico.read_bytes()
reserved, kind, count = struct.unpack("<HHH", raw[:6])
check("it is an icon file", reserved == 0 and kind == 1, f"type {kind}")
found = []
for i in range(count):
    w, h, _colors, _res, _planes, _bpp, size, offset = struct.unpack(
        "<BBBBHHII", raw[6 + 16 * i:22 + 16 * i])
    found.append(256 if w == 0 else w)
    # Each entry must actually point at a PNG inside the file.
    blob = raw[offset:offset + size]
    if not blob.startswith(b"\x89PNG"):
        FAILURES.append("entry is not a PNG")
check("all the sizes are there", sorted(found) == sorted(WANTED), str(sorted(found)))
check("every entry holds a real image", "entry is not a PNG" not in FAILURES)

print("\n== it loads as an icon ==")
icon = app_icon()
check("the icon is not empty", not icon.isNull())
sizes = sorted((s.width() for s in icon.availableSizes()))
check("Qt sees every size", sizes == sorted(WANTED), str(sizes))
check("the taskbar size renders", not icon.pixmap(16, 16).isNull())

print("\n== the mark still reads at 16 px ==")
img = icon.pixmap(16, 16).toImage().convertToFormat(
    img_fmt := __import__("PySide6.QtGui", fromlist=["QImage"]).QImage.Format_ARGB32)
w, h = img.width(), img.height()
buf = np.frombuffer(img.constBits(), np.uint8).reshape(h, img.bytesPerLine() // 4, 4)
rgb = buf[:, :w, 2::-1].astype(np.float32)          # BGRA -> RGB
alpha = buf[:, :w, 3].astype(np.float32) / 255.0
lum = rgb.mean(axis=2) * alpha

centre = lum[6:10, 6:10].mean()                     # the lit field
corners = np.concatenate([lum[2:5, 2:5].ravel(), lum[2:5, 11:14].ravel(),
                          lum[11:14, 2:5].ravel(), lum[11:14, 11:14].ravel()])
check("the lit field is the brightest thing in it",
      centre > corners.mean() * 1.8,
      f"center {centre:.0f} vs surrounding tiles {corners.mean():.0f}")
check("the badge fills the square (it is not a floating sliver)",
      float((alpha > 0.5).mean()) > 0.75,
      f"{100 * float((alpha > 0.5).mean()):.0f}% covered")
check("it is blue, as the app's accent is",
      float(rgb[6:10, 6:10, 2].mean()) > float(rgb[6:10, 6:10, 0].mean()) * 1.4,
      f"R {rgb[6:10, 6:10, 0].mean():.0f} B {rgb[6:10, 6:10, 2].mean():.0f}")

print("\n== Windows is told whose window this is ==")
from fathomscan.gui import _claim_taskbar_identity  # noqa: E402

_claim_taskbar_identity()          # must never raise, on any platform
check("claiming the taskbar identity is safe to call", True)
if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes
    ptr = ctypes.c_wchar_p()
    ctypes.windll.shell32.GetCurrentProcessExplicitAppUserModelID(
        ctypes.byref(ptr))
    check("the process now identifies as FathomScan",
          (ptr.value or "") == "HattoriLab.FathomScan", repr(ptr.value))

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All icon checks passed.")
