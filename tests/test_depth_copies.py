"""The atlas part is DEPTH's (fathomscan/_depth.py): what holds the two programs together.

  - fathomscan.atlas, .atlaswindow, .atlas3d and ._atlas_kernel ARE depth_gui's modules (one copy in memory)
  - the atlas window opened from FathomScan keeps its settings in FathomScan's store
  - the small modules both keep (_depth.HELPERS) are the same to the letter, but for the one line that names where
    the display colors live; and those colors are the same
  - without DEPTH: _depth.available() is False and the stand-ins say what to install

Without DEPTH installed there is nothing to compare: the test says so and passes.

    python tests/test_depth_copies.py
"""

import importlib
import importlib.util
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

from fathomscan import _depth  # noqa: E402

FAILED = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail if not ok else ''}")
    if not ok:
        FAILED.append(name)


def lines(path: Path) -> list:
    return [ln for ln in path.read_text(encoding="utf-8").splitlines()
            if "import display_colour" not in ln]               # mosaic here, colors there


print("== without DEPTH ==")
real = _depth.PACKAGE
_depth.PACKAGE = "depth_gui_that_is_not_installed"
try:
    check("not available", not _depth.available())
    try:
        _depth.use("fathomscan.atlas")
        said = ""
    except ImportError as exc:
        said = str(exc)
    check("the stand-in says what to install", "pip install" in said and "DEPTH" in said, said)
    from PySide6.QtWidgets import QApplication  # noqa: E402

    from fathomscan.gui import MainWindow  # noqa: E402
    app = QApplication.instance() or QApplication([])
    w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
    told = []
    w._warn = lambda title, text: told.append(text)
    w._open_atlas()
    check("the main window opens; 'Then register...' is greyed out", not w.chk_atlas_after.isEnabled()
          and not w.chk_atlas_after.isChecked())
    check("DEPTH > Register scans or images says what to install", len(told) == 1 and "pip install" in told[0])
    w.close()
finally:
    _depth.PACKAGE = real

if not _depth.available():
    print("DEPTH is not installed: nothing to compare")
    sys.exit(1 if FAILED else 0)

print("== one copy of the atlas part ==")
for m in _depth.MODULES:
    ours = importlib.import_module(f"fathomscan.{m}")
    theirs = importlib.import_module(f"depth_gui.{m}")
    check(f"fathomscan.{m} is depth_gui.{m}", ours is theirs and sys.modules[f"fathomscan.{m}"] is theirs)
from fathomscan import atlas as A  # noqa: E402
from fathomscan import atlaswindow as AW  # noqa: E402
import fathomscan  # noqa: E402

check("from fathomscan import atlas: the same module", A is sys.modules["depth_gui.atlas"] and fathomscan.atlas is A)
check("the atlas window's settings are FathomScan's", tuple(AW.SETTINGS_APP) == ("FathomScan", "FathomScan"))
from fathomscan import gui  # noqa: E402

check("as the main window names them", _depth.SETTINGS == (gui.SETTINGS_ORG, gui.SETTINGS_APP))

print("== the modules both keep ==")
here = Path(fathomscan.__file__).resolve().parent
there = Path(importlib.util.find_spec("depth_gui").origin).resolve().parent
for m in _depth.HELPERS:
    a, b = lines(here / f"{m}.py"), lines(there / f"{m}.py")
    diff = next((i + 1 for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)) + 1)
    check(f"{m}.py: the same to the letter", diff is None, f"first difference at line {diff}")
from depth_gui import colours  # noqa: E402
from fathomscan import mosaic  # noqa: E402

check("the display colors are the same", colours.DISPLAY_COLOURS == mosaic.DISPLAY_COLOURS
      and all(colours.display_colour(n, i) == mosaic.display_colour(n, i)
              for n in list(mosaic.DISPLAY_COLOURS) + ["x", "405", "c2"] for i in range(8)))

print()
print("FAILED: " + ", ".join(FAILED) if FAILED else "all passed")
sys.exit(1 if FAILED else 0)
