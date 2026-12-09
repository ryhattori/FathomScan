"""The atlas part of FathomScan lives in DEPTH (Damage-robust Estimation of Placement in Three-dimensional Histology;
https://github.com/ryhattori/DEPTH, its `depth_gui` package).

fathomscan.atlas, fathomscan.atlaswindow, fathomscan.atlas3d and fathomscan._atlas_kernel are DEPTH's modules of the
same names: each of those files here is a stand-in of two lines that hands over to DEPTH's (use()), so that
``from fathomscan import atlas`` is the very module ``depth_gui.atlas`` - one copy of the code, of its settings and
of what it keeps in memory. Without DEPTH installed FathomScan scans, stitches and shows as before; registering
sections to an atlas says what to install (MISSING).

The small modules both programs need (HELPERS: the image views, the look-up bar, unmixing, ...) are kept in both,
the same to the letter; tests/test_depth_copies.py holds them so.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys

PACKAGE = "depth_gui"
MODULES = ("atlas", "atlaswindow", "atlas3d", "_atlas_kernel")
HELPERS = ("unmix", "unmixdialog", "compose", "enhance", "accel", "widgets", "updates", "updatesdialog", "taskbar")
SETTINGS = ("FathomScan", "FathomScan")       # gui.SETTINGS_ORG, gui.SETTINGS_APP: the atlas window's settings stay here
INSTALL = 'pip install "depth-registration[gui] @ git+https://github.com/ryhattori/DEPTH.git"'
MISSING = ("Registering sections to an atlas needs DEPTH, which is not installed in this Python environment:\n\n    "
           + INSTALL)


def available() -> bool:
    """DEPTH's application package can be imported here."""
    try:
        return importlib.util.find_spec(PACKAGE) is not None
    except (ImportError, ValueError):
        return False


def _host() -> None:
    """DEPTH's atlas window, once loaded, told it runs in FathomScan: its settings are FathomScan's."""
    window = sys.modules.get(f"{PACKAGE}.atlaswindow")
    if window is not None and getattr(window, "SETTINGS_APP", None) != SETTINGS:
        window.SETTINGS_APP = SETTINGS


def use(name: str):
    """Make the module `name` (fathomscan.<x>) DEPTH's depth_gui.<x>; called by the stand-in of that name."""
    short = name.rsplit(".", 1)[-1]
    try:
        module = importlib.import_module(f"{PACKAGE}.{short}")
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] != PACKAGE:
            raise                                               # DEPTH is there; something it needs is not
        raise ImportError(MISSING) from exc
    _host()
    sys.modules[name] = module
    return module
