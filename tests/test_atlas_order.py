"""How the sections on a slide are numbered - by rows or by columns - in the scan's own path to the atlas.

  - the main window's choice under 'Then register the brain sections to an atlas' is DEPTH's own setting
    (atlas/reading_order), the one beside 'Reading order' in the atlas window: set in either, seen in both, and
    kept in a settings file
  - fathomscan.atlasprep, finding the sections while the scan runs (a process of its own: no atlas window), numbers
    them as chosen, and the sections it keeps are found again when the choice changes

    python tests/test_atlas_order.py
"""

import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

os.environ["FATHOMSCAN_GROUP_BY_MODEL"] = "0"     # the rules: drawn slides are no tissue the slide model knows
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

import atlas_synthetic as S  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


TMP = Path(tempfile.mkdtemp(prefix="fathomscan_atlas_order_"))
os.environ["BRAINGLOBE_DIR"] = str(TMP / "brainglobe")
S.make_atlas(TMP / "brainglobe")
from fathomscan import atlas as A  # noqa: E402

APS = [2000.0, 2600.0, 3200.0, 3800.0]
TRUTH = [A.Placement(ap, S.CENTRE[1], S.CENTRE[2], source="truth") for ap in APS]
BOX = (420, 600)

D = types.ModuleType("depth_registration")                  # DEPTH's networks are not what is tested here
D.__version__, D.MODEL_VERSION = "9.9", "9.9.0"
D.read_image = lambda img, *_a, **_k: {"h": int(len(img))}
D.place_readings = lambda readings, **_k: {"slices": []}
D.model_installed = lambda: True
sys.modules["depth_registration"] = D

from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
from fathomscan import atlasprep, gui  # noqa: E402
from fathomscan import atlaswindow as AW  # noqa: E402


def kept_order(folder: Path) -> list:
    """The sections atlasprep kept for a slide, as (row, column) of the 2 x 2 grid, in their numbers' order."""
    f = max((folder / A.DEPTH_CACHE).glob("sections_*.json"), key=lambda p: p.stat().st_mtime_ns)
    secs = sorted((A.Section.from_dict(d) for d in json.loads(f.read_text())["sections"]), key=lambda s: s.number)
    ys = sorted(s.centre_px[0] for s in secs)
    xs = sorted(s.centre_px[1] for s in secs)
    mid_y, mid_x = (ys[1] + ys[2]) / 2, (xs[1] + xs[2]) / 2
    return [(int(s.centre_px[0] > mid_y), int(s.centre_px[1] > mid_x)) for s in secs]


ROWS = [(0, 0), (0, 1), (1, 0), (1, 1)]
COLUMNS = [(0, 0), (1, 0), (0, 1), (1, 1)]

print("== the main window's choice ==")
w = gui.MainWindow(restore=False, auto_camera=False, auto_stage=False)
check("by rows unless chosen", w.cmb_atlas_order.currentData() == "rows" and A.order_by() == "rows")
w.cmb_atlas_order.setCurrentIndex(w.cmb_atlas_order.findData("columns"))
w.cmb_atlas_order.activated.emit(w.cmb_atlas_order.currentIndex())
check("chosen here: DEPTH's own setting, the atlas window's", AW.reading_order() == "columns"
      and A.order_by() == "columns")
cfg = w._config_dict()
check("kept in a settings file", cfg.get("atlas_reading_order") == "columns")
gui.make_settings().setValue("atlas/reading_order", "rows")  # as the atlas window's choice beside 'Reading order'
w._show_atlas_order()
check("chosen in the atlas window: shown here", w.cmb_atlas_order.currentData() == "rows")
w._apply_config(cfg)
check("a settings file loaded: its choice", w.cmb_atlas_order.currentData() == "columns" and A.order_by() == "columns")

print("== atlasprep, finding the sections during the scan ==")
area = TMP / "scan" / "area1"
S.make_slide(area, TRUTH, BOX, per_row=2)
atlasprep.prepare(area, "385")
check("by columns: numbered down each column", kept_order(area) == COLUMNS, str(kept_order(area)))
gui.make_settings().setValue("atlas/reading_order", "rows")
atlasprep.prepare(area, "385")
check("by rows: found again, numbered along each row", kept_order(area) == ROWS, str(kept_order(area)))

area2 = TMP / "scan" / "area2"
S.make_slide(area2, TRUTH, BOX, per_row=2)
gui.make_settings().setValue("atlas/reading_order", "columns")
env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
run = subprocess.run([sys.executable, "-m", "fathomscan.atlasprep", "--channel", "385", str(area2)], env=env,
                     capture_output=True, text=True, timeout=600, cwd=str(Path(__file__).resolve().parent.parent))
found = any('"found"' in line for line in run.stdout.splitlines())
check("in a process of its own (as during a scan): by columns too", found and kept_order(area2) == COLUMNS,
      run.stdout[-500:] + run.stderr[-500:])

print()
print("FAILED: " + ", ".join(FAILURES) if FAILURES else "all passed")
sys.exit(1 if FAILURES else 0)
