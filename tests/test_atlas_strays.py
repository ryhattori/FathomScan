"""Pieces taken for sections of their own, joined to the section beside them (atlas.stray_joins).

DEPTH's readings and series step are stood in for, so what is checked is FathomScan's rule:

  - a small section DEPTH reads off the series line, among posterior sections, joins the section nearest it on
    its slide (a lone hemisphere flap read as an olfactory bulb, beside its own section)
  - not where its neighbors lie among the bulbs (small sections are real there), not a section of usual size,
    not one on the series line, not for a series placed each section on its own
  - not into a section of full size: the section a piece came off is short of it (together at most
    STRAY_UNION_SHARE x the slide's median); a whole small section beside a full one stays its own
  - the joins come back nearest first by the gap between the boxes, and only on the stray's own slide
  - the window: 'Place automatically' joins them first (as the Join button would), renumbers, then places

    python tests/test_atlas_strays.py
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

from fathomscan import atlas as A  # noqa: E402

FAILURES = []
_READINGS, _STEPS, _JOINS = A.depth_readings, A._depth_steps, A.stray_joins


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


def series(aps, small=(), off=(), slide_of=None, beside=None, whole=False, short=None):
    """Items of one row of sections 400 px apart (boxes 300 px wide), their own APs `aps`; the numbers in `small`
    a third of the usual area, those in `off` flagged by the series step; `beside` {number: number}: set 5 px
    to the right of that one's box instead, the one it lies beside short of its area (it came off it) unless
    `whole` (a section of its own beside a full one); `short`: the sections short of their area, if not those."""
    items, readings = [], {}
    short = set() if whole else set(short) if short is not None else set((beside or {}).values())
    for k, ap in enumerate(aps, 1):
        c0 = 400 * (k - 1)
        if beside and k in beside:
            c0 = 400 * (beside[k] - 1) + 305
        area = 3.0 if k in small else 6.0 if k in short else 9.0
        sec = A.Section(k, (0, c0, 300, c0 + (80 if k in small else 300)), area)
        items.append(A.Item(None, sec, k, (slide_of or {}).get(k, 1)))
        readings[k] = {"plane": {"ap_c": ap}}
    seen = {}

    def place(rd, series="rules", **_kw):
        seen["series"] = series
        return {"slices": [dict(nr=n, **({"series_outlier": True, "own_ap_c": rd[n]["plane"]["ap_c"]}
                                         if n in off else {})) for n in rd]}
    A.depth_readings = lambda use, ch, **_kw: [(readings[it.number], 25.0) for it in use]
    A._depth_steps = lambda D: {"read": None, "place": place, "version": ("", "")}
    return items, seen


POST = [9000.0 + 100 * k for k in range(8)]

print("\n== a lone flap among posterior sections ==")
POST[3] = 2000.0                                        # section 4: read as a bulb, lying beside section 3
items, seen = series(POST, small={4}, off={4}, beside={4: 3})
got = A.stray_joins(items, "DAPI")
check("joined to the section it lies beside", [(a.number, b.number) for a, b in got] == [(4, 3)],
      str([(a.number, b.number) for a, b in got]))
check("from DEPTH's series step", seen.get("series") == "rules")

print("\n== left alone ==")
ANT = [200.0 + 150 * k for k in range(8)]
ANT[3] = 2500.0
items, _ = series(ANT, small={4}, off={4}, beside={4: 3})
check("among the bulbs (neighbors at the front)", A.stray_joins(items, "DAPI") == [])
items, _ = series(POST, small=(), off={4}, beside={4: 3})
check("a section of usual size off the line", A.stray_joins(items, "DAPI") == [])
items, _ = series(POST, small={4}, off=(), beside={4: 3})
check("a small section on the line", A.stray_joins(items, "DAPI") == [])
items, _ = series(POST, small={4}, off={4}, beside={4: 3})
check("each section placed on its own (series 'none')", A.stray_joins(items, "DAPI", series="none") == [])
items, _ = series(POST, small={4}, off={4}, beside={4: 3}, whole=True)
check("a whole small section beside a full one (together 1.33 x the median)", A.stray_joins(items, "DAPI") == [])

print("\n== nearest on its own slide ==")
items, _ = series(POST, small={4}, off={4}, beside={4: 5}, slide_of={k: 1 for k in range(1, 9)})
got = A.stray_joins(items, "DAPI")
check("the section whose box is nearest (beside 5, not 3)", [(a.number, b.number) for a, b in got] == [(4, 5)],
      str([(a.number, b.number) for a, b in got]))
items, _ = series(POST, small={4}, off={4}, beside={4: 3}, slide_of={1: 1, 2: 1, 3: 1, 4: 2, 5: 2, 6: 2, 7: 2, 8: 2},
                  short={5})
got = A.stray_joins(items, "DAPI")
check("never a section on another slide", all(a.slide_index == b.slide_index for a, b in got) and
      [(a.number, b.number) for a, b in got] == [(4, 5)], str([(a.number, b.number) for a, b in got]))

print("\n== the window ==")
A.depth_readings, A._depth_steps = _READINGS, _STEPS
import tempfile  # noqa: E402
import types  # noqa: E402

import atlas_synthetic as S  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="fathomscan_strays_test_"))
os.environ["BRAINGLOBE_DIR"] = str(TMP / "brainglobe")
S.make_atlas(TMP / "brainglobe")
TRUTH = [A.Placement(2000.0 + 600 * i, S.CENTRE[1], S.CENTRE[2], source="truth") for i in range(5)]


class FakeDepth(types.ModuleType):
    """depth_registration answering with the true placements (place_images only: no kept readings)."""

    def __init__(self):
        super().__init__("depth_registration")
        self.calls = []

    def model_installed(self):
        return True

    def place_images(self, images, um_per_px, series="rules", **_):
        self.calls.append(list(images))
        return {"slices": [{"nr": nr, "width": im.shape[1], "height": im.shape[0], "series_outlier": False,
                            "anchoring": A.placement_to_quicknii(TRUTH[min(nr, 5) - 1], im.shape[1], im.shape[0],
                                                                 um_per_px[nr])} for nr, im in images.items()]}


fake = FakeDepth()
sys.modules["depth_registration"] = fake
slide_dir = TMP / "slide"
S.make_slide(slide_dir, TRUTH, (420, 600), per_row=3)
asked = []


def joins_once(use, channel, series="order", spacing_um=0.0, direction=0):
    asked.append(series)
    by = {it.number: it for it in use}
    return [(by[4], by[3])] if len(asked) == 1 else []


A.stray_joins = joins_once
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402
app = QApplication.instance() or QApplication([])
A.ATLASES[S.NAME] = "Synthetic test atlas, 50 µm"
from fathomscan import atlaswindow as AW  # noqa: E402
AW._settings().setValue("atlas/name", S.NAME)
AW._settings().setValue("atlas/faces", False)
AW._settings().setValue("atlas/snap", False)
for name in ("information", "question", "warning"):
    setattr(QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.Yes if a and "?" in str(a[1:2]) else
                                            QMessageBox.Ok))
w = AW.AtlasWindow(slide_dir)
w.show()
app.processEvents()
w.sections = [A.Section(i + 1, b) for i, b in enumerate(S.make_slide(TMP / "boxes", TRUTH, (420, 600), per_row=3))]
w.cmb_series.setCurrentIndex(w.cmb_series.findData("order"))
w._auto_place()
for _ in range(3):                                      # the check, then the placement it starts again
    while w._worker is not None and w._worker.isRunning():
        app.processEvents()
    for _ in range(20):
        app.processEvents()
check("checked for strays once, then placed once with the joined section", len(asked) == 2 and len(fake.calls) == 1,
      f"asked {asked}, DEPTH calls {fake.calls}")
check("section 4 joined to section 3: four sections, numbered 1-4",
      len(w.sections) == 4 and [s.number for s in w.sections] == [1, 2, 3, 4]
      and "off the series" in w.sections[2].note and len(w.sections[2].pieces) == 2, str([s.note for s in w.sections]))
check("every section placed by DEPTH", all(s.placement is not None and s.placement.source == "DEPTH"
                                           for s in w.sections))
A.stray_joins = _JOINS

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)}")
    for f in FAILURES:
        print("  -", f)
    sys.exit(1)
print("all passed")
