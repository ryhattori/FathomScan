"""Atlas registration after a scan, and DEPTH's readings kept.

  - place_items_depth reads each section with DEPTH once: a section read before - in this process, or by an earlier
    placement or fathomscan.atlasprep (its slide folder's atlas_cache/) - is not read again, and the placements are
    the same as placing everything afresh; a changed file, turn or box is read again
  - fathomscan.atlasprep prepares a slide (stood up, sections found and put together as the atlas window does,
    each read and kept), so placing its series afterwards reads nothing
  - the main window's 'Then register the brain sections to an atlas': the preparation started with the scan, each
    area handed on as its stitched images are written, and when the scan's files are written the atlas window
    opened on every area (a series file, in scan order) and placed once the last slide is prepared; one popup
    from then until the brain is shown in 3D, over each window as it opens, saying each step
  - the window opens as soon as every slide's sections are kept at the series' turn (DEPTH still reading the
    last), and places as soon as every slide is prepared, not when the preparation's process ends; the readings
    of the slides prepared loaded ahead (load_depth_readings), none read

    python tests/test_atlas_after_scan.py
"""

import os
import sys
os.environ["FATHOMSCAN_GROUP_BY_MODEL"] = "0"     # the rules: drawn slides are no tissue the slide model knows
import tempfile
import time
import types
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

import numpy as np  # noqa: E402

import atlas_synthetic as S  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


TMP = Path(tempfile.mkdtemp(prefix="fathomscan_after_scan_"))
os.environ["BRAINGLOBE_DIR"] = str(TMP / "brainglobe")
S.make_atlas(TMP / "brainglobe")
from fathomscan import atlas as A  # noqa: E402

APS = [2000.0, 2600.0, 3200.0, 3800.0]
TRUTH = [A.Placement(ap, S.CENTRE[1], S.CENTRE[2], source="truth") for ap in APS]
BOX = (420, 600)


def fake_depth():
    """depth_registration with DEPTH's two steps (read_image, place_readings), reading each section by its image
    (so a reading is a function of the pixels) and counting the reads."""
    D = types.ModuleType("depth_registration")
    D.__version__, D.MODEL_VERSION = "9.9", "9.9.0"
    D.reads = 0

    def read_image(img, um_per_px=None, upright=True, threads=4, ensemble=False, models=None):
        D.reads += 1
        img = np.asarray(img, np.float32)
        h, w = img.shape
        return {"w": w, "h": h, "sig": float(img.mean()), "um": float(um_per_px)}

    def place_readings(readings, series="rules", direction=0, spacing_um=0.0, **_):
        out = []
        for nr, r in readings.items():
            k = int(nr) - 1
            out.append({"nr": nr, "width": r["w"], "height": r["h"],
                        "anchoring": A.placement_to_quicknii(TRUTH[k % len(TRUTH)], r["w"], r["h"], r["um"]),
                        "sig": r["sig"]})
        return {"slices": out}
    D.read_image, D.place_readings = read_image, place_readings
    D.model_installed = lambda: True
    D.place_images = lambda *a, **k: (_ for _ in ()).throw(AssertionError("place_images is not used any more"))
    return D


D = fake_depth()
sys.modules["depth_registration"] = D

print("== DEPTH's readings, kept ==")
slide_dir = TMP / "scan" / "area1"
S.make_slide(slide_dir, TRUTH, BOX, per_row=2)
slide = A.Slide.from_folder(slide_dir)
ov, stp = slide.overview(slide.channels[0], 512)
sections = A.find_sections(ov, stp, slide.um_per_px)
check("the synthetic slide's sections are found", len(sections) == len(APS), str(len(sections)))
items = A.slide_items(slide, sections)
n, _flags = A.place_items_depth(items, "385", "order")
first = [it.section.placement.to_dict() for it in items]
check("every section read once", D.reads == len(items) and n == len(items), f"{D.reads} reads")
cache = slide_dir / A.DEPTH_CACHE
check("the readings kept in the slide's folder", len(list(cache.glob("depth_*.pkl"))) == len(items))
D.reads = 0
A.place_items_depth(items, "385", "order")
check("placed again: nothing read again", D.reads == 0)
A._DEPTH_READINGS.clear()
A.place_items_depth(items, "385", "order")
check("in a fresh process (the folder's only): nothing read again", D.reads == 0)
check("the same placements", [it.section.placement.to_dict() for it in items] == first)
A._DEPTH_READINGS.clear()
check("loaded ahead from the slide's folder (load_depth_readings), none read",
      A.load_depth_readings(items, "385") == len(items) and D.reads == 0 and len(A._DEPTH_READINGS) == len(items))
check("... once", A.load_depth_readings(items, "385") == 0)
slide.turn = 2
check("turned otherwise: another key", A.depth_reading_key(items[0], "385")
      != (lambda: (setattr(slide, "turn", 0), A.depth_reading_key(items[0], "385"))[1])())
slide.turn = 0
sections[0].box = (sections[0].box[0] + 4, *sections[0].box[1:])
items = A.slide_items(slide, sections)
D.reads = 0
A.place_items_depth(items, "385", "order")
check("a box drawn otherwise is read again, the rest not", D.reads == 1, f"{D.reads} reads")
f = Path(slide.paths["385"])
os.utime(f, (time.time() + 5, time.time() + 5))
items = A.slide_items(slide, sections)
D.reads = 0
A.place_items_depth(items, "385", "order")
check("a file written again (an end-of-scan rewrite): everything read again", D.reads == len(items))

print("")
print("== a slide prepared during the scan ==")
from fathomscan import atlasprep  # noqa: E402
seen = []
_read = D.read_image
D.read_image = lambda img, upx=None, upright=True, threads=4, **k: (seen.append(threads), _read(img, upx, upright,
                                                                                                 threads))[1]
D.reads = 0
atlasprep._warm()
D.read_image = _read
check("DEPTH loaded before the scan: one reading, on the threads the slides behind it use",
      D.reads == 1 and seen == [atlasprep.BACKGROUND["depth_threads"]], f"{D.reads} reads, threads {seen}")
area2 = TMP / "scan" / "area2"
S.make_slide(area2, TRUTH, BOX, per_row=2)
D.reads = 0
A._DEPTH_READINGS.clear()
done = atlasprep.prepare(area2, "385")
check("prepared: its sections found and read", done["sections"] == len(APS) and D.reads == len(APS),
      str(done))
check("what it did, written beside the readings", (area2 / A.DEPTH_CACHE / "prepared.json").exists())
A._DEPTH_READINGS.clear()
D.reads = 0
from fathomscan import atlaswindow as AW  # noqa: E402
s2 = A.Slide.from_folder(area2)
s2.turn = done["turn"]
ov2, st2 = s2.overview("385", AW.OVERVIEW_PX)
secs2 = A.group_pieces(s2, A.find_sections(ov2, st2, s2.um_per_px), "385")
A.place_items_depth(A.slide_items(s2, secs2), "385", "order")
check("the window's own sections then: none read again", D.reads == 0, f"{D.reads} reads")
kept = A.kept_sections(s2, "385", True, AW.OVERVIEW_PX)
bare = lambda secs: [{k: v for k, v in s.to_dict().items() if k != "placement"} for s in secs]  # noqa: E731
check("its sections kept, as the window finds them", kept is not None and bare(kept) == bare(secs2),
      "none kept" if kept is None else f"{bare(kept)[:1]} vs {bare(secs2)[:1]}")
s2.turn = 0
check("and how it stands up", A.kept_turn(s2, AW.OVERVIEW_PX) == done["turn"])
check("not for other choices", A.kept_sections(s2, "385", False, AW.OVERVIEW_PX) is None
      and A.kept_sections(s2, "473", True, AW.OVERVIEW_PX) is None)
s2.turn = done["turn"]

print("")
print("== the main window: register after the scan ==")
from PySide6.QtWidgets import QApplication, QMessageBox, QWidget  # noqa: E402
app = QApplication.instance() or QApplication([])
for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))
import subprocess  # noqa: E402
from fathomscan import gui as G  # noqa: E402


class FakeProc:
    def __init__(self, cmd, **kw):
        self.cmd, self.lines, self.alive = cmd, [], True
        self.stdout = iter(())
        self.stdin = self

    closed = False

    def write(self, s):
        self.lines.append(s.strip())

    def flush(self):
        pass

    def close(self):
        self.closed = True
        self.alive = False          # it finishes its queue and ends

    def poll(self):
        return None if self.alive else 0

    def terminate(self):
        self.alive = False


started = []
subprocess.Popen = lambda cmd, **kw: started.append(FakeProc(cmd, **kw)) or started[-1]
w = G.MainWindow(restore=False, auto_camera=False, auto_stage=False)
w._atlas_prep_start()
check("unticked: nothing started", not started and w._atlas_prep is None)
w.chk_atlas_after.setChecked(True)
w._atlas_prep_start()
check("ticked: the preparation started with the scan", len(started) == 1 and "fathomscan.atlasprep" in started[0].cmd)
w._atlas_prep_submit(TMP / "scan" / "area1")
w._atlas_prep_submit(TMP / "scan" / "area2")
w._atlas_prep_submit(TMP / "scan" / "area2")
check("each area handed on as its files are written",
      started[0].lines == [str(TMP / "scan" / "area1"), str(TMP / "scan" / "area2"), str(TMP / "scan" / "area2")])
check("the scan's areas, in the order they were written", w._scan_area_folders(TMP / "scan")
      == [str(TMP / "scan" / "area1"), str(TMP / "scan" / "area2")])
opened = []


class FakeExplorer(QWidget):
    volume = None

    def isVisible(self):
        return True


class FakeWindow(QWidget):
    def __init__(self, folder):
        super().__init__()
        self.folder, self.placed, self.popup = folder, [], None
        self._worker, self._explorers = None, []

    def isVisible(self):
        return True

    def place_automatically(self, quiet=False, then_explore=False, report=None):
        self.placed.append((quiet, then_explore))
        if report is not None:                                  # the window's steps, as it says them
            report("Fitting each section's pieces to the atlas: 3 of 8...", 3, 8)
            dlg = getattr(w, "_atlas_wait_dlg", None)
            self.popup = None if dlg is None else (dlg.isVisible(), dlg.parentWidget() is self, dlg.labelText(),
                                                   dlg.value(), dlg.maximum())
        self._explorers.append(FakeExplorer())


wait_seen = []
explore_asked = []


def _fake_open(parent, folder, explore=True):
    explore_asked.append(explore)
    dlg = getattr(w, "_atlas_wait_dlg", None)
    wait_seen.append(None if dlg is None else (dlg.isVisible(), dlg.labelText()))
    opened.append(FakeWindow(folder))
    return opened[-1]


AW.open_atlas_window = _fake_open
later = []
w._after_scan_stitch = [("atlas registration", lambda: w._register_scan_atlas(TMP / "scan")),
                        ("flat refinement", lambda: later.append(time.monotonic()))]
w._scan_t0 = None
w._scan_stitch_settled(stitched=True)
deadline = time.monotonic() + 5
while not (opened and opened[0].placed) and time.monotonic() < deadline:
    app.processEvents()
    time.sleep(0.02)
check("the atlas window opened on the first area", opened and Path(opened[0].folder) == TMP / "scan" / "area1")
check("not opened on the 3-D tab by itself: the scan's own placing rebuilds the brain", explore_asked == [False],
      str(explore_asked))
check("a popup said what was going on until the window opened",
      wait_seen and wait_seen[0] is not None and wait_seen[0][0] and "atlas window" in wait_seen[0][1], str(wait_seen))
seen = opened[0].popup if opened else None
check("then it stays, over the atlas window, saying the window's own steps",
      seen is not None and seen[0] and seen[1] and "Fitting" in seen[2] and seen[3:] == (3, 8), str(seen))
series = TMP / "scan" / "area1" / A.SERIES_FILE
folders, cfg = A.load_series(series) if series.exists() else ([], {})
check("a series of every area, in scan order", [Path(f).name for f in folders] == ["area1", "area2"]
      and cfg.get("plane") == "coronal", str(folders))
check("the preparation told there is nothing more", started[0].closed)
check("placed without waiting for clicks, then rebuilt in 3D", opened and opened[0].placed == [(True, True)])
t = time.monotonic()
while time.monotonic() - t < 1.0:
    app.processEvents()
    time.sleep(0.02)
check("the flat refinement waits while the brain is rebuilt", not later)
dlg = getattr(w, "_atlas_wait_dlg", None)
check("the popup stays while the brain is rebuilt, over the 3-D view",
      dlg is not None and dlg.isVisible() and "3D" in dlg.labelText()
      and dlg.parentWidget() is opened[0]._explorers[-1], "" if dlg is None else dlg.labelText())
opened[0]._explorers[-1].volume = object()
t = time.monotonic()
while not later and time.monotonic() - t < 5:
    app.processEvents()
    time.sleep(0.02)
check("and runs once it is", len(later) == 1)
check("the popup gone once the brain is shown", getattr(w, "_atlas_wait_dlg", None) is None)


def pump(seconds, until=None):
    t_ = time.monotonic()
    while time.monotonic() - t_ < seconds and not (until and until()):
        app.processEvents()
        time.sleep(0.02)


print("")
print("== the window opens once the last slide's sections are kept, and places once it is read ==")
opened.clear()
w._atlas_prep_start()
proc2 = started[-1]
proc2.close = lambda: setattr(proc2, "closed", True)           # told the scan is over, it goes on with the last
w._atlas_prep_submit(TMP / "scan" / "area1")
w._atlas_prep_submit(TMP / "scan" / "area2")
a1, a2 = (str((TMP / "scan" / name).resolve()) for name in ("area1", "area2"))
w._atlas_prep_found[a1] = w._atlas_prep_ready[a1] = 1             # as its lines say: the first read, at turn 1
w._after_scan_stitch = [("atlas registration", lambda: w._register_scan_atlas(TMP / "scan"))]
w._scan_stitch_settled(stitched=True)
pump(0.6)
check("the last slide's sections not kept yet: no window", not opened)
w._atlas_prep_found[a2] = 0
pump(0.6)
check("kept standing another way (its first to be prepared again): no window either", not opened)
w._atlas_prep_found[a2] = 1
pump(5, lambda: bool(opened))
check("kept at the series' turn: the window opens, DEPTH still reading the last", bool(opened) and proc2.alive)
pump(0.6)
check("... and waits for it to place", opened and opened[0].placed == [])
w._atlas_prep_ready[a2] = 1
pump(5, lambda: opened and opened[0].placed)
check("read: placed at once, the preparation's process not waited for",
      opened and opened[0].placed == [(True, True)] and proc2.alive)
opened[0]._explorers[-1].volume = object()
pump(2, lambda: getattr(w, "_atlas_wait_dlg", None) is None)
proc2.alive = False
print("")
print("== one click: find the tissue, scan, register ==")
w.chk_find_then_scan.setChecked(False)
w.chk_atlas_after.setChecked(False)
check("the button says what a click does: find", w.btn_find_tissue.text() == "Find the tissue")
w.chk_find_then_scan.setChecked(True)
check("... and scan", w.btn_find_tissue.text() == "Find the tissue and scan")
w.chk_atlas_after.setChecked(True)
check("... and register", w.btn_find_tissue.text() == "Find, scan and register")
asked, started_scans = [], []
w._confirm_tissue_plan = lambda *a, **k: asked.append(1) or True
w._save_tissue_survey_soon = lambda *a, **k: None
w._start_scan = lambda *a, **k: started_scans.append(k.get("ask", True))
Box = types.SimpleNamespace
survey = types.SimpleNamespace(n_visited=10, threshold=500.0, contrast=1.3)
boxes = [Box(name="slot1", x0_um=0.0, y0_um=0.0, x1_um=5000.0, y1_um=8000.0, at_edge=()),
         Box(name="slot2", x0_um=9000.0, y0_um=0.0, x1_um=14000.0, y1_um=8000.0, at_edge=("low Y",))]
w._find_tissue_done("", {"survey": survey, "boxes": boxes, "seconds": 25.0, "aborted": False})
t = time.monotonic()
while not started_scans and time.monotonic() - t < 3:
    app.processEvents()
    time.sleep(0.02)
check("ticked: the areas used without asking", not asked and [r.name for r in w.regions] == ["slot1", "slot2"])
check("and the scan started, not asked either", started_scans == [False], str(started_scans))
w.chk_find_then_scan.setChecked(False)
started_scans.clear()
w._find_tissue_done("", {"survey": survey, "boxes": boxes, "seconds": 25.0, "aborted": False})
for _ in range(20):
    app.processEvents()
check("unticked: asked first, and no scan started", asked == [1] and not started_scans)
cfg = w._config_dict()
check("both kept in the settings", cfg.get("atlas_after_scan") is True and cfg.get("find_then_scan") is False)

# one click with nothing focused yet with this objective: Auto focus first, then the find (19 Oct 2026)
w.chk_find_then_scan.setChecked(True)
af_calls, finds = [], []
w._focused_tags = set()
w._auto_focus_now = lambda: af_calls.append(1)
w._search_boxes = lambda: ([(0.0, 0.0, 5000.0, 8000.0)], "the slide holder")
w.camera, w.scope = object(), types.SimpleNamespace(position_um=lambda: (2500.0, 4000.0, 24300.0))
w._find_tissue()
check("one click, nothing focused: Auto focus first, no survey yet", af_calls == [1] and w._find_after_af)
real_find = w._find_tissue
w._find_tissue = lambda: finds.append(1)
w._refresh_position = w._refresh_af_label = w._refresh_laser_button = w._restore_after_focus = lambda: None
w._finish_auto_focus()
for _ in range(5):
    app.processEvents()
check("Auto focus that found nothing: the one click stops there", finds == [] and not w._find_after_af)
w._find_after_af = True
w._mark_focused()
w._finish_auto_focus()
for _ in range(5):
    app.processEvents()
check("Auto focus that found the specimen: the one click goes on", finds == [1])
w._find_tissue = real_find
af_calls.clear()
w.chk_find_then_scan.setChecked(False)
w.camera = w.scope = None

print("")
print("== a scan already made: DEPTH > Register the last scan ==")
(TMP / "scan" / "area1" / A.SERIES_FILE).unlink(missing_ok=True)
w.regions = []
areas = w._scan_series(TMP / "scan")
check("a whole scan's folder: its areas, as a series written beside the first",
      [Path(a).name for a in areas] == ["area1", "area2"] and (TMP / "scan" / "area1" / A.SERIES_FILE).exists(),
      str(areas))
check("one area's folder: opened as it is", w._scan_series(TMP / "scan" / "area1") == [])
opened.clear()
w._last_scan_dir = TMP / "scan"
w._atlas_prep_folders = [str(TMP / "elsewhere" / "areaX")]   # an earlier scan's: not this one's
w._register_last_scan()
t = time.monotonic()
while not (opened and opened[0].placed) and time.monotonic() - t < 5:
    app.processEvents()
    time.sleep(0.02)
check("registered with one click: opened on the first area, placed, rebuilt in 3D",
      opened and Path(opened[0].folder) == TMP / "scan" / "area1" and opened[0].placed == [(True, True)])
w.scan = object()
opened.clear()
w._register_last_scan()
check("not while a scan runs", not opened)
w.scan = None
w.close()

print("\n== the preparation stands the slides as the series will ==")
# a series beginning with a frontal slide (its sections in halves look sideways on their own): each slide is
# prepared standing by the majority so far, and one prepared otherwise again as soon as the majority turns - so
# the window, voting as AtlasWindow._series_turn, has nothing left to read (2026-10-17)
import fathomscan.atlasprep as P  # noqa: E402
own = {"s1": 0, "s2": 1, "s3": 1, "s4": 1}
calls = []
P_own, P_own_at, P_prepare = P.own_turn, P.own_turn_at, P.prepare
P.own_turn = lambda f: own[f]
P.own_turn_at = lambda f, turn, ch="": (own[f], ["found at", turn], "385")   # judged at the series' turn so far
P.prepare = lambda f, ch="", pieces=True, turn=None, found_at=None: (
    calls.append((f, turn)) or found.append((f, turn, found_at)) or {"folder": f, "turn": turn, "own_turn": own[f]})
found = []
try:
    P.main(["s1", "s2", "s3", "s4"])
finally:
    P.own_turn, P.own_turn_at, P.prepare = P_own, P_own_at, P_prepare
check("each slide by the majority so far, the first again once the series turns",
      calls == [("s1", 0), ("s2", 1), ("s1", 1), ("s3", 1), ("s4", 1)], str(calls))
check("the series' turn as the window takes it: most slides', the larger on a tie",
      P.series_turn([0, 1, 1, 1]) == 1 and P.series_turn([0, 1]) == 1 and P.series_turn([0, 0, 1]) == 0)
check("a slide after the first: its sections found once, at the series' turn so far, and handed on",
      [(f, t, fa[0] if fa else None) for f, t, fa in found] == [("s1", 0, None), ("s2", 1, 0), ("s1", 1, None),
                                                               ("s3", 1, 1), ("s4", 1, 1)], str(found))

print("")
if FAILURES:
    print(f"{len(FAILURES)} FAILED: " + "; ".join(FAILURES))
    sys.exit(1)
print("all passed")
