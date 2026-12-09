"""Placing sections with DEPTH, as FathomScan calls it.

DEPTH (the depth-registration package) is stood in for by a module that answers with the true placements, so
what is checked here is FathomScan's side, without DEPTH's network:

  - whether DEPTH can place is told apart: ready, its network not downloaded, the package not installed
  - each enabled section goes to DEPTH as its own cutout at its pixel size, numbered as in the series; the
    QuickNII anchorings that come back are the sections' placements, source DEPTH, to the micrometer
  - the series settings reach DEPTH: in order / evenly spaced (with the spacing) / each on its own, and the way
    the numbers run
  - a section DEPTH flags as far off the series line comes back with its other reading
  - the window: 'Place automatically' uses DEPTH for a coronal series, the search otherwise; it reports the
    flagged sections, and 'DEPTH's other reading' switches a flagged one between its two placements and back
  - a section in pieces whose pieces were set into its frame otherwise than DEPTH reads them in the brain: they
    are set as DEPTH reads them (turned, moved, mirrored), to a pixel, from its one reading, and its placement is the true one
  - with DEPTH's real network downloaded, it places the synthetic sections in their order (a smoke test: the
    synthetic brain is not a mouse brain)

    python tests/test_atlas_depth.py
"""

import dataclasses
import os
import sys
import tempfile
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


TMP = Path(tempfile.mkdtemp(prefix="fathomscan_depth_test_"))
os.environ["BRAINGLOBE_DIR"] = str(TMP / "brainglobe")
S.make_atlas(TMP / "brainglobe")

try:                                                    # the real package, if installed, for the smoke test
    import depth_registration as REAL
except ImportError:
    REAL = None

from fathomscan import atlas as A  # noqa: E402

APS = [2000.0, 2600.0, 3200.0, 3800.0, 4400.0]
BOX = (420, 600)
TRUTH = [A.Placement(ap, S.CENTRE[1] + 30.0 * i, S.CENTRE[2] - 20.0 * i, rotation_deg=4.0 * i - 8.0,
                     source="truth") for i, ap in enumerate(APS)]
FLAGGED, SHIFT = 3, 900.0                               # section 3 read 0.9 mm off the series line
PTS = np.array([[300.0, -200.0], [-1500.0, 600.0], [2000.0, 400.0]])


class FakeDepth(types.ModuleType):
    """depth_registration as FathomScan uses it, answering with the true placements."""

    def __init__(self):
        super().__init__("depth_registration")
        self.installed, self.calls = True, []
        self.DownloadCancelled = type("DownloadCancelled", (Exception,), {})

    def model_installed(self):
        return self.installed

    def download_size(self):
        return 117_000_000

    def download_model(self, progress=None, cancelled=None):
        self.installed = True
        return TMP

    def place_images(self, images, um_per_px, series="rules", direction=0, spacing_um=0.0, threads=4,
                     progress=None, **_):
        self.calls.append({"numbers": list(images), "um": dict(um_per_px), "series": series,
                           "direction": direction, "spacing_um": spacing_um,
                           "shapes": {n: im.shape for n, im in images.items()}})
        slices = []
        for k, (nr, img) in enumerate(images.items()):
            h, w = img.shape
            t = TRUTH[nr - 1]
            s = {"nr": nr, "width": w, "height": h,
                 "anchoring": A.placement_to_quicknii(t, w, h, um_per_px[nr]), "series_outlier": False}
            if nr == FLAGGED and series == "rules":
                alt = A.Placement.from_dict(t.to_dict())
                alt.ap_um += SHIFT
                s.update(series_outlier=True, own_ap_c=alt.ap_um, kept_own_ap=False,
                         alternative={"anchoring": A.placement_to_quicknii(alt, w, h, um_per_px[nr])})
            slices.append(s)
            if progress:
                progress(k + 1, len(images))
        return {"slices": slices}


def close(pl, truth):
    return float(np.abs(pl.plane_points(PTS) - truth.plane_points(PTS)).max())


slide_dir = TMP / "slide"
boxes = S.make_slide(slide_dir, TRUTH, BOX, per_row=3)
slide = A.Slide.from_folder(slide_dir)
sections = [A.Section(i + 1, b) for i, b in enumerate(boxes)]

print("== whether DEPTH can place ==")
fake = FakeDepth()
sys.modules["depth_registration"] = fake
check("ready", A.depth_status() == "ready")
fake.installed = False
check("its network not downloaded", A.depth_status() == "no-model")
check("the download's size is known", abs(A.depth_download_mb() - 117.0) < 0.5)
A.download_depth()
check("downloaded, ready", A.depth_status() == "ready")
sys.modules["depth_registration"] = None                # import fails: not installed
check("the package not installed", A.depth_status() == "missing")
sys.modules["depth_registration"] = fake

print("\n== placing a series ==")
sections[1].enabled = False
items = A.slide_items(slide, sections)
seen = []
n, flags = A.place_items_depth(items, "385", "order", progress=lambda a, b: seen.append((a, b)), direction=1)
call = fake.calls[-1]
check("the enabled sections go in, numbered as in the series", n == 4 and call["numbers"] == [1, 3, 4, 5],
      str(call["numbers"]))
check("each as its own cutout at its pixel size",
      all(abs(u - 10.0) < 0.5 for u in call["um"].values())
      and all(abs(sh[0] - BOX[0]) <= 2 and abs(sh[1] - BOX[1]) <= 2 for sh in call["shapes"].values()),
      str(call["shapes"]))
err = [close(s.placement, t) for s, t in zip(sections, TRUTH) if s.enabled]
check("the anchorings that come back are the placements, to the micrometer", max(err) < 1.0, str(err))
check("placed by DEPTH; the unticked section left alone",
      all(s.placement.source == "DEPTH" for s in sections if s.enabled) and sections[1].placement is None)
check("in order: one line, the numbers' direction passed on", call["series"] == "rules" and call["direction"] == 1
      and call["spacing_um"] == 0.0)
check("progress runs to the end", seen and seen[-1][0] == seen[-1][1] == 8, str(seen[-3:]))
check("the flagged section comes back with its other reading",
      len(flags) == 1 and flags[0].item.number == FLAGGED and abs(flags[0].own_ap_um - (APS[2] + SHIFT)) < 1.0
      and abs(flags[0].alternative.ap_um - flags[0].item.section.placement.ap_um - SHIFT) < 1.0
      and not flags[0].kept_own)
A.place_items_depth(items, "385", "spacing", spacing_um=600.0)
check("evenly spaced: the spacing passed on", fake.calls[-1]["series"] == "rules"
      and fake.calls[-1]["spacing_um"] == 600.0)
n2, flags2 = A.place_items_depth(items, "385", "none", direction=1)
check("each on its own: no line, no direction, nothing flagged", fake.calls[-1]["series"] == "none"
      and fake.calls[-1]["direction"] == 0 and not flags2)
sections[1].enabled = True

print("\n== the window ==")
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402
app = QApplication.instance() or QApplication([])
A.ATLASES[S.NAME] = "Synthetic test atlas, 50 µm"
from fathomscan import atlaswindow as AW  # noqa: E402
AW._settings().setValue("atlas/name", S.NAME)
AW._settings().setValue("atlas/faces", False)
said = []
QMessageBox.information = staticmethod(lambda *a, **k: (said.append(a[2] if len(a) > 2 else ""), QMessageBox.Ok)[1])
QMessageBox.question = staticmethod(lambda *a, **k: (said.append(a[2] if len(a) > 2 else ""), QMessageBox.Yes)[1])
QMessageBox.warning = staticmethod(lambda *a, **k: (said.append(a[2] if len(a) > 2 else ""), QMessageBox.Ok)[1])
w = AW.AtlasWindow(slide_dir)
w.show()
app.processEvents()


def wait():
    while w._worker is not None and w._worker.isRunning():
        app.processEvents()
    for _ in range(20):
        app.processEvents()


check("a coronal series is placed by DEPTH", w._engine() == "depth" and "DEPTH" in w.lbl_engine.text())
check("standing sections up first is the search's, not DEPTH's", not w.chk_orient.isEnabled())
fake.installed = False
w._update_engine_label()
check("network not downloaded: offered for download, the search meanwhile",
      w._engine() == "builtin" and w.b_get_depth.isVisibleTo(w) and "not downloaded" in w.lbl_engine.text())
fake.installed = True
w._update_engine_label()
w.cmb_series.setCurrentIndex(w.cmb_series.findData("order"))
calls = len(fake.calls)
w._auto_place()
wait()
check("'Place automatically' places every section with DEPTH",
      len(fake.calls) == calls + 1 and all(s.placement is not None and s.placement.source == "DEPTH"
                                           for s in w.sections), str([s.placement for s in w.sections][:1]))
from PySide6.QtWidgets import QPushButton as _QPB  # noqa: E402
_n3d = len(w._explorers)
next(b for b in w.findChildren(_QPB) if b.text().startswith("Explore in 3D")).click()   # the button itself
for _ in range(20):
    app.processEvents()
check("the 'Explore in 3D' button opens the 3D window (its click's checked state not taken for a window)",
      len(w._explorers) == _n3d + 1 and w._explorers[-1].isVisible())
_ex = w._explorers[-1]
check("the brain in 3D opens as a tab of the window, shown - not a window of its own",
      not _ex.isWindow() and w.tabs.indexOf(_ex) > 0 and w.tabs.currentWidget() is _ex)
_ex.close()
check("closed, its tab goes, the sections shown again",
      w.tabs.count() == 1 and w.tabs.currentIndex() == 0 and not w._explorers)
check("the flagged section is reported", any("check" in m.lower() and str(FLAGGED) in m for m in said),
      str(said[-2:]))
sec = next(s for s in w.sections if s.number == FLAGGED)
w.current = sec
w._show_placement()
check("on the flagged section, its other reading is offered", w.b_other.isVisibleTo(w)
      and "far from where" in w.lbl_section.text())
before = sec.placement.ap_um
w._other_reading()
mid = sec.placement.ap_um
w._other_reading()
check("'DEPTH's other reading' switches to it and back", abs(mid - before - SHIFT) < 1.0
      and abs(sec.placement.ap_um - before) < 1e-6, f"{before:.0f} -> {mid:.0f} -> {sec.placement.ap_um:.0f}")
other = next(s for s in w.sections if s.number != FLAGGED)
w.current = other
w._show_placement()
check("on a section not flagged, nothing to switch", not w.b_other.isVisibleTo(w))
# A section made of pieces is placed through its frame (SectionInFrame, a new one each time it is viewed); the
# window shows the section itself, so its flag must be found by the section, not by the frame.
_place = A.place_items_depth


def _framed(use, *a, **k):
    n, flags = _place(use, *a, **k)
    for fl in flags:
        fl.item = dataclasses.replace(fl.item, section=A.SectionInFrame(A.real_section(fl.item.section)))
    return n, flags


A.place_items_depth = _framed
w._auto_place()
wait()
A.place_items_depth = _place
w.current = sec
w._show_placement()
check("a flagged section made of pieces offers its other reading too", w.b_other.isVisibleTo(w))
before = sec.placement.ap_um
w._other_reading()
mid = sec.placement.ap_um
w._other_reading()
check("and switches to it and back", abs(mid - before - SHIFT) < 1.0 and abs(sec.placement.ap_um - before) < 1e-6,
      f"{before:.0f} -> {mid:.0f} -> {sec.placement.ap_um:.0f}")
w._plane_changed("sagittal")
check("a sagittal series is placed by the search", w._engine() == "builtin" and w.chk_orient.isEnabled()
      and "coronal" in w.lbl_engine.text())
w.close()

print("\n== a section in pieces, set as DEPTH reads them ==")
# Two pieces of one section on a slide. In truth piece b lies turned 30 degrees and face down against a; FathomScan
# set it otherwise (unturned, face up, elsewhere). The stand-in DEPTH reads every piece where the true arrangement
# puts it in the brain - each piece face up, as DEPTH does - with its debug output (piece cells, canvas map).
A.DEPTH_MIDLINE_UM = S.CENTRE[2]                      # the synthetic atlas's midline
pdir = TMP / "pieces"
pboxes = S.make_slide(pdir, TRUTH[1:3], BOX)
pslide = A.Slide.from_folder(pdir)
(ra, ca), (rb, cb) = A.Piece(pboxes[0]).centre, A.Piece(pboxes[1]).centre
TRUE_PIECES = A._fit_frame([A.Piece(tuple(pboxes[0]), 0.0, False, (ra, ca)),
                            A.Piece(tuple(pboxes[1]), 30.0, True, (ra + 80.0, ca + 640.0))])
TRUE_FRAME = A._frame_size(TRUE_PIECES)
P_TRUE = A.Placement(3000.0, S.CENTRE[1], S.CENTRE[2] + 200.0, rotation_deg=5.0, source="truth")


def truth_atlas(sec, rows, cols, k):
    """Where the true arrangement puts frame points (rows, cols) of piece k of `sec` as it is now set (asr um)."""
    p, t = sec.pieces[k], TRUE_PIECES[k]
    sy, sx = p.to_source(rows, cols)                                    # the slide pixel shown there
    m = np.linalg.inv(t.matrix())                                       # back into the true frame
    dx, dy = sx - t.centre[1], sy - t.centre[0]
    qx, qy = t.at[1] + m[0, 0] * dx + m[0, 1] * dy, t.at[0] + m[1, 0] * dx + m[1, 1] * dy
    H, W = TRUE_FRAME
    xy = np.column_stack([(qx - W / 2.0) * S.UM_PX, (qy - H / 2.0) * S.UM_PX])
    return P_TRUE.atlas_points(xy, (W * S.UM_PX / 2.0, H * S.UM_PX / 2.0))


def fit_anchoring(xy, asr, w, h, face_up):
    """QuickNII anchoring of the least-squares affine image px -> asr, read face up (DEPTH's fit.face_up)."""
    X = np.column_stack([xy, np.ones(len(xy))])
    Af = np.linalg.lstsq(X, asr, rcond=None)[0]                         # rows: x, y, offset; columns asr
    if face_up and np.cross(Af[0], Af[1])[0] > 0:
        Af[:2, 2] = -Af[:2, 2]
        Af[2, 2] = 2 * A.DEPTH_MIDLINE_UM - Af[2, 2]
    q = A.asr_to_quicknii((np.array([[0, 0, 1.0], [w, 0, 1.0], [0, h, 1.0]]) @ Af).T).T
    return list(q[0]) + list(q[1] - q[0]) + list(q[2] - q[0])


class FakePieces(types.ModuleType):
    def __init__(self, sec):
        super().__init__("depth_registration")
        self.sec, self.reads = sec, 0
        self.__version__, self.MODEL_VERSION = "9.9", "9.9.0"

    def model_installed(self):
        return True

    def read_image(self, img, um_per_px=None, upright=True, threads=4, **_):
        self.reads += 1
        sec = self.sec
        view, _s = A.section_view(pslide, sec)
        H, W = sec.frame
        s = 512.0 / max(H, W)                                           # image px = frame px; canvas = s x
        c = (np.arange(128) + 0.5) * 4.0 / s
        rr, cc = np.meshgrid(c, c, indexing="ij")
        lab = view.piece_index(rr, cc)
        pieces, pts_all, asr_all = [], [], []
        for k in range(len(sec.pieces)):
            m_ = lab == k
            xy = np.column_stack([cc[m_], rr[m_]])
            asr = truth_atlas(sec, rr[m_], cc[m_], k)
            pts_all.append(xy)
            asr_all.append(asr)
            side = "right" if np.mean(asr[:, 2]) < A.DEPTH_MIDLINE_UM else "left"
            read = fit_anchoring(xy, asr, W, H, True)
            if np.cross(*np.linalg.lstsq(np.column_stack([xy, np.ones(len(xy))]), asr, rcond=None)[0][:2])[0] > 0:
                side = "left" if side == "right" else "right"           # face up: read on the other side
            pieces.append({"cells": int(m_.sum()), "anchoring": read, "side": side})
        whole = fit_anchoring(np.vstack(pts_all), np.vstack(asr_all), W, H, True)
        return {"w": W, "h": H, "um": float(um_per_px), "entry": {
            "width": W, "height": H, "anchoring": whole, "pieces": pieces, "series_outlier": False,
            "_debug": {"M": [[s, 0, 0], [0, s, 0], [0, 0, 1]], "piece_cells": lab.tolist()}}}

    def place_readings(self, readings, series="rules", direction=0, spacing_um=0.0, debug=False, **_):
        return {"slices": [{**r["entry"], "nr": nr} for nr, r in readings.items()]}


wrong = A._fit_frame([A.Piece(tuple(pboxes[0]), 0.0, False, (ra, ca)),
                      A.Piece(tuple(pboxes[1]), 0.0, False, (ra + 500.0, ca + 900.0))])
psec = A.Section(1, (0, 0, 1, 1), pieces=wrong, frame=A._frame_size(wrong))
fp = FakePieces(psec)
sys.modules["depth_registration"] = fp
A._DEPTH_READINGS.clear()
pitem = A.Item(*A.section_view(pslide, psec), 1)
A.place_items_depth([pitem], "385", "none")
psec = A.real_section(pitem.section)
H0, W0 = TRUE_FRAME
yy, xx = np.mgrid[0:H0:23, 0:W0:23].astype(float) + 0.5
own = A.section_view(pslide, A.Section(1, (0, 0, 1, 1), pieces=[A.Piece.from_dict(p.to_dict()) for p in TRUE_PIECES],
                                       frame=TRUE_FRAME))[0].piece_index(yy, xx)


def frame_of(p, sy, sx):
    """The frame point (x, y) where piece p shows slide pixel (sy, sx)."""
    m = np.linalg.inv(p.matrix())
    dx, dy = sx - p.centre[1], sy - p.centre[0]
    return np.column_stack([p.at[1] + m[0, 0] * dx + m[0, 1] * dy, p.at[0] + m[1, 0] * dx + m[1, 1] * dy])


Qt, Qn = [], []                                       # each true frame point, and where the new frame shows it
for k in (0, 1):
    m_ = own == k
    sy, sx = TRUE_PIECES[k].to_source(yy[m_], xx[m_])
    Qt.append(np.column_stack([xx[m_], yy[m_]]))
    Qn.append(frame_of(psec.pieces[k], sy, sx))
Qt, Qn = np.vstack(Qt), np.vstack(Qn)
ct, cn = Qt.mean(0), Qn.mean(0)
U_, _s, Vt_ = np.linalg.svd((Qt - ct).T @ (Qn - cn))
G = (U_ @ Vt_).T                                      # one turn (or turn and mirror) of the whole frame
res_px = np.linalg.norm((Qt - ct) @ G.T + cn - Qn, axis=1).max()
check("a mis-set piece is set where DEPTH reads it: the true arrangement (the whole frame turned at most), to a "
      "pixel", res_px < 1.0, f"{res_px:.2f} px")
check("from its one reading (no second one), and noted", fp.reads == 1 and "set as DEPTH read them" in psec.note,
      f"{fp.reads} {psec.note}")
Pn = Qn[: int((own == 0).sum())]                     # piece 0's points in the new frame
truth_pl = A.placement_from_quicknii(fit_anchoring(Pn, truth_atlas(psec, Pn[:, 1], Pn[:, 0], 0), *psec.frame[::-1],
                                                   True), *psec.frame[::-1], S.UM_PX)
check("its placement is the true one", close(psec.placement, truth_pl) < 2.0, f"{close(psec.placement, truth_pl):.2f}")
fp.reads = 0
before = [p.to_dict() for p in psec.pieces]
A._DEPTH_READINGS.clear()
A.place_items_depth([pitem], "385", "none")
check("placed again: the frame as set now is read (once) and its pieces left as they are",
      [p.to_dict() for p in psec.pieces] == before and fp.reads == 1, f"{fp.reads} reads")
# DEPTH reading piece b right over piece a (a misreading: pieces never overlap on a slide) - not set so
TRUE_PIECES = A._fit_frame([A.Piece(tuple(pboxes[0]), 0.0, False, (ra, ca)),
                            A.Piece(tuple(pboxes[1]), 0.0, False, (ra + 40.0, ca + 60.0))])
TRUE_FRAME = A._frame_size(TRUE_PIECES)
wrong2 = A._fit_frame([A.Piece(tuple(pboxes[0]), 0.0, False, (ra, ca)),
                       A.Piece(tuple(pboxes[1]), 0.0, False, (ra + 501.0, ca + 901.0))])
osec = A.Section(2, (0, 0, 1, 1), pieces=wrong2, frame=A._frame_size(wrong2))
fp.sec = osec
A._DEPTH_READINGS.clear()
oitem = A.Item(*A.section_view(pslide, osec), 2)
was = [p.to_dict() for p in osec.pieces]
A.place_items_depth([oitem], "385", "none")
osec = A.real_section(oitem.section)
check("pieces DEPTH reads over each other are left as they were, the section placed by its largest piece",
      [p.to_dict() for p in osec.pieces] == was and "placed by its largest piece" in osec.note
      and "set as DEPTH read them" not in osec.note, osec.note)
# read a little over each other (along their cut, as a series' one plane leaves halves): pushed apart, not dropped
def _overlap(pieces):
    s_ = A.Section(3, (0, 0, 1, 1), pieces=A._fit_frame([A.Piece.from_dict(p.to_dict()) for p in pieces]))
    s_.frame = A._frame_size(s_.pieces)
    return A.frame_overlap(A.section_view(pslide, s_)[0])


near = [A.Piece.from_dict(p.to_dict()) for p in TRUE_PIECES]
toward = np.subtract(near[0].at, near[1].at)
toward = toward / np.linalg.norm(toward)
while _overlap(near) > 0.0:                             # piece b first clear of a, then moved towards it until it
    near[1].at = (near[1].at[0] - 20.0 * toward[0], near[1].at[1] - 20.0 * toward[1])   # lies 10-20 % over it
for _ in range(2000):
    if _overlap(near) > 0.12:
        break
    near[1].at = (near[1].at[0] + 2.0 * toward[0], near[1].at[1] + 2.0 * toward[1])
ov0 = _overlap(near)
apart = A._set_apart(pslide, A.Section(3, (0, 0, 1, 1)), near, 0, S.UM_PX)
pushed = float(np.hypot(*np.subtract(apart[1].at, near[1].at))) * S.UM_PX
check("pieces read a little over each other are pushed apart (piece a left), no further than APART_UM",
      A.OVERLAP_MAX < ov0 < 0.25 and _overlap(apart) <= A.OVERLAP_MAX and apart[0].at == near[0].at
      and 0 < pushed <= A.APART_UM, f"overlap {ov0:.3f} -> {_overlap(apart):.3f}, pushed {pushed:.0f} um")
check("pieces read right over each other are not (left for the guard)",
      [p.to_dict() for p in A._set_apart(pslide, A.Section(3, (0, 0, 1, 1)), wrong2, 0, S.UM_PX)]
      == [p.to_dict() for p in wrong2])
A.DEPTH_MIDLINE_UM = 5700.0

print("\n== DEPTH's readings, kept compact ==")
r16 = A._compact_reading({"raw6": np.array([[0.0, 1234.4], [65535.0, 7.6]], np.float32), "w": 2})
r32 = A._compact_reading({"raw6": np.array([[0.0, 70000.0]], np.float32)})
check("the image copy kept as uint16 when its values are 16-bit ones, to a count; otherwise as it is",
      r16["raw6"].dtype == np.uint16 and r16["raw6"].tolist() == [[0, 1234], [65535, 8]] and r16["w"] == 2
      and r32["raw6"].dtype == np.float32)

print("\n== DEPTH's real network (smoke test) ==")
sys.modules["depth_registration"] = REAL
if REAL is None or not REAL.model_installed():
    print("  skipped: DEPTH or its network is not installed")
else:
    secs = [A.Section(i + 1, b) for i, b in enumerate(boxes)]
    n3, _f = A.place_items_depth(A.slide_items(slide, secs), "385", "order", direction=1)
    aps = [s.placement.ap_um for s in secs]
    check("every section placed, in order along the series", n3 == len(secs) and bool(np.all(np.diff(aps) > 0)),
          str([round(a) for a in aps]))

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)}")
    for f in FAILURES:
        print("  -", f)
    sys.exit(1)
print("all passed")
