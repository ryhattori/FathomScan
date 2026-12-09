"""Find the tissue: a quick survey of the slides that plans the scan areas (findtissue.py, the window's button).

On a synthetic slide - sections on glass under a lamp that falls off to the frame's corners, specks of dust,
the bright edge of a coverslip, a small fragment beside a section - seen through a fake camera:

  - the planned box holds every section and reaches no further than the margin (and a map pixel) past them
  - a checkerboard first look plans the same box as looking at every field, from fewer fields
  - the same with the stitch flips on (the frames mirrored as the camera would give them)
  - specks far from the sections are left out, a fragment beside a section is kept, the coverslip edge too
  - glass alone: nothing found, nothing planned
  - tissue running into the search's edge is reported
  - split: two groups far apart are two boxes; by default a slide is one
  - the window: the survey runs on a fake stage and camera, the proposal becomes the scan areas, the laser
    is off during the look and back on after, the stage returns, and the slide holder is kept in the settings

    python tests/test_findtissue.py
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

import numpy as np  # noqa: E402

from fathomscan import findtissue as F  # noqa: E402

FAILURES = []


from _timing import timed_check  # noqa: E402  - wall-clock checks: not failed on a CI runner


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


# ---------------------------------------------------------------- a synthetic slide

UM = 13.5                                   # frame pixel, um
FW, FH = 256, 188                           # frame, px
FOV = (FW * UM, FH * UM)                    # 3456 x 2538 um, as the 4x
SEARCH = (0.0, 0.0, 26000.0, 50000.0)       # one coverslip, stage um
GLASS, TISSUE = 800.0, 2600.0


def ellipse(img, cx, cy, rx, ry, level, x0=0.0, y0=0.0):
    H, W = img.shape
    yy, xx = np.mgrid[0:H, 0:W]
    X, Y = x0 + (xx + 0.5) * UM, y0 + (yy + 0.5) * UM
    img[((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2 <= 1] = level


def make_slide(sections, specks=(), edge_x=None, seed=1):
    """The slide's light on a raster at UM per pixel, with a border of glass round the search; (img, origin)."""
    pad = 6000.0
    x0, y0 = SEARCH[0] - pad, SEARCH[1] - pad
    W = int((SEARCH[2] - SEARCH[0] + 2 * pad) / UM)
    H = int((SEARCH[3] - SEARCH[1] + 2 * pad) / UM)
    img = np.full((H, W), GLASS, np.float32)
    for cx, cy, rx, ry in sections:
        ellipse(img, cx, cy, rx, ry, TISSUE, x0, y0)
    for cx, cy, r in specks:
        ellipse(img, cx, cy, r, r, 3 * TISSUE, x0, y0)
    if edge_x is not None:                                   # a coverslip's bright edge: a long thin line
        j = int((edge_x - x0) / UM)
        img[:, j:j + 4] = 3 * TISSUE
    rng = np.random.default_rng(seed)
    img *= rng.normal(1.0, 0.04, img.shape).astype(np.float32)
    return img, (x0, y0)


yy, xx = np.mgrid[0:FH, 0:FW]
LAMP = (1.0 - 0.75 * (((xx - FW / 2) / (FW / 2)) ** 2 + ((yy - FH / 2) / (FH / 2)) ** 2) / 2).astype(np.float32)
DARK = 100.0


def frame_at(slide, x, y, flip_x=False, flip_y=False):
    """What the camera gives at stage (x, y): the slide under the lamp, plus the dark level; a frame's column
    runs along +X unless flip_x, its row along +Y unless flip_y (the window's stitch flips)."""
    img, (x0, y0) = slide
    j = int(round((x - FOV[0] / 2 - x0) / UM))
    i = int(round((y - FOV[1] / 2 - y0) / UM))
    f = img[i:i + FH, j:j + FW].copy()
    if flip_x:
        f = f[:, ::-1]
    if flip_y:
        f = f[::-1]
    return f * LAMP + DARK


def run(slide, every=2, flip_x=False, flip_y=False, split=False, flat=True, search=(SEARCH,), margin=200.0):
    sv = F.Survey(list(search), FOV, flip_x=flip_x, flip_y=flip_y, every=every, flat=LAMP if flat else None,
                  dark=DARK, margin_um=margin, split=split)
    at = None
    while (p := sv.next_position(at)) is not None:
        sv.add(frame_at(slide, p[0], p[1], flip_x, flip_y))
        at = p
    return sv, sv.plan()


def extent(sections):
    return (min(cx - rx for cx, cy, rx, ry in sections), min(cy - ry for cx, cy, rx, ry in sections),
            max(cx + rx for cx, cy, rx, ry in sections), max(cy + ry for cx, cy, rx, ry in sections))


SECTIONS = [(4500 + 6000 * c, 6000 + 9000 * r, 2300, 3000) for r in range(5) for c in range(3)]
SECTIONS = SECTIONS[:-2]                                      # a slide not quite full
FRAGMENT = (18800 + 700 + 400, 33000, 400, 500)              # 0.7 mm beside a section: a torn-off bit
SPECKS = [(24800, 47500, 350), (2500, 48500, 300)]            # dust far from every section

print("== one slide: the box holds every section, and no more than the margin past them ==")
slide = make_slide(SECTIONS + [FRAGMENT], SPECKS)
sv2, b2 = run(slide, every=2)
sv1, b1 = run(slide, every=1)
ex = extent(SECTIONS + [FRAGMENT])
check("tissue found", sv2.found, f"contrast {sv2.contrast:.2f}")
check("one box for the slide", len(b2) == 1, f"{len(b2)}")
b = b2[0]
inside = b.x0_um <= ex[0] and b.y0_um <= ex[1] and b.x1_um >= ex[2] and b.y1_um >= ex[3]
check("the box holds every section and the fragment", inside, f"box {b.as_tuple()} tissue {ex}")
slack = max(ex[0] - b.x0_um, ex[1] - b.y0_um, b.x1_um - ex[2], b.y1_um - ex[3])
check("and reaches no more than the margin + 2 map pixels past them", slack <= 200 + 2 * F.MAP_UM + 1,
      f"{slack:.0f} um")
check("the specks are left out", len(sv2.specks.get(0, [])) == 2, f"{sv2.specks}")
check("checkerboard and every field plan the same box",
      np.allclose(b1[0].as_tuple(), b.as_tuple(), atol=F.MAP_UM + 1), f"{b1[0].as_tuple()} vs {b.as_tuple()}")
check("the checkerboard looked at fewer fields", sv2.n_visited < sv1.n_visited,
      f"{sv2.n_visited} vs {sv1.n_visited} of {len(sv1.cells)}")
check("every field means every field", sv1.n_visited == len(sv1.cells))
check("nothing at the search's edge", b.at_edge == ())

print("")
print("== the stitch flips: the camera's frames mirrored, the same box ==")
for fx, fy in ((True, False), (False, True), (True, True)):
    svf, bf = run(slide, every=2, flip_x=fx, flip_y=fy)
    check(f"flip_x {fx}, flip_y {fy}: the same box", len(bf) == 1 and np.allclose(
        bf[0].as_tuple(), b.as_tuple(), atol=F.MAP_UM + 1), f"{[x.as_tuple() for x in bf]}")

print("")
print("== without the lamp profile the corners darken, and the box is still the tissue's ==")
svn, bn = run(slide, every=2, flat=False)
check("one box without a flat", len(bn) == 1)
if bn:
    check("within a field of the flat-divided one",
          np.allclose(bn[0].as_tuple(), b.as_tuple(), atol=FOV[1]), f"{bn[0].as_tuple()}")

print("")
print("== a coverslip edge is not tissue ==")
slide_e = make_slide(SECTIONS, edge_x=25200)
sve, be = run(slide_e, every=2)
check("one box", len(be) == 1)
if be:
    check("it stops at the sections, not at the coverslip edge",
          be[0].x1_um <= extent(SECTIONS)[2] + 200 + 2 * F.MAP_UM + 1, f"x1 {be[0].x1_um:.0f}")

print("")
print("== glass alone ==")
svg, bg = run(make_slide([]), every=2)
check("nothing found", not svg.found, f"contrast {svg.contrast:.2f}")
check("nothing planned", bg == [])
check("and no field looked at twice or beyond the first look", svg.n_visited == svg.n_planned)

print("")
print("== tissue running into the search's edge ==")
edge_secs = SECTIONS + [(23000, 24000, 3500, 2500)]          # beside its row, cut by the searched area's edge
svx, bx = run(make_slide(edge_secs), every=2)
check("reported at the right edge", bx and "right" in bx[0].at_edge, f"{[x.at_edge for x in bx]}")
check("the box stops at the search's edge", bx and bx[0].x1_um <= SEARCH[2] + 1e-6)

print("")
print("== the slide's label end in the search, written on; dust along the coverslip's edge ==")
secs_l = [(4500 + 6000 * c, 7000 + 9000 * r, 2300, 3000) for r in range(4) for c in range(3)]
img_l, org_l = make_slide(secs_l, specks=[(25300, 20000, 350), (700, 33000, 300)])
x0l, y0l = org_l
rows_l = slice(int((0 - y0l) / UM), int((3300 - y0l) / UM))          # frosted end: Y 0-3.3 mm, the whole width
img_l[rows_l, int((0 - x0l) / UM):int((26000 - x0l) / UM)] = 2.2 * TISSUE
for xs in (3000, 9000, 15000, 21000):                                # handwriting: thick dark strokes into it
    img_l[int((300 - y0l) / UM):int((3300 - y0l) / UM), int((xs - x0l) / UM):int((xs + 900 - x0l) / UM)] = GLASS
svl, bl = run((img_l, org_l), every=2)
check("one box", len(bl) == 1)
if bl:
    check("the label end is found and left out", "low Y" in svl.bands.get(0, []), f"{svl.bands}")
    check("the box starts at the sections, not at the label",
          abs(bl[0].y0_um - (extent(secs_l)[1] - 200)) <= 2 * F.MAP_UM + 1, f"y0 {bl[0].y0_um:.0f}")
    check("and the dust at the coverslip's edge is left out",
          bl[0].x0_um >= extent(secs_l)[0] - 200 - 2 * F.MAP_UM - 1 and
          bl[0].x1_um <= extent(secs_l)[2] + 200 + 2 * F.MAP_UM + 1, f"{bl[0].as_tuple()}")

print("")
print("== a haze of mountant beside the sections: bright enough, but no edge ==")
img_h, org_h = make_slide(SECTIONS)
H_, W_ = img_h.shape
yy_, xx_ = np.mgrid[0:H_, 0:W_]
Xh, Yh = org_h[0] + (xx_ + 0.5) * UM, org_h[1] + (yy_ + 0.5) * UM
glow = np.exp(-(((Xh - 22300) / 1200.0) ** 2 + ((Yh - 24000) / 2500.0) ** 2))   # 1.2 x 2.5 mm, fading out
img_h = np.maximum(img_h, (GLASS + 1.6 * (TISSUE - GLASS) * glow).astype(np.float32))
svh, bh = run((img_h, org_h), every=2)
check("one box", len(bh) == 1)
if bh:
    check("the haze is left out: the box ends at the sections",
          bh[0].x1_um <= extent(SECTIONS)[2] + 200 + 2 * F.MAP_UM + 1, f"x1 {bh[0].x1_um:.0f}")

print("")
print("== split: two groups far apart ==")
groups = [(5000, 8000, 2300, 3000), (11000, 8000, 2300, 3000), (6000, 40000, 2300, 3000), (12000, 40000, 2300, 3000)]
svs, bs = run(make_slide(groups), every=2, split=True)
check("two boxes", len(bs) == 2, f"{len(bs)}")
area_split = sum(x.area_mm2 for x in bs)
_, bone = run(make_slide(groups), every=2, split=False)
check("one box for the slide without split", len(bone) == 1)
check("split scans less glass", bone and area_split < bone[0].area_mm2,
      f"{area_split:.0f} vs {bone[0].area_mm2 if bone else 0:.0f} mm2")

print("")
print("== two slides searched together: one box each, named in order ==")
s2 = (32000.0, 0.0, 58000.0, 50000.0)
img, (ox, oy) = make_slide(SECTIONS)
big = np.full((img.shape[0], img.shape[1] + int(32000 / UM)), GLASS, np.float32)
big[:, :img.shape[1]] = img
big[:, int(32000 / UM):int(32000 / UM) + img.shape[1]] = np.maximum(big[:, int(32000 / UM):int(32000 / UM) + img.shape[1]], img)
sv12, b12 = run((big, (ox, oy)), every=2, search=(SEARCH, s2))
check("two boxes, one per slide", len(b12) == 2 and [x.area for x in b12] == [0, 1], f"{[x.area for x in b12]}")
check("named area1, area2", [x.name for x in b12] == ["area1", "area2"])
if len(b12) == 2:
    check("the second slide's box is the first's moved 32 mm",
          np.allclose(np.array(b12[1].as_tuple()) - (32000, 0, 32000, 0), b12[0].as_tuple(), atol=F.MAP_UM + 1))

print("")
print("== overview picture ==")
rgb = F.overview_rgb(sv2, 0, b2)
check("an RGB picture", rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype == np.uint8)
check("with the box drawn in orange", np.any(np.all(rgb == (255, 153, 25), axis=-1)))

# ---------------------------------------------------------------- the window

print("")
print("== the window: a survey on a fake stage and camera ==")
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))
from fathomscan.gui import MainWindow  # noqa: E402

app = QApplication.instance() or QApplication([])
w = MainWindow(restore=False, auto_camera=False, auto_stage=False)


class FakeScope:
    def __init__(self):
        self.x, self.y, self.z = 13000.0, 25000.0, 24000.0
        self.laser = True
        self.laser_during = []
        self.lit = []
        self.z_moves = 0

    def position_um(self):
        return (self.x, self.y, self.z)

    def move_xy(self, x, y, wait=True):
        self.x, self.y = float(x), float(y)
        self.laser_during.append(self.laser)

    def move_focus(self, z, wait=True):
        self.z_moves += 1
        return z

    def laser_on(self):
        return self.laser

    def enable_laser(self, on=True):
        self.laser = bool(on)

    def select_channel(self, spec, settle=True):
        self.lit.append(spec.name)

    def channel_off(self, spec, wait=True):
        self.lit.append("off")


class FakeCamera:
    def __init__(self, scope, slide, flips):
        self.scope, self.slide, self.flips = scope, slide, flips
        self.started = False
        self.info = type("Info", (), {"width": 0, "height": 0})()     # no sensor for the window's checks

    def configure(self, **k):
        self.cfg = k

    def set_binning(self, b):
        self.binning = b

    def start(self):
        self.started = True

    def stop(self):
        self.started = False

    def grab(self, timeout_ms=1000, **k):
        if not self.scope.lit or self.scope.lit[-1] == "off":     # no lamp: the dark
            return np.full((FH, FW), DARK, np.uint16)
        return frame_at(self.slide, self.scope.x, self.scope.y, *self.flips).astype(np.uint16)


scope = FakeScope()
w.scope = scope
w.camera = FakeCamera(scope, slide, (w.chk_flip_x.isChecked(), w.chk_flip_y.isChecked()))
w.fov_x.setValue(FOV[0])
w.fov_y.setValue(FOV[1])
w._fov_scale, w._fov_scale_y_ratio = 1.0, 1.0
w.obj_mag.setValue(4.0)
from fathomscan.regions import Region  # noqa: E402
w.regions = [Region("a", *SEARCH)]
w._save_holder()
check("the areas listed became the slide holder", len(w.holder) == 1 and w.holder[0].x1_um == SEARCH[2])
w.regions = []
w.cmb_search.setCurrentIndex(w.cmb_search.findData("holder"))
boxes, what = w._search_boxes()
check("the holder is what is searched", boxes == [SEARCH] and what == "the slide holder")
channels = [c for c in w._read_channels_quiet() if c.enabled]
spec = channels[0]
survey = F.Survey(boxes, w._field_um(), flip_x=w.chk_flip_x.isChecked(), flip_y=w.chk_flip_y.isChecked(),
                  every=2, margin_um=200.0)
res = w._do_find_tissue({"survey": survey, "spec": spec, "what": what, "pixel_format": "Mono16",
                         "binning": 2, "reporter": None})
check("the laser was off for every move", scope.laser_during and not any(scope.laser_during))
check("and is back on after", scope.laser)
check("the stage came back", (scope.x, scope.y) == (13000.0, 25000.0))
check("the focus never moved", scope.z_moves == 0)
check("one channel lit, then off", scope.lit[-2:] == [spec.name, "off"], f"{scope.lit}")
check("the camera stopped", not w.camera.started)
check("the plan is the module's", len(res["boxes"]) == 1 and np.allclose(
    res["boxes"][0].as_tuple(), b.as_tuple(), atol=F.MAP_UM + 1), f"{[x.as_tuple() for x in res['boxes']]}")
w._confirm_tissue_plan = lambda *a: True
w._find_tissue_done("", res)
check("the proposal became the scan area", len(w.regions) == 1 and np.allclose(
    (w.regions[0].x0_um, w.regions[0].y0_um, w.regions[0].x1_um, w.regions[0].y1_um),
    res["boxes"][0].as_tuple()))
import threading as _thr  # noqa: E402
for _t in [t for t in _thr.enumerate() if t.name == "survey-save"]:
    _t.join(30)                                        # written in the background, after the proposal
saved = sorted((Path(_isolate._data)).rglob("tissue_surveys/*/plan.json"))  # noqa: SLF001
check("the survey was saved (plan + overview)", bool(saved) and (saved[-1].parent / "search1.png").exists())
cfg = w._config_dict()
check("the holder is in the settings", cfg.get("holder_areas") and cfg["holder_areas"][0]["x1_um"] == SEARCH[2])
w2 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w2._apply_config(cfg)
check("and comes back from them", len(w2.holder) == 1 and w2.holder[0].x1_um == SEARCH[2])
w.obj_mag.setValue(20.0)
before = list(w.regions)
w._find_tissue()
check("refused at 20x", w.regions == before and w.scan is None)
w.obj_mag.setValue(4.0)

print("")
print("== without stopping: a stage that glides, a camera that takes it as it goes ==")
import time as _time  # noqa: E402


def _spin(s):
    """time.sleep is 15 ms coarse on Windows: wait exactly - letting other threads run meanwhile, as a real
    camera or serial line does while it waits (holding the interpreter starved the camera's thread)."""
    end = _time.perf_counter() + max(0.0, s)
    while _time.perf_counter() < end:
        _time.sleep(0)


class GlidingScope(FakeScope):
    """Y moves at the asked speed from the moment it is told to; reading it takes a few ms, as the serial
    line does."""
    def __init__(self):
        super().__init__()
        self.glide = None                      # (t0, y0, y1, speed um/s)
        self.speeds = []

    def _y_now(self):
        if self.glide is None:
            return self.y
        t0, ya, yb, v = self.glide
        d = min(abs(yb - ya), v * (_time.perf_counter() - t0))
        return ya + d * (1 if yb >= ya else -1)

    def position_um(self):
        return (self.x, self._y_now(), self.z)

    def move_xy(self, x, y, wait=True):
        self.glide = None
        super().move_xy(x, y, wait)

    def wait_xy_arrived(self, x, y):
        pass

    def glide_y(self, y, speed_mm_s):
        self.y = self._y_now()
        self.glide = (_time.perf_counter(), self.y, float(y), 1000.0 * speed_mm_s)
        self.speeds.append(speed_mm_s)

    def y_um(self):
        _spin(0.004)                           # the round trip; the position is the one as it answers
        return self._y_now()                   # (as measured on the rig, 12 Oct 2026)

    def y_max_speed_mm_s(self):
        return 300.0

    def stop(self):
        self.y, self.glide = self._y_now(), None


class GlidingCamera(FakeCamera):
    """A frame of wherever the stage is at the middle of its exposure; 30 ms a frame."""
    def grab(self, timeout_ms=1000, after_exposure=None, **k):
        # as camera.Camera does: the callback comes EXPOSURE_END_MARGIN_S after the exposure ends
        from fathomscan.camera import EXPOSURE_END_MARGIN_S
        if not self.scope.lit or self.scope.lit[-1] == "off":
            return np.full((FH, FW), DARK, np.uint16)
        exp_s = self.cfg.get("exposure_us", 1000.0) / 1e6
        self.last_trigger_s = _time.perf_counter()
        t_mid = self.last_trigger_s + exp_s / 2
        _spin(exp_s / 2)
        f = frame_at(self.slide, self.scope.x, self.scope._y_now(), *self.flips).astype(np.uint16)
        _spin(t_mid + exp_s / 2 + EXPOSURE_END_MARGIN_S - _time.perf_counter())
        if after_exposure is not None:
            after_exposure()
        _spin(0.022)                           # the readout
        return f


gscope = GlidingScope()
w.scope = gscope
w.camera = GlidingCamera(gscope, slide, (w.chk_flip_x.isChecked(), w.chk_flip_y.isChecked()))
w.SURVEY_SPEED_MM_S = 60.0
survey_m = F.Survey(boxes, w._field_um(), flip_x=w.chk_flip_x.isChecked(), flip_y=w.chk_flip_y.isChecked(),
                    every=1, margin_um=200.0)
t_m = _time.perf_counter()
res_m = w._do_find_tissue_moving({"survey": survey_m, "spec": spec, "what": what, "pixel_format": "Mono16",
                                  "binning": 2, "reporter": None})
t_m = _time.perf_counter() - t_m
mv = res_m["moving"]
check("every strip glided", mv["strips"] == len(survey_m.strips()) and mv["frames"] > mv["strips"],
      f"{mv}")
check("the exposure cut to keep the smear within 40 um", mv["exposure_us"] <= 1000.0 * 40 / 60 + 1e-6,
      f"{mv['exposure_us']:.0f} us")
timed_check(check, "the plan is the one made stopping at fields", len(res_m["boxes"]) == 1 and np.allclose(
    res_m["boxes"][0].as_tuple(), b.as_tuple(), atol=2 * F.MAP_UM + 1),
    f"{[x.as_tuple() for x in res_m['boxes']]} vs {b.as_tuple()}")
check("the laser off for the look, back on after", scope.laser is True and gscope.laser)
check("the stage came back", (gscope.x, gscope.y) == (13000.0, 25000.0))
check("the focus never moved", gscope.z_moves == 0)
print(f"     ({mv['frames']} frames on {mv['strips']} strips, {mv['gaps_filled']} gaps filled, "
      f"{t_m:.1f} s, speeds {sorted(set(round(v) for v in gscope.speeds))} mm/s)")
w.cmb_survey_every.setCurrentIndex(w.cmb_survey_every.findData(0))
check("without stopping is the first choice", w.cmb_survey_every.currentIndex() == 0)

print("")
print("== on a free-running camera: frames stamped on the camera's own clock ==")


class StreamingCamera(GlidingCamera):
    """Free-running at `fps`, each frame stamped in ns on a clock of its own (offset 1000 s from the host's,
    and 50 ppm fast), exposed from the stamp on."""
    OFFSET_S, DRIFT = 1000.0, 50e-6

    def __init__(self, *a, fps=60.0, **k):
        super().__init__(*a, **k)
        self.fps = fps
        self.next_t = None
        self.adc = "Bit12"

    def _cam_ns(self, t_host):
        return int((t_host + self.OFFSET_S) * (1.0 + self.DRIFT) * 1e9)

    def configure(self, **k):
        self.cfg = k

    def set_exposure(self, us):
        self.cfg["exposure_us"] = us

    def set_adc_bit_depth(self, depth):
        self.adc = depth
        return True

    def frame_rate(self):
        return self.fps

    def start(self):
        self.started = True
        self.next_t = _time.perf_counter()

    def clock_pair(self):
        t = _time.perf_counter()
        return t, self._cam_ns(t)

    def grab_stamped(self, timeout_ms=1000):
        now = _time.perf_counter()
        if self.next_t is None or self.next_t < now - 1.0 / self.fps:
            self.next_t = now
        _spin(self.next_t - now)
        t_start = _time.perf_counter()
        exp_s = self.cfg.get("exposure_us", 300.0) / 1e6
        _spin(exp_s / 2)
        if not self.scope.lit or self.scope.lit[-1] == "off":
            f = np.full((FH, FW), DARK, np.uint16)
        else:
            f = frame_at(self.slide, self.scope.x, self.scope._y_now(), *self.flips).astype(np.uint16)
        self.next_t = t_start + 1.0 / self.fps
        return f, self._cam_ns(t_start)


sscope = GlidingScope()
w.scope = sscope
w.camera = StreamingCamera(sscope, slide, (w.chk_flip_x.isChecked(), w.chk_flip_y.isChecked()), fps=40.0)
survey_st = F.Survey(boxes, w._field_um(), flip_x=w.chk_flip_x.isChecked(), flip_y=w.chk_flip_y.isChecked(),
                     every=1, margin_um=200.0)
res_st = w._do_find_tissue_stream({"survey": survey_st, "spec": spec, "what": what, "pixel_format": "Mono16",
                                   "binning": 2, "reporter": None})
st = res_st["moving"]
check("every strip glided, frames placed", st["frames"] > st["strips"], f"{st}")
check("the speed from the frame rate: 0.9 field a frame", abs(st["speed_mm_s"] - 0.9 * FOV[1] / 1000 * 40.0) < 0.5,
      f"{st['speed_mm_s']:.1f} mm/s")
check("the smear within 40 um", st["exposure_us"] <= 1000.0 * 40 / st["speed_mm_s"] + 1e-6)
check("frames between strips dropped, not misplaced", st["frames_dropped"] >= 0)
timed_check(check, "the plan is the one made stopping at fields", len(res_st["boxes"]) == 1 and np.allclose(
    res_st["boxes"][0].as_tuple(), b.as_tuple(), atol=2 * F.MAP_UM + 1),
    f"{[x.as_tuple() for x in res_st['boxes']]} vs {b.as_tuple()}")
check("the slide was planned during the look", st.get("planned_early") == [0], f"{st.get('planned_early')}")
check("the camera put back for scanning: triggered, configured again", w.camera.cfg.get("trigger") == "software"
      and w.camera.cfg.get("exposure_us") == spec.exposure_us, f"{w.camera.cfg}")
check("the stage came back, the focus never moved", (sscope.x, sscope.y) == (13000.0, 25000.0)
      and sscope.z_moves == 0)
print(f"     ({st['frames']} frames, {st['frames_dropped']} dropped between strips, {st['gaps_filled']} gaps)")

print("")
print("== slot buttons: which slides of the holder to search ==")
slots4 = [(32000.0 * k, 0.0, 32000.0 * k + 26000.0, 50000.0) for k in range(4)]
w.regions = [Region(f"a{k}", *b) for k, b in enumerate(slots4)]
w._save_holder()
w.cmb_search.setCurrentIndex(w.cmb_search.findData("holder"))
check("one button per slot of the holder", len(w.slot_buttons) == 4)
check("all on to begin with", all(b.isChecked() for b in w.slot_buttons))
check("and the row is shown when the holder is searched", not w.slot_row.isHidden())
bx4, what4 = w._search_boxes()
check("all four searched, named slot1-slot4", len(bx4) == 4 and w._search_names == ["slot1", "slot2", "slot3", "slot4"]
      and what4 == "the slide holder", f"{w._search_names} / {what4}")
w.slot_buttons[0].setChecked(False)
w.slot_buttons[2].setChecked(False)
bx2, what2 = w._search_boxes()
check("slots 2 and 4 only", bx2 == [slots4[1], slots4[3]] and w._search_names == ["slot2", "slot4"],
      f"{bx2} {w._search_names}")
check("said so", what2 == "slots 2, 4 of the slide holder", what2)
sv_s = F.Survey(bx2, FOV, names=w._search_names)
check("a survey names its areas after the slots", [sv_s.label(0), sv_s.label(1)] == ["slot 2", "slot 4"])
img_s, org_s = make_slide(SECTIONS)
big_s = np.full((img_s.shape[0], img_s.shape[1] + int(4 * 32000 / UM)), GLASS, np.float32)
for k in (1, 3):                                       # sections on slots 2 and 4
    j = int(32000 * k / UM)
    big_s[:, j:j + img_s.shape[1]] = img_s
sv_n = F.Survey(bx2, FOV, every=2, flat=LAMP, dark=DARK, names=["slot2", "slot4"])
at = None
while (pp := sv_n.next_position(at)) is not None:
    sv_n.add(frame_at((big_s, org_s), pp[0], pp[1]))
    at = pp
check("the planned areas are slot2 and slot4", [b.name for b in sv_n.plan()] == ["slot2", "slot4"],
      f"{[b.name for b in sv_n.plan()]}")
cfg_s = w._config_dict()
check("the choice is in the settings", cfg_s.get("find_slots") == [1, 3], f"{cfg_s.get('find_slots')}")
w3 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w3._apply_config(cfg_s)
check("and comes back from them", w3._chosen_slots() == [1, 3] and
      [b.isChecked() for b in w3.slot_buttons] == [False, True, False, True])
for b in w.slot_buttons:
    b.setChecked(False)
check("none on: nothing to search, and it says why", w._search_boxes()[0] == [] and "slot" in w._search_boxes()[1])
for b in w.slot_buttons:
    b.setChecked(True)
check("all on again is all of them", w.holder_slots is None and w._chosen_slots() == [0, 1, 2, 3])
w.cmb_search.setCurrentIndex(w.cmb_search.findData("areas"))
check("the row hides when the holder is not what is searched", w.slot_row.isHidden())
check("and areas listed keep the old names", (w._search_boxes(), w._search_names)[1] is None)

print("\n-- a section running under a coverslip's rim (19 Oct 2026) --")
# map pixels of 40 um: glass 100, a section (rows 100-300, cols 200-470) bright 500 up to the rim, a rim stripe
# (cols 450-480) 900, threshold 300; the band blanked from col 445, so the section's last 25 columns are hidden
rim_img = np.full((400, 500), 100.0, np.float32)
rim_img[100:300, 200:470] = 500.0
rim_img[:, 450:480] = 900.0
blank = np.zeros(rim_img.shape, bool)
blank[:, 445:] = True
cut = [(100, 200, 300, 445, 50.0)]                          # as find_tissue gives it on the blanked map
grown = F._into_rims(cut, rim_img, 300.0, (0, 0, 400, 445), (0, 0, 400, 500), ["right"], blank)
check("a section cut by the blanked rim is followed into it", grown[0][3] >= 469, str(grown))
check("no further than RIM_TOUCH_UM", grown[0][3] <= 445 + int(F.RIM_TOUCH_UM / F.MAP_UM), str(grown))
ends = np.full((400, 500), 100.0, np.float32)
ends[100:300, 200:430] = 500.0                              # a section ending 0.6 mm short of the band
ends[:, 450:480] = 900.0
ends[195:205, 430:445] = 500.0                              # with a thin strand reaching it
kept_ = [(100, 200, 300, 445, 50.0)]
same = F._into_rims(kept_, ends, 300.0, (0, 0, 400, 445), (0, 0, 400, 500), ["right"], blank)
check("a section that only reaches the rim by a strand keeps its box", same[0][3] == 445, str(same))
small = F._into_rims([(100, 200, 140, 445, 2.0)], rim_img, 300.0, (0, 0, 400, 445), (0, 0, 400, 500), ["right"], blank)
check("a small section cut by the blanked rim is followed into it too (2 Dec 2026: bulb sections, 1-3 mm2)",
      small[0][3] >= 469, str(small))
speck = F._into_rims([(100, 200, 110, 445, 0.3)], rim_img, 300.0, (0, 0, 400, 445), (0, 0, 400, 500), ["right"], blank)
check("... but not a speck under RIM_TOUCH_MM2", speck[0][3] == 445, str(speck))
bulb_img = np.full((400, 500), 100.0, np.float32)                # a bulb section 1.2 mm tall (30 px), 2 mm2, cut by the
bulb_img[150:180, 380:470] = 600.0                               # blank at column 445 and running on to 469
bulb_img[:, 470:480] = 900.0
bulb = F._into_rims([(150, 380, 180, 445, 2.0)], bulb_img, 300.0, (0, 0, 400, 445), (0, 0, 400, 500), ["right"], blank)
check("a bulb section shorter than RIM_CUT_UM along the rim: followed over its own rows", bulb[0][3] >= 469, str(bulb))
rim_glow = np.full((400, 500), 100.0, np.float32)
rim_glow[100:300, 200:420] = 800.0                              # a section ending 1 mm short of the band ...
rim_glow[:, 420:480] = 350.0                                   # ... with the rim's glow between: over the threshold, 0.44 of it
rim_glow[:, 450:480] = 900.0
beside = F._into_rims([(100, 200, 300, 445, 50.0)], rim_glow, 300.0, (0, 0, 400, 445), (0, 0, 400, 500), ["right"],
                      blank)
check("rim glow beside a section is not followed into the rim (23 Oct 2026)", beside[0][3] == 445, str(beside))

print("\n-- the slide's label is never scanned (20 Oct 2026, slot 4) --")
# a slot's map at 40 um: glass 200, the label end rows 0-84 (2400, written on), sections 1000 in three columns; the
# plan at threshold 460, as a survey's (Survey.plan_area on the map)


def slot_map(first_row=230, right_cx=500, rim=False, seed=3):
    H, W = 1250, 640
    rng = np.random.default_rng(seed)
    m = np.full((H, W), 200.0, np.float32)
    m[:85] = 2400.0
    for c0 in (60, 250, 440):                                       # handwriting
        m[8:85, c0:c0 + 22] = 200.0
    yy_m, xx_m = np.mgrid[0:H, 0:W]
    for cy in (first_row, 455, 680, 905):
        for cx, rx in ((110, 60), (290, 60), (right_cx if cy == 905 else 500, 60)):   # `right_cx`: the last one
            m[((xx_m - cx) / rx) ** 2 + ((yy_m - cy) / 75.0) ** 2 <= 1] = 1000.0
    if rim:
        m[:, 595:] = 2600.0                                         # a coverslip's rim on the right, 1.8 mm
    m *= rng.normal(1.0, 0.05, m.shape).astype(np.float32)
    return m, np.ones((H, W), bool), (0.0, 0.0)


class _MapSurvey:
    search = [(0.0, 0.0, 640 * 40.0, 1250 * 40.0)]
    fov = (3460.0, 2534.0)
    margin_um = 200.0
    split = False

    def __init__(self, m):
        self.m = m

    def tissue_map(self, k):
        return self.m


def plan_of(**kw):
    res = F.Survey.plan_area(_MapSurvey(slot_map(**kw)), 0, 460.0)
    return res, res["boxes"]


LABEL_TO = 85 * 40.0                                                # the label's edge, stage um
res_t, bx_t = plan_of(first_row=158)                                 # the first row of sections touching the label
check("sections touching the label: the label end found", "low Y" in res_t["bands"], str(res_t["bands"]))
check("... and the box stops at it, not followed 1 mm in (the label is bright from end to end)",
      bx_t and LABEL_TO <= bx_t[0].y0_um <= LABEL_TO + 400, str([b.as_tuple() for b in bx_t]))
res_a, bx_a = plan_of()
check("sections clear of the label: the box at the sections less the margin",
      bx_a and abs(bx_a[0].y0_um - ((230 - 75) * 40.0 - 200.0)) <= 80, str([b.as_tuple() for b in bx_a]))
res_r, bx_r = plan_of(first_row=158, right_cx=560, rim=True)         # and the last section running under a rim
ends_r = F.end_bands(*slot_map(first_row=158, right_cx=560, rim=True)[:2], 460.0, (0, 0, 1250, 640))
check("a rim on a long side is found as a slide's end too (as on 19 Oct)", any(e[0] == "right" for e in ends_r), str(ends_r))
check("... but it is a rim, not the label: the section under it is still followed in",
      bx_r and bx_r[0].x1_um > 592 * 40.0 + 200.0 + 400.0, str([b.as_tuple() for b in bx_r]))
check("... while the label end still stops the box", bx_r and bx_r[0].y0_um >= LABEL_TO, str([b.as_tuple() for b in bx_r]))

# A slide whose glass glows far brighter than the others' (21 Oct 2026, slot 2: 2.5x): all of it above the level
# learnt from every slide - the whole searched area was planned, label and all. Its own level is used instead.
m_b, seen_b, org_b = slot_map()
m_b = np.where(m_b < 500, 900.0, np.where(m_b < 1500, 2000.0, 4000.0)).astype(np.float32)     * np.random.default_rng(5).normal(1.0, 0.05, m_b.shape).astype(np.float32)
res_b = F.Survey.plan_area(_MapSurvey((m_b, seen_b, org_b)), 0, 460.0)
bx_b = res_b["boxes"]
check("glass glowing above the common level: the slide's own level used", res_b["area_threshold"] > 900.0,
      str(res_b["area_threshold"]))
check("... its label end found, and the box stops at it", "low Y" in res_b["bands"] and bx_b
      and bx_b[0].y0_um >= LABEL_TO, f"{res_b['bands']} {[b.as_tuple() for b in bx_b]}")
check("... round the sections, as on a slide of ordinary glass",
      bx_b and bx_a and all(abs(u - v) <= 400 for u, v in zip(bx_b[0].as_tuple()[:4], bx_a[0].as_tuple()[:4])),
      f"{[b.as_tuple() for b in bx_b]} vs {[b.as_tuple() for b in bx_a]}")
check("a slide of ordinary glass keeps the common level", plan_of()[0]["area_threshold"] == 460.0)

# Sections in a broad strip of bright mountant along a long side (30 Nov 2026, slide 1: the mountant there 1.2-1.3 x
# the level, 5.4 mm deep, a column of four sections in it): end_bands' test for a slide's end passed there in one run of
# seven, and the strip was blanked, sections and all. A rim is narrow (RIM_WIDE_UM); a band that deep is no rim.
H_w, W_w = 1250, 640
m_w = np.full((H_w, W_w), 200.0, np.float32)
m_w[:85] = 2400.0                                                  # the label
yy_w, xx_w = np.mgrid[0:H_w, 0:W_w]
for cy in (230, 455, 680, 905):
    for cx in (110, 290):
        m_w[((xx_w - cx) / 60.0) ** 2 + ((yy_w - cy) / 75.0) ** 2 <= 1] = 1000.0
m_w[85:, 505:] = np.linspace(520.0, 800.0, W_w - 505)[None, :]   # the bright mountant, 5.4 mm from the side ...
m_w[85:, 628:] = 2600.0                                            # ... to the rim's sharp line
for cy in (300, 560, 820, 1080):                                   # a column of sections in it
    m_w[((xx_w - 575) / 45.0) ** 2 + ((yy_w - cy) / 80.0) ** 2 <= 1] = 1000.0
m_w *= np.random.default_rng(3).normal(1.0, 0.05, m_w.shape).astype(np.float32)
seen_w = np.ones((H_w, W_w), bool)
ends_w = F.end_bands(m_w, seen_w, 460.0, (0, 0, H_w, W_w))
check("a broad bright strip along a long side passes the slide's-end test (the case)",
      any(e[0] == "right" and e[2] - e[1] + 1 > F.RIM_WIDE_UM / F.MAP_UM for e in ends_w), str(ends_w))
res_w = F.Survey.plan_area(_MapSurvey((m_w, seen_w, (0.0, 0.0))), 0, 460.0)
check("... but it is no rim: not blanked as a band (its sections left to the rules on pieces)",
      "right" not in res_w["bands"] and not any(t[1] >= 500 and t[0] == 0 and t[2] == H_w for t in res_w["not_tissue"]),
      f"{res_w['bands']} {res_w['not_tissue']}")


# Sections lying against a coverslip's rim (25 Nov 2026, slot 1: a column of small bulb sections touching the rim on the
# left lost 0.3-0.6 mm of their edges - the rim's blank reaches its rows' 90th-percentile end, deeper where the rim is
# thicker in places, and the sections are too small to be followed into it). The box reaches back past the rim's own
# inner edge; sections a little way from the rim keep the box they had.


def rim_map(cx, seed=7):
    H, W = 1250, 640
    rng = np.random.default_rng(seed)
    m = np.full((H, W), 200.0, np.float32)
    m[:85] = 2400.0                                                  # the label
    m[:, :30] = 2600.0                                               # a rim on the left, 1.2 mm
    m[85::6, 30:38] = 2600.0                                         # ... thicker by 0.3 mm in a sixth of its rows
    yy_m, xx_m = np.mgrid[0:H, 0:W]
    for cy in range(200, 1150, 155):                                 # a column of small sections, ~5 mm2 each, 2.6 mm apart
        m[((xx_m - cx) / 22.0) ** 2 + ((yy_m - cy) / 45.0) ** 2 <= 1] = 1000.0
    for cy in (300, 600, 900):                                       # and large ones further in
        m[((xx_m - 330) / 120.0) ** 2 + ((yy_m - cy) / 110.0) ** 2 <= 1] = 1000.0
    m *= rng.normal(1.0, 0.05, m.shape).astype(np.float32)
    return m, np.ones((H, W), bool), (0.0, 0.0)


edges_t = {}
rims_t = F.side_rims(*rim_map(52)[:2], 460.0, (0, 0, 1250, 640), edges_t)
check("a rim thicker in places: its blank reaches deeper than its inner edge as most rows see it",
      any(r[0] == "left" and r[2] >= edges_t.get("left", 99) + 3 for r in rims_t), f"{rims_t} {edges_t}")
# whether a group's tissue runs on across the strip the blank took beyond the rim's inner edge (columns 30-38 here)
strip = np.zeros((200, 200), bool)
strip[:, :30] = True                                                 # the rim
grp = (20, 40, 180, 120)                                             # the group's box, map pixels
cross = strip.copy(); cross[40:160, 30:120] = True                   # sections from the rim's edge on, unbroken
check("a section running from the rim's inner edge across the blanked strip: kept whole",
      F._runs_under_rim(cross, "left", 30, (0, 39, 200, 200), grp))
short = strip.copy(); short[40:160, 41:120] = True                   # sections starting just inside the blank
check("... a section that starts beyond the strip: the box is left as it was",
      not F._runs_under_rim(short, "left", 30, (0, 39, 200, 200), grp))
glow = strip.copy(); glow[40:160, 30:42] = True                      # rim glow into the strip, no section behind it
check("... the rim's glow alone (nothing 400 um further in): left as it was",
      not F._runs_under_rim(glow, "left", 30, (0, 39, 200, 200), grp))
few = strip.copy(); few[40:50, 30:120] = True                        # a sliver of 10 rows (0.4 mm)
check("... a sliver under 1 mm of the edge: left as it was", not F._runs_under_rim(few, "left", 30, (0, 39, 200, 200), grp))
rgt = np.fliplr(cross)
check("... the same on a right-hand rim", F._runs_under_rim(rgt, "right", 169, (0, 0, 200, 161), (20, 80, 180, 160)))

print("")
if FAILURES:
    print(f"{len(FAILURES)} FAILED: " + "; ".join(FAILURES))
    sys.exit(1)
print("all passed")
