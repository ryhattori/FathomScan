"""Scan geometry that reaches the mosaic: regions, pixel scale and rotation.

Also pins the trigger mode the focus sweep uses: a free-running camera hands
back whichever frame completes next, which at a 150 ms exposure began before
the focus finished moving - so the sweep scored each height against the picture
from the previous one and the Auto focus button never found the sample.

    python tests/test_roi_scan.py
"""

import os
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))

from synthetic import blurred_field  # noqa: E402
from fathomscan.camera import SOFTWARE, CameraInfo  # noqa: E402
from fathomscan.gui import MainWindow, combine_summaries  # noqa: E402
from fathomscan.acquisition import RunSummary  # noqa: E402
from fathomscan.regions import Region  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


class Scope:
    class info:
        autofocus = True
        focus_limits_um = (0.0, 50_000.0)
        devices = []
        magnification = 5.0

    def __init__(self):
        self.x = self.y = 0.0
        self.z = 1000.0
        self.visited = []

    def move_xy(self, x, y):
        self.x, self.y = x, y
        self.visited.append((round(x, 1), round(y, 1)))

    def move_focus(self, z, wait=True):
        self.z = float(z)

    def position_um(self):
        return (self.x, self.y, self.z)

    def autofocus_once(self, timeout=0, scan=False, **kw):
        self.z = 1000.0                    # the coverslip
        return (True, "in range")

    def autofocus_limits(self):
        return (900.0, 1100.0)

    def find_surface(self, span_um=None, step_um=20.0, hint_z=None):
        self.z = 1000.0
        return self.z

    def set_autofocus_reference(self, band):
        self.band = band
        return f"reference at {self.z:.1f} um"

    def all_leds_off(self):
        pass

    def select_channel(self, spec, settle=True):
        pass

    def channel_off(self, spec):
        pass

    def all_leds_off(self):
        pass

    def enable_laser(self, on=True):
        pass

    def trigger_camera(self, ms):
        pass

    def objective_magnification(self, objective=1):
        return 5.0


class Camera:
    info = CameraInfo(model="Blackfly S BFS-U3-123S6M", serial="1",
                      width=128, height=96, sensor_px_um=3.45)

    def __init__(self, scope):
        self.scope = scope
        self.triggers = []

    def configure(self, **kw):
        self.triggers.append(kw.get("trigger"))

    def start(self):
        pass

    def stop(self):
        pass

    def set_exposure(self, us):
        pass

    def grab(self, timeout_ms=0):
        return blurred_field(self.scope.z, 988.0, size=96, seed=1)[:96, :128]


app = QApplication.instance() or QApplication([])

print("== the focus sweep triggers each frame instead of free-running ==")
w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
scope, cam = Scope(), Camera(Scope())
w.scope, w.camera = scope, cam
w._do_fine_focus(w._focus_channel_spec(), w._fine_focus_params())
check("the camera was configured", cam.triggers, "configure() was never called")
check("with a software trigger, not free-running",
      cam.triggers[-1] == SOFTWARE,
      f"{cam.triggers[-1]!r} - a free-running frame lags the focus move")

cam2 = Camera(scope)
w.camera = cam2
result = w._do_auto_focus(w._focus_channel_spec(), w._fine_focus_params(), 500.0)
refined = result["fine"]
check("Auto focus refines on the image", refined is not None and refined.moved,
      str(refined.detail if refined else None))
check("and lands on the sample, not where autofocus left it",
      abs(scope.z - 988.0) < 6.0, f"{scope.z:.1f} vs sample at 988.0")

from fathomscan.acquisition import ScanConfig  # noqa: E402
from fathomscan.hardware import ChannelSpec  # noqa: E402

print("\n== several scan areas are marked from the stage, and kept ==")
# One slide often carries several sections. Marking a pair of corners and
# pressing "Add this area" keeps it and clears the corners for the next; each
# area is then scanned, stitched and saved on its own.
w.fov_x.setValue(2826.24)
w.fov_y.setValue(2070.0)
w.regions = []
w._refresh_areas()
check("nothing is marked to begin with", not w.regions)
check("and the readout says the scan follows the corners",
      "no separate areas" in w.lbl_areas.text(), w.lbl_areas.text())

w.corner_a, w.corner_b = (None, None)
w._add_area()
check("adding with no corners marked is refused", not w.regions)

w.corner_a, w.corner_b = (0.0, 0.0), (6000.0, 4000.0)
w._add_area()
check("one area was kept", len(w.regions) == 1, str(len(w.regions)))
check("named area1 - it becomes a folder name", w.regions[0].name == "area1",
      w.regions[0].name)
check("and the corners were cleared for the next one",
      w.corner_a is None and w.corner_b is None,
      f"{w.corner_a} {w.corner_b}")

w.corner_a, w.corner_b = (20000.0, 10000.0), (26000.0, 14000.0)
w._add_area()
check("a second area was kept", [r.name for r in w.regions] == ["area1", "area2"],
      str([r.name for r in w.regions]))
check("the readout totals them",
      "2 area(s)" in w.lbl_areas.text() and "48.0 mm2" in w.lbl_areas.text(),
      w.lbl_areas.text().replace(chr(10), " | "))

# They are as slow to set as the corners, so they persist with them.
saved = w._config_dict()
check("they are persisted", len(saved["areas"]) == 2, str(saved["areas"]))
w_back = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w_back._apply_config(saved)
w_back._refresh_areas()
check("and restored", [r.name for r in w_back.regions] == ["area1", "area2"],
      str([r.name for r in w_back.regions]))
check("with their coordinates intact",
      abs(w_back.regions[1].x0_um - 20000.0) < 1e-9
      and abs(w_back.regions[1].y1_um - 14000.0) < 1e-9,
      str(w_back.regions[1]))
w_back.close()

print("\n== each area is scanned into its own folder ==")
with tempfile.TemporaryDirectory() as tmp:
    w.out_dir.setText(tmp)
    cfg_multi = ScanConfig(corner_a=(0.0, 0.0), corner_b=(6000.0, 4000.0),
                           fov_um=(2826.24, 2070.0),
                           channels=[ChannelSpec("385", 1, 1)],
                           output_dir=Path(tmp), autofocus=False, settle_ms=0.0)
    acqs = w._acquisitions_for(cfg_multi)
    check("one run per area", len(acqs) == 2, str(len(acqs)))
    # One run is one folder: scan_<timestamp>/area1, .../area2. Letting each
    # area make its own scan_<timestamp> put the areas at the top level and
    # gave them different timestamps, since they are scanned one after another.
    dirs = [a.config.run_dir for a in acqs]
    check("each into a folder named after its area",
          [d.name for d in dirs] == ["area1", "area2"], str([str(d) for d in dirs]))
    check("both inside ONE timestamped run folder",
          dirs[0].parent == dirs[1].parent and dirs[0].parent.name.startswith("scan_"),
          str([str(d.parent) for d in dirs]))
    check("and that run folder is under the chosen output folder",
          dirs[0].parent.parent == Path(tmp), str(dirs[0].parent.parent))
    check("and each covers its own rectangle, not the marked corners",
          all(all(r.x0_um - 1500 <= t.x_um <= r.x1_um + 1500
                  and r.y0_um - 1500 <= t.y_um <= r.y1_um + 1500 for t in a.grid)
              for a, r in zip(acqs, w.regions)),
          "an area's tiles fell outside it")
    check("the tile counts are per area, not shared",
          all(len(a.grid) > 0 for a in acqs), str([len(a.grid) for a in acqs]))

    # Removing works from the end, and clearing empties it.
    w._remove_last_area()
    check("remove takes the last one", [r.name for r in w.regions] == ["area1"],
          str([r.name for r in w.regions]))
    w._clear_areas()
    check("clear empties the list", not w.regions)
    check("and the scan goes back to following the corners",
          len(w._acquisitions_for(cfg_multi)) == 1
          and w._acquisitions_for(cfg_multi)[0].config.run_dir is None
          and w._acquisitions_for(cfg_multi)[0].config.output_dir == Path(tmp))

    print("\n== the files really land there, and the run reports its folder ==")
    w.regions = [Region("area1", 0.0, 0.0, 3000.0, 2000.0),
                 Region("area2", 20000.0, 10000.0, 23000.0, 12000.0)]
    run_cfg = replace(cfg_multi, save_tiles=True, laser_af_mode="off", autofocus=False)
    runs = w._acquisitions_for(run_cfg)
    summaries = [a.run() for a in runs]
    total = combine_summaries(summaries)
    root = total.output_dir
    check("the run folder is the timestamped one", root.name.startswith("scan_"),
          str(root))
    check("with one subfolder per area",
          sorted(d.name for d in root.iterdir() if d.is_dir()) == ["area1", "area2"],
          str(sorted(d.name for d in root.iterdir())))
    check("each holding its own images and records",
          all((root / name / "records.jsonl").exists()
              and list((root / name).glob("*.tif")) for name in ("area1", "area2")))
    check("the tile counts add up", total.n_tiles == sum(len(a.grid) for a in runs),
          f"{total.n_tiles} vs {sum(len(a.grid) for a in runs)}")
    # What the window then does with that folder has to keep working.
    check("the geometry check can still find a records file under it",
          bool(sorted(root.glob("*/records.jsonl"))))
    w.regions = []

w.regions = []
w._refresh_areas()

print("\n== a scan still splits into one run per region ==")
# Regions used to be drawn on the mosaic with an "Add ROI" button. The button
# is gone; the scan-side support is not, so it is driven directly here.
w.scope, w.camera = Scope(), Camera(Scope())
w.corner_a, w.corner_b = (0.0, 0.0), (12000.0, 9000.0)
w.fov_x.setValue(2826.24)
w.fov_y.setValue(2070.0)
app.processEvents()
check("no regions by default", w.regions == [])

from fathomscan.acquisition import ScanConfig  # noqa: E402
from fathomscan.hardware import ChannelSpec  # noqa: E402
from fathomscan.regions import Region  # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    scan_cfg = ScanConfig(corner_a=w.corner_a, corner_b=w.corner_b,
                          fov_um=(2826.24, 2070.0),
                          channels=[ChannelSpec("385", 1, 1)],
                          output_dir=Path(tmp), autofocus=False, settle_ms=0.0)
    plain = w._acquisitions_for(scan_cfg)
    check("with no regions, one run into the chosen folder",
          len(plain) == 1 and plain[0].config.output_dir == Path(tmp),
          str([str(a.config.output_dir) for a in plain]))

    w.regions = [Region("roi1", 0.0, 0.0, 3000.0, 3000.0),
                 Region("roi2", 9000.0, 6000.0, 12000.0, 9000.0)]
    acqs = w._acquisitions_for(scan_cfg)
    check("one run per region", len(acqs) == 2, str(len(acqs)))
    check("each into its own folder, inside one timestamped run folder",
          {a.config.run_dir.name for a in acqs} == {"roi1", "roi2"}
          and len({a.config.run_dir.parent for a in acqs}) == 1,
          str([str(a.config.run_dir) for a in acqs]))
    check("the regions' tiles stay inside their rectangles",
          all(r.x0_um - 1500 <= t.x_um <= r.x1_um + 1500
              for a, r in zip(acqs, w.regions) for t in a.grid),
          "a tile center fell outside its region")

    print("\n== the mosaic spans every region ==")
    m = w._start_mosaic(acqs, scan_cfg.active_channels())
    xs = [t.x_um for a in acqs for t in a.grid]
    ys = [t.y_um for a in acqs for t in a.grid]
    check("the canvas reaches both regions",
          m.x0_um <= min(xs) and m.x1_um >= max(xs)
          and m.y0_um <= min(ys) and m.y1_um >= max(ys),
          f"canvas x {m.x0_um:.0f}-{m.x1_um:.0f} vs tiles {min(xs):.0f}-{max(xs):.0f}")
    w.regions = []

print("\n== the measured pixel scale reaches the mosaic ==")
# The configured field of view assumes the objective is exactly nominal; this
# rig measures ~1.5% off, and pasting content at the wrong scale made every
# seam need a shift that accumulated along each row - the misaligned-tiles
# photo. The measured scale is adopted from geometry reports and applied to
# the mosaic's field of view, so content and canvas agree.
from types import SimpleNamespace  # noqa: E402

from fathomscan.acquisition import Acquisition as _Acq  # noqa: E402
from fathomscan.acquisition import ScanConfig as _SC  # noqa: E402


def fake_report(x_scale=None, y_scale=None, configured=0.690):
    # Clean axes: pairs that agree (small spread), so the credibility guards
    # added on 2026-08-21 pass and what is under test here is the arithmetic.
    def axis(s):
        return SimpleNamespace(um_per_px=(None if s is None else configured * s),
                               along_px=3000.0, spread_px=5.0)
    return SimpleNamespace(um_per_px_configured=configured,
                           x=axis(x_scale), y=axis(y_scale), rotation_deg=None)


check("both axes average", abs(MainWindow._implied_scale(
    fake_report(0.98, 0.99)) - 0.985) < 1e-9)
# This USED to assert one axis was enough. It was enough to poison the whole
# config: a thin scan measured one plausible-looking wrong axis and the
# adopted scale misplaced every tile ~200 um. One axis cannot corroborate
# itself, so it is now refused - test_stitchcheck covers the full guard.
check("one axis alone is refused", MainWindow._implied_scale(
    fake_report(0.985, None)) is None)
check("no axes means no answer", MainWindow._implied_scale(
    fake_report(None, None)) is None)
check("a wild ratio is distrusted", MainWindow._implied_scale(
    fake_report(0.5, 0.5)) is None)
check("no configured scale means no answer", MainWindow._implied_scale(
    fake_report(0.98, 0.98, configured=0.0)) is None)

w10 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w10.scope, w10.camera = Scope(), Camera(Scope())
w10._load_objective_calibration()
check("a fresh machine is uncalibrated: scale 1.0",
      w10._fov_scale == 1.0 and not w10._geometry_calibrated,
      str(w10._fov_scale))
# A measurement inside the 0.002 dead-band of the value in force is noise;
# outside it, it is adopted AND recorded in calibration.json.
w10._adopt_scale(fake_report(0.9995, 1.0005))
check("a measurement inside the dead-band leaves the value alone",
      w10._fov_scale == 1.0, str(w10._fov_scale))
w10._adopt_scale(fake_report(0.975, 0.977))
check("a credible measurement outside it is adopted",
      abs(w10._fov_scale - 0.976) < 1e-4, str(w10._fov_scale))
check("and lands in the calibration file",
      abs(w10.calibration.get(w10._objective_tag()).fov_scale - 0.976) < 1e-4)
check("with the per-axis ratio riding along",
      abs(w10._fov_scale_y_ratio - 0.977 / 0.975) < 1e-6,
      str(w10._fov_scale_y_ratio))

with tempfile.TemporaryDirectory() as tmp2:
    cfg10 = _SC(corner_a=(0.0, 0.0), corner_b=(8000.0, 5000.0),
                fov_um=(2826.24, 2070.0), channels=[ChannelSpec("385", 1, 1)],
                output_dir=Path(tmp2), autofocus=False, settle_ms=0.0)
    acq10 = _Acq(w10.scope, w10.camera, cfg10)
    mos10 = w10._start_mosaic([acq10], cfg10.active_channels())
    # The mosaic is built at the calibrated per-axis scale in force.
    check("the mosaic is built at the measured scale",
          abs(mos10.fov_um[0] - 2826.24 * w10._fov_scale) < 0.01
          and abs(mos10.fov_um[1]
                  - 2070.0 * w10._fov_scale * w10._fov_scale_y_ratio) < 0.01,
          f"{mos10.fov_um} vs configured (2826.24, 2070.0)")
    check("while the acquisition still steps at the configured one",
          acq10.config.fov_um == (2826.24, 2070.0), str(acq10.config.fov_um))

# Persistence is the calibration FILE, per objective - not the window config.
w11 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w11._load_objective_calibration()
check("a new window loads the calibrated scale from the file",
      abs(w11._fov_scale - 0.976) < 1e-4, str(w11._fov_scale))
poisoned = w10._config_dict()
poisoned["fov_scale"] = 7.0
w12 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w12._apply_config(poisoned)
w12._load_objective_calibration()
check("garbage in a stored config cannot touch the geometry",
      abs(w12._fov_scale - 0.976) < 1e-4, str(w12._fov_scale))

print("\n== region summaries roll up ==")
a = RunSummary(output_dir=Path("/tmp/scan/area1"), n_tiles=7, n_images=6,
               elapsed_s=7.0, autofocus_misses=1, failures=["something"])
b = RunSummary(output_dir=Path("/tmp/scan/area2"), n_tiles=7, n_images=8,
               elapsed_s=8.0)
one = combine_summaries([a, b])
check("images add up", one.n_images == 14, str(one.n_images))
check("time adds up", one.elapsed_s == 15.0, str(one.elapsed_s))
check("misses add up", one.autofocus_misses == 1, str(one.autofocus_misses))
check("failures are kept", one.failures == ["something"], str(one.failures))
check("the folder is the parent", one.output_dir == Path("/tmp/scan"),
      str(one.output_dir))
check("a single run is passed through unchanged", combine_summaries([a]) is a)

w.scope = None
w.camera = None
w.close()


print("\n== saved areas override the corners, and say so ==")
# 2026-08-22: after a scan, marking new corners appeared to do nothing -
# area1 was still saved and silently won. Behavior kept (areas are the
# multi-region feature) but it must be visible.
wov = MainWindow(restore=False, auto_camera=False, auto_stage=False)
wov.fov_x.setValue(2826.24); wov.fov_y.setValue(2070.0)
wov.regions = []
wov.corner_a, wov.corner_b = (0.0, 0.0), (6000.0, 4000.0)
wov._update_summary()
check("with no areas the summary is about the corners",
      "IGNORED" not in wov.lbl_summary.text(), wov.lbl_summary.text()[:70])

wov._add_area()                                   # clears the corners
wov.corner_a, wov.corner_b = (20000.0, 10000.0), (26000.0, 14000.0)
wov._update_summary()
check("newly marked corners while an area exists are flagged as ignored",
      "IGNORED" in wov.lbl_summary.text(), wov.lbl_summary.text()[-90:])
check("and the note says how to fix it",
      "clear the areas" in wov.lbl_summary.text().lower())

wov.regions = []
wov._update_summary()
check("clearing the areas returns the corners to force",
      "IGNORED" not in wov.lbl_summary.text())
wov.close()

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All ROI scan checks passed.")
