"""Auto exposure: each channel's exposure found from the field in view (fathomscan.autoexposure).

  - on a linear camera (a pedestal, shot noise, 12 bits in 16, clipped at the top) the search lands its frame's
    99.9th percentile on the target from any start - clipped, too dark or near - in a few frames, the same exposure
    each time, and a few saturated specks of dust decide nothing
  - a channel too dim at the longest exposure allowed, or too bright at the shortest, is said so
  - the button at the top of the window, beside the binning: each ticked channel lit in turn and searched at the
    scan's binning, power and gain, its exposure set in the table (two significant figures), an unticked one left
    alone; the lamps off and the live view back after, and nothing moved

    python tests/test_autoexposure.py
"""

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

import numpy as np  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


from fathomscan import autoexposure as AE  # noqa: E402

FULL = 65504
rng = np.random.default_rng(4)
yy, xx = np.mgrid[0:600, 0:800]
SCENE = (0.15 + 0.85 * np.exp(-(((xx - 420) / 160.0) ** 2 + ((yy - 300) / 110.0) ** 2))
         + 0.1 * rng.random((600, 800))).astype(np.float32)          # tissue over glow, a little texture
SPECKS = np.zeros(SCENE.shape, bool)
SPECKS[rng.integers(0, 600, 30), rng.integers(0, 800, 30)] = True    # dust: always saturated


def camera(rate_per_us):
    """frames of SCENE at `rate_per_us` counts per us at its brightest: pedestal 256, shot noise, 16-count steps."""
    def grab(exposure_us):
        sig = SCENE * rate_per_us * exposure_us
        noisy = 256.0 + sig + rng.normal(0, 1, sig.shape) * np.sqrt(16.0 * sig + 64.0)
        frame = np.clip(np.round(noisy / 16.0) * 16.0, 0, FULL).astype(np.uint16)
        frame[SPECKS] = FULL
        return frame
    return grab


print("== the search ==")
grab = camera(0.4)                                   # 0.4 counts/us at the brightest: full scale at ~160 ms
found = []
for start in (2_000_000.0, 500_000.0, 60_000.0, 1_000.0):
    r = AE.find_exposure(grab, start, 10.0, 2_000_000.0)
    found.append(r.exposure_us)
    check(f"from {start / 1000:g} ms: on the target in {r.frames} frames",
          abs(r.level - AE.AUTO_TARGET) <= AE.AUTO_TOLERANCE * AE.AUTO_TARGET and r.frames <= 6
          and not r.limited, f"level {r.level:.3f}, {[round(t[0] / 1000, 1) for t in r.tries]}")
check("the same exposure from every start (within 5 %)", max(found) / min(found) < 1.05,
      str([round(e / 1000, 1) for e in found]))
check("the specks of dust decided nothing: clipped only where they are",
      r.clipped < AE.AUTO_CLIPPED_MAX, f"{r.clipped:.5f}")
check("and the picture has structure in it", r.contrast > AE.AUTO_FLAT, f"{r.contrast:.2f}")

dim = AE.find_exposure(camera(1e-5), 50_000.0, 10.0, 2_000_000.0)
check("too dim even at the longest allowed: left there, and said so",
      dim.limited == "longest" and dim.exposure_us == 2_000_000.0, f"{dim.limited} {dim.exposure_us}")
bright = AE.find_exposure(camera(5000.0), 50_000.0, 10.0, 2_000_000.0)
check("too bright even at the shortest: said so", bright.limited == "shortest" and bright.exposure_us == 10.0,
      f"{bright.limited} {bright.exposure_us}")
check("two significant figures", (AE.rounded_us(141_300.0), AE.rounded_us(5_730.0), AE.rounded_us(1_234_567.0))
      == (140_000.0, 5_700.0, 1_200_000.0))

print("\n== the button ==")
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))
from fathomscan.gui import CH_EXPOSURE, MainWindow  # noqa: E402

app = QApplication.instance() or QApplication([])
RATES = {1: 2.0, 2: 0.4, 3: 0.05}                    # counts/us at the brightest, unbinned, per LED


class Scope:
    def __init__(self):
        self.lit, self.events, self.moves = None, [], 0

    def select_channel(self, spec, settle=True):
        self.lit = spec.led_channel
        self.events.append(("on", spec.led_channel, spec.intensity))

    def channel_off(self, spec, wait=True):
        self.lit = None
        self.events.append(("off", spec.led_channel))

    def all_leds_off(self):
        self.lit = None

    def __getattr__(self, name):                     # anything that would move: counted
        if name.startswith(("move", "jog", "home", "goto", "set_z")):
            def moved(*a, **k):
                self.moves += 1
            return moved
        raise AttributeError(name)


class Camera:
    def __init__(self, scope):
        from fathomscan.camera import CameraInfo
        self.scope, self.binning, self.exposure, self.gain = scope, 1, 0.0, 0.0
        self.info = CameraInfo(model="Fake", serial="0", width=800, height=600, sensor_px_um=3.45)
        self.frames = []

    def configure(self, exposure_us=0.0, gain_db=0.0, pixel_format="Mono16", trigger=None, **_):
        self.exposure, self.gain, self.binning = float(exposure_us), float(gain_db), 1

    def set_binning(self, f):
        self.binning = int(f)

    def set_exposure(self, e):
        self.exposure = float(e)

    def start(self):
        pass

    def stop(self):
        pass

    def grab(self, timeout_ms=10_000, software_trigger=True):
        rate = RATES.get(self.scope.lit, 0.0) * self.binning ** 2      # binning sums the wells
        self.frames.append((self.scope.lit, self.binning, self.exposure))
        return camera(rate)(self.exposure)


w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
check("at the top of the window, beside the binning",
      w.objective_bar.isAncestorOf(w.btn_auto_exposure), str(w.btn_auto_exposure.parent()))
scope = Scope()
cam = Camera(scope)
w.scope, w.camera = scope, cam
w.image_mode.setCurrentIndex(1)                     # 2x2
for r in range(w.tbl.rowCount()):
    w._table_spin(r, CH_EXPOSURE).setValue(500_000.0)
specs = w._read_channels()
from PySide6.QtWidgets import QCheckBox  # noqa: E402

w.tbl.cellWidget(2, 0).findChild(QCheckBox).setChecked(False)      # 568 unticked
ticked = [s.enabled for s in w._read_channels()]
check("one channel unticked for the test", ticked == [True, True, False], str(ticked))
w.btn_auto_exposure.click()
t0 = time.monotonic()
while w._tasks and time.monotonic() - t0 < 30:
    app.processEvents()
    time.sleep(0.02)
app.processEvents()
after = [s.exposure_us for s in w._read_channels()]
check("the search ran in the background and finished", not w._tasks)
for r, (spec, on) in enumerate(zip(specs, ticked)):
    if not on:
        check(f"{spec.name} unticked: left at 500 ms", after[r] == 500_000.0, str(after[r]))
        continue
    want = AE.AUTO_TARGET * FULL / (RATES[spec.led_channel] * 4 * 1.0)   # the scene's brightest ~1.0 + texture
    check(f"{spec.name}: set from its own lamp, binned 2x2 (rate x4)",
          0.7 * want < after[r] < 1.15 * want and after[r] == AE.rounded_us(after[r]),
          f"{after[r] / 1000:.1f} ms, about {want / 1000:.1f} expected")
check("every frame binned as the scan's, each with its own lamp lit",
      cam.frames and all(b == 2 for _l, b, _e in cam.frames)
      and {l for l, _b, _e in cam.frames} == {s.led_channel for s, on in zip(specs, ticked) if on},
      str(sorted({(l, b) for l, b, _e in cam.frames})))
check("each lamp off after its own, none left on", scope.lit is None
      and [e[0] for e in scope.events].count("on") == [e[0] for e in scope.events].count("off"), str(scope.events))
check("nothing moved", scope.moves == 0)
check("the controls back", w.btn_auto_exposure.isEnabled() and w.image_mode.isEnabled())
w.close()

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)}")
    for f in FAILURES:
        print("  -", f)
    sys.exit(1)
print("all passed")
