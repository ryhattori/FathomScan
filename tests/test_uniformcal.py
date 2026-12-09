"""uniformcal and the window's Measure on a uniform slide.

A uniform slide that is not quite uniform: its own slope would pass for the
lamp's tilt, and its unevenness for the lamp's shape. The grid solve takes the
shape, the half-frame pairs (the same patch of slide in both views) the tilt;
a ratio that changes across the overlap is not a tilt and is not applied.

    python tests/test_uniformcal.py
"""

import logging
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings and data dir

import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from fathomscan import uniformcal as uc  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


H, W = 240, 320
UPP = (10.0, 10.0)                      # um per px: a 3.2 x 2.4 mm field
FOV = (W * UPP[0], H * UPP[1])
INV_X, INV_Y = False, True              # this rig's stitch flags
yy, xx = np.mgrid[0:H, 0:W] / np.array([H, W])[:, None, None]
LAMP = 0.45 + 0.8 * np.exp(-((xx - 0.38) / 0.55) ** 2 - ((yy - 0.45) / 0.6) ** 2)
LAMP *= np.exp(0.05 * (xx - 0.5) - 0.03 * (yy - 0.5))      # the tilt a sloped slide hides
LAMP /= LAMP.mean()


def slide(X, Y):
    """The slide's own brightness at stage um: a slope, a curve and two bumps."""
    a, b = X / 4000.0, Y / 4000.0
    bump = 0.02 * np.exp(-((X - 900) ** 2 + (Y + 700) ** 2) / 900 ** 2) \
        - 0.015 * np.exp(-((X + 1500) ** 2 + (Y - 1200) ** 2) / 1100 ** 2)
    return np.exp(0.10 * a - 0.06 * b + 0.03 * a * a + bump)


def stage_of_pixels(x, y):
    sx = -1.0 if INV_X else 1.0
    sy = -1.0 if INV_Y else 1.0
    v, u = np.mgrid[0:H, 0:W]
    return x + sx * (u + 0.5 - W / 2) * UPP[0], y + sy * (v + 0.5 - H / 2) * UPP[1]


def frame_at(x, y, rng, level=20000.0):
    X, Y = stage_of_pixels(x, y)
    clean = level * LAMP * slide(X, Y)
    return (rng.poisson(clean / 2.5) * 2.5).astype(np.float32)


print("== the grid takes the shape, the pairs the tilt ==")
rng = np.random.default_rng(3)
grid = uc.grid_offsets()
g_offs = [(fx * FOV[0], fy * FOV[1]) for fx, fy in grid]
g_frames = [frame_at(ox, oy, rng) for ox, oy in g_offs]
prof, coef = uc.grid_profile(g_frames, g_offs, UPP, INV_X, INV_Y)


def err(p):
    e = np.log(p / p.mean()) - np.log(LAMP)
    return e - e.mean()


def tilt_of(e):
    xv = (np.arange(W) + 0.5 - W / 2) / W
    yv = (np.arange(H) + 0.5 - H / 2) / H
    return np.polyfit(xv, e.mean(axis=0), 1)[0], np.polyfit(yv, e.mean(axis=1), 1)[0]


# Whatever tilt the grid leaves - on the real slide of 2026-10-02 it left 5%
# in X, where its smooth slide fit could not follow the slide - the pairs must
# take out: here a 5% / -3% tilt is put on the grid's profile on purpose.
v_, u_ = np.mgrid[0:H, 0:W]
prof = (prof * np.exp(0.05 * (u_ + 0.5 - W / 2) / W - 0.03 * (v_ + 0.5 - H / 2) / H)).astype(np.float32)
e0 = err(prof)
tx0, ty0 = tilt_of(e0)
check("the grid's profile carries a tilt it cannot see", abs(tx0) > 0.03 and abs(ty0) > 0.02,
      f"{100 * tx0:+.1f}% / {100 * ty0:+.1f}%")
sums = {}
for centre, axis, side in uc.pair_offsets():
    fx, fy = uc.pair_offset_fields(centre, axis, side)
    f = frame_at(fx * FOV[0], fy * FOV[1], rng)
    key = (centre, axis, side)
    sums[key] = (f, 1) if key not in sums else (sums[key][0] + f, sums[key][1] + 1)
pairs = [(a, s / n, sums[(c, a, "B")][0] / sums[(c, a, "B")][1])
         for (c, a, side), (s, n) in sums.items() if side == "A"]
hx = uc.content_shift_px((0.5 * FOV[0], 0.0), UPP, INV_X, INV_Y)
hy = uc.content_shift_px((0.0, 0.5 * FOV[1]), UPP, INV_X, INV_Y)
shift = {"x": (-hx[1], -hx[0]), "y": (-hy[1], -hy[0])}
tilts = uc.pair_tilt(pairs, prof, shift)
final = uc.apply_tilt(prof, tilts)
e1 = err(final)
tx1, ty1 = tilt_of(e1)
check("the pairs measure that tilt and it is applied, X and Y",
      tilts["x"]["apply"] and tilts["y"]["apply"],
      str({k: (round(100 * v["tilt"], 2), round(100 * v["flatness"], 2), v["apply"]) for k, v in tilts.items()}))
check("leaving the profile within 1% rms of the lamp", float(e1.std()) < 0.01,
      f"{100 * e1.std():.2f}% (grid alone {100 * e0.std():.2f}%)")
check("and no tilt to speak of", abs(tx1) < 0.006 and abs(ty1) < 0.006,
      f"{100 * tx1:+.2f}% / {100 * ty1:+.2f}%")

print("\n== a ratio that changes across the overlap is not a tilt ==")
bent = prof * np.exp(0.06 * np.sin(np.pi * (np.arange(H)[:, None] / H)) ** 8)
t2 = uc.pair_tilt(pairs, bent.astype(np.float32), shift)
check("Y is not applied when the residual is a bend, not a tilt",
      not t2["y"]["apply"] and t2["y"]["flatness"] > uc.TILT_FLATNESS,
      f"flatness {100 * t2['y']['flatness']:.1f}%")

print("\n== defocus suits the objective ==")
check("4x moves about 740 um away, 20x about 130", 700 < uc.defocus_um(4) < 780
      and 110 < uc.defocus_um(20) < 150, f"{uc.defocus_um(4):.0f} / {uc.defocus_um(20):.0f}")

print("\n== the window: Measure on a uniform slide ==")
app = QApplication.instance() or QApplication([])
said = []
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
QMessageBox.information = staticmethod(lambda *a, **k: (said.append(a[2] if len(a) > 2 else ""), QMessageBox.Ok)[1])
QMessageBox.warning = staticmethod(lambda *a, **k: (said.append("warn: " + str(a[2] if len(a) > 2 else "")), QMessageBox.Ok)[1])
from fathomscan.gui import MainWindow  # noqa: E402
from fathomscan.hardware import ChannelSpec  # noqa: E402

RATE = {"385": 4.0e6, "473": 3.0e6, "568": 2.0e3}     # counts per second at the lamp, per channel


class _Info:
    width, height = W, H


class FakeCamera:
    info = _Info()

    def __init__(self, scope):
        self.scope, self.exposure_us, self.rng = scope, 1000.0, np.random.default_rng(9)

    def configure(self, exposure_us, gain_db=0.0, pixel_format="Mono16", trigger=None):
        self.exposure_us = float(exposure_us)

    def set_binning(self, b):
        pass

    def start(self):
        pass

    def stop(self):
        pass

    def grab(self, timeout_ms=0):
        s = self.scope
        X, Y = stage_of_pixels(s.x, s.y)
        t = self.exposure_us / 1e6
        img = np.full((H, W), 16.0)
        if s.lamp is not None:
            img += RATE[s.lamp] * t * LAMP * slide(X, Y)
            s.lit_grabs.append((s.lamp, s.z, s.laser))
        # the slide's afterglow: a share of what the last exposure lit,
        # where it lit it, fading - in every frame, lamp on or off
        if s.glow is not None:
            img += s.glow
            s.glow = s.glow * 0.5
        if s.lamp is not None:
            g = 0.01 * (img - 16.0)
            s.glow = g if s.glow is None else s.glow + g
        img = self.rng.poisson(np.clip(img, 0, None) / 2.5) * 2.5
        return np.clip(img, 0, 65535).astype(np.uint16)


class FakeScope:
    def __init__(self):
        self.x, self.y, self.z = 0.0, 0.0, 5000.0
        self.lamp, self.laser, self.glow = None, True, None
        self.lit_grabs, self.zs = [], []

    def position_um(self):
        return (self.x, self.y, self.z)

    def move_xy(self, x, y):
        self.x, self.y = float(x), float(y)

    def move_focus(self, z, wait=True):
        self.z = max(float(z), 1000.0)
        self.zs.append(self.z)
        return self.z

    def select_channel(self, spec, settle=True):
        self.lamp = spec.name

    def channel_off(self, spec, wait=True):
        self.lamp = None

    def all_leds_off(self):
        self.lamp = None

    def laser_on(self):
        return self.laser

    def enable_laser(self, on=True):
        self.laser = bool(on)


w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
scope = FakeScope()
w.scope, w.camera = scope, FakeCamera(scope)
w._run_async = lambda fn, done, *a: done("", fn(*a))      # on this thread
w._stop_live = lambda *a, **k: True
w._fov_um = lambda: FOV
w.image_binning = lambda: 1
w.obj_mag.setValue(4.0)
# The stitch flips say which way the image moves with the stage; the routine
# reads them as scans do, so they must match the camera, as they must for stitching.
w.chk_flip_x.setChecked(INV_X)
w.chk_flip_y.setChecked(INV_Y)
w._read_channels_quiet = lambda: [ChannelSpec(name=n, led_channel=i + 1, filter_position=1,
                                              exposure_us=2000.0, intensity=1.0)
                                  for i, n in enumerate(("385", "473", "568"))]
tag = w._objective_tag()
old568 = w.flat_reference_path("568", tag)
old568.parent.mkdir(parents=True, exist_ok=True)
np.save(str(old568), np.ones((29, 40), np.float32))
before568 = old568.read_bytes()
w._measure_uniform_slide()
app.processEvents()
dz = uc.defocus_um(4.0)
check("every lit frame was taken away from the slide, with the laser off",
      scope.lit_grabs and all(abs(z - (5000.0 - dz)) < 1e-6 and not laser
                              for _lamp, z, laser in scope.lit_grabs),
      str(sorted({(round(z), laser) for _l, z, laser in scope.lit_grabs})[:4]))
check("stage, focus and laser are back as they were",
      (scope.x, scope.y, scope.z) == (0.0, 0.0, 5000.0) and scope.laser and scope.lamp is None,
      str((scope.x, scope.y, scope.z, scope.laser, scope.lamp)))
for ch in ("385", "473"):
    p = w.flat_reference_path(ch, tag)
    ok = p.exists()
    got = np.load(str(p)) if ok else None
    e = err(got) if ok else None
    check(f"{ch} nm is stored, within 1.5% rms of the lamp", ok and float(e.std()) < 0.015,
          "missing" if not ok else f"{100 * e.std():.2f}%")
    check(f"{ch} nm is noted as measured on a uniform slide",
          w.flat_reference_source(p).get("source") == w.UNIFORM_SLIDE)
check("568 nm is too dim on this slide: left exactly as it was",
      old568.read_bytes() == before568 and not old568.with_suffix(".json").exists())
check("and the summary says so", any("568 nm: not measured" in s for s in said), str(said)[:300])
w.close()

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All uniformcal checks passed.")
