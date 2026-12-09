"""The lamp profile, measured by moving the specimen instead of trusting it.

A reference taken from a specimen scan stores whatever the specimen does in
the same part of every frame as if it were illumination - which is how a
uniform-slide reference got replaced by a much worse one on 2026-08-24.
Photographing ONE field at several positions removes that: the tissue is the
same tissue, so whatever changes as it moves is the lamp.

    python tests/test_shiftcal.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Before any MainWindow: keeps the test off the real settings.ini
# and calibration.json (tests/_isolate.py).
import _isolate  # noqa: F401,E402
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

from fathomscan.shiftcal import (  # noqa: E402
    _cells, measure_offsets, shift_offsets, solve_profile,
)

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}"
          + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


H, W = 240, 320
DARK = 255.0
rng = np.random.default_rng(4)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
# As lopsided as the real rig: bright center-right, dark bottom-left.
P = 0.25 + 0.75 * np.exp(-(((xx - W * 0.62) / (W * 0.75)) ** 2
                           + ((yy - H * 0.45) / (H * 0.8)) ** 2))
P = (P / P.mean()).astype(np.float32)
blobs = gaussian_filter(rng.normal(0, 1, (H * 3, W * 3)), 5.0)
blobs = (blobs - blobs.min()) / (blobs.max() - blobs.min())
SCENE = (600.0 + 9000.0 * blobs ** 2).astype(np.float32)


def capture(offsets, noise=12.0):
    out = []
    for (dx, dy) in offsets:
        patch = SCENE[H + dy:H + dy + H, W + dx:W + dx + W]
        frame = P * patch + DARK
        out.append((frame + rng.normal(0, noise, frame.shape)).astype(np.float32))
    return out


print("== the walk ==")
offs = shift_offsets((W, H), steps=4)
check("it visits a square of positions", len(offs) == 16, str(len(offs)))
steps = [(abs(offs[i][0] - offs[i - 1][0]), abs(offs[i][1] - offs[i - 1][1]))
         for i in range(1, len(offs))]
check("consecutive frames always overlap generously",
      all(dx <= W / 4 + 1 and dy <= H / 4 + 1 for dx, dy in steps),
      f"worst step {max(steps)}")

print("\n== reading the moves off the pictures ==")
frames = capture(offs)
seen = measure_offsets(frames, offs)
check("the offsets are recovered", seen is not None)
if seen:
    worst = max(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(seen, offs))
    check("to within a few pixels of the commanded move", worst < 12,
          f"worst {worst:.1f} px")

print("")
print("== a consistent scale factor is a measurement, not a fault ==")
# The instrument reported the image moving exactly 2.00x the commanded step
# in x and -2.00x in y: the capture had run at a different binning from the
# one the walk was computed for. That is precisely what this measurement
# exists to catch, and refusing it threw away a good calibration
# (2026-08-24). A consistent factor must be believed; an inconsistent one
# must not.
half = [(x / 2.0, -y / 2.0) for x, y in offs]
doubled = measure_offsets(frames, half)
check("a clean factor of two is adopted",
      doubled is not None
      and abs(doubled[3][0] / max(half[3][0], 1e-9) - 2.0) < 0.2,
      str(doubled[3] if doubled else None))
check("and the inverted axis comes back inverted",
      doubled is not None and doubled[12][1] * half[12][1] < 0,
      str(doubled[12] if doubled else None))
_rng2 = np.random.default_rng(11)
scrambled = [(x * float(_rng2.uniform(0.4, 2.5)), y) for x, y in offs]
check("offsets that disagree with each other are refused",
      measure_offsets(frames, scrambled) is None)

print("\n== the profile ==")
dark = np.full((H, W), DARK, np.float32)
got = solve_profile(frames, seen or offs, dark=dark, grid=32)
check("a profile comes out", got is not None)
if got is not None:
    truth = _cells(P, got.shape[0], got.shape[1])
    truth = truth / truth.mean()
    err = np.abs(got / truth - 1)
    check("it matches the real one to a couple of percent",
          float(np.median(err)) < 0.04,
          f"median {100*np.median(err):.2f}%")
    check("including the dark corner, which is what seams show",
          abs(float(got[-1, 0] / truth[-1, 0]) - 1) < 0.06,
          f"{got[-1, 0]:.3f} vs {truth[-1, 0]:.3f}")
    check("and it spans the real range",
          abs(float(got.min()) - float(truth.min())) < 0.08
          and abs(float(got.max()) - float(truth.max())) < 0.08,
          f"{got.min():.2f}..{got.max():.2f} vs {truth.min():.2f}..{truth.max():.2f}")

print("\n== the specimen cannot leak into it ==")
# The same profile measured through a completely different specimen must
# give the same answer - that is the whole claim.
blobs2 = gaussian_filter(rng.normal(0, 1, (H * 3, W * 3)), 9.0)
blobs2 = (blobs2 - blobs2.min()) / (blobs2.max() - blobs2.min())
SCENE = (400.0 + 12000.0 * blobs2 ** 3).astype(np.float32)
other = solve_profile(capture(offs), offs, dark=dark, grid=32)
check("a different specimen gives the same profile",
      other is not None and got is not None
      and float(np.median(np.abs(other / got - 1))) < 0.03,
      f"median difference "
      f"{100*float(np.median(np.abs(other / got - 1))) if other is not None else -1:.2f}%")

print("\n== a uniform slide is just the easy case ==")
# Frames of a FEATURELESS specimen are the classic flat-field slide: the
# frame IS the profile. It must come out, and come out right.
plain = [(P * 9000.0 + DARK).astype(np.float32) for _ in offs]
easy = solve_profile(plain, offs, dark=dark, grid=32)
if easy is None:
    check("a uniform specimen gives the profile straight back", False,
          "declined")
else:
    tr = _cells(P, easy.shape[0], easy.shape[1])
    tr = tr / tr.mean()
    d = float(np.median(np.abs(easy / tr - 1)))
    check("a uniform specimen gives the profile straight back", d < 0.02,
          "median %.2f%%" % (100 * d))

print("\n== it refuses what it cannot measure ==")
dim = [np.full((H, W), DARK + 5.0, np.float32) for _ in offs]
check("frames at the noise floor measure nothing",
      solve_profile(dim, offs, dark=dark, grid=32) is None)
check("too few frames measure nothing",
      solve_profile(frames[:2], offs[:2], dark=dark) is None)
check("frames and offsets must match",
      solve_profile(frames, offs[:5], dark=dark) is None)

print("")
print("== the button reaches its dialog ==")
# It did not: the import of shift_offsets never landed in gui.py, so the
# handler raised NameError before showing anything and pressing the button
# did nothing at all, silently (2026-08-24). A compile check cannot catch a
# name that is only used at runtime; pressing the button can.
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

_seen = []
for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(
        lambda *a, **k: (_seen.append(a[1] if len(a) > 1 else "?"),
                         QMessageBox.No)[1]))

from fathomscan.gui import MainWindow  # noqa: E402
from fathomscan.hardware import ChannelSpec  # noqa: E402


class _Info:
    width, height = 4096, 3000


class _Cam:
    info = _Info()


class _Scope:
    def position_um(self):
        return (0.0, 0.0, 0.0)

    def all_leds_off(self):
        pass


_app = QApplication.instance() or QApplication([])
# auto_camera/auto_stage OFF: a test that opens the real camera and
# COM3 fights the running application for them. Three of mine did,
# on 2026-08-24, and froze the user's session mid-experiment.
_w = MainWindow(restore=False, auto_camera=False,
                 auto_stage=False)
_w.camera, _w.scope = _Cam(), _Scope()
_w._read_channels_quiet = lambda: [ChannelSpec(name="385", led_channel=1,
                                               filter_position=1,
                                               exposure_us=50000.0,
                                               intensity=1.0)]
_w.btn_shift_cal.click()
_app.processEvents()
check("pressing it asks the question instead of doing nothing",
      _seen == ["Calibrate illumination"], str(_seen))
# And with no hardware it must say so rather than fail silently.
_seen.clear()
_w.camera = None
_w.btn_shift_cal.click()
_app.processEvents()
check("with no camera it explains itself", _seen == ["Illumination"], str(_seen))

print("")
print("== it shows progress and frames while it runs ==")
# A minute of stage motion with no feedback is what made this look frozen.
import time as _time  # noqa: E402


class _CalInfo:
    """The sensor the replayed frames actually came from - the walk is
    computed from this, so claiming a 4096 px sensor while handing back 320
    px frames makes the measurement (rightly) refuse itself."""

    width, height = W, H


class _CalCam:
    info = _CalInfo()

    def set_binning(self, factor):
        pass

    def __init__(self):
        self.grabs = 0

    def configure(self, **kw):
        return None

    def start(self):
        pass

    def stop(self):
        pass

    def grab(self, timeout_ms=10_000, software_trigger=True):
        # Replays the very frames the solver was shown to handle earlier in
        # this file, so this exercises the plumbing - capture to progress to
        # disk - rather than re-testing the maths through a stub stage.
        frame = frames[self.grabs % len(frames)]
        self.grabs += 1
        return frame.astype(np.uint16)


class _CalScope(_Scope):
    def __init__(self):
        self.moves = []

    def select_channel(self, spec, settle=True):
        pass

    def channel_off(self, spec):
        pass

    def move_xy(self, x, y, wait=True):
        self.moves.append((x, y))


for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))
_w.camera, _w.scope = _CalCam(), _CalScope()
_w._fov_um = lambda: (float(W), float(H))     # 1 um per frame pixel
_refs = Path(tempfile.mkdtemp(prefix="fathomscan_refs_"))
_w._flat_ref_dir = lambda: _refs
_w._objective_tag = lambda: "5x"
_ticks, _frames = [], []
_w._on_calibrate_progress_real = _w._on_calibrate_progress
_w._on_calibrate_progress = lambda d, t, s: (_ticks.append((d, t)),
                                             _w._on_calibrate_progress_real(d, t, s))
_w._show_frame_real = _w._show_frame
_w._show_frame = lambda img, stats: (_frames.append(img),
                                     _w._show_frame_real(img, stats))
_w.btn_shift_cal.click()
_deadline = _time.monotonic() + 60
while _w._tasks and _time.monotonic() < _deadline:
    _app.processEvents()
    _time.sleep(0.02)
_app.processEvents()
check("it grabbed one frame per position",
      _w.camera.grabs == 16, f"{_w.camera.grabs} grabs")
check("it moved the stage for each one and put it back",
      len(_w.scope.moves) == 17 and _w.scope.moves[-1] == (0.0, 0.0),
      f"{len(_w.scope.moves)} moves, last {_w.scope.moves[-1]}")
check("it reported progress for every position", len(_ticks) >= 16,
      str(len(_ticks)))
# The bar covers taking the frames AND the arithmetic afterwards, which is
# the heavier half - counting only the frames left it sitting full while
# the window looked hung.
check("the bar reaches the end", _ticks and _ticks[-1][0] == _ticks[-1][1],
      str(_ticks[-1] if _ticks else None))
check("the solve is reported too", len(_ticks) > 16, str(len(_ticks)))
check("it handed every frame to the viewer", len(_frames) >= 16,
      str(len(_frames)))
check("the progress window was closed afterwards",
      getattr(_w, "_shift_progress", None) is None)
# The measurement is worthless if it does not reach a file. Three good
# profiles were once solved and none was written, with nothing in the log
# (2026-08-24), because the save sat in a Qt slot behind the worker.
_written = sorted(q.name for q in _refs.glob("flat_reference_5x_ch*.npy"))
check("the measured profile was actually written",
      _written == ["flat_reference_5x_ch385.npy"], str(_written))
if _written:
    _prof = np.load(_refs / "flat_reference_5x_ch385.npy")
    check("and it is a real profile, not a placeholder",
          _prof.ndim == 2 and 0.05 < float(_prof.min()) < float(_prof.max()) < 3.0,
          f"{_prof.shape} {float(_prof.min()):.2f}..{float(_prof.max()):.2f}")

print("")
print("== a channel too sparse to read the walk borrows it ==")
# Every channel walks the same commanded offsets at the same binning, so how
# the image moved is the same for all of them. On 2026-09-30, with the camera
# made linear, 568 nm had too little texture on the slide to read it and was
# refused while 385 and 473 measured it fine.
_flat = [(P * 3000.0 + DARK + rng.normal(0, 12.0, (H, W))).astype(np.float32)
         for _ in range(16)]


class _TwoCam(_CalCam):
    """385 sees textured tissue; 568 sees only an even glow under the lamp."""

    def grab(self, timeout_ms=10_000, software_trigger=True):
        k = self.grabs
        self.grabs += 1
        return (frames if k < 16 else _flat)[k % 16].astype(np.uint16)


_w.camera, _w.scope = _TwoCam(), _CalScope()
_w._read_channels_quiet = lambda: [
    ChannelSpec(name="385", led_channel=1, filter_position=1,
                exposure_us=50000.0, intensity=1.0),
    ChannelSpec(name="568", led_channel=3, filter_position=1,
                exposure_us=50000.0, intensity=1.0)]
for _q in _refs.glob("flat_reference_5x_ch*.npy"):
    _q.unlink()
_w.btn_shift_cal.click()
_deadline = _time.monotonic() + 90
while _w._tasks and _time.monotonic() < _deadline:
    _app.processEvents()
    _time.sleep(0.02)
_app.processEvents()
_written = sorted(q.name for q in _refs.glob("flat_reference_5x_ch*.npy"))
check("the sparse channel is stored as well, not refused",
      _written == ["flat_reference_5x_ch385.npy", "flat_reference_5x_ch568.npy"],
      str(_written))
if "flat_reference_5x_ch568.npy" in _written:
    _p568 = np.load(_refs / "flat_reference_5x_ch568.npy")
    _truth = _cells(P, *_p568.shape)
    _err = float(np.max(np.abs(_p568 / _p568.mean() - _truth / _truth.mean())))
    check("and its profile is the lamp's", _err < 0.05, f"worst cell {_err:.3f}")
_w.close()

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)

print("")
print("== clipped frames must be refused, not solved ==")
# 2026-08-25: the calibration ran on a bright uniform target at exposures
# tuned for tissue - 385 saturated over 25% of every frame, 473 over 49%,
# 568 over 100% - and stored three profiles reporting "0 refused". A clipped
# region carries no gradient, so the solve reports the vignette of the
# unclipped margin and calls it the whole field: 385 came out as a 14x
# correction where the honest measurement showed about 2x.
import numpy as _np
from fathomscan.gui import (MAX_CALIBRATION_SATURATION,  # noqa: E402
                            _saturated_fraction)

clean = [_np.full((60, 80), 20000.0) for _ in range(4)]
check("an unclipped set reads as zero saturation",
      _saturated_fraction(clean) == 0.0)

hot = [_np.full((60, 80), 20000.0) for _ in range(4)]
hot[0][:30, :] = 65535.0                       # half of one frame of four
frac = _saturated_fraction(hot)
check("clipping is measured across the whole set",
      0.10 < frac < 0.15, f"{frac:.3f}")
check("and that is over the limit", frac > MAX_CALIBRATION_SATURATION,
      f"{frac:.3f} vs {MAX_CALIBRATION_SATURATION}")
# The limit itself is a measurement, not a preference: clipping up to ~2.5%
# left the recovered profile indistinguishable from unclipped (median error
# 3.39% against a 3.47% floor), damage appeared near 10% and was plain at
# 25%. Set at 0.5% it refused the instrument at 1.0% and 1.6% for no gain.
check("the limit sits in the range the experiment cleared",
      0.02 <= MAX_CALIBRATION_SATURATION <= 0.05,
      f"{MAX_CALIBRATION_SATURATION} - below 2% refuses harmless clipping, "
      f"above 5% admits real damage")
mild = [_np.full((60, 80), 20000.0) for _ in range(4)]
mild[0].ravel()[:int(60 * 80 * 0.06)] = 65535.0        # ~1.5% of the set
check("a 1.5% clip - what the instrument had - is accepted",
      _saturated_fraction(mild) <= MAX_CALIBRATION_SATURATION,
      f"{_saturated_fraction(mild):.4f}")

speck = [_np.full((60, 80), 20000.0) for _ in range(4)]
speck[0][0, 0] = 65535.0                       # one dust fleck
check("but a speck of debris does not refuse a good calibration",
      _saturated_fraction(speck) <= MAX_CALIBRATION_SATURATION,
      f"{_saturated_fraction(speck):.5f}")
check("the guard is actually wired into the calibration",
      "_saturated_fraction(frames)" in
      Path(__import__("fathomscan.gui", fromlist=["gui"]).__file__)
      .read_text(encoding="utf-8"))


gui_text = Path(__import__("fathomscan.gui", fromlist=["gui"]).__file__)     .read_text(encoding="utf-8")
i0 = gui_text.index("clipped = _saturated_fraction(frames)")
msg = gui_text[i0:i0 + 1400]
check("the refusal states the limit to one decimal, not as '0%'",
      '%.1f%% of the frames' in msg and 'limit %.1f%%' in msg,
      "0.5% printed with %.0f reads as 'limit 0%'")
check("and it names an exposure to try instead",
      "Try %.0f ms instead of" in msg)

print("")
print("== the calibration's dark must match the channel's gain too ==")
# 2026-08-25: the 568 nm channel solved its profile at 23 dB against a dark
# reference taken at 0 dB. _apply_dark_reference was fixed for the stitch
# path; the calibration read the same reference and had the same hole.
i1 = gui_text.index("dark = (dref.at(exposure, frames[0].shape)")
solve = gui_text[i1:i1 + 1200]
check("the channel's gain reaches the solver",
      "for name, (frames, exposure, gain_db) in out.items():" in gui_text,
      "the capture only carried exposure")
check("a gain mismatch drops the dark rather than subtracting a wrong one",
      "dark = None" in solve and "dref.gain_db" in solve)
check("and says so", "runs at %.1f dB" in solve)

print("All shift-calibration checks passed.")
