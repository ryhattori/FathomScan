"""Binning (the image mode): the speed/resolution trade the user picks, not one guessed.

2x2 binning sums four wells, so signal rises 4x against 2x the shot noise -
a quarter of the exposure holds the same noise per binned pixel, and readout
falls with the pixel count as well (measured 110-120 ms at bin 1 against
40-45 ms at bin 2). That is about half off a ~2.6 s field.

It is not free: the sharpest brain tile measured 2.2x the noise floor above
the bin-2 Nyquist, so real detail goes. Whether that matters depends on the
science, which is why this is a control rather than a default.

Two choices since 2026-10-21, full resolution or 2x2 (Fast and Sensitive took
the same images at the same exposure), at the top of the window beside the
objective. The live view bins as the scan does, and draws saturated pixels
red: 473 at 500 ms looked fine unbinned and clipped half a binned scan.

    python tests/test_image_mode.py
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))

from fathomscan.acquisition import ScanConfig  # noqa: E402
from fathomscan.gui import CH_EXPOSURE, IMAGE_MODES, MainWindow  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


def exposures(w):
    out = []
    for r in range(w.tbl.rowCount()):
        spin = w._table_spin(r, CH_EXPOSURE)
        if spin is not None:
            out.append(spin.value())
    return out


app = QApplication.instance() or QApplication([])
w = MainWindow(restore=False, auto_camera=False, auto_stage=False)

print("== the default is full detail ==")
# Binning must never be applied because nobody chose it: it silently halves
# the resolution of everything the instrument records.
check("starts at full resolution", w.image_mode.currentIndex() == 0,
      w.image_mode.currentText())
check("chosen at the top of the window, beside the objective",
      w.image_mode.parent() is w.objective_bar or w.objective_bar.isAncestorOf(w.image_mode),
      str(w.image_mode.parent()))
check("binning is 1", w.image_binning() == 1, str(w.image_binning()))
check("ScanConfig defaults to no binning", ScanConfig.image_binning == 1,
      str(ScanConfig.image_binning))

print("\n== 2x2 bins and cuts exposure to match ==")
base = exposures(w)
w.image_mode.setCurrentIndex(1)               # 2x2: bin 2, /4
check("binning is 2", w.image_binning() == 2, str(w.image_binning()))
fast = exposures(w)
check("exposures quartered - same noise per binned pixel",
      all(abs(f - b / 4.0) < 1.0 for f, b in zip(fast, base)),
      f"{base} -> {fast}")

print("\n== switching is exactly reversible ==")
# Scaling from the CURRENT values by the ratio of divisors, rather than from
# a remembered baseline, is what makes a round trip land back where it began
# and lets a hand-edited exposure survive a mode change.
w.image_mode.setCurrentIndex(0)
w.image_mode.setCurrentIndex(1)
w.image_mode.setCurrentIndex(0)
back = exposures(w)
check("full -> 2x2 -> full -> 2x2 -> full restores the exposures",
      all(abs(a - b) < 1.0 for a, b in zip(back, base)), f"{base} -> {back}")
check("and binning with it", w.image_binning() == 1)

print("\n== a hand-edited exposure is carried, not overwritten ==")
spin = w._table_spin(0, CH_EXPOSURE)
spin.setValue(200_000.0)
w.image_mode.setCurrentIndex(1)
check("edited value scaled rather than replaced",
      abs(exposures(w)[0] - 50_000.0) < 1.0, str(exposures(w)[0]))
w.image_mode.setCurrentIndex(0)

print("\n== the choice survives a save/restore ==")
w.image_mode.setCurrentIndex(1)
before = exposures(w)
cfg = w._config_dict()
w2 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w2._apply_config(cfg)
check("mode restored", w2.image_mode.currentIndex() == 1,
      w2.image_mode.currentText())
check("binning restored", w2.image_binning() == 2)
# The saved exposures were ALREADY at Fast; restoring must not divide again.
check("exposures not rescaled a second time on restore",
      all(abs(a - b) < 1.0 for a, b in zip(exposures(w2), before)),
      f"{before} -> {exposures(w2)}")
w2.close()

print("\n== the table matches what was measured ==")
check("two choices: full resolution and 2x2", len(IMAGE_MODES) == 2
      and IMAGE_MODES[0][1:] == (1, 1), str(IMAGE_MODES))
check("2x2 is bin 2 at quarter exposure", IMAGE_MODES[1][1:] == (2, 4),
      str(IMAGE_MODES[1]))

print("\n== a saved Sensitive comes back as 2x2, its exposures as they were ==")
wl = MainWindow(restore=False, auto_camera=False, auto_stage=False)
cfg = wl._config_dict()
for c in cfg["channels"]:
    c["exposure_us"] = 500_000.0
cfg["image_mode"], cfg["image_exp_div"] = 2, 1  # as written before 21 Oct 2026
wl._apply_config(cfg)
check("2x2", wl.image_mode.currentIndex() == 1 and wl.image_binning() == 2,
      str(wl.image_mode.currentIndex()))
check("the exposures not quartered: they were the ones its scans used",
      all(abs(e - 500_000.0) < 1.0 for e in exposures(wl)), str(exposures(wl)))
wl.close()

w.close()

print("== exposures and the mode are restored as a matched pair ==")
# The mode and the exposure column are rescaled by separate steps, so a save
# landing between them stored FAST's mode with Full detail's exposures - and
# a restart came back showing the wrong numbers (user, 2026-08-23).
w2 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
rows = w2.tbl.rowCount()
for r in range(rows):
    sp = w2._table_spin(r, CH_EXPOSURE)
    if sp is not None:
        sp.setValue(400.0)
w2._image_exp_div = 1                      # showing Full detail numbers...
cfg = w2._config_dict()
cfg["image_mode"] = 1                      # ...while the saved mode is FAST
check("the divisor the exposures were written at is saved",
      cfg.get("image_exp_div") == 1, str(cfg.get("image_exp_div")))

w3 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w3._apply_config(cfg)
div_now = int(getattr(w3, "_image_exp_div", 1))
first = w3._table_spin(0, CH_EXPOSURE)
check("the mode came back as saved", w3.image_mode.currentIndex() == 1,
      str(w3.image_mode.currentIndex()))
check("and the exposures were rescaled to match it",
      first is not None and abs(first.value() - 400.0 / div_now) < 1.0,
      f"{first.value() if first else None} with divisor {div_now}")

print("\n== connecting the stage must not overwrite the exposures ==")
# The real mechanism behind "restart comes back in FAST mode showing Full
# detail's exposures" (user, 2026-08-23): the config restored the binned
# values, then the stage connected and _populate_channels rebuilt the table
# from the illuminator with default_exposure_us() - the UNBINNED defaults.
# The lamp knows its wavelength; the user knows the exposure.
w4 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
for r in range(w4.tbl.rowCount()):
    sp = w4._table_spin(r, CH_EXPOSURE)
    if sp is not None:
        sp.setValue(75.0)                  # a FAST-scale exposure
before = [c.exposure_us for c in w4._read_channels()]


class _Led:
    def __init__(self, channel, label, peak_nm):
        self.channel, self.label, self.peak_nm = channel, label, peak_nm
        self.active = True
        self.fwhm_nm = 20.0

    def describe(self):
        return self.label


w4._populate_channels([_Led(1, "385", 385), _Led(2, "473", 473),
                       _Led(3, "568", 568)], 1)
after = [c.exposure_us for c in w4._read_channels()]
check("the exposures survive a hardware repopulate", after == before,
      f"{after} vs {before}")
check("and the rows are still named from the lamps",
      [c.name for c in w4._read_channels()] == ["385", "473", "568"],
      str([c.name for c in w4._read_channels()]))

# A channel the table has never seen still gets a sensible default.
w5 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w5.tbl.setRowCount(0)
w5._populate_channels([_Led(1, "385", 385)], 1)
check("an unknown channel falls back to the default exposure",
      w5._read_channels()[0].exposure_us > 0,
      str(w5._read_channels()[0].exposure_us))

print("\n== the live view is binned as the scan will be ==")


class _LiveCam:
    def __init__(self):
        import types
        self.info = types.SimpleNamespace(width=4096, height=3000, binning=1, model="Fake", serial="0")
        self.calls = []

    def configure(self, **kw):
        self.calls.append(("configure", kw.get("exposure_us")))
        self.info.binning = 1                   # the sensor back to full, as the real one

    def set_binning(self, f):
        self.calls.append(("bin", int(f)))
        self.info.binning = int(f)

    def start(self):
        self.calls.append(("start",))

    def stop(self):
        self.calls.append(("stop",))

    def grab_latest(self, timeout_ms=250):
        import time as _t
        _t.sleep(0.01)
        raise CameraError("no frame")


from fathomscan.camera import CameraError  # noqa: E402
from fathomscan.gui import prepare_preview  # noqa: E402

wv = MainWindow(restore=False, auto_camera=False, auto_stage=False)
cam = _LiveCam()
wv.camera = cam
wv.image_mode.setCurrentIndex(1)
wv._start_live(announce=False)
check("started binned 2x2, after configure() and before the stream",
      [c[0] for c in cam.calls[:3]] == ["configure", "bin", "start"] and cam.calls[1] == ("bin", 2),
      str(cam.calls))
check("its width still the full sensor's", cam.info.width == 4096)
cam.calls.clear()
wv.image_mode.setCurrentIndex(0)
check("full resolution chosen while it runs: the live view follows",
      ("bin", 1) in cam.calls and cam.info.binning == 1, str(cam.calls))
wv._stop_live()
cam.calls.clear()
wv._start_live(announce=False)
check("started at full resolution: not binned", not any(c[0] == "bin" for c in cam.calls), str(cam.calls))
wv._stop_live()
wv.close()

print("\n== saturated pixels drawn red ==")
import numpy as np  # noqa: E402

frame = np.full((300, 400), 20_000, np.uint16)
small, _stats = prepare_preview(frame)
check("nothing saturated: gray", small.ndim == 2 and small.dtype == np.uint8, str(small.shape))
frame[100:150, 100:200] = 65504                 # the camera's top count (12 bits, shifted)
small, stats = prepare_preview(frame)
red = (small[..., 0] == 255) & (small[..., 1] == 0) & (small[..., 2] == 0) if small.ndim == 3 else None
check("clipped pixels red, the rest gray", red is not None and red.any()
      and abs(red.mean() - (50 * 100) / (300 * 400)) < 0.02, str(None if red is None else red.mean()))
check("and the readout says so", "SATURATED" in stats, stats)

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All image mode checks passed.")
