"""Imaging defaults, and fine focus inside the scan loop.

The 2026-08-17 runs were shot at 10% LED with 36 dB of gain into 8-bit files:
every one of 201 images topped out at exactly 255, and the grain that produces
reads as poor focus. The defaults now buy brightness with light and time
instead of gain.

    python tests/test_imaging_defaults.py
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

from synthetic import blurred_field  # noqa: E402
from fathomscan.acquisition import ScanConfig  # noqa: E402
from fathomscan.hardware import ChannelSpec  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


print("== the defaults use light, not gain ==")
spec = ChannelSpec("385", led_channel=1, filter_position=3)
check("LED defaults to full intensity", spec.intensity == 1.0, str(spec.intensity))
check("exposure defaults to 300 ms", spec.exposure_us == 300_000.0, str(spec.exposure_us))

cfg = ScanConfig(corner_a=(0, 0), corner_b=(1000, 1000), fov_um=(2826.24, 2070.0),
                 channels=[spec], output_dir=Path("."))
check("gain defaults to 0 dB", cfg.gain_db == 0.0, str(cfg.gain_db))
check("pixel format defaults to Mono16", cfg.pixel_format == "Mono16", cfg.pixel_format)

from fathomscan.gui import DEFAULT_CHANNELS, default_exposure_us  # noqa: E402

check("every default channel is at full intensity",
      all(c.intensity == 1.0 for c in DEFAULT_CHANNELS),
      str([c.intensity for c in DEFAULT_CHANNELS]))
check("UV starts at 300 ms", default_exposure_us(385) == 300_000.0)
check("the visible channels start longer, being dimmer here",
      default_exposure_us(473) == 500_000.0 and default_exposure_us(568) == 500_000.0)
check("an unknown wavelength still gets a value", default_exposure_us(None) > 0)

print("\n== fine focus configuration ==")
chans = [ChannelSpec("385", 1, 3), ChannelSpec("473", 2, 3),
         ChannelSpec("568", 3, 3, enabled=False)]


def make(**kw):
    return ScanConfig(corner_a=(0, 0), corner_b=(1000, 1000),
                      fov_um=(2826.24, 2070.0), channels=[ChannelSpec(**c.__dict__)
                                                          for c in chans],
                      output_dir=Path("."), **kw)


cfg = make()
check("fine focus is off unless asked for", cfg.fine_focus is False)
cfg.validate()

cfg = make(fine_focus=True)
cfg.validate()
check("it defaults to the first enabled channel", cfg.fine_focus_spec().name == "385")

cfg = make(fine_focus=True, fine_focus_channel="473")
cfg.validate()
check("a named channel is used", cfg.fine_focus_spec().name == "473")

for label, kw in (
    ("fewer than 3 steps", {"fine_focus": True, "fine_focus_steps": 2}),
    ("a zero span", {"fine_focus": True, "fine_focus_span_um": 0.0}),
    ("a disabled channel", {"fine_focus": True, "fine_focus_channel": "568"}),
    ("an unknown channel", {"fine_focus": True, "fine_focus_channel": "999"}),
):
    try:
        make(**kw).validate()
        check(label + " is rejected", False, "no error raised")
    except ValueError:
        check(label + " is rejected", True)

check("those settings are ignored while fine focus is off",
      make(fine_focus_steps=1, fine_focus_channel="nope").validate() is None)

print("\n== fine focus runs inside the scan loop ==")


class FakeScope:
    """Focus is best at a height that differs per field, as a real slide does."""

    class info:
        autofocus = True
        focus_limits_um = (0.0, 50_000.0)
        devices = []

    def __init__(self):
        self.z = 1000.0
        self.x = self.y = 0.0
        self.channels_on = []
        self.af_calls = 0
        # Event stream, for asserting WHEN the lamp is lit, not just whether.
        self.events = []
        self.lamp_lit = 0

    def move_xy(self, x, y):
        self.x, self.y = x, y
        self.events.append(("move_xy", self.lamp_lit))

    def move_focus(self, z, wait=True):
        self.z = float(z)
        self.events.append(("move_focus", self.lamp_lit))

    def position_um(self):
        return (self.x, self.y, self.z)

    def autofocus_once(self, timeout, scan=False, **kw):
        self.af_calls += 1
        self.z = 1000.0                       # the coverslip, 12 um above tissue
        return (True, "focused")

    def select_channel(self, spec, settle=True):
        self.channels_on.append(spec.name)
        self.lamp_lit += 1
        self.events.append(("on", self.lamp_lit))

    def channel_off(self, spec):
        self.lamp_lit = max(0, self.lamp_lit - 1)
        self.events.append(("off", self.lamp_lit))

    def all_leds_off(self):
        pass

    def enable_laser(self, on=True):
        pass

    def trigger_camera(self, ms):
        pass


class FakeCamera:
    from fathomscan.camera import CameraInfo
    info = CameraInfo(model="Blackfly S BFS-U3-123S6M", serial="1",
                      width=64, height=64, sensor_px_um=3.45)

    def __init__(self, scope):
        self.scope = scope
        self.exposures = []

    def configure(self, **kw):
        pass

    def start(self):
        pass

    def stop(self):
        pass

    def set_exposure(self, us):
        self.exposures.append(us)

    def grab(self, timeout_ms=0):
        # Sharpest 12 um below wherever autofocus parks: the tissue under glass.
        return blurred_field(self.scope.z, 988.0, size=96, seed=1)


import tempfile  # noqa: E402

from fathomscan.acquisition import Acquisition  # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    scope = FakeScope()
    camera = FakeCamera(scope)
    config = ScanConfig(
        corner_a=(0.0, 0.0), corner_b=(100.0, 100.0), fov_um=(2826.24, 2070.0),
        channels=[ChannelSpec("385", 1, 3, exposure_us=300_000)],
        output_dir=Path(tmp), autofocus=True, settle_ms=0.0,
        # adaptive off: this test pins the exact pulse count per field, and
        # the adaptive tiers exist precisely to make later fields cheaper.
        adaptive_focus=False,
        fine_focus=True, fine_focus_span_um=60.0, fine_focus_steps=9,
        fine_focus_exposure_us=50_000.0,
    )
    acq = Acquisition(scope, camera, config)
    summary = acq.run()

    check("the scan completed", summary.n_images == len(acq.grid),
          f"{summary.n_images} of {len(acq.grid)}")
    shifts = [r["fine_focus_shift_um"] for r in acq.records]
    check("every field was refined", all(s is not None for s in shifts), str(shifts))
    check("it corrected towards the tissue, not the glass",
          all(s < -6.0 for s in shifts if s is not None), str(shifts))
    check("the stage ended near the true best height", abs(scope.z - 988.0) < 4.0,
          f"{scope.z:.1f}")
    check("the short focus exposure was used, then the imaging one",
          50_000.0 in camera.exposures and 300_000.0 in camera.exposures,
          str(sorted(set(camera.exposures))))
    check("the reason is recorded", all(r["fine_focus_detail"] for r in acq.records))

    print("\n== the sweep pulses the lamp, not holds it ==")
    # Held on for the whole sweep, the lamp burned through every move and
    # settle - most of a field's UV dose, spent lighting nothing. Now it is on
    # only around each exposure, so no motion ever happens under illumination.
    moves_lit = [e for e in scope.events
                 if e[0] in ("move_focus", "move_xy") and e[1] > 0]
    check("no focus or stage move happens with a lamp on", not moves_lit,
          f"{len(moves_lit)} move(s) under illumination: {moves_lit[:4]}")
    ons = sum(1 for e in scope.events if e[0] == "on")
    per_field = config.fine_focus_steps + 1          # sweep pulses + the capture
    check("one pulse per sweep step plus the capture, per field",
          ons == len(acq.grid) * per_field,
          f"{ons} vs {len(acq.grid)} fields x {per_field}")
    check("every pulse was released", scope.lamp_lit == 0, str(scope.lamp_lit))

    check("the trimmed focus exposure is the default",
          ScanConfig.__dataclass_fields__["fine_focus_exposure_us"].default == 50_000.0,
          str(ScanConfig.__dataclass_fields__["fine_focus_exposure_us"].default))

    # Without fine focus the run stays on the coverslip.
    scope2 = FakeScope()
    acq2 = Acquisition(scope2, FakeCamera(scope2),
                       ScanConfig(corner_a=(0.0, 0.0), corner_b=(100.0, 100.0),
                                  fov_um=(2826.24, 2070.0),
                                  channels=[ChannelSpec("385", 1, 3)],
                                  output_dir=Path(tmp), autofocus=True,
                                  settle_ms=0.0, fine_focus=False))
    acq2.run()
    check("with fine focus off, focus stays where the HL04 put it",
          abs(scope2.z - 1000.0) < 1e-6, f"{scope2.z:.1f}")
    check("and no shift is recorded",
          all(r["fine_focus_shift_um"] is None for r in acq2.records))

print("\n== the GUI controls ==")
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))

from fathomscan.gui import MainWindow  # noqa: E402

app = QApplication.instance() or QApplication([])
w = MainWindow(restore=False, auto_camera=False, auto_stage=False)

# On by default: the HL04 tracks the coverslip and the tissue sits below it,
# so a run without refinement focuses on glass at every field.
check("fine focus starts ON", w.chk_fine.isChecked())
check("its settings start enabled", w.fine_span.isEnabled()
      and w.fine_steps.isEnabled() and w.fine_exp.isEnabled()
      and w.btn_fine_test.isEnabled())
w.chk_fine.setChecked(False)
check("unticking it disables them", not w.btn_fine_test.isEnabled())
w.chk_fine.setChecked(True)
check("ticking it enables them again",
      w.fine_span.isEnabled() and w.btn_fine_test.isEnabled())

old = w._config_dict()
old["config_version"] = 3
old["fine_focus"] = False
w_old = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w_old._apply_config(old)
check("a config from before it became the default cannot switch it off",
      w_old.chk_fine.isChecked(), "refinement came back off from a stale config")
w_old.close()

check("the camera defaults match", w.fmt_combo.currentText() == "Mono16"
      and all(c.gain_db == 0.0 for c in w._read_channels()),
      f"{w.fmt_combo.currentText()}, gains {[c.gain_db for c in w._read_channels()]}")
# One gain per channel, in the table: a camera-wide box set only the preview
# and read 3 dB while every saved image was taken at 0 (2026-09-30).
check("there is no camera-wide gain box", not hasattr(w, "gain_spin"))

names = [w.fine_channel.itemText(i) for i in range(w.fine_channel.count())]
check("the focus channel list is populated", names == ["385", "473", "568"], str(names))

w.chk_fine.setChecked(True)
w.fine_span.setValue(80.0)
w.fine_steps.setValue(11)
w.fine_exp.setValue(25_000.0)
w.fine_channel.setCurrentText("473")
check("adaptive focus defaults on", w.chk_adaptive.isChecked())
w.chk_adaptive.setChecked(False)
saved = w._config_dict()

w2 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w2._apply_config(saved)
check("settings survive a save/load round trip",
      w2.chk_fine.isChecked() and w2.fine_span.value() == 80.0
      and w2.fine_steps.value() == 11 and w2.fine_exp.value() == 25_000.0
      and w2.fine_channel.currentText() == "473"
      and not w2.chk_adaptive.isChecked(),
      f"{w2.chk_fine.isChecked()}, {w2.fine_span.value()}, {w2.fine_steps.value()}, "
      f"{w2.fine_exp.value()}, {w2.fine_channel.currentText()!r}, "
      f"adaptive {w2.chk_adaptive.isChecked()}")
w.chk_adaptive.setChecked(True)

w.corner_a, w.corner_b = (0.0, 0.0), (6000.0, 4000.0)
w._update_summary()
check("the estimate says what fine focus costs",
      "fine focus adds" in w.lbl_summary.text(), w.lbl_summary.text())
w.chk_fine.setChecked(False)
w._update_summary()
check("and drops it again when off",
      "fine focus adds" not in w.lbl_summary.text(), w.lbl_summary.text())

print("\n== settings saved before the fix cannot reinstate Mono8 ==")
# Settings are written on exit and read on launch, so an install that has run
# before would otherwise keep its own Mono8 and 36 dB no matter what the code
# says - which is exactly what happened to two runs on 2026-08-17.
old = dict(saved)
old.pop("config_version", None)
old["pixel_format"] = "Mono8"
old["gain_db"] = 36.0
old["channels"] = [{"name": "385", "led_channel": 1, "filter_position": 3,
                    "intensity": 0.10, "exposure_us": 50_000.0, "enabled": True}]

w3 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w3._apply_config(old)
check("Mono8 is not restored", w3.fmt_combo.currentText() == "Mono16",
      w3.fmt_combo.currentText())
check("36 dB of gain is not restored",
      all(c.gain_db == 0.0 for c in w3._read_channels()),
      str([c.gain_db for c in w3._read_channels()]))
check("the 10% LED channel table is not restored",
      all(c.intensity == 1.0 for c in w3._read_channels()),
      str([c.intensity for c in w3._read_channels()]))
check("but the region and paths still come back",
      w3.overlap_spin.value() == w.overlap_spin.value())

w4 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w4._apply_config(saved)
check("a current config is still honoured in full",
      w4.fmt_combo.currentText() == saved["pixel_format"],
      w4.fmt_combo.currentText())
# The per-channel gain is now the only one, so it must round-trip - and a
# camera-wide "gain_db" left in an old config must change nothing.
from fathomscan.gui import CH_GAIN  # noqa: E402
w4._table_spin(2, CH_GAIN).setValue(6.0)
kept = w4._config_dict()
check("the camera-wide gain is no longer saved", "gain_db" not in kept)
kept["gain_db"] = 12.0
w5 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w5._apply_config(kept)
check("a channel's gain survives a save/load round trip, alone",
      [c.gain_db for c in w5._read_channels()] == [0.0, 0.0, 6.0],
      str([c.gain_db for c in w5._read_channels()]))
w5.close()

print("\n== Set AF reference refines on the image first ==")
# The HL04 stores an offset from the coverslip. Set that offset while the glass
# is sharp and every later field lands on the glass, which per-field refinement
# then has to undo one tile at a time. Refining here fixes it once.


class RefScope:
    class info:
        autofocus = True
        focus_limits_um = (0.0, 50_000.0)

    def __init__(self):
        self.z = 23454.0                  # the coverslip
        self.order = []
        self.band = None

    def move_focus(self, z, wait=True):
        self.z = float(z)

    def position_um(self):
        return (0.0, 0.0, self.z)

    def select_channel(self, spec, settle=True):
        self.order.append("led on")

    def channel_off(self, spec):
        self.order.append("led off")

    def set_autofocus_reference(self, band):
        self.order.append("set reference")
        self.band = band
        self.reference_z = self.z
        return f"reference at {self.z:.1f} um"

    # -- what "go to the glass" needs
    def autofocus_limits(self):
        return (23_000.0, 24_000.0)

    def autofocus_once(self, timeout_ms=10_000, scan=False, **kw):
        self.order.append("autofocus")
        self.af_calls = getattr(self, "af_calls", 0) + 1
        self.z = 23_454.0                              # the coverslip
        return (True, "in range, in focus")

    def find_surface(self, span_um=None, step_um=20.0, hint_z=None):
        self.order.append("hunt")
        self.z = 23_454.0
        return self.z

    def all_leds_off(self):
        pass


class RefCamera:
    from fathomscan.camera import CameraInfo
    info = CameraInfo(model="Blackfly S BFS-U3-123S6M", serial="1",
                      width=64, height=64, sensor_px_um=3.45)

    def __init__(self, scope):
        self.scope = scope

    def configure(self, **kw):
        self.scope.order.append("camera configured")

    def start(self):
        pass

    def stop(self):
        self.scope.order.append("camera stopped")

    def set_exposure(self, us):
        pass

    def grab(self, timeout_ms=0):
        return blurred_field(self.scope.z, 23440.0, size=96, seed=2)


print("== one press: glass, then the specimen under it, then the reference ==")
# The laser cannot see the specimen and the image sweep cannot find the glass,
# so this used to be three buttons and a thing to remember. The sequence never
# varied, so the application does it: lock on the coverslip from wherever focus
# is, bracket the tissue below it, settle on the sharpest plane, and store that
# plane as the reference - but only if a sharp plane was actually found.
GLASS_Z, TISSUE_Z = 23_454.0, 23_440.0

ref_scope = RefScope()
ref_scope.z = 26_000.0                     # parked far above, outside the band
w5 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w5.scope = ref_scope
w5.camera = RefCamera(ref_scope)
params = w5._fine_focus_params()
result = w5._do_auto_focus(w5._focus_channel_spec(), params, 500.0)

check("the coverslip was found", result["glass_ok"]
      and abs(result["glass_z"] - GLASS_Z) < 1e-6, str(result["glass_z"]))
check("the laser ran before any lamp was lit",
      ref_scope.order.index("autofocus") < ref_scope.order.index("led on"),
      str(ref_scope.order[:4]))
check("a coarse sweep bracketed the specimen", result["coarse"] is not None)
check("and a fine sweep followed it", result["fine"] is not None)
check("focus ended on the tissue, not on the glass",
      abs(ref_scope.z - TISSUE_Z) < 5.0, f"{ref_scope.z:.1f} vs tissue at {TISSUE_Z}")
check("the reference was stored, and after every sweep frame",
      result["reference"] is not None
      and ref_scope.order.index("set reference")
      > max(i for i, e in enumerate(ref_scope.order) if e == "led off"),
      str(ref_scope.order))
# The camera is configured ONCE for the whole press and released at the end,
# not set up and torn down per sweep - ~0.5-0.7 s of plumbing per extra
# sweep, and a press runs two to four of them (2026-08-23).
check("the camera was set up once for the press, not once per sweep",
      ref_scope.order.count("camera configured") == 1,
      f"{ref_scope.order.count('camera configured')} configures")
check("and released when the press finished",
      ref_scope.order[-1] == "camera stopped", str(ref_scope.order[-3:]))
check("it was stored at the specimen plane",
      abs(getattr(ref_scope, "reference_z", 0.0) - TISSUE_Z) < 5.0,
      f"{getattr(ref_scope, 'reference_z', None)}")
check("the band width was passed through", ref_scope.band == 500.0, str(ref_scope.band))
lamp_events = [e for e in ref_scope.order if e in ("led on", "led off")]
check("the lamp ends dark",
      lamp_events and lamp_events[-1] == "led off"
      and lamp_events.count("led off") >= lamp_events.count("led on"),
      str(ref_scope.order))

print("\n== the sweep looks BELOW the glass, where the specimen is ==")
# A sweep centered on the coverslip would spend half its window inside the glass
# and still miss tissue 90 um down. The coarse pass has to start below it.
depths = [GLASS_Z - z for z in getattr(ref_scope, "swept", [])] or None
from fathomscan.gui import COARSE_SPAN_UM, TISSUE_BELOW_GLASS_UM  # noqa: E402
check("the coarse sweep is centered below the coverslip", TISSUE_BELOW_GLASS_UM > 0)
check("and is wide enough to cover 40-90 um down",
      COARSE_SPAN_UM / 2 + TISSUE_BELOW_GLASS_UM >= 90.0,
      f"reaches {COARSE_SPAN_UM / 2 + TISSUE_BELOW_GLASS_UM:.0f} um below the glass")

print("\n== an empty field leaves the old reference alone ==")
# Storing "wherever the objective happened to be" as the specimen plane would
# send every later scan to the wrong height.
blank = RefScope()
blank.z = 26_000.0


class BlankCamera(RefCamera):
    def grab(self, timeout_ms=0):
        import numpy as _np
        return _np.full((96, 96), 400, _np.uint16)      # bare glass: no peak


w5.scope = blank
w5.camera = BlankCamera(blank)
result = w5._do_auto_focus(w5._focus_channel_spec(), w5._fine_focus_params(), 500.0)
check("the glass was still found", result["glass_ok"])
check("but nothing was stored", result["reference"] is None and "set reference" not in blank.order,
      str(blank.order))

print("\n== no coverslip: the image takes over, as it does in a scan ==")
# The lock is FIELD-DEPENDENT: on 2026-08-21 the same run failed to lock at
# r000_c000 and locked cleanly at r011_c003, while the scan focused every
# field from the image alone. Refusing to focus on a lock failure was
# therefore the wrong contract; the right one is the scan's own - hunt from
# the current height and let the SWEEP decide whether anything is there.
# "A bad height must not poison the reference" is still enforced, by the
# blind case below, not by refusing to look.


class NoGlass(RefScope):
    def autofocus_once(self, timeout_ms=10_000, scan=False, **kw):
        return (False, "Limit Error (FE)")

    def find_surface(self, span_um=None, step_um=20.0, hint_z=None):
        return None


empty = NoGlass()
empty.z = TISSUE_Z + 30.0                      # parked near the specimen
w5.scope = empty
w5.camera = RefCamera(empty)
result = w5._do_auto_focus(w5._focus_channel_spec(), w5._fine_focus_params(), 500.0)
check("it reports the failure", not result["glass_ok"], str(result["detail"]))
check("the hunt ran from the CURRENT height, not a NaN lock",
      result.get("origin") == TISSUE_Z + 30.0, str(result.get("origin")))
check("the image still found the specimen",
      result["fine"] is not None and result["fine"].moved
      and abs(result["fine"].best_z - TISSUE_Z) < 6.0,
      str(result["fine"] and result["fine"].best_z))
check("and stored the reference", result["reference"] is not None)

print("\n== no coverslip AND a blank field: NOW nothing is stored ==")
blind = NoGlass()
blind.z = 26_000.0
w5.scope = blind
w5.camera = BlankCamera(blind)
result = w5._do_auto_focus(w5._focus_channel_spec(), w5._fine_focus_params(), 500.0)
check("the failure is reported", not result["glass_ok"])
check("no reference was stored from nothing",
      result["reference"] is None and "set reference" not in blind.order,
      str(blind.order))

print("\n== with no camera it still finds the glass ==")
alone = RefScope()
alone.z = 26_000.0
w5.scope = alone
w5.camera = None
result = w5._do_auto_focus(None, w5._fine_focus_params(), 500.0)
check("the coverslip was found", result["glass_ok"] and abs(alone.z - GLASS_Z) < 1e-6)
check("nothing was swept", result["fine"] is None)
check("and the reference was not touched", result["reference"] is None)
w5.scope = None
w5.close()

print("\n== the sweep reads no Qt widgets from the worker thread ==")
check("every parameter is a plain value",
      all(not hasattr(v, "value") for v in params.values()), str(params))
check("the snapshot carries what the sweep needs",
      {"exposure_us", "gain_db", "pixel_format", "span_um", "steps",
       "settle_s", "min_contrast", "limits"} <= set(params), str(sorted(params)))

w5.scope = None
w.close()
w2.close()
w3.close()
w4.close()
w5.close()

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All imaging default and fine focus integration checks passed.")
