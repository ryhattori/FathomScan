"""Autofocus failure handling in the scan loop, with fake hardware."""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fathomscan.acquisition import Acquisition, ScanConfig  # noqa: E402
from fathomscan.camera import CameraInfo  # noqa: E402
from fathomscan.hardware import ChannelSpec, ScopeInfo  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


class FakeScope:
    """Reproduces the observed failure: autofocus works for the first two
    fields, then jams against its tracking limit and never recovers."""

    def __init__(self, fail_from=2, jam_z=24038.33):
        self.info = ScopeInfo(devices=["fake"], n_filters=6, led_channels=[1], autofocus=True)
        self.x = self.y = 0.0
        self.z = 23500.0
        self.fail_from = fail_from
        self.jam_z = jam_z
        self.af_calls = 0
        self.focus_moves = []
        self.leds_on = 0

    def enable_laser(self, on=True):
        pass

    def move_xy(self, x, y, wait=True):
        self.x, self.y = x, y

    def move_focus(self, z, wait=True):
        self.z = z
        self.focus_moves.append(round(z, 2))

    def autofocus_once(self, timeout_ms=10_000, scan=False, **kw):
        self.af_calls += 1
        if self.af_calls > self.fail_from:
            self.z = self.jam_z          # parked against the limit
            return (False, "Limit Error: autofocus loop reached its tracking limit")
        self.z = 23500.0 + self.af_calls
        return (True, "in range, in focus")

    def position_um(self):
        return (self.x, self.y, self.z)

    def select_channel(self, spec):
        self.leds_on += 1

    def channel_off(self, spec):
        self.leds_on -= 1

    def all_leds_off(self):
        pass

    def trigger_camera(self, pulse_ms):
        pass


class FakeCamera:
    def __init__(self):
        self.info = CameraInfo(model="FakeCam", serial="0", width=64, height=48,
                               pixel_format="Mono16")

    def configure(self, **kw):
        return self.info

    def start(self):
        pass

    def stop(self):
        pass

    def set_exposure(self, us):
        pass

    def grab(self, timeout_ms=10_000):
        return np.zeros((48, 64), dtype=np.uint16)


channels = [ChannelSpec("385", 1, 1, 0.1, 10_000)]

print("== a jammed autofocus must not silently ruin the rest of the scan ==")
with tempfile.TemporaryDirectory() as td:
    scope, cam = FakeScope(fail_from=2), FakeCamera()
    cfg = ScanConfig(
        corner_a=(0.0, 0.0), corner_b=(12_000.0, 0.0),
        fov_um=(1516.0, 1110.0), channels=channels, output_dir=Path(td),
        autofocus=True, settle_ms=0, max_autofocus_failures=3,
    )
    acq = Acquisition(scope, cam, cfg)
    n_tiles = len(acq.grid)
    summary = acq.run()
    print(f"  grid {n_tiles} tiles; captured {summary.n_images}")

    check("scan aborted rather than running to the end",
          summary.aborted and summary.n_images < n_tiles, f"{summary.n_images}/{n_tiles}")
    check("stopped after the configured run of failures",
          summary.autofocus_misses == 3, f"misses={summary.autofocus_misses}")
    check("reason recorded in the summary",
          any("autofocus failures in a row" in f for f in summary.failures),
          str(summary.failures))
    check("focus was restored toward the last good height after each failure",
          scope.focus_moves and all(abs(z - 23502.0) < 5 for z in scope.focus_moves),
          str(scope.focus_moves))
    check("sidecars still written", (summary.output_dir / "acquisition.json").exists())

print("\n== recovery keeps a scan alive when failures are isolated ==")
with tempfile.TemporaryDirectory() as td:
    class Intermittent(FakeScope):
        def autofocus_once(self, timeout_ms=10_000, scan=False, **kw):
            self.af_calls += 1
            if self.af_calls % 3 == 0:      # every third field misses
                self.z = self.jam_z
                return (False, "Limit Error")
            self.z = 23500.0 + self.af_calls
            return (True, "in range, in focus")

    scope, cam = Intermittent(), FakeCamera()
    cfg = ScanConfig(
        corner_a=(0.0, 0.0), corner_b=(12_000.0, 0.0),
        fov_um=(1516.0, 1110.0), channels=channels, output_dir=Path(td),
        autofocus=True, settle_ms=0, max_autofocus_failures=3,
    )
    acq = Acquisition(scope, cam, cfg)
    summary = acq.run()
    check("isolated misses do not abort the run", not summary.aborted)
    check("every tile still captured", summary.n_images == len(acq.grid),
          f"{summary.n_images}/{len(acq.grid)}")
    check("misses still counted", summary.autofocus_misses > 0)
    check("focus recovered each time rather than staying jammed",
          all(abs(z - 24038.33) > 100 for z in scope.focus_moves), str(scope.focus_moves))

print("\n== the autofocus laser must be OFF during every exposure ==")
with tempfile.TemporaryDirectory() as td:
    class LaserScope(FakeScope):
        """Models the real behavior: autofocus_once lights the beam, measures,
        and puts it back the way it found it."""

        def __init__(self):
            super().__init__(fail_from=999)
            self.laser = False
            self.laser_history = []

        def enable_laser(self, on=True):
            self.laser = on
            self.laser_history.append(on)

        def autofocus_once(self, timeout_ms=10_000, scan=False, **kw):
            was_on = self.laser
            if not was_on:
                self.enable_laser(True)
            self.af_calls += 1
            self.z = 23500.0 + self.af_calls
            if not was_on:
                self.enable_laser(False)
            return (True, "in range, in focus")

    class SpyCamera(FakeCamera):
        def __init__(self, scope):
            super().__init__()
            self.scope = scope
            self.laser_at_capture = []

        def grab(self, timeout_ms=10_000):
            self.laser_at_capture.append(self.scope.laser)
            return np.zeros((48, 64), dtype=np.uint16)

    scope = LaserScope()
    cam = SpyCamera(scope)
    cfg = ScanConfig(
        corner_a=(0.0, 0.0), corner_b=(6_000.0, 0.0),
        fov_um=(1516.0, 1110.0),
        channels=[ChannelSpec("385", 1, 1, 0.1, 10_000),
                  ChannelSpec("473", 2, 1, 0.1, 10_000)],
        output_dir=Path(td), autofocus=True, settle_ms=0,
    )
    acq = Acquisition(scope, cam, cfg)
    summary = acq.run()

    check("scan completed", summary.n_images == len(acq.grid) * 2,
          f"{summary.n_images}")
    check("every exposure taken with the laser OFF",
          cam.laser_at_capture and not any(cam.laser_at_capture),
          f"on during {sum(cam.laser_at_capture)} of {len(cam.laser_at_capture)} captures")
    # One per field, plus the probe that establishes a starting focus height
    # before anything is saved (tests/test_first_tile_focus.py).
    check("the laser was used, not simply never switched on",
          scope.laser_history.count(True) == len(acq.grid) + 1,
          f"lit {scope.laser_history.count(True)}x for {len(acq.grid)} fields")
    check("laser left off at the end", not scope.laser)

print("\n== a failed laser lock does not mean a tile imaged blind ==")
# scan_20260819_111728: a third of the fields failed the lock, and each was
# then imaged with NO fine focus at the recovered height - a coverslip
# height, 50-70 um above the tissue. Those were the soft tiles in the mosaic.
# The image sweep does not need the laser; it runs from the best guess.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from synthetic import blurred_field  # noqa: E402

LOCK, TISSUE = 23500.0, 23440.0                 # tissue 60 um under the lock


class LockLosingScope(FakeScope):
    """Locks on fields 1-2, fails on 3, locks again afterwards."""

    def autofocus_once(self, timeout_ms=10_000, scan=False, **kw):
        self.af_calls += 1
        self.lock_starts = getattr(self, "lock_starts", [])
        self.lock_starts.append(round(self.z, 1))     # where the lock BEGAN
        if self.af_calls == 3:
            return (False, "Limit Error (FE)")
        self.z = LOCK
        return (True, "in range, in focus")


class TissueCamera(FakeCamera):
    def __init__(self, scope):
        super().__init__()
        self.scope = scope

    def grab(self, timeout_ms=10_000):
        return blurred_field(self.scope.z, TISSUE, size=96, seed=2)


scope = LockLosingScope(fail_from=99)
with tempfile.TemporaryDirectory() as td:
    cfg = ScanConfig(corner_a=(0.0, 0.0), corner_b=(6000.0, 0.0),
                     fov_um=(2826.24, 2070.0), channels=channels,
                     output_dir=Path(td), autofocus=True, settle_ms=0,
                     fine_focus=True, fine_focus_steps=9, fine_focus_span_um=120.0,
                     adaptive_focus=False)
    acq = Acquisition(scope, TissueCamera(scope), cfg)
    summary = acq.run()
    by = {r["tile"]: r for r in acq.records}
    failed = [r for r in acq.records if not r["autofocus_ok"]]
    check("one field failed its lock, as staged", len(failed) == 1, str(len(failed)))
    f = failed[0]
    check("that field was still fine-focused", f["fine_focus_mode"] == "no-lock",
          f"mode {f['fine_focus_mode']!r}")
    check("and landed on the tissue, not the coverslip",
          abs(f["actual_z_um"] - TISSUE) < 6.0,
          f"{f['actual_z_um']:.1f} vs tissue {TISSUE} (lock {LOCK})")
    # Every lock after the first must START from the previous lock height,
    # not from the tissue height fine focus left behind - down there the
    # sensor cannot see the glass.
    starts = scope.lock_starts[1:]          # the seed lock starts wherever
    check("every later lock starts from the last lock height, not the tissue",
          all(abs(s - LOCK) < 6.0 for s in starts[1:]),
          f"lock start heights: {starts}")

print()
if FAILURES:
    print(f"FAILED: {FAILURES}")
    sys.exit(1)
print("All autofocus-recovery checks passed.")
