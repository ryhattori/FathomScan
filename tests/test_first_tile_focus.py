"""The first field must never be saved at an unvalidated focus height.

scan_20260817_111622: autofocus failed at r000_c000 and the recovery path is
guarded by `last_good_z is not None` - which it is, at the first field, because
nothing has succeeded yet. So the tile was photographed at 23951.7 um, the
height the stage happened to be parked at, 512 um off the specimen. Every later
failure recovered correctly; only the first had nothing to fall back to.

The fix establishes a focus height before anything is saved, probing positions
spread across the grid so an empty first corner does not decide the outcome.

    python tests/test_first_tile_focus.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from synthetic import blurred_field  # noqa: E402
from fathomscan.acquisition import Acquisition, ScanConfig  # noqa: E402
from fathomscan.camera import CameraInfo  # noqa: E402
from fathomscan.hardware import ChannelSpec  # noqa: E402

FAILURES = []

PARKED_Z = 23951.7          # where the stage sat when that scan started
SURFACE_Z = 23440.0         # where the specimen actually was


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


class Scope:
    """Autofocus fails at the tiles named in `fails`, succeeds elsewhere."""

    class info:
        autofocus = True
        focus_limits_um = (0.0, 50_000.0)
        devices = []

    def __init__(self, fails=(), start_z=PARKED_Z):
        self.z = start_z
        self.x = self.y = 0.0
        self.fails = set(fails)
        self.tile = None
        self.af_calls = 0
        self.where = {}          # (x, y) -> tile index, filled in by make()

    def move_xy(self, x, y):
        self.x, self.y = x, y
        self.tile = self.where.get((round(x, 3), round(y, 3)))

    def move_focus(self, z, wait=True):
        self.z = float(z)

    def position_um(self):
        return (self.x, self.y, self.z)

    def autofocus_once(self, timeout, scan=False, **kw):
        self.af_calls += 1
        if self.tile in self.fails:
            return (False, "Limit Error (FE)")
        self.z = SURFACE_Z
        return (True, "in range, in focus")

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


class Camera:
    info = CameraInfo(model="Blackfly S BFS-U3-123S6M", serial="1",
                      width=64, height=64, sensor_px_um=3.45)

    def __init__(self, scope):
        self.scope = scope

    def configure(self, **kw):
        pass

    def start(self):
        pass

    def stop(self):
        pass

    def set_exposure(self, us):
        pass

    def grab(self, timeout_ms=0):
        return blurred_field(self.scope.z, SURFACE_Z, size=96, seed=1)


def make(scope, camera, tmp, **kw):
    """Build the run and tell the scope which coordinates belong to which tile."""
    acq = Acquisition(scope, camera, ScanConfig(
        corner_a=(0.0, 0.0), corner_b=(6000.0, 2000.0), fov_um=(2826.24, 2070.0),
        channels=[ChannelSpec("385", 1, 3, exposure_us=300_000)],
        output_dir=Path(tmp), autofocus=True, settle_ms=0.0, **kw))
    scope.where = {(round(t.x_um, 3), round(t.y_um, 3)): t.index for t in acq.grid}
    return acq


with tempfile.TemporaryDirectory() as tmp:
    print("== the exact failure from scan_20260817_111622 ==")
    scope = Scope(fails={"r000_c000", "r000_c002"})
    acq = make(scope, Camera(scope), tmp)
    summary = acq.run()

    first = acq.records[0]
    check("the first tile was still imaged", first["tile"] == "r000_c000")
    check("it was NOT saved at the parked height",
          abs(first["actual_z_um"] - PARKED_Z) > 100.0,
          f"saved at {first['actual_z_um']:.1f}, parked at {PARKED_Z}")
    check("it was saved near the specimen",
          abs(first["actual_z_um"] - SURFACE_Z) < 20.0,
          f"{first['actual_z_um']:.1f} vs {SURFACE_Z}")
    zs = [r["actual_z_um"] for r in acq.records]
    check("no tile is a wild outlier", max(zs) - min(zs) < 40.0,
          f"spread {max(zs) - min(zs):.1f} um across {len(zs)} tiles")
    check("the failures are still recorded",
          sum(not r["autofocus_ok"] for r in acq.records) == 2,
          str([r["tile"] for r in acq.records if not r["autofocus_ok"]]))

    print("\n== an empty first corner does not stop the run ==")
    tiles_all = None
    scope = Scope(fails=set())
    probe = make(scope, Camera(scope), tmp)
    tiles_all = [t.index for t in probe.grid]
    # Everything fails except one tile late in the grid.
    scope = Scope(fails=set(tiles_all) - {tiles_all[-1]})
    acq = make(scope, Camera(scope), tmp, max_autofocus_failures=99)
    summary = acq.run()
    check("it kept going and imaged every tile",
          len(acq.records) == len(tiles_all),
          f"{len(acq.records)} of {len(tiles_all)}")
    check("even the failing tiles landed near the specimen",
          all(abs(r["actual_z_um"] - SURFACE_Z) < 20.0 for r in acq.records),
          str([round(r["actual_z_um"], 1) for r in acq.records]))

    print("\n== nothing is saved when focus cannot be found at all ==")
    scope = Scope(fails=set(tiles_all))
    acq = make(scope, Camera(scope), tmp)
    summary = acq.run()
    check("no images were written", summary.n_images == 0, str(summary.n_images))
    check("no record was written", acq.records == [], str(acq.records))
    check("the run is marked aborted", summary.aborted)
    check("the reason names the problem",
          any("did not lock anywhere" in f for f in summary.failures),
          str(summary.failures))
    # 5 spread probes (now cheap: no band hunt each) plus ONE final deep
    # search at the grid middle - the 2026-08-21 restructure that took a
    # failing seed from ~20 s per probe to ~2 s, keeping the expensive hunt
    # as a single last resort instead of a per-probe tax.
    check("it gave up rather than probing every tile",
          scope.af_calls <= 6, f"{scope.af_calls} autofocus attempts")

    print("\n== seeding is skipped when autofocus is off ==")
    scope = Scope(fails=set(tiles_all))
    acq = Acquisition(scope, Camera(scope), ScanConfig(
        corner_a=(0.0, 0.0), corner_b=(6000.0, 2000.0), fov_um=(2826.24, 2070.0),
        channels=[ChannelSpec("385", 1, 3)], output_dir=Path(tmp),
        autofocus=False, settle_ms=0.0))
    summary = acq.run()
    check("the scan runs without autofocus", summary.n_images == len(tiles_all),
          f"{summary.n_images}")
    check("and never called autofocus", scope.af_calls == 0, str(scope.af_calls))

    print("\n== recovery lands on the tissue, not the coverslip ==")
    # With fine focus on, the height a failure falls back to should be the
    # refined one, not the raw autofocus height above the tissue.
    class GlassScope(Scope):
        def autofocus_once(self, timeout, scan=False, **kw):
            self.af_calls += 1
            if self.tile in self.fails:
                return (False, "Limit Error (FE)")
            self.z = SURFACE_Z + 14.0        # the coverslip, above the section
            return (True, "in range, in focus")

    scope = GlassScope(fails={"r000_c001"})
    acq = make(scope, Camera(scope), tmp, fine_focus=True,
               fine_focus_span_um=120.0, fine_focus_steps=11,
               fine_focus_exposure_us=150_000.0)
    summary = acq.run()
    by_tile = {r["tile"]: r for r in acq.records}
    failed = by_tile["r000_c001"]
    check("the failed tile fell back to a refined height",
          abs(failed["actual_z_um"] - SURFACE_Z) < 8.0,
          f"{failed['actual_z_um']:.1f} vs tissue at {SURFACE_Z}, "
          f"glass at {SURFACE_Z + 14.0}")

with tempfile.TemporaryDirectory() as tmp:
    print("\n== the start-focus hint replaces the slow first seed ==")
    # The image seed sweeps from the CURRENT height; parked 511 um away it
    # escalates or falls into the laser ladder (tens of seconds live). With
    # the remembered plane passed in, the axis moves there first and the one
    # short sweep is the whole seed.

    class TrackingScope(Scope):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.moves = []

        def move_focus(self, z, wait=True):
            self.moves.append(float(z))
            super().move_focus(z, wait)

    scope = TrackingScope(start_z=PARKED_Z)
    acq = make(scope, Camera(scope), tmp, fine_focus=True, adaptive_focus=True,
               laser_af_mode="seed", fine_focus_span_um=120.0,
               fine_focus_steps=11, fine_focus_exposure_us=150_000.0,
               start_focus_hint_um=SURFACE_Z + 8.0)
    summary = acq.run()
    check("the axis went to the remembered plane before sweeping",
          any(abs(m - (SURFACE_Z + 8.0)) < 0.1 for m in scope.moves[:3]),
          str([f"{m:.1f}" for m in scope.moves[:3]]))
    check("the image seed succeeded - the laser never fired",
          scope.af_calls == 0, f"{scope.af_calls} laser call(s)")
    first = acq.records[0]
    check("and the first tile is focused on the tissue",
          abs(first["actual_z_um"] - SURFACE_Z) < 10.0,
          f"{first['actual_z_um']:.1f} vs {SURFACE_Z}")

with tempfile.TemporaryDirectory() as tmp:
    print("\n== the first field is not swept twice ==")
    # 2026-08-23 17:52: the image seed swept r000_c000 and moved -26.8 um,
    # then r000_c000's own [learn] sweep ran at the same XY from the same
    # height and moved -2.5 um - a second full pass, four seconds, to
    # re-measure a peak already in hand.

    class CountingCam(Camera):
        def __init__(self, scope):
            super().__init__(scope)
            self.grabs = 0

        def grab(self, timeout_ms=0):
            self.grabs += 1
            return super().grab(timeout_ms)

    scope = Scope(start_z=SURFACE_Z + 30.0)
    cam = CountingCam(scope)
    acq = make(scope, cam, tmp, fine_focus=True, adaptive_focus=True,
               laser_af_mode="seed", fine_focus_span_um=120.0,
               fine_focus_steps=11, fine_focus_exposure_us=150_000.0,
               start_focus_hint_um=SURFACE_Z)
    summary = acq.run()
    first = acq.records[0]
    check("the first tile is recorded as seeded, not re-swept",
          first.get("fine_focus_mode") == "seeded",
          str(first.get("fine_focus_mode")))
    check("it is focused on the tissue",
          abs(first["actual_z_um"] - SURFACE_Z) < 10.0,
          f"{first['actual_z_um']:.1f} vs {SURFACE_Z}")
    check("and the whole run still completed", summary.n_images > 0,
          str(summary.n_images))
    # Only the first field may claim the seed; the rest sweep as usual.
    check("later fields are not marked seeded",
          all(r.get("fine_focus_mode") != "seeded" for r in acq.records[1:]),
          str([r.get("fine_focus_mode") for r in acq.records[:4]]))

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All first-tile focus checks passed.")
