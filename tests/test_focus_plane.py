"""Focus-plane fitting and its use during a scan. No hardware.

    python tests/test_focus_plane.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fathomscan.acquisition import Acquisition, ScanConfig  # noqa: E402
from fathomscan.camera import CameraInfo  # noqa: E402
from fathomscan.focus import fit_plane, plane_from_tuple  # noqa: E402
from fathomscan.hardware import ChannelSpec, ScopeInfo  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


print("== exact fit through three points ==")
plane = fit_plane([(0.0, 0.0, 100.0), (1000.0, 0.0, 110.0), (0.0, 1000.0, 90.0)])
check("z at first point", abs(plane.z_at(0, 0) - 100.0) < 1e-6)
check("z at second point", abs(plane.z_at(1000, 0) - 110.0) < 1e-6)
check("z at third point", abs(plane.z_at(0, 1000) - 90.0) < 1e-6)
check("interpolates the middle", abs(plane.z_at(500, 500) - 100.0) < 1e-6,
      f"{plane.z_at(500, 500)}")
check("residual is zero for an exact fit", plane.residual_um < 1e-6)
tx, ty = plane.tilt_um_per_mm()
check("tilt reported per mm", abs(tx - 10.0) < 1e-6 and abs(ty + 10.0) < 1e-6, f"{tx}, {ty}")

print("\n== more points are averaged, residual exposes a bad one ==")
good = [(0, 0, 100.0), (1000, 0, 110.0), (0, 1000, 90.0), (1000, 1000, 100.0)]
check("flat set has a small residual", fit_plane(good).residual_um < 1e-6)
bad = good + [(500.0, 500.0, 400.0)]      # focused on the wrong thing
check("an outlier shows up as a large residual", fit_plane(bad).residual_um > 100,
      f"{fit_plane(bad).residual_um:.1f}")

print("\n== rejects unusable input ==")
for label, pts in (
    ("fewer than three points", [(0, 0, 1.0), (1, 1, 2.0)]),
    ("collinear points", [(0, 0, 1.0), (100, 100, 2.0), (200, 200, 3.0)]),
):
    try:
        fit_plane(pts)
        check(label, False, "no exception")
    except ValueError as exc:
        check(label, True)

print("\n== the scan puts focus on the plane at every field ==")


class FakeScope:
    def __init__(self):
        self.info = ScopeInfo(devices=["fake"], n_filters=6, led_channels=[1], autofocus=False)
        self.x = self.y = 0.0
        self.z = 0.0
        self.focus_targets = []

    def enable_laser(self, on=True):
        pass

    def move_xy(self, x, y, wait=True):
        self.x, self.y = x, y

    def move_focus(self, z, wait=True):
        self.z = z
        self.focus_targets.append((round(self.x, 1), round(self.y, 1), round(z, 3)))

    def position_um(self):
        return (self.x, self.y, self.z)

    def select_channel(self, spec):
        pass

    def channel_off(self, spec):
        pass

    def all_leds_off(self):
        pass

    def trigger_camera(self, pulse_ms):
        pass


class FakeCamera:
    def __init__(self):
        self.info = CameraInfo(model="Fake", serial="0", width=64, height=48,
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


tilted = fit_plane([(0.0, 0.0, 20_000.0), (10_000.0, 0.0, 20_050.0), (0.0, 10_000.0, 19_980.0)])
with tempfile.TemporaryDirectory() as td:
    scope, cam = FakeScope(), FakeCamera()
    cfg = ScanConfig(
        corner_a=(0.0, 0.0), corner_b=(4000.0, 2000.0),
        fov_um=(1516.0, 1110.0),
        channels=[ChannelSpec("385", 1, 1, 0.1, 1000)],
        output_dir=Path(td), autofocus=False, settle_ms=0,
        focus_plane=tilted.to_tuple(),
    )
    acq = Acquisition(scope, cam, cfg)
    summary = acq.run()

    check("every tile captured", summary.n_images == len(acq.grid), f"{summary.n_images}")
    check("focus moved once per tile", len(scope.focus_targets) == len(acq.grid),
          f"{len(scope.focus_targets)}")
    worst = 0.0
    for tile in acq.grid:
        want = tilted.z_at(tile.x_um, tile.y_um)
        got = next(z for x, y, z in scope.focus_targets
                   if abs(x - tile.x_um) < 0.2 and abs(y - tile.y_um) < 0.2)
        worst = max(worst, abs(got - want))
    check("focus followed the plane at every tile", worst < 0.01, f"worst error {worst:.4f} um")
    check("focus really varied across the scan",
          max(z for _, _, z in scope.focus_targets)
          - min(z for _, _, z in scope.focus_targets) > 1.0)

print("\n== no plane configured means focus is left alone ==")
with tempfile.TemporaryDirectory() as td:
    scope, cam = FakeScope(), FakeCamera()
    cfg = ScanConfig(
        corner_a=(0.0, 0.0), corner_b=(2000.0, 0.0), fov_um=(1516.0, 1110.0),
        channels=[ChannelSpec("385", 1, 1, 0.1, 1000)],
        output_dir=Path(td), autofocus=False, settle_ms=0,
    )
    Acquisition(scope, cam, cfg).run()
    check("focus never touched", scope.focus_targets == [], str(scope.focus_targets))

check("plane_from_tuple round-trips", abs(
    plane_from_tuple(tilted.to_tuple()).z_at(5000, 5000) - tilted.z_at(5000, 5000)) < 1e-9)

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All focus-plane checks passed.")
