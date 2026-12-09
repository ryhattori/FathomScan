"""Two speed paths of a field's focus, pinned so they stay cheap and stay right.

1. A verify sweep's decision waits on its scoring tables, not on specimen
   checks: once a frame has shown specimen, later frames are not checked, and
   the table goes on the worker ahead of any check. On 2026-10-03 the check
   (~32 ms a frame) sat ahead of the last table and held each verify's move to
   its peak back by most of 44 ms.
2. A field whose focus was pre-positioned at its predicted height during the
   stage's travel starts its sweep there, without sending the move again and
   reading the axis back (~23 ms a field).

    python tests/test_speed_paths.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from synthetic import blurred_field  # noqa: E402
import fathomscan.finefocus as ff  # noqa: E402
from fathomscan import waits  # noqa: E402

FAILURES = []


from _timing import timed_check  # noqa: E402  - wall-clock checks: not failed on a CI runner


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


print("== 1. a verify sweep does not wait on checks it no longer needs ==")
BEST = 100.0
state = {"z": BEST + 4.0}
calls = []
_smooth = ff.specimen_smoothness


def slow_smoothness(frame, *a, **k):
    calls.append(time.perf_counter())
    time.sleep(0.03)                          # a check's cost on a binned frame
    return _smooth(frame, *a, **k)


def move(z):
    state["z"] = float(z)


def grab():
    waits.sleep(0.06)                         # a focus frame's move, lamp and grab
    return blurred_field(state["z"], BEST, size=192, seed=2)


def timed_sweep(check_s):
    """One verify sweep from 4 um off the peak; checks costing check_s each."""
    def smoothness(frame, *a, **k):
        calls.append(time.perf_counter())
        waits.sleep(check_s)
        return _smooth(frame, *a, **k)
    ff.specimen_smoothness = smoothness
    try:
        state["z"] = BEST + 4.0
        t0 = time.perf_counter()
        r = ff.sweep_lazy(move=move, grab=grab, centre_z=BEST + 4.0, settle_s=0.0,
                          move_nowait=move, lead_s=0.0)
        return r, time.perf_counter() - t0
    finally:
        ff.specimen_smoothness = _smooth


timed_sweep(0.0)                              # warm-up
fast_s = float(np.median([timed_sweep(0.0)[1] for _ in range(3)]))
slow = []
for _ in range(3):
    calls.clear()
    slow.append(timed_sweep(0.03))            # a check's cost on a binned frame
res, took = slow[-1][0], float(np.median([t for _r, t in slow]))
check("the sweep still finds the peak", res.moved and abs(res.best_z - BEST) < 5.0,
      f"{res.best_z:.1f} vs {BEST} ({res.detail})")
check("only the frames before specimen was seen were checked",
      len(calls) < len(res.zs), f"{len(calls)} checks for {len(res.zs)} frames")
timed_check(check, "and 30-ms checks add almost nothing to the sweep",
      took - fast_s < 0.02, f"{took:.3f} s against {fast_s:.3f} s with instant checks")

print("\n== 2. a pre-positioned field starts its sweep without moving again ==")
from fathomscan.acquisition import Acquisition, ScanConfig  # noqa: E402
from fathomscan.camera import CameraInfo  # noqa: E402
from fathomscan.hardware import ChannelSpec, ScopeInfo  # noqa: E402


class Scope:
    def __init__(self):
        self.info = ScopeInfo(devices=["fake"], n_filters=6, led_channels=[1],
                              autofocus=False, focus_limits_um=(0.0, 50_000.0))
        self.x = self.y = 0.0
        self.z = 1000.0
        self.log = []

    def move_xy(self, x, y, wait=True):
        self.x, self.y = x, y
        self.log.append(("xy", x, y))

    def move_focus(self, z, wait=True):
        self.z = float(z)
        self.log.append(("z", round(float(z), 3)))
        return float(z)

    def wait_focus_arrived(self, timeout_s=3.0):
        self.log.append(("arrived",))

    def wait_xy_arrived(self, x, y, timeout_s=3.0):
        pass

    def position_um(self):
        return (self.x, self.y, self.z)

    def select_channel(self, spec, settle=True):
        pass

    def channel_off(self, spec, wait=True):
        pass

    def all_leds_off(self):
        pass


class Camera:
    info = CameraInfo(model="FakeCam", serial="0", width=96, height=96, pixel_format="Mono16")

    def __init__(self, scope):
        self.scope = scope

    def configure(self, **kw):
        return self.info

    def start(self):
        pass

    def stop(self):
        pass

    def set_exposure(self, us):
        pass

    def set_binning(self, factor):
        pass

    def grab(self, timeout_ms=0):
        self.scope.log.append(("grab", round(self.scope.z, 3)))
        return blurred_field(self.scope.z, 1000.0, size=96, seed=3)


scope = Scope()
cfg = ScanConfig(corner_a=(0.0, 0.0), corner_b=(1.0, 1.0), fov_um=(2826.24, 2070.0),
                 channels=[ChannelSpec("385", 1, 1, 0.5, 10_000)], output_dir=Path("."),
                 settle_ms=0.0, fine_focus=True, adaptive_focus=True, autofocus=False)
acq = Acquisition(scope, Camera(scope), cfg)
acq._camera_binned, acq._focus_modes, acq.timing = False, {}, {}         # set up by run()
acq._adaptive = ff_model = __import__("fathomscan.adaptivefocus", fromlist=["AdaptiveFocus"]).AdaptiveFocus(
    cfg.fine_focus_span_um, cfg.fine_focus_steps, tol_um=cfg.adaptive_tol_um)
for i, (x, z) in enumerate(((0.0, 1000.0), (3000.0, 1000.5), (6000.0, 1001.0))):
    ff_model.observe(x, 0.0, z)
tile = type("T", (), {"index": "r000_c003", "x_um": 9000.0, "y_um": 0.0})()
target = ff_model.predict(tile.x_um, tile.y_um)
plan = ff_model.plan(tile.x_um, tile.y_um)
acq._prepos = (tile.index, 1001.0, float(target))       # sent during the travel
scope.z = float(target)
scope.log.clear()
acq._adaptive_fine_focus(tile)
first_grab = next(i for i, e in enumerate(scope.log) if e[0] == "grab")
before = scope.log[:first_grab]
check("no move or read-back before the sweep's first frame",
      not any(e[0] in ("z", "arrived") for e in before), str(before))
check("and that frame is at the predicted height",
      abs(scope.log[first_grab][1] - target) < 1e-3, f"{scope.log[first_grab]} vs {target:.3f}")

scope.log.clear()
target = ff_model.predict(tile.x_um, tile.y_um)           # after the sweep above taught it
acq._prepos = (tile.index, 1001.0, float(target) + 7.0)  # sent before the prediction moved
scope.z = float(target) + 7.0
acq._adaptive_fine_focus(tile)
first_grab = next(i for i, e in enumerate(scope.log) if e[0] == "grab")
check("a field pre-positioned somewhere else is moved to its prediction first",
      ("z", round(float(target), 3)) in scope.log[:first_grab], f"{scope.log[:first_grab]} vs {target:.3f}")

print("\n== 3. a trusted field pre-positioned at its height is not sent there again ==")
from fathomscan.adaptivefocus import FocusPlan  # noqa: E402
target = ff_model.predict(tile.x_um, tile.y_um)
ff_model.plan = lambda x, y, t=float(target): FocusPlan("trust", t, 0.0, 0, True)
acq._prepos = (tile.index, 1001.0, float(target))
scope.log.clear()
shift, detail, mode, anchored = acq._adaptive_fine_focus(tile)
check("trusted, no focus command (12 ms a field)", mode == "trust" and not any(e[0] == "z" for e in scope.log),
      str(scope.log))
acq._prepos = (tile.index, 1001.0, float(target) + 3.0)
scope.log.clear()
acq._adaptive_fine_focus(tile)
check("pre-positioned elsewhere: sent to its height", ("z", round(float(target), 3)) in scope.log, str(scope.log))

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All speed-path checks passed.")
