"""Exercise the full scan loop with fake hardware - no stage, no camera.

Validates the parts that only run during a real acquisition: the loop order,
per-image metadata, records.jsonl, TileConfiguration output and acquisition.json.

    python tests/test_acquisition.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fathomscan.acquisition import Acquisition, ScanConfig  # noqa: E402
from fathomscan.camera import CameraInfo  # noqa: E402
from fathomscan.hardware import ChannelSpec, ScopeInfo  # noqa: E402

FAILURES = []


def check(label, condition, detail=""):
    print(f"  {'PASS' if condition else 'FAIL'}  {label}" + (f"  {detail}" if not condition else ""))
    if not condition:
        FAILURES.append(label)


class FakeScope:
    def __init__(self):
        self.info = ScopeInfo(devices=["addr 1: X-JOY3 (SN 152199)"], n_filters=6,
                              led_channels=[1, 2, 3], autofocus=True)
        self.x = self.y = 0.0
        self.calls = []
        self.leds_on = 0

    def enable_laser(self, on=True):
        self.calls.append(("laser", on))

    def move_xy(self, x, y, wait=True):
        self.x, self.y = x, y
        self.calls.append(("move", round(x, 3), round(y, 3)))

    def autofocus_once(self, timeout_ms=10_000, scan=False, **kw):
        self.calls.append(("autofocus",))
        return (True, "in range")

    def position_um(self):
        # Pretend the stage lands 0.4 um short, so the sidecar must record the
        # ACTUAL position rather than the requested one.
        return (self.x + 0.4, self.y - 0.4, 100.0)

    def select_channel(self, spec):
        self.leds_on += 1
        self.calls.append(("channel", spec.name))

    def channel_off(self, spec):
        self.leds_on -= 1

    def all_leds_off(self):
        self.calls.append(("all_off",))

    def trigger_camera(self, pulse_ms):
        self.calls.append(("trigger", pulse_ms))


class FakeCamera:
    def __init__(self):
        self.info = CameraInfo(model="FakeCam", serial="0", width=64, height=48,
                               pixel_format="Mono16")
        self.exposures = []
        self.grabs = 0

    def configure(self, **kw):
        self.config = kw
        return self.info

    def start(self):
        self.started = True

    def stop(self):
        self.started = False

    def set_exposure(self, us):
        self.exposures.append(us)

    def grab(self, timeout_ms=10_000):
        self.grabs += 1
        return np.full((48, 64), self.grabs, dtype=np.uint16)


channels = [
    ChannelSpec("385", 1, 1, 0.1, 50_000),
    ChannelSpec("473", 2, 2, 0.1, 30_000),
    ChannelSpec("568", 3, 3, 0.1, 30_000),
]

with tempfile.TemporaryDirectory() as td:
    scope, cam = FakeScope(), FakeCamera()
    cfg = ScanConfig(
        corner_a=(1000.0, 2000.0),
        corner_b=(2200.0, 2900.0),
        fov_um=(1516.0, 1110.0),
        channels=channels,
        output_dir=Path(td),
        min_overlap=0.20,
        autofocus=True,
        settle_ms=0,
    )
    acq = Acquisition(scope, cam, cfg)
    print(f"grid: {acq.grid.summary()}")
    summary = acq.run()
    print(f"summary: {summary.describe()}\n")

    out = summary.output_dir
    n_tiles, n_ch = len(acq.grid), len(channels)

    print("== counts ==")
    check("one image per tile per channel", summary.n_images == n_tiles * n_ch,
          f"{summary.n_images} vs {n_tiles * n_ch}")
    check("camera grabbed exactly that many", cam.grabs == n_tiles * n_ch, f"{cam.grabs}")
    check("no failures", not summary.failures, str(summary.failures))
    check("not aborted", not summary.aborted)
    check("all LEDs released", scope.leds_on == 0, f"{scope.leds_on} still on")

    print("\n== loop order: seed focus first, then autofocus once per tile ==")
    # Nothing is saved until a focus height is known to work, so the run opens
    # with one probe - move, autofocus - before the grid. Without it a failure
    # at the first field has nothing to fall back to and the tile is saved at
    # whatever height the stage was parked at. See tests/test_first_tile_focus.py.
    seq = [c[0] for c in scope.calls if c[0] in ("move", "autofocus", "channel")]
    check("the run opens by seeding focus", seq[:2] == ["move", "autofocus"],
          str(seq[:2]))
    expected = (["move", "autofocus"] + ["channel"] * n_ch) * n_tiles
    check("then move -> autofocus -> channels per tile", seq[2:] == expected,
          f"got {seq[2:10]}... expected {expected[:8]}...")
    af_count = sum(1 for c in scope.calls if c[0] == "autofocus")
    check("autofocus once per tile, plus the seed", af_count == n_tiles + 1,
          f"{af_count} vs {n_tiles + 1}")
    moves = [c for c in scope.calls if c[0] == "move"]
    check("one move per tile, plus the seed", len(moves) == n_tiles + 1,
          f"{len(moves)}")
    check("exposure set per channel", len(cam.exposures) == n_tiles * n_ch, f"{len(cam.exposures)}")
    check("exposures cycle 50k/30k/30k",
          cam.exposures[:3] == [50_000, 30_000, 30_000], f"{cam.exposures[:3]}")
    check("the scan never switches the laser on for the whole run",
          ("laser", True) not in scope.calls,
          "a run-long beam saturates the middle of every frame")
    check("laser explicitly left off at the end", ("laser", False) in scope.calls)

    print("\n== files ==")
    tifs = sorted(out.glob("*.tif"))
    check("tif per image", len(tifs) == n_tiles * n_ch, f"{len(tifs)}")
    check("filenames carry tile and channel",
          all(f.name.startswith("r") and "_ch" in f.name for f in tifs))
    jsonl = (out / "records.jsonl").read_text(encoding="utf-8").strip().splitlines()
    check("records.jsonl line per image", len(jsonl) == n_tiles * n_ch, f"{len(jsonl)}")

    print("\n== TileConfiguration ==")
    for ch in ("385", "473", "568"):
        p = out / f"TileConfiguration_ch{ch}.txt"
        check(f"TileConfiguration_ch{ch}.txt exists", p.exists())
        if p.exists():
            body = p.read_text(encoding="utf-8")
            entries = [ln for ln in body.splitlines() if ";" in ln]
            check(f"  ch{ch} has one entry per tile", len(entries) == n_tiles, f"{len(entries)}")
            check(f"  ch{ch} references its own files", f"_ch{ch}.tif" in body)

    print("\n== metadata ==")
    meta = json.loads((out / "acquisition.json").read_text(encoding="utf-8"))
    check("config recorded", meta["config"]["min_overlap"] == 0.20)
    check("grid recorded", meta["grid"]["n_tiles"] == n_tiles)
    check("camera info recorded", meta["camera"]["model"] == "FakeCam")
    check("devices recorded", "X-JOY3" in meta["devices"][0])
    check("per-image records", len(meta["records"]) == n_tiles * n_ch)
    check("pixel size computed", meta["pixel_size_um"]["x"] > 0)

    rec = meta["records"][0]
    check("record has actual position", "actual_x_um" in rec and "actual_y_um" in rec)
    check("actual differs from target (readback used, not the request)",
          abs(rec["actual_x_um"] - rec["target_x_um"]) > 0.3,
          f"{rec['actual_x_um']} vs {rec['target_x_um']}")
    check("autofocus status recorded", rec["autofocus_ok"] is True)
    check("channel provenance recorded",
          rec["led_channel"] == 1 and rec["filter_position"] == 1 and rec["channel"] == "385")

    print("\n== abort mid-scan ==")
    scope2, cam2 = FakeScope(), FakeCamera()
    cfg2 = ScanConfig(corner_a=(0.0, 0.0), corner_b=(9000.0, 9000.0), fov_um=(1516.0, 1110.0),
                      channels=channels, output_dir=Path(td), autofocus=False, settle_ms=0)
    acq2 = Acquisition(scope2, cam2, cfg2)
    stop_after = 5
    summary2 = acq2.run(should_abort=lambda: cam2.grabs >= stop_after)
    check("abort flagged", summary2.aborted)
    check("stopped promptly", summary2.n_images <= stop_after + len(channels),
          f"{summary2.n_images}")
    check("sidecars still written on abort", (summary2.output_dir / "acquisition.json").exists())
    check("LEDs off after abort", scope2.leds_on == 0, f"{scope2.leds_on}")


print("\n== an abort can never leak a binned sensor ==")
# 2026-08-21 23:38: an abort mid focus-sweep left the camera at bin 2. The
# NEXT scan's fresh _camera_binned flag said "unbinned" so nothing restored
# it - every tile saved at 2048x1500 - and live view failed on the state.
# run() now forces the configured binning at start and restores 1 on exit.
_bin_cam = FakeCamera()
_bin_cam.binning = 2                       # what a previous abort left behind
_bin_calls = []
_bin_cam.set_binning = lambda f: (_bin_calls.append(f),
                                  setattr(_bin_cam, "binning", f))
_bs = FakeScope()
_cfgb = ScanConfig(corner_a=(0.0, 0.0), corner_b=(1000.0, 0.0),
                   fov_um=(1200.0, 900.0),
                   channels=[ChannelSpec("385", 1, 1, 0.5, 1000.0)],
                   output_dir=Path(tempfile.mkdtemp()), autofocus=False,
                   fine_focus=False, settle_ms=0.0)
Acquisition(_bs, _bin_cam, _cfgb).run()
check("the configured binning is forced at scan start",
      _bin_calls and _bin_calls[0] == 1, str(_bin_calls[:3]))
check("and full frame is restored on the way out",
      _bin_calls and _bin_calls[-1] == 1 and _bin_cam.binning == 1,
      f"calls {_bin_calls} end state {_bin_cam.binning}")

print("== the sweep's binning flag must match the sensor from frame one ==")
# 2026-08-23: the imaging binning was applied BEFORE configure(), which resets
# the sensor to full frame - so in FAST mode (image_binning 2) the flag said
# "binned" while the hardware was not, the first focus sweep skipped its own
# set_binning, and the seed swept at full resolution: 143 ms per grab against
# 71 at bin 2, and a visibly longer LED pulse. Only the FIRST sweep, because
# the per-field restore put the sensor right afterwards.


class OrderCam(FakeCamera):
    """Models the real camera: configure() un-bins the sensor."""

    def __init__(self):
        super().__init__()
        self.binning = 1
        self.first_grab_binning = None

    def configure(self, **kw):
        self.binning = 1                    # _reset_to_full_sensor
        return super().configure(**kw)

    def set_binning(self, factor):
        self.binning = int(factor)

    def grab(self, timeout_ms=10_000):
        if self.first_grab_binning is None:
            self.first_grab_binning = self.binning
        return super().grab(timeout_ms)


for mode_name, image_binning in (("Full detail", 1), ("FAST", 2)):
    with tempfile.TemporaryDirectory() as td:
        cam = OrderCam()
        scope = FakeScope()
        cfg = ScanConfig(
            corner_a=(0.0, 0.0), corner_b=(100.0, 100.0), fov_um=(200.0, 150.0),
            channels=channels[:1], output_dir=Path(td), autofocus=False,
            fine_focus=False, image_binning=image_binning, settle_ms=0.0)
        acq = Acquisition(scope, cam, cfg)
        acq.run()
        check(f"{mode_name}: the flag agrees with the sensor after setup",
              acq._camera_binned == (cam.binning > 1),
              f"flag {acq._camera_binned}, sensor bin {cam.binning}")
        # The state that actually matters: what the sensor was at when the
        # very first frame was taken, not what it is after the run's restore.
        check(f"{mode_name}: the first frame was taken at the right binning",
              cam.first_grab_binning == image_binning,
              f"bin {cam.first_grab_binning}, wanted {image_binning}")

print("== the next field's move launches under this field's tail ==")
# The stage's work for a field ends with the last grab and the position
# readback; preview/report/writer need no stage. Issuing the next move there
# hides ~0.1 s of the measured 0.27 s travel per field. The recorded
# coordinates must come from BEFORE the launch, or the departing stage's
# position is written against the finished image.


class SplitScope(FakeScope):
    """A scope that can split command from wait, recording the order."""

    def __init__(self):
        super().__init__()
        self.log = []

    def move_xy(self, x, y, wait=True):
        self.log.append(("move", round(x, 1), round(y, 1), wait))
        self.x, self.y = x, y

    def wait_xy_idle(self):
        self.log.append(("wait",))

    def position_um(self):
        return (self.x, self.y, 100.0)


with tempfile.TemporaryDirectory() as td:
    scope = SplitScope()
    cam = FakeCamera()
    cfg = ScanConfig(
        corner_a=(0.0, 0.0), corner_b=(400.0, 100.0), fov_um=(200.0, 150.0),
        channels=channels[:2], output_dir=Path(td), autofocus=False,
        fine_focus=False, settle_ms=0.0)
    acq = Acquisition(scope, cam, cfg)
    acq.run()
    moves = [e for e in scope.log if e[0] == "move"]
    n_tiles = len({r["tile"] for r in acq.records})
    check("every move is fire-and-forget on a splitting scope",
          all(e[3] is False for e in moves), str(moves[:4]))
    check("each tile is moved to exactly once - no duplicate for prefetches",
          len(moves) == n_tiles, f"{len(moves)} moves for {n_tiles} tiles")
    by_tile = {}
    for r in acq.records:
        by_tile.setdefault(r["tile"], r)
    check("recorded coordinates are each tile's own, not the next one's",
          all(abs(r["actual_x_um"] - r["target_x_um"]) < 1e-6
              and abs(r["actual_y_um"] - r["target_y_um"]) < 1e-6
              for r in by_tile.values()),
          str([(r["tile"], r["actual_x_um"], r["target_x_um"])
               for r in by_tile.values()][:3]))

print("== a scope that can report arrival is waited on for ARRIVAL ==")
# The controller's idle comes 120-230 ms after the stage is on target, and
# the image is still 50 ms after arrival (hardware.Scope.wait_xy_arrived).


class ArriveScope(SplitScope):
    def wait_xy_arrived(self, x, y):
        self.log.append(("arrived", round(x, 1), round(y, 1)))


with tempfile.TemporaryDirectory() as td:
    scope = ArriveScope()
    cam = FakeCamera()
    cfg = ScanConfig(
        corner_a=(0.0, 0.0), corner_b=(400.0, 100.0), fov_um=(200.0, 150.0),
        channels=channels[:2], output_dir=Path(td), autofocus=False,
        fine_focus=False, settle_ms=0.0)
    acq = Acquisition(scope, cam, cfg)
    acq.run()
    arrivals = [e[1:] for e in scope.log if e[0] == "arrived"]
    want = [(round(t.x_um, 1), round(t.y_um, 1)) for t in acq.grid]
    check("each field waits for arrival at its OWN target", arrivals == want,
          f"{arrivals[:3]} vs {want[:3]}")
    check("and never for the controller's idle",
          not [e for e in scope.log if e[0] == "wait"])

print("== the lamp and the next move ride each frame's readout ==")
# Camera.grab(after_exposure=...): once a frame's exposure is over its lamp
# goes off unwaited and, after the field's last frame, the stage leaves -
# while the frame is still reading out. The next lamp is lit only as the
# camera's trigger hold-off ends (Acquisition._light).


class LitScope(ArriveScope):
    """Knows which lamps are lit, and whether each lamp-off was waited for."""

    def __init__(self, fail_on=None):
        super().__init__()
        self.lit = set()
        self.off_waits = []
        self.fail_on = fail_on

    def select_channel(self, spec):
        if spec.name == self.fail_on:
            self.fail_on = None                      # fail once
            raise ScopeError(f"{spec.name}: lamp would not light")
        self.lit.add(spec.name)
        self.log.append(("on", spec.name, time.perf_counter()))

    def channel_off(self, spec, wait=True):
        self.lit.discard(spec.name)
        self.off_waits.append(wait)
        self.log.append(("off", spec.name))

    def all_leds_off(self):
        self.lit.clear()
        self.log.append(("all_off",))


class HookCamera(FakeCamera):
    """Exposes under whatever is lit at the trigger, then runs the hook; keeps
    a trigger hold-off from each grab's end, as the real camera does."""

    HOLDOFF_S = 0.030

    def __init__(self, scope):
        super().__init__()
        self.scope = scope
        self.lit_at_exposure = []
        self.last_end = None

    def holdoff_remaining_s(self):
        if self.last_end is None:
            return 0.0
        return max(0.0, self.HOLDOFF_S - (time.perf_counter() - self.last_end))

    def grab(self, timeout_ms=10_000, after_exposure=None):
        time.sleep(self.holdoff_remaining_s())
        self.lit_at_exposure.append(frozenset(self.scope.lit))
        self.scope.log.append(("expose", time.perf_counter()))
        if after_exposure is not None:
            after_exposure()
        frame = super().grab(timeout_ms)
        self.last_end = time.perf_counter()
        self.scope.log.append(("fetched", self.last_end))
        return frame


import time  # noqa: E402

from fathomscan.hardware import ScopeError  # noqa: E402

with tempfile.TemporaryDirectory() as td:
    scope = LitScope()
    cam = HookCamera(scope)
    cfg = ScanConfig(
        corner_a=(0.0, 0.0), corner_b=(400.0, 100.0), fov_um=(200.0, 150.0),
        channels=channels, output_dir=Path(td), autofocus=False,
        fine_focus=False, settle_ms=0.0)
    acq = Acquisition(scope, cam, cfg)
    summary = acq.run()
    n_tiles = len(acq.grid)
    check("every frame was taken", summary.n_images == n_tiles * len(channels),
          f"{summary.n_images} of {n_tiles * len(channels)}")
    check("each frame exposed under its own lamp and no other",
          [set(s) for s in cam.lit_at_exposure]
          == [{r["channel"]} for r in acq.records],
          str([sorted(s) for s in cam.lit_at_exposure[:4]]))
    check("no lamp-off was waited for", scope.off_waits
          and not any(scope.off_waits), str(scope.off_waits[:6]))
    check("one lamp-on per frame, not one per frame plus a relight",
          sum(1 for e in scope.log if e[0] == "on") == n_tiles * len(channels))
    moves = [i for i, e in enumerate(scope.log) if e[0] == "move"]
    exposes = [i for i, e in enumerate(scope.log) if e[0] == "expose"]
    check("each field is moved to exactly once",
          len(moves) == n_tiles, f"{len(moves)} moves for {n_tiles} tiles")
    # The next field's move follows its predecessor's LAST exposure directly
    # (off, then move - inside that frame's readout), before anything else.
    after_last = [scope.log[exposes[(k + 1) * len(channels) - 1] + 1:
                            exposes[(k + 1) * len(channels) - 1] + 3]
                  for k in range(n_tiles - 1)]
    check("the stage leaves under the field's last readout",
          all(seq[0][0] == "off" and seq[1][0] == "move" for seq in after_last),
          str(after_last[:2]))
    by_tile = {}
    for r in acq.records:
        by_tile.setdefault(r["tile"], []).append(r)
    check("recorded coordinates are each field's own, not the next one's",
          all(abs(r["actual_x_um"] - r["target_x_um"]) < 1e-6
              for rs in by_tile.values() for r in rs))
    check("the frames are in channel order within each field",
          all([r["channel"] for r in rs] == [c.name for c in channels]
              for rs in by_tile.values()))
    # Within a field, each lamp comes on no sooner than the hold-off since
    # the previous frame allows, less its own round trip and its lead (plus
    # slack) - and every exposure gets at least that lead.
    early, short = [], []
    fetched = lit_at = None
    for e in scope.log:
        if e[0] == "fetched":
            fetched = e[1]
        elif e[0] == "move":
            fetched = None                  # a new field: nothing to pace
        elif e[0] == "on":
            lit_at = e[2]
            if fetched is not None:
                gap = e[2] - fetched
                if gap < (HookCamera.HOLDOFF_S - Acquisition.LAMP_ON_S
                          - Acquisition.LAMP_LEAD_S - 0.004):
                    early.append(round(1000 * gap, 1))
        elif e[0] == "expose" and lit_at is not None:
            if e[1] - lit_at < Acquisition.LAMP_LEAD_S - 0.0005:
                short.append(round(1000 * (e[1] - lit_at), 2))
    check("each lamp waits out the trigger hold-off dark", not early,
          f"lit {early[:4]} ms after the previous frame")
    check("every exposure is lit at least the lamp lead ahead", not short,
          f"exposed {short[:4]} ms after its lamp came on")

with tempfile.TemporaryDirectory() as td:
    # A lamp that will not light costs its own frame and no other.
    scope = LitScope(fail_on="473")
    cam = HookCamera(scope)
    cfg = ScanConfig(
        corner_a=(0.0, 0.0), corner_b=(100.0, 100.0), fov_um=(200.0, 150.0),
        channels=channels, output_dir=Path(td), autofocus=False,
        fine_focus=False, settle_ms=0.0)
    acq = Acquisition(scope, cam, cfg)
    summary = acq.run()
    want = [c.name for c in channels] * len(acq.grid)
    want.remove("473")
    check("a lamp that fails costs only its own frame",
          [r["channel"] for r in acq.records] == want
          and len(summary.failures) == 1 and "473" in summary.failures[0],
          f"{[r['channel'] for r in acq.records]} {summary.failures}")
    check("and every frame taken exposed under its own lamp",
          [set(s) for s in cam.lit_at_exposure]
          == [{r["channel"]} for r in acq.records],
          str([sorted(s) for s in cam.lit_at_exposure]))

print("== a focus sweep pulses its lamp inside time it waits anyway ==")
# Dark through every focus move; lit only once the move's lead has run out;
# off unwaited as each exposure ends. (Held on through a sweep, the lamp
# biased verify sweeps toward their start - Acquisition._fine_focus.)
from fathomscan.finefocus import LEAD_S as FOCUS_LEAD_S  # noqa: E402


class FocusLitScope(LitScope):
    def __init__(self):
        super().__init__()
        self.z = 100.0

    def move_focus(self, z, wait=True):
        self.z = float(z)
        self.log.append(("focus", frozenset(self.lit), time.perf_counter()))

    def position_um(self):
        return (self.x, self.y, self.z)


with tempfile.TemporaryDirectory() as td:
    scope = FocusLitScope()
    cam = HookCamera(scope)
    cfg = ScanConfig(
        corner_a=(0.0, 0.0), corner_b=(100.0, 100.0), fov_um=(200.0, 150.0),
        channels=channels[:1], output_dir=Path(td), autofocus=False,
        fine_focus=True, fine_focus_steps=5, fine_focus_span_um=60.0,
        adaptive_focus=False, settle_ms=0.0)
    acq = Acquisition(scope, cam, cfg)
    acq.run()
    lit_moves = [e for e in scope.log if e[0] == "focus" and e[1]]
    check("no focus move with a lamp lit", not lit_moves, str(lit_moves[:3]))
    early = []
    moved = None
    for e in scope.log:
        if e[0] == "focus":
            moved = e[2]
        elif e[0] == "on" and moved is not None:
            if e[2] - moved < FOCUS_LEAD_S - Acquisition.LAMP_ON_S - 0.004:
                early.append(round(1000 * (e[2] - moved), 1))
            moved = None
    check("each sweep lamp comes on only as the move's lead runs out", not early,
          f"lit {early[:4]} ms after its move")
    sweep_frames = len(cam.lit_at_exposure) - len(acq.records)
    check("the sweep ran", sweep_frames >= 5, f"{sweep_frames} sweep frames")
    check("one pulse per frame, each switched off unwaited",
          sum(1 for e in scope.log if e[0] == "on") == len(cam.lit_at_exposure)
          and scope.off_waits and not any(scope.off_waits[:-1]),
          f"{sum(1 for e in scope.log if e[0] == 'on')} pulses, "
          f"{len(cam.lit_at_exposure)} frames, waits {scope.off_waits[:6]}")

print("== FAST mode never pays the per-field unbin ==")
# When the imaging and focus binnings are the same (FAST: both 2), restoring
# after the sweep is a no-op that still costs a full acquisition stop/start -
# a measured 0.08 s on every field of the 2026-08-23 runs.


class BinCountCam(OrderCam):
    def __init__(self):
        super().__init__()
        self.bin_calls = 0

    def set_binning(self, factor):
        self.bin_calls += 1
        super().set_binning(factor)


class SweepScope(FakeScope):
    """FakeScope plus the focus axis the fine-focus sweep drives."""

    def __init__(self):
        super().__init__()
        self.z = 100.0

    def move_focus(self, z, wait=True):
        self.z = float(z)

    def position_um(self):
        return (self.x, self.y, self.z)

    def select_channel(self, spec):
        pass

    def channel_off(self, spec):
        pass


for mode_name, image_binning, cap in (("FAST", 2, 1), ("Full detail", 1, 99)):
    with tempfile.TemporaryDirectory() as td:
        cam = BinCountCam()
        scope = SweepScope()
        cfg = ScanConfig(
            corner_a=(0.0, 0.0), corner_b=(400.0, 100.0), fov_um=(200.0, 150.0),
            channels=channels[:1], output_dir=Path(td), autofocus=False,
            fine_focus=True, fine_focus_steps=5, fine_focus_span_um=60.0,
            adaptive_focus=False, image_binning=image_binning, settle_ms=0.0)
        acq = Acquisition(scope, cam, cfg)
        acq.run()
        n_tiles = len({r["tile"] for r in acq.records}) or 1
        if mode_name == "FAST":
            # Two calls total: the setup and the end-of-run restore to full
            # frame (the abort-leak guard). Nothing per field.
            check("FAST: binning is touched at setup and teardown only",
                  cam.bin_calls == 2, f"{cam.bin_calls} calls")
        else:
            check("Full detail: the per-field bin/unbin pair still runs",
                  cam.bin_calls >= 2 + 2 * n_tiles,
                  f"{cam.bin_calls} calls for {n_tiles} tiles")

print("== the preview cannot block or break the run ==")
with tempfile.TemporaryDirectory() as td:
    shown = []

    def bad_preview(record, frame):
        shown.append(record["tile"])
        raise RuntimeError("display blew up")

    scope = FakeScope()
    cam = FakeCamera()
    cfg = ScanConfig(
        corner_a=(0.0, 0.0), corner_b=(400.0, 100.0), fov_um=(200.0, 150.0),
        channels=channels[:1], output_dir=Path(td), autofocus=False,
        fine_focus=False, settle_ms=0.0)
    acq = Acquisition(scope, cam, cfg)
    summary = acq.run(on_image=bad_preview)
    check("every image still reached the preview callback",
          len(shown) == summary.n_images, f"{len(shown)} vs {summary.n_images}")
    check("a raising preview cost the run nothing",
          summary.n_images > 0 and not summary.failures,
          str(summary.failures[:2]))

print("== the measured pixel scale reaches TileConfiguration ==")
# 2026-08-23: fov_scale (0.9843) had been applied in the live mosaic since
# the 21st, but TileConfiguration, the TIFF resolution tags and
# pixel_size_um were all written at NOMINAL scale - so the stitcher placed
# every pair ~1.6% of a step too close, and every seam ghosted by +37/-31 um
# in both imaging modes. Applying the scale offline collapsed the measured
# ghost to 0-2 um. The scale must reach the FILES, not just the preview.
import re as _re

with tempfile.TemporaryDirectory() as td:
    scope, cam = FakeScope(), FakeCamera()
    cfg = ScanConfig(
        corner_a=(0.0, 0.0), corner_b=(2000.0, 100.0), fov_um=(1516.0, 1110.0),
        channels=channels[:1], output_dir=Path(td), autofocus=False,
        min_overlap=0.2, settle_ms=0.0,
        pixel_scale_x=0.9843, pixel_scale_y=0.9843 * 0.99848)
    acq = Acquisition(scope, cam, cfg)
    summary = acq.run()
    out = summary.output_dir
    meta = json.loads((out / "acquisition.json").read_text(encoding="utf-8"))
    nominal_x = 1516.0 / 64.0                 # fov / fake sensor width
    check("pixel_size_um carries the measured scale",
          abs(meta["pixel_size_um"]["x"] - nominal_x * 0.9843) < 1e-6,
          f"{meta['pixel_size_um']['x']:.5f} vs nominal {nominal_x:.5f}")
    body = (out / "TileConfiguration_ch385.txt").read_text(encoding="utf-8")
    xs = [float(m.group(1)) for m in
          _re.finditer(r"; ; \(([-0-9.]+), [-0-9.]+\)", body)]
    xs = sorted(set(round(x, 2) for x in xs))
    step_um = meta["grid"]["step_x_um"] if "step_x_um" in str(meta.get(
        "grid", {})) else None
    if len(xs) >= 2:
        spacing_px = xs[1] - xs[0]
        expect_px = (meta["records"][1]["actual_x_um"]
                     - meta["records"][0]["actual_x_um"]) / (nominal_x * 0.9843)
        check("tile spacing in the file uses the SCALED pixel size",
              abs(abs(spacing_px) - abs(expect_px)) < 0.51,
              f"{spacing_px:.2f} px vs expected {expect_px:.2f}")
    else:
        check("tile spacing in the file uses the SCALED pixel size", False,
              f"only {len(xs)} distinct x positions")

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All acquisition checks passed.")
