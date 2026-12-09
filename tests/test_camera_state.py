"""The camera must never inherit a shrunk sensor from whatever ran before it.

Binning and region-of-interest live in the CAMERA. They survive a disconnect,
a power cycle, and any other application that touched them. If one is left
shrunk, this app goes on acquiring a fraction of the sensor and nothing
downstream notices - the metadata still says Mono16, the sidecar still records
a pixel size computed from the configured field of view, and the images still
look like images. A whole run gets saved at a quarter resolution while every
file claims otherwise. That happened on 2026-08-20, so configure() now resets
the sensor every time rather than trusting what it finds.

    python tests/test_camera_state.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fathomscan.camera import Camera  # noqa: E402

FAILURES = []


def check(label, condition, detail=""):
    print(f"  {'PASS' if condition else 'FAIL'}  {label}"
          + (f"  {detail}" if not condition else ""))
    if not condition:
        FAILURES.append(label)


class Node:
    """Stands in for a PySpin node: a value, a maximum, and writability."""

    def __init__(self, value, maximum=None, writable=True):
        self.value = value
        self.maximum = maximum if maximum is not None else value
        self.writable = writable
        self.writes = 0

    def GetValue(self):
        return self.value

    def GetMax(self):
        return self.maximum

    def SetValue(self, v):
        if not self.writable:
            raise RuntimeError("node is not writable")
        self.value = v
        self.writes += 1


class FakeCam:
    """A camera left cropped and binned by something else."""

    def __init__(self, **over):
        self.BinningHorizontal = Node(4, 4)
        self.BinningVertical = Node(4, 4)
        self.OffsetX = Node(512, 4096)
        self.OffsetY = Node(376, 3000)
        self.Width = Node(1024, 4096)
        self.Height = Node(750, 3000)
        for k, v in over.items():
            setattr(self, k, v)


print("== a camera found in a shrunk state ==")

cam = FakeCam()
Camera._reset_to_full_sensor(cam)
check("binning goes back to 1",
      (cam.BinningHorizontal.value, cam.BinningVertical.value) == (1, 1),
      f"{cam.BinningHorizontal.value}x{cam.BinningVertical.value}")
check("the offsets go back to 0",
      (cam.OffsetX.value, cam.OffsetY.value) == (0, 0),
      f"{cam.OffsetX.value},{cam.OffsetY.value}")
check("width and height go to the full sensor",
      (cam.Width.value, cam.Height.value) == (4096, 3000),
      f"{cam.Width.value}x{cam.Height.value}")

# Order is not cosmetic: the maximum width depends on the binning in force, so
# binning must be reset first or the width is clamped to the binned maximum.
order = FakeCam()
seen = []
for name in ("BinningHorizontal", "Width"):
    node = getattr(order, name)
    original = node.SetValue

    def record(v, n=name, f=original):
        seen.append(n)
        f(v)
    node.SetValue = record
Camera._reset_to_full_sensor(order)
check("binning is reset BEFORE the width",
      seen.index("BinningHorizontal") < seen.index("Width"), str(seen))

print()
print("== it must not fall over on a camera that lacks these nodes ==")

bare = FakeCam()
del bare.BinningHorizontal
del bare.OffsetY
try:
    Camera._reset_to_full_sensor(bare)
    survived = True
except Exception as exc:  # noqa: BLE001
    survived = False
    print(f"        {type(exc).__name__}: {exc}")
check("a missing node is skipped rather than raising", survived)
check("and the nodes that do exist are still reset",
      bare.Width.value == 4096 and bare.OffsetX.value == 0,
      f"{bare.Width.value} {bare.OffsetX.value}")

locked = FakeCam(Width=Node(1024, 4096, writable=False))
try:
    Camera._reset_to_full_sensor(locked)
    survived = True
except Exception as exc:  # noqa: BLE001
    survived = False
    print(f"        {type(exc).__name__}: {exc}")
check("a read-only node is logged, not raised", survived)

print()
print("== a camera already correct is left alone ==")

good = FakeCam(BinningHorizontal=Node(1, 4), BinningVertical=Node(1, 4),
               OffsetX=Node(0, 4096), OffsetY=Node(0, 3000),
               Width=Node(4096, 4096), Height=Node(3000, 3000))
Camera._reset_to_full_sensor(good)
check("it still ends up at the full sensor",
      (good.Width.value, good.Height.value, good.BinningHorizontal.value)
      == (4096, 3000, 1))

print("\n== orientation is the app's, not the camera's ==")
# 2026-08-23: the PC was restarted, the camera lost power and came back from
# its boot user set ("Default": ReverseX/ReverseY both off), so left-right and
# top-bottom motion in the viewer swapped between sessions - while flip_x /
# flip_y and the measured rotation were still calibrated for the old
# orientation. Nothing in the app wrote those nodes, so nothing put them back.


class RevCam(FakeCam):
    def __init__(self, rx=False, ry=False, writable=True):
        super().__init__()
        self.ReverseX = Node(rx, writable=writable)
        self.ReverseY = Node(ry, writable=writable)


class FakeLock:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def rev_camera(cam):
    c = Camera.__new__(Camera)
    c._lock = FakeLock()
    c._acquiring = False
    c.info = type("I", (), {"reverse_x": False, "reverse_y": False})()
    c._require = lambda: cam
    return c


cam = RevCam(False, False)
c = rev_camera(cam)
check("a camera booted unreversed reports so", c.reverse() == (False, False))
check("and takes the orientation the app asks for",
      c.set_reverse(True, True) == (True, True))
check("which it recorded on the info", (c.info.reverse_x, c.info.reverse_y)
      == (True, True))
check("one write per node, not one per open",
      cam.ReverseX.writes == 1 and cam.ReverseY.writes == 1)

# Already right: no USB round trip at all.
cam = RevCam(True, False)
c = rev_camera(cam)
check("a matching orientation is left alone", c.set_reverse(True, False)
      == (True, False))
check("with no writes", cam.ReverseX.writes == 0 and cam.ReverseY.writes == 0)

# A camera that refuses must not be reported as having complied.
cam = RevCam(False, False, writable=False)
c = rev_camera(cam)
check("a refused write reports what the camera actually does",
      c.set_reverse(True, True) == (False, False))

# Cameras without the feature at all (not every model has it).
cam = FakeCam()
c = rev_camera(cam)
check("a camera with no Reverse nodes does not raise",
      c.set_reverse(True, True) == (False, False))

print("\n== the link throughput is the app's too ==")
# 2026-08-23: the camera booted with DeviceLinkThroughputLimit at 60 MB/s.
# A 24.6 MB frame then takes 410 ms to transmit, the camera reported
# AcquisitionResultingFrameRate 2.04, and with TriggerOverlap off a trigger
# arriving during readout is DROPPED - so every other focus grab waited out
# the full 15 s timeout. The scan crawled and every fine focus "failed".
# camera.SpinnakerError IS SpinnakerError when the SDK is
# installed, and a stand-in when it is not - so this exercises the same
# handlers on a machine without Teledyne FLIR's SDK, which is every machine
# that clones the repository and every CI runner.
from fathomscan.camera import (  # noqa: E402
    MIN_TRIGGER_INTERVAL_S, SpinnakerError,
)


class LinkCam(FakeCam):
    def __init__(self, limit=60_000_000, top=500_000_000, fps=2.04):
        super().__init__()
        self.DeviceLinkThroughputLimit = Node(limit, top)
        self.AcquisitionResultingFrameRate = Node(fps, fps)


def link_camera(cam):
    c = Camera.__new__(Camera)
    c._lock = FakeLock()
    c._acquiring = False
    c.info = type("I", (), {"reverse_x": False, "reverse_y": False})()
    c._require = lambda: cam
    return c


cam = LinkCam()
c = link_camera(cam)
c._open_the_link(cam)
check("a throttled link is opened to its maximum",
      cam.DeviceLinkThroughputLimit.value == 500_000_000,
      str(cam.DeviceLinkThroughputLimit.value))
check("and the trigger hold-off follows the camera's own frame rate",
      abs(c._min_trigger_interval_s - 1.05 / 2.04) < 1e-6,
      f"{c._min_trigger_interval_s:.3f}s")

cam = LinkCam(limit=500_000_000, fps=200.0)      # 1.05/fps = 5 ms, under the floor
c = link_camera(cam)
c._open_the_link(cam)
check("an already-open link is not rewritten",
      cam.DeviceLinkThroughputLimit.writes == 0)
check("and a fast camera keeps the floor",
      c._min_trigger_interval_s == MIN_TRIGGER_INTERVAL_S,
      f"{c._min_trigger_interval_s}")

print("\n== the hold-off follows the exposure, and is served in the dark ==")
# The hold-off is 1.05/frame_rate, and the frame rate is mostly a function of
# the exposure. Learned once at configure, a 300 ms imaging exposure's
# interval was still in force for 50 ms focus frames - and grab() serves that
# wait with the lamp already lit, so the user saw the first scan sweep pulse
# the LED far longer than the exposure (2026-08-23).


class ExpCam(LinkCam):
    def __init__(self, fps=3.0):
        super().__init__(limit=500_000_000, fps=fps)
        self.ExposureTime = Node(300_000.0, 1_000_000.0)

    def set_fps(self, fps):
        self.AcquisitionResultingFrameRate = Node(fps, fps)


cam = ExpCam(fps=3.0)                       # 300 ms exposure -> ~3 fps
c = link_camera(cam)
c._learn_trigger_interval(cam)
slow = c._min_trigger_interval_s
check("a long exposure earns a long hold-off", slow > 0.3, f"{slow:.3f}s")
cam.set_fps(12.5)                           # as a 50 ms focus frame allows
c._set_exposure_locked = None               # (real path needs PySpin nodes)
c._learn_trigger_interval(cam)
check("a short one re-learns a short hold-off",
      c._min_trigger_interval_s < 0.1, f"{c._min_trigger_interval_s:.3f}s")

# And the wait is available to callers BEFORE they light anything.
check("the camera exposes a public wait for callers that pulse a lamp",
      callable(getattr(Camera, "wait_until_triggerable", None)))

print("\n== confirmed trigger overlap leaves only the floor hold-off ==")
# The interval is measured from the previous grab END, and a grab returns
# only once its frame has ARRIVED - exposure and readout both over. With
# TriggerOverlap=ReadOut confirmed the camera is free from that instant, so
# only the settling floor remains. (A first cut kept 1.05 x exposure here,
# re-counting an exposure already finished: measured 131 ms of pure waiting
# between channels at a 125 ms exposure. Bench at the floor: 30/30 frames at
# the real 75/125/125 channel pattern, no drops, 0.469 s per field against
# 0.58 before.)
cam = ExpCam(fps=3.0)                       # 300 ms exposure -> ~3 fps
c = link_camera(cam)
c.info.exposure_us = 300_000.0
c._overlap_readout = True
c._learn_trigger_interval(cam)
check("with overlap only the floor remains, whatever the exposure",
      abs(c._min_trigger_interval_s - MIN_TRIGGER_INTERVAL_S) < 1e-6,
      f"{c._min_trigger_interval_s:.3f}s")
c._overlap_readout = False
c._learn_trigger_interval(cam)
check("without confirmed overlap the conservative 1.05/fps stands",
      abs(c._min_trigger_interval_s - 1.05 / 3.0) < 1e-6,
      f"{c._min_trigger_interval_s:.3f}s")

print("\n== a dropped trigger costs a retry, not the field ==")


class Img:
    def IsIncomplete(self):
        return False

    def GetImageStatus(self):
        return 0

    def GetNDArray(self):
        import numpy as np
        return np.zeros((4, 4), np.uint16)

    def Release(self):
        pass


class TriggerCam:
    """Answers every SECOND trigger, like a camera still reading out."""

    def __init__(self, fail_first=1):
        self.triggers = 0
        self.gets = 0
        self.fail_first = fail_first
        self.TriggerSoftware = type("T", (), {
            "Execute": lambda _self: None})()

    def GetNextImage(self, _timeout):
        self.gets += 1
        if self.gets <= self.fail_first:
            raise SpinnakerError("Failed waiting for EventData")
        return Img()


cam = TriggerCam(fail_first=1)
c = link_camera(cam)
c._acquiring = True
c._trigger_mode = "software"
c._min_trigger_interval_s = 0.0
got = c._grab_locked(50, True)
check("the frame still arrives after one dropped trigger", got.shape == (4, 4))
check("by asking the camera twice, not by failing", cam.gets == 2, str(cam.gets))

cam = TriggerCam(fail_first=99)
c = link_camera(cam)
c._acquiring = True
c._trigger_mode = "software"
c._min_trigger_interval_s = 0.0
try:
    c._grab_locked(50, True)
    check("a camera that never answers still reports", False, "no exception")
except Exception as exc:
    check("a camera that never answers still reports", "twice" in str(exc),
          str(exc)[:80])

print("\n== after_exposure runs between the exposure and the fetch ==")


class HookCam(TriggerCam):
    """Records the order of trigger, hook and fetch."""

    def __init__(self, fail_first=0):
        super().__init__(fail_first)
        self.events = []
        outer = self
        self.TriggerSoftware = type("T", (), {
            "Execute": lambda _self: outer.events.append(
                ("trigger", time.perf_counter()))})()

    def GetNextImage(self, _timeout):
        self.events.append(("fetch", time.perf_counter()))
        return super().GetNextImage(_timeout)


def hook_camera(cam, exposure_us=20_000.0):
    c = link_camera(cam)
    c._acquiring = True
    c._trigger_mode = "software"
    c._min_trigger_interval_s = 0.0
    c.info.exposure_us = exposure_us
    return c


import time  # noqa: E402

from fathomscan.camera import EXPOSURE_END_MARGIN_S  # noqa: E402

cam = HookCam()
c = hook_camera(cam)
got = c._grab_locked(50, True, after_exposure=lambda: cam.events.append(
    ("hook", time.perf_counter())))
kinds = [e[0] for e in cam.events]
check("trigger, then the hook, then the fetch", kinds == ["trigger", "hook", "fetch"],
      str(kinds))
waited = cam.events[1][1] - cam.events[0][1]
check("the hook waits out the exposure and the margin",
      waited >= 0.020 + EXPOSURE_END_MARGIN_S - 0.0005, f"{1000 * waited:.1f} ms")
check("and the frame comes back", got.shape == (4, 4))

cam = HookCam()
c = hook_camera(cam, exposure_us=1000.0)


def failing_hook():
    raise RuntimeError("lamp controller gone")


try:
    c._grab_locked(50, True, after_exposure=failing_hook)
    check("a failing hook is reported", False, "no exception")
except RuntimeError as exc:
    check("a failing hook is reported", "lamp controller" in str(exc), str(exc))
check("...only after its frame was fetched - never left for the next grab",
      cam.gets == 1, str(cam.gets))

cam = HookCam(fail_first=1)
c = hook_camera(cam, exposure_us=1000.0)
try:
    c._grab_locked(50, True, after_exposure=lambda: None)
    check("a lost frame after the hook is reported", False, "no exception")
except Exception as exc:
    check("a lost frame after the hook is reported", "not re-triggered" in str(exc),
          str(exc)[:80])
check("...without a second trigger under the next channel's lamp",
      [e[0] for e in cam.events].count("trigger") == 1, str(cam.events))

print("\n== what is left of the hold-off can be asked ==")
cam = HookCam()
c = hook_camera(cam, exposure_us=1000.0)
c._last_grab_end = None
check("nothing is owed before the first grab", c.holdoff_remaining_s() == 0.0)
c._min_trigger_interval_s = 0.025
c._grab_locked(50, True)
left = c.holdoff_remaining_s()
check("a grab just ended owes about the whole interval", 0.015 < left <= 0.025,
      f"{1000 * left:.1f} ms")
time.sleep(0.03)
check("and nothing once it has passed", c.holdoff_remaining_s() == 0.0)

print("\n== the camera is made linear: gamma off, 12-bit ADC ==")
# The factory Default user set runs a 0.8 gamma over a 10-bit ADC, and
# nothing used to change it - every image before 2026-09-30 was nonlinear.
from fathomscan.camera import ADC_BIT_DEPTH  # noqa: E402


class Entry:
    def __init__(self, name, value):
        self.name, self.value = name, value

    def GetValue(self):
        return self.value

    def GetSymbolic(self):
        return self.name


class EnumNode:
    """An enumeration node: entries by name, the current one by value."""

    def __init__(self, names, current, writable=True):
        self.entries = {n: Entry(n, i) for i, n in enumerate(names)}
        self.value = self.entries[current].value
        self.writable = writable
        self.writes = 0

    def GetEntryByName(self, name):
        return self.entries.get(name)

    def GetIntValue(self):
        return self.value

    def SetIntValue(self, v):
        if not self.writable:
            raise RuntimeError("node is not writable")
        self.value = v
        self.writes += 1

    def GetCurrentEntry(self):
        return next(e for e in self.entries.values() if e.value == self.value)


cam = FakeCam(GammaEnable=Node(True), AdcBitDepth=EnumNode(["Bit10", "Bit12"], "Bit10"))
c = link_camera(cam)
c._linear_output(cam)
check("gamma is switched off", cam.GammaEnable.value is False, str(cam.GammaEnable.value))
check("the ADC is set to the linear depth",
      Camera._enum_symbol(cam.AdcBitDepth) == ADC_BIT_DEPTH == "Bit12",
      Camera._enum_symbol(cam.AdcBitDepth))
c._linear_output(cam)
check("a camera already linear is left alone",
      cam.GammaEnable.writes == 1 and cam.AdcBitDepth.writes == 1,
      f"{cam.GammaEnable.writes} gamma, {cam.AdcBitDepth.writes} ADC writes")

cam = FakeCam(AdcBitDepth=EnumNode(["Bit8", "Bit10"], "Bit10"))
c = link_camera(cam)
c._linear_output(cam)
check("a camera without the depth, or the gamma node, is left as it is",
      Camera._enum_symbol(cam.AdcBitDepth) == "Bit10" and cam.AdcBitDepth.writes == 0)

cam = FakeCam(GammaEnable=Node(True, writable=False),
              AdcBitDepth=EnumNode(["Bit10", "Bit12"], "Bit10", writable=False))
c = link_camera(cam)
try:
    c._linear_output(cam)
    check("a locked node is logged, not raised", True)
except Exception as exc:  # noqa: BLE001
    check("a locked node is logged, not raised", False, str(exc))

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All camera state checks passed.")
