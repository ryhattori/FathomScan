"""Tile TIFFs are written off the scan loop's thread.

A frame is ~25 MB and takes about 40 ms to land; three channels per field made
that ~0.12 s of every field spent watching a disk with the stage and the lamps
idle. Handing the write to another thread only helps if nothing else changes:
every file must still exist when the run says it is finished, the sidecars must
still be able to read the first one back, and a write that fails must still
stop the run rather than being swallowed.

    python tests/test_writeback.py
"""

import json
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fathomscan.acquisition import Acquisition, ScanConfig, _TileWriter  # noqa: E402
from fathomscan.camera import CameraInfo  # noqa: E402
from fathomscan.hardware import ChannelSpec, ScopeInfo  # noqa: E402

FAILURES = []


def check(label, condition, detail=""):
    print(f"  {'PASS' if condition else 'FAIL'}  {label}"
          + (f"  {detail}" if not condition else ""))
    if not condition:
        FAILURES.append(label)


print("== the writer on its own ==")

order = []
w = _TileWriter()
for i in range(10):
    w.submit(lambda i=i: order.append(i), f"tile{i}")
w.close()
check("everything submitted is written", len(order) == 10, str(len(order)))
check("and in the order it was submitted", order == list(range(10)), str(order))
check("with nothing reported as failed", w.errors == [], str(w.errors))

# A failure must be kept, named, and not stop the writer taking the next one.
w = _TileWriter()
done = []
w.submit(lambda: done.append("a"), "good-1")
w.submit(lambda: (_ for _ in ()).throw(OSError("disk full")), "bad")
w.submit(lambda: done.append("b"), "good-2")
w.close()
check("a failed write is recorded rather than lost", len(w.errors) == 1, str(w.errors))
check("and it names the file", w.errors and w.errors[0][0] == "bad",
      str(w.errors[0][0]) if w.errors else "none")
check("the writer carries on afterwards", done == ["a", "b"], str(done))

# The queue is short on purpose: it must apply backpressure rather than grow.
w = _TileWriter(depth=2)
started = threading.Event()
release = threading.Event()


def blocker():
    started.set()
    release.wait(10.0)


w.submit(blocker, "slow")
started.wait(5.0)
for i in range(2):                      # fills the queue behind the slow one
    w.submit(lambda: None, f"q{i}")
blocked = threading.Event()


def submit_one_more():
    w.submit(lambda: None, "overflow")
    blocked.set()


t = threading.Thread(target=submit_one_more, daemon=True)
t.start()
t.join(0.5)
check("a full queue blocks the caller instead of growing", not blocked.is_set(),
      "the submission went through when it should have waited")
release.set()
t.join(5.0)
w.close()
check("and it goes through once the disk catches up", blocked.is_set())

print()
print("== through a whole scan ==")


class FakeScope:
    def __init__(self):
        self.info = ScopeInfo(devices=["addr 1: X-JOY3"], n_filters=6,
                              led_channels=[1, 2, 3], autofocus=True)
        self.x = self.y = 0.0

    def enable_laser(self, on=True): pass
    def move_xy(self, x, y, wait=True): self.x, self.y = x, y
    def autofocus_once(self, timeout_ms=10_000, scan=False, **kw): return (True, "in range")
    def position_um(self): return (self.x, self.y, 100.0)
    def select_channel(self, spec): pass
    def channel_off(self, spec): pass
    def all_leds_off(self): pass
    def trigger_camera(self, pulse_ms): pass


class FakeCamera:
    def __init__(self):
        self.info = CameraInfo(model="FakeCam", serial="0", width=64, height=48,
                               pixel_format="Mono16")
        self.grabs = 0

    def configure(self, **kw): return self.info
    def start(self): pass
    def stop(self): pass
    def set_exposure(self, us): pass

    def grab(self, timeout_ms=10_000):
        self.grabs += 1
        return np.full((48, 64), self.grabs, dtype=np.uint16)


channels = [ChannelSpec("385", 1, 1, 0.1, 50_000),
            ChannelSpec("473", 2, 2, 0.1, 30_000)]


def scan(td, save_hook=None):
    cfg = ScanConfig(corner_a=(1000.0, 2000.0), corner_b=(2200.0, 2900.0),
                     fov_um=(1516.0, 1110.0), channels=channels,
                     output_dir=Path(td), min_overlap=0.20, autofocus=True,
                     settle_ms=0)
    acq = Acquisition(FakeScope(), FakeCamera(), cfg)
    if save_hook is not None:
        real = acq._save

        def hooked(path, frame, record):
            save_hook(path)
            return real(path, frame, record)
        acq._save = hooked
    return acq, acq.run()


with tempfile.TemporaryDirectory() as td:
    acq, summary = scan(td)
    out = summary.output_dir
    named = [r["file"] for r in acq.records]
    missing = [f for f in named if not (out / f).exists()]
    check("every tile is on disk the moment run() returns", not missing,
          f"missing {missing[:3]}")
    check("the count matches what was captured",
          summary.n_images == len(named) > 0,
          f"{summary.n_images} vs {len(named)}")

    # Written after the drain, and it reads a tile back for its pixel size.
    check("acquisition.json was written", (out / "acquisition.json").exists())
    check("TileConfiguration was written",
          any(out.glob("TileConfiguration*.txt")))

    # The pixels must be the frames that were captured, matched by name.
    first = tifffile.imread(str(out / named[0]))
    check("a saved tile holds real pixels", first.shape == (48, 64),
          str(first.shape))
    with tifffile.TiffFile(str(out / named[0])) as tf:   # closed, or Windows
        desc = json.loads(tf.pages[0].description)        # keeps the folder held

    check("and carries its own metadata", desc.get("channel") == "385",
          str(desc.get("channel")))

# A write that fails must still stop the run - later than it used to, but not
# never, and not silently.
with tempfile.TemporaryDirectory() as td:
    calls = {"n": 0}

    def explode(path):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("simulated disk failure")

    failed = None
    try:
        acq, summary = scan(td, save_hook=explode)
    except OSError as exc:
        failed = exc
    check("a failed tile write stops the run", failed is not None,
          "the run finished as though nothing was wrong")
    check("and the error names the file",
          failed is not None and "could not write" in str(failed), str(failed))

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All write-behind checks passed.")
