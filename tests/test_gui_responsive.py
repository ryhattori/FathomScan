"""The GUI refresh paths must not talk to the hardware.

A summary refresh runs on every table edit and every spinbox tick. When
_fov_sanity() queried the HL04 for its objective magnification (~50 ms over the
network) a single spinbox drag blocked the GUI thread for about a second.

    python tests/test_gui_responsive.py
"""

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))

from fathomscan.camera import CameraInfo  # noqa: E402
from fathomscan.gui import MainWindow  # noqa: E402
from fathomscan.hardware import Scope  # noqa: E402

FAILURES = []


from _timing import timed_check  # noqa: E402  - wall-clock checks: not failed on a CI runner


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


app = QApplication.instance() or QApplication([])
w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w.show()
app.processEvents()


class FakeCamera:
    info = CameraInfo(model="Blackfly", serial="0", width=4096, height=3000,
                      pixel_format="Mono16")


# A real Scope, never connected: any call that would reach hardware blows up.
scope = Scope()
scope.info.autofocus = True
scope.info.magnification = 5.0          # what connect() caches

calls = {"magnification_query": 0}


def forbidden(*args, **kwargs):
    calls["magnification_query"] += 1
    raise AssertionError("hardware query from a GUI refresh path")


scope._read_magnification = forbidden
w.scope = scope
w.camera = FakeCamera()
w.corner_a, w.corner_b = (0.0, 0.0), (6000.0, 4000.0)

print("== the summary refresh uses cached values only ==")
try:
    w._update_summary()
    ok, text = w._fov_sanity()
    check("summary refresh completed without touching hardware", True)
    check("magnification came from the cache", calls["magnification_query"] == 0)
    check("sanity check still works", "1.85" in text or "um per pixel" in text, text)
except AssertionError as exc:
    check("summary refresh completed without touching hardware", False, str(exc))

print("\n== and it is fast enough to run on every keystroke ==")
t0 = time.perf_counter()
for _ in range(200):
    w._update_summary()
elapsed = (time.perf_counter() - t0) * 1000
per_call = elapsed / 200
print(f"  200 refreshes took {elapsed:.1f} ms ({per_call:.2f} ms each)")
timed_check(check, "under 5 ms per refresh", per_call < 5.0, f"{per_call:.2f} ms")
check("200 refreshes under one second", elapsed < 1000, f"{elapsed:.0f} ms")

print("\n== a spinbox drag stays responsive ==")
t0 = time.perf_counter()
for i in range(30):
    w.overlap_spin.setValue(10.0 + i % 20)
    app.processEvents()
drag = (time.perf_counter() - t0) * 1000
print(f"  30 spinbox steps took {drag:.1f} ms")
timed_check(check, "a 30-step drag under 500 ms", drag < 500, f"{drag:.0f} ms")

print("\n== preview work happens off the GUI thread ==")
import numpy as np  # noqa: E402

from fathomscan.gui import LiveWorker, prepare_preview  # noqa: E402

full = (np.random.rand(3000, 4096) * 4000 + 255).astype(np.uint16)

t0 = time.perf_counter()
small, stats = prepare_preview(full)
prep_ms = (time.perf_counter() - t0) * 1000
check("preview is downsampled, not full resolution",
      small.shape[1] <= 1200 and small.dtype == np.uint8, f"{small.shape} {small.dtype}")
check("statistics still measured on the full frame", "saturated" in stats, stats)
print(f"  prepare_preview (worker thread): {prep_ms:.1f} ms")

t0 = time.perf_counter()
for _ in range(20):
    w._show_frame(small, stats)
    app.processEvents()
draw_ms = (time.perf_counter() - t0) * 1000 / 20
print(f"  _show_frame (GUI thread): {draw_ms:.2f} ms per frame")
timed_check(check, "GUI-thread drawing under 10 ms per frame", draw_ms < 10.0, f"{draw_ms:.2f} ms")
check("30 fps would use under a third of the GUI thread",
      draw_ms * 30 < 333, f"{draw_ms * 30:.0f} ms per second")

check("worker drops frames rather than queueing them",
      hasattr(LiveWorker, "frame_consumed"))

print("\n== position polling is skipped when its panel is collapsed ==")
polls = {"n": 0}


class CountingScope(Scope):
    def position_um(self):
        polls["n"] += 1
        return (0.0, 0.0, 0.0)


counting = CountingScope()
counting.info.autofocus = True
counting.info.magnification = 5.0
w.scope = counting
w.sections["stage"].set_expanded(False)
for _ in range(5):
    w._refresh_position()
check("collapsed: no hardware polling", polls["n"] == 0, f"{polls['n']} polls")
w.sections["stage"].set_expanded(True)
for _ in range(5):
    w._refresh_position()
check("expanded: polling resumes", polls["n"] == 5, f"{polls['n']} polls")

w.scope = None
w.camera = None
w.close()

print("\n== display processing never blocks the window ==")
# Denoising and deconvolving three million-pixel planes is about a second.
# Paid on the GUI thread it froze the picture for that long every time a
# setting was touched, and again every time a field arrived during a scan
# (measured: 760-1215 ms). It belongs on a worker; the window draws what is
# ready and redraws when the real thing lands.
import time as _time  # noqa: E402

import tifffile as _tf  # noqa: E402

from fathomscan.enhance import Enhancement  # noqa: E402
from fathomscan.mosaic import Mosaic as _Mosaic  # noqa: E402
from fathomscan.mosaic import display_colour as _colour  # noqa: E402

_names = ["385", "473", "568"]
_pos = [(c * 1900.0, r * 1425.0) for r in range(4) for c in range(3)]
w_fast = MainWindow(restore=False, auto_camera=False, auto_stage=False)
_m = _Mosaic(_pos, (2786.0, 2041.0), _names,
             {n: _colour(n, i) for i, n in enumerate(_names)},
             max_px=1200, flip_x=True, rotation_deg=-3.7, reference_channel="385")
_m.defer_enhancement = True
w_fast.mosaic = _m
w_fast._view_mode = "mosaic"
w_fast._rebuild_mosaic_rows()
_frame = (np.random.default_rng(4).random((3000, 4096)) * 20000 + 2000).astype(np.uint16)
_prep = {n: _m.prepare(_frame) for n in _names}
for _x, _y in _pos[:6]:
    for _n in _names:
        w_fast._on_tile_ready(_n, _x, _y, _prep[_n][0], "", _prep[_n][1])
app.processEvents()


def _settle(window, limit=15.0):
    end = _time.time() + limit
    while window._enhancer is not None and _time.time() < end:
        app.processEvents()
        _time.sleep(0.01)


heavy = Enhancement(denoise="median", deblur="deconvolve")
_settle(w_fast)
t0 = _time.perf_counter()
w_fast._apply_enhancement(heavy)
app.processEvents()
toggle_ms = (_time.perf_counter() - t0) * 1000
print(f"  toggling denoise + deconvolve blocks the GUI for {toggle_ms:.0f} ms")
check("switching heavy processing on does not freeze the window", toggle_ms < 200,
      f"{toggle_ms:.0f} ms on the GUI thread")
check("and the work really is outstanding, not skipped",
      w_fast._enhancer is not None or _m.pending_enhancement() is None)

_settle(w_fast)
check("the processed planes arrive and are kept",
      _m.pending_enhancement() is None, "the worker never delivered")
check("and they are not the raw planes",
      not np.array_equal(_m._enhanced["385"][1], _m.planes["385"]),
      "the processing did not change anything")

# A field landing mid-scan must not drag the heavy work onto the GUI thread.
# What matters is not the absolute number - registration costs what it costs,
# and that varies with the machine - but that switching the processing on adds
# almost nothing to it. On the GUI thread it used to add 970 ms.
def _field_cost(index):
    _settle(w_fast)
    t0 = _time.perf_counter()
    for name in _names:
        w_fast._on_tile_ready(name, _pos[index][0], _pos[index][1],
                              _prep[name][0], "", _prep[name][1])
    w_fast._render_mosaic()
    app.processEvents()
    return (_time.perf_counter() - t0) * 1000


w_fast._apply_enhancement(Enhancement())
plain_ms = _field_cost(6)
w_fast._apply_enhancement(heavy)
heavy_ms = _field_cost(7)
print(f"  a field arriving costs {plain_ms:.0f} ms with no processing, "
      f"{heavy_ms:.0f} ms with denoise + deconvolve")
timed_check(check, "heavy processing adds almost nothing to an arriving field",
      heavy_ms < plain_ms * 1.4 + 120,
      f"{plain_ms:.0f} ms -> {heavy_ms:.0f} ms on the GUI thread")
_settle(w_fast)

# Stale results must be dropped rather than painted over a newer picture.
_m.set_enhancement(Enhancement(denoise="median"))
stale_keys = {n: (0, Enhancement(gamma=3.0).key()) for n in _names}
check("a result from settings that have moved on is discarded",
      not _m.install_enhanced({n: _m.planes[n] for n in _names}, stale_keys))
w_fast.close()

print("\n== registering a field runs off the GUI thread, and changes nothing ==")
# Matching a field against its neighbors is 150-500 ms of FFTs and was paid on
# the GUI thread every time a field landed. It moved to a worker: the job
# carries its own snapshot of the neighbors, so nothing it reads can be
# changed under it, and only the placement afterwards touches the mosaic. The
# answer must be identical either way - a faster picture that is not the same
# picture would be worthless.
_pos2 = [(c * 1900.0, r * 1425.0) for r in range(4) for c in range(3)]
_frame2 = (np.random.default_rng(11).random((600, 800)) * 20000 + 2000).astype(np.uint16)


def _run(defer):
    win = MainWindow(restore=False, auto_camera=False, auto_stage=False)
    mos = _Mosaic(_pos2, (2786.0, 2041.0), _names,
                  {n: _colour(n, i) for i, n in enumerate(_names)},
                  max_px=900, flip_x=True, rotation_deg=-3.7, reference_channel="385")
    mos.defer_registration = defer
    win.mosaic = mos
    win._view_mode = "mosaic"
    win._rebuild_mosaic_rows()
    prep = {n: mos.prepare(_frame2) for n in _names}
    spent = 0.0
    for x, y in _pos2:
        t0 = _time.perf_counter()
        for name in _names:
            win._on_tile_ready(name, x, y, prep[name][0], "", prep[name][1])
        app.processEvents()
        spent += _time.perf_counter() - t0
    if defer:
        win._drain_registration()
    placements = {(round(p["x_um"], 1), round(p["y_um"], 1), p["channel"]):
                  (p["left_f"], p["top_f"]) for p in mos._placed}
    return win, mos, spent * 1000, placements


_w_sync, _m_sync, _ms_sync, _place_sync = _run(False)
_w_async, _m_async, _ms_async, _place_async = _run(True)
print(f"  {len(_pos2)} fields: {_ms_sync:.0f} ms of GUI thread on it, "
      f"{_ms_async:.0f} ms off it")
check("every tile is placed either way",
      _m_sync.n_tiles == _m_async.n_tiles == len(_pos2) * len(_names),
      f"{_m_sync.n_tiles} vs {_m_async.n_tiles}")
check("and placed in exactly the same spots",
      _place_sync.keys() == _place_async.keys()
      and all(abs(_place_sync[k][0] - _place_async[k][0]) < 1e-9
              and abs(_place_sync[k][1] - _place_async[k][1]) < 1e-9
              for k in _place_sync),
      "the off-thread answer differs from the on-thread one")
check("with the same alignment summary",
      _m_sync.alignment_summary() == _m_async.alignment_summary(),
      f"{_m_sync.alignment_summary()!r} vs {_m_async.alignment_summary()!r}")
check("and it costs the GUI thread materially less",
      _ms_async < _ms_sync * 0.75, f"{_ms_sync:.0f} ms -> {_ms_async:.0f} ms")
check("nothing is left queued afterwards", not _m_async.ready and _w_async._registrar is None)

# A rebuild - a flip, an angle change - must not leave half its tiles queued
# on a worker: it is one operation, so it registers on this thread throughout.
_m_async.set_rotation(-3.60)
check("a rotation change replaces every tile at once",
      _m_async.n_tiles == len(_pos2) * len(_names) and not _m_async.ready,
      f"{_m_async.n_tiles} tiles, {len(_m_async.ready)} queued")
_w_sync.close()
_w_async.close()

# The camera search at startup runs off the window's thread (3 s on the microscope PC), the window drawing on
import fathomscan.gui as _G  # noqa: E402
_was_list = _G.list_cameras
_G.list_cameras = lambda: (time.sleep(0.6), [("Test cam", "123")])[1]
_ticks = []
from PySide6.QtCore import QTimer  # noqa: E402
_tick = QTimer()
_tick.timeout.connect(lambda: _ticks.append(time.monotonic()))
_tick.start(50)
w._rescan_cameras(background=True)
_tick.stop()
_G.list_cameras = _was_list
check("the camera search keeps the window drawing", len(_ticks) >= 5 and w.cam_combo.count() == 1
      and w.cam_combo.currentData() == "123", f"{len(_ticks)} ticks, {w.cam_combo.count()} camera(s)")

# The idle warm-up: not while a scan runs; otherwise the atlas's code and a hidden 3-D view, once
w.scan = object()
w.WARM_RETRY_MS = 50
w._idle_warm_up()
check("no warm-up while a scan runs", getattr(w, "_warm_state", None) is None)
w.scan = None
_t0 = time.monotonic()
while getattr(w, "_warm_state", None) != "done" and time.monotonic() - _t0 < 120:
    app.processEvents()
    time.sleep(0.02)
check("the warm-up runs once the scan is over: the atlas loaded, a 3-D view held hidden",
      getattr(w, "_warm_state", None) == "done" and "fathomscan.atlas3d" in sys.modules
      and w._warm_box is not None and not w._warm_box.isVisible(), str(getattr(w, "_warm_state", None)))
_box = w._warm_box
w._idle_warm_up()
check("and only once", w._warm_box is _box)

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All GUI responsiveness checks passed.")
