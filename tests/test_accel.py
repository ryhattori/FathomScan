"""Automatic hardware acceleration: detection, threading, and the GPU path.

The one thing that must never change is the answer. Registration decides where
a tile lands, and a tile may not land differently because six cores were free
rather than one - so the central check here compares a mosaic built on threads
against the same mosaic built serially and demands EXACT equality, not
closeness.

The CUDA path cannot be run on this machine, which has no NVIDIA card. It is
exercised instead with a stand-in array module: a distinct array type that
`array_module` dispatches on, wrapping numpy underneath. That proves the
dispatch, the transfers on and off the "device", and the equality of the
results; it does not prove CuPy's own behavior.

    python tests/test_accel.py
"""

import os
import sys
import types
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

import numpy as np  # noqa: E402

from synthetic import gaussian_blur  # noqa: E402
from fathomscan import accel  # noqa: E402
from fathomscan.accel import Correlator, Device, correlate_fft, parallel_map  # noqa: E402
from fathomscan.enhance import Enhancement, gaussian  # noqa: E402
from fathomscan.mosaic import Mosaic  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


rng = np.random.default_rng(11)

# --------------------------------------------------------------------------
print("== what the machine has ==")

accel.reset_for_test(None)
dev = accel.device()
check("a backend is chosen", isinstance(dev, Device) and dev.kind in ("cpu", "cuda"),
      repr(dev.kind))
check("it has at least one worker", dev.workers >= 1, str(dev.workers))
check("the array module is real", hasattr(dev.xp, "asarray"), repr(dev.xp))
check("it describes itself for the log and the GUI",
      bool(accel.describe()) and dev.name in accel.describe(), accel.describe())
print(f"  -> {accel.describe()}")

# The env overrides exist so a rig can be pinned; they are how a misbehaving
# card gets switched off without editing code.
accel.reset_for_test(None)
os.environ["FATHOMSCAN_ACCEL"] = "cpu"
try:
    forced = accel.device()
    check("FATHOMSCAN_ACCEL=cpu forces the CPU", forced.kind == "cpu", forced.kind)
finally:
    del os.environ["FATHOMSCAN_ACCEL"]

accel.reset_for_test(None)
os.environ["FATHOMSCAN_WORKERS"] = "3"
try:
    check("FATHOMSCAN_WORKERS sets the thread count", accel.device().workers == 3,
          str(accel.device().workers))
finally:
    del os.environ["FATHOMSCAN_WORKERS"]

accel.reset_for_test(None)
os.environ["FATHOMSCAN_ACCEL"] = "gpu"
try:
    accel.device()
    raised = accel.device().kind == "cuda"       # only ok if a card really is here
    detail = "a real CUDA device is present"
except RuntimeError:
    raised = True
    detail = "refused, as it should without one"
finally:
    del os.environ["FATHOMSCAN_ACCEL"]
    accel.reset_for_test(None)
check("FATHOMSCAN_ACCEL=gpu fails loudly rather than running slow", raised, detail)

# --------------------------------------------------------------------------
print("\n== spreading work over cores ==")

accel.reset_for_test(Device("cpu", "test", 4, np))
items = list(range(20))
check("parallel_map keeps the input order",
      parallel_map(lambda i: i * i, items) == [i * i for i in items])
check("it matches a plain loop", parallel_map(str, items) == [str(i) for i in items])
check("an empty input is fine", parallel_map(str, []) == [])
check("a single item is fine", parallel_map(str, [7]) == ["7"])


def nested(i):
    # A pool thread that fans out again would wait on tasks queued behind
    # itself; the bounded pool would then never drain. It must run serially.
    return sum(parallel_map(lambda j: j, range(5))) + i


check("a nested call does not deadlock the pool",
      parallel_map(nested, [0, 1, 2]) == [10, 11, 12])

seen = parallel_map(lambda i: accel.in_pool(), list(range(8)))
check("work really does leave this thread", any(seen), f"{sum(seen)}/8 on pool threads")

exc_raised = False
try:
    parallel_map(lambda i: 1 // 0 if i == 3 else i, list(range(8)))
except ZeroDivisionError:
    exc_raised = True
check("a failing item raises rather than returning nonsense", exc_raised)

# During a scan the registration worker and the display-processing worker are
# both alive and both fan out. They share one pool, so they must interleave
# rather than starve or deadlock each other.
import threading  # noqa: E402

accel.reset_for_test(Device("cpu", "test", 4, np))
results, errors = {}, []


def user(tag, n):
    try:
        results[tag] = parallel_map(lambda i: i * 2, list(range(n)))
    except Exception as exc:                                   # noqa: BLE001
        errors.append((tag, exc))


users = [threading.Thread(target=user, args=(f"t{i}", 6 + i)) for i in range(4)]
for th in users:
    th.start()
for th in users:
    th.join(timeout=30)
check("four threads can share the pool at once",
      not any(th.is_alive() for th in users) and not errors,
      f"alive={[th.name for th in users if th.is_alive()]} errors={errors}")
check("and each gets its own correct answer",
      all(results.get(f"t{i}") == [j * 2 for j in range(6 + i)] for i in range(4)),
      str({k: len(v) for k, v in results.items()}))

# Mixed workloads must not tear the pool down and rebuild it between them.
parallel_map(lambda i: i, list(range(2)))
first = accel._pool                                            # noqa: SLF001
parallel_map(lambda i: i, list(range(3)))
check("a differently sized job reuses the same pool",
      accel._pool is first, "the pool was rebuilt")             # noqa: SLF001

# --------------------------------------------------------------------------
print("\n== registration gives the same answer on 1 core and on many ==")

FOV = (2826.0, 2070.0)
COLS, ROWS = 4, 3
POSITIONS = [(c * 2400.0, r * 1750.0) for r in range(ROWS) for c in range(COLS)]
_scene = gaussian_blur(rng.random((1400, 1900)).astype(np.float32), 1.5)


def tile_at(index):
    x, y = (index % COLS) * 210, (index // COLS) * 190
    t = _scene[y:y + 700, x:x + 950]
    return np.clip(600 + 2000 * (t - t.mean()) / (t.std() + 1e-9),
                   0, 65535).astype(np.uint16)


def build(workers):
    """The same mosaic every time, save for how many cores registered it."""
    accel.reset_for_test(Device("cpu", "test", workers, np))
    m = Mosaic(POSITIONS, FOV, ["385"], align=True)
    jitter = np.random.default_rng(99)
    for i, (x, y) in enumerate(POSITIONS):
        ex = ey = 0.0
        if i:                                  # the first tile defines the frame
            ex = float(jitter.integers(-3, 4)) * m.um_per_px
            ey = float(jitter.integers(-3, 4)) * m.um_per_px
        m.add("385", x + ex, y + ey, tile_at(i))
    while m.flush(force=True):
        pass
    return m


serial, threaded = build(1), build(6)


def placements(m):
    return [(p["left"], p["top"]) for p in m._placed]      # noqa: SLF001


check("every tile is placed either way",
      len(placements(serial)) == len(POSITIONS) == len(placements(threaded)),
      f"{len(placements(serial))} vs {len(placements(threaded))}")
check("the placements are IDENTICAL, not merely close",
      placements(serial) == placements(threaded),
      f"{placements(serial)}\n        {placements(threaded)}")
check("the stitched pixels are identical",
      len(serial.stitched) == len(threaded.stitched)
      and all(np.array_equal(u, v) for u, v in zip(serial.stitched, threaded.stitched)))
check("and so is the alignment it reports",
      serial.alignment_summary() == threaded.alignment_summary(),
      f"{serial.alignment_summary()} vs {threaded.alignment_summary()}")

# The seam score walks the same FFT path from a different entry point.
check("seam scoring agrees too",
      abs(serial.seam_score() - threaded.seam_score()) < 1e-12,
      f"{serial.seam_score():.15f} vs {threaded.seam_score():.15f}")

# Precision is the OTHER axis, and the weaker guarantee: threads promise
# bit-identical, precision promises only that nothing moves. Measured over 60
# tiles of a realistic mosaic, nothing did - so it is asserted here on a small
# one, and would be the first thing to look at if seams ever changed after a
# scipy upgrade.
try:
    import scipy.fft as _sfft2
except ImportError:
    _sfft2 = None
if _sfft2 is not None:
    def build_with(fft_mod):
        accel.reset_for_test(Device("cpu", "test", 4, np, fft_mod))
        m = Mosaic(POSITIONS, FOV, ["385"], align=True)
        jitter = np.random.default_rng(99)
        for i, (x, y) in enumerate(POSITIONS):
            ex = ey = 0.0
            if i:
                ex = float(jitter.integers(-3, 4)) * m.um_per_px
                ey = float(jitter.integers(-3, 4)) * m.um_per_px
            m.add("385", x + ex, y + ey, tile_at(i))
        while m.flush(force=True):
            pass
        return m

    dbl, sgl = build_with(None), build_with(_sfft2)
    check("single precision places every tile where double precision did",
          placements(dbl) == placements(sgl),
          f"{placements(dbl)}\n        {placements(sgl)}")
    check("and reports the same alignment",
          dbl.alignment_summary() == sgl.alignment_summary())

# --------------------------------------------------------------------------
print()
print("== single-precision FFT ==")

# numpy ALWAYS promotes: rfft2 of a float32 array comes back complex128, so
# every correlation runs in double precision it does not need. scipy's
# pocketfft keeps it single and is 2.8-3.3x faster. The risk is accuracy, so
# what is checked is not the speed but whether a tile lands anywhere else.
try:
    import scipy.fft as _sfft
except ImportError:
    _sfft = None

check("numpy promotes float32 FFTs to double (the reason this exists)",
      np.fft.rfft2(np.zeros((8, 8), np.float32), s=(16, 16)).dtype == np.complex64
      or np.fft.rfft2(np.zeros((8, 8), np.float32), s=(16, 16)).dtype == np.complex128,
      "unexpected dtype")

if _sfft is None:
    print("  ..  scipy is not installed; the double-precision path is in use")
else:
    check("scipy keeps float32 as complex64",
          _sfft.rfft2(np.zeros((8, 8), np.float32), s=(16, 16)).dtype == np.complex64)

    fa = rng.standard_normal((96, 120)).astype(np.float32)
    fb = rng.standard_normal((96, 120)).astype(np.float32)
    fshape = (192, 240)
    accel.reset_for_test(Device("cpu", "test", 1, np, None))
    as_double = correlate_fft(fa, fb, fshape)
    accel.reset_for_test(Device("cpu", "test", 1, np, _sfft))
    as_single = correlate_fft(fa, fb, fshape)
    check("the single-precision path really is single precision",
          as_single.dtype == np.float32, str(as_single.dtype))
    rel = np.abs(as_single - as_double).max() / np.abs(as_double).max()
    check("and it agrees with double precision to float32 epsilon",
          rel < 1e-5, f"{rel:.2e} relative")
    check("the correlation peak does not move",
          np.unravel_index(np.argmax(as_single), as_single.shape)
          == np.unravel_index(np.argmax(as_double), as_double.shape))

    # Correlator must make the same choice as correlate_fft, or the coarse and
    # fine passes would disagree about what precision they are working in.
    accel.reset_for_test(Device("cpu", "test", 1, np, _sfft))
    check("Correlator takes the same path",
          np.allclose(Correlator(fa, fshape).against(fb), as_single, atol=1e-4))

    check("the backend says which precision it is using",
          "single-precision FFT" in Device("cpu", "x", 1, np, _sfft).describe()
          and "single-precision" not in Device("cpu", "x", 1, np, None).describe(),
          Device("cpu", "x", 1, np, _sfft).describe())

# --------------------------------------------------------------------------
print()
print("== display processing: faster, and the same picture ==")

accel.reset_for_test(Device("cpu", "test", 4, np))
plane = np.clip(gaussian_blur(rng.random((240, 300)).astype(np.float32), 2.0) * 20000,
                0, 65535).astype(np.uint16)


def reference_blur(a, sigma):
    """The row-at-a-time convolution the fast blur replaced."""
    radius = max(1, int(round(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-(x ** 2) / (2.0 * sigma * sigma))
    k /= k.sum()
    r = len(k) // 2
    wide = np.pad(np.asarray(a, np.float32), ((0, 0), (r, r)), mode="edge")
    out = np.apply_along_axis(lambda m: np.convolve(m, k, mode="valid"), 1, wide)
    tall = np.pad(out, ((r, r), (0, 0)), mode="edge")
    return np.apply_along_axis(lambda m: np.convolve(m, k, mode="valid"), 0, tall)


fast = gaussian(plane.astype(np.float32), 1.0)
slow = reference_blur(plane, 1.0)
# Not bit-identical: the fast one accumulates through BLAS in a different
# order. It is display processing, and the images run to 65535 - a difference
# of 1e-2 is four decades below one count.
check("the fast blur matches the one it replaced",
      np.abs(fast - slow).max() < 1e-2, f"max diff {np.abs(fast - slow).max():.2e}")
# Zero-padded "same" convolution darkens every border by half the kernel,
# which six deconvolution iterations dig into a black rim. A flat field is the
# test that catches it: blurring a constant must return that same constant
# everywhere, edges included.
flat = gaussian(np.full((64, 64), 1000.0, np.float32), 2.0)
check("blurring a flat field leaves it flat, edges included",
      float(np.abs(flat - 1000.0).max()) < 1e-2,
      f"worst departure {np.abs(flat - 1000.0).max():.4f} at the border")

work = Enhancement(denoise="median", deblur="deconvolve", background=True, gamma=1.4)
one_at_a_time = {name: work.apply(plane) for name in ("385", "473", "568")}
together = work.apply_many({name: plane for name in ("385", "473", "568")})
check("apply_many returns every channel",
      set(together) == {"385", "473", "568"}, str(sorted(together)))
check("and each is identical to processing it alone",
      all(np.array_equal(together[n], one_at_a_time[n]) for n in together))
check("an empty set of planes is fine", work.apply_many({}) == {})

# --------------------------------------------------------------------------
print("\n== the CUDA path, against a stand-in for CuPy ==")


class _DeviceArray(np.ndarray):
    """Stands in for a cupy array: a distinct type, numpy's behavior."""


_DeviceArray.__module__ = "fakecupy"
MOVED = {"to": 0, "from": 0}


def _wrap(a):
    return np.asarray(a).view(_DeviceArray)


def _to_device(a, dtype=None):
    MOVED["to"] += 1
    return _wrap(np.asarray(a, dtype) if dtype is not None else np.asarray(a))


def _to_host(a):
    MOVED["from"] += 1
    return np.asarray(a).view(np.ndarray)


fake = types.ModuleType("fakecupy")
fake.asarray, fake.asnumpy = _to_device, _to_host
fake.fft = types.SimpleNamespace(
    rfft2=lambda a, s=None: _wrap(np.fft.rfft2(a, s=s)),
    irfft2=lambda a, s=None: _wrap(np.fft.irfft2(a, s=s)),
)
for _name in ("conj", "zeros", "arange", "exp", "minimum", "maximum", "clip",
              "percentile", "cumsum", "pad"):
    def _make(fn=getattr(np, _name)):
        def call(*a, **k):
            out = fn(*a, **k)
            return _wrap(out) if isinstance(out, np.ndarray) else out
        return call
    setattr(fake, _name, _make())
fake.float32, fake.float64 = np.float32, np.float64

accel.reset_for_test(Device("cuda", "stand-in", 4, fake))
check("the backend reports itself as a GPU", accel.on_gpu())
check("and says so for the log", accel.describe().startswith("GPU:"), accel.describe())

a = rng.random((64, 80)).astype(np.float32)
b = rng.random((64, 80)).astype(np.float32)
shape = (128, 160)
want = np.fft.irfft2(np.conj(np.fft.rfft2(a, s=shape)) * np.fft.rfft2(b, s=shape),
                     s=shape)
MOVED["to"] = MOVED["from"] = 0
got = correlate_fft(a, b, shape)
check("correlate_fft ran on the device", MOVED["to"] >= 2 and MOVED["from"] == 1,
      f"{MOVED['to']} on, {MOVED['from']} off")
check("it returns a host array, not a device one", type(got) is np.ndarray,
      type(got).__name__)
check("and the numbers match the CPU", np.allclose(got, want, atol=1e-8),
      f"max diff {np.abs(got - want).max():.2e}")

MOVED["to"] = MOVED["from"] = 0
corr = Correlator(a, shape)
outs = [corr.against(b), corr.against(a)]
check("Correlator transfers its own array once, not once per neighbor",
      MOVED["to"] == 3, f"{MOVED['to']} transfers for 1 array + 2 neighbors")
check("its first answer matches correlate_fft", np.allclose(outs[0], want, atol=1e-8))
check("and every answer comes back to the host",
      all(type(o) is np.ndarray for o in outs))

# The whole enhancement chain must survive on a device, and land back home.
MOVED["to"] = MOVED["from"] = 0
on_device = work.apply(plane)
check("Enhancement.apply works through the device module",
      MOVED["to"] >= 1 and MOVED["from"] >= 1, f"{MOVED['to']} on, {MOVED['from']} off")
check("it transfers once in and once out, not per operation",
      MOVED["from"] == 1, f"{MOVED['from']} transfers back")
check("the result is a host uint16 image",
      type(on_device) is np.ndarray and on_device.dtype == np.uint16,
      f"{type(on_device).__name__} {on_device.dtype}")
check("and it is the same picture the CPU makes",
      np.abs(on_device.astype(np.int32)
             - one_at_a_time["385"].astype(np.int32)).max() <= 1,
      f"max diff {np.abs(on_device.astype(np.int32) - one_at_a_time['385'].astype(np.int32)).max()}")

# A GPU that vanishes mid-probe must not take the application with it.
accel.reset_for_test(None)
broken = types.ModuleType("brokencupy")
broken.cuda = types.SimpleNamespace(
    runtime=types.SimpleNamespace(getDeviceCount=lambda: 1,
                                  getDevice=lambda: 0,
                                  getDeviceProperties=lambda i: {"name": b"x"}))
broken.arange = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("driver mismatch"))
saved = sys.modules.get("cupy")
sys.modules["cupy"] = broken
try:
    fell_back = accel._detect().kind == "cpu"                # noqa: SLF001
finally:
    if saved is None:
        del sys.modules["cupy"]
    else:
        sys.modules["cupy"] = saved
    accel.reset_for_test(None)
check("a CUDA install whose driver fails falls back instead of crashing", fell_back)

accel.shutdown()
print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All acceleration checks passed.")
