"""Use whatever compute this machine has, without being told about it.

One module decides, once, what the heavy array work should run on, and every
hot path asks it rather than hard-coding numpy. Two answers are possible:

  cuda   an NVIDIA GPU with a working CuPy install. The correlation FFTs and
         the display processing run on the card.
  cpu    everything else. The work is spread over the machine's cores instead,
         which is not nothing: the per-neighbor registration FFTs and the
         per-channel display processing are independent of each other, and
         this box has six cores sitting idle while one of them works.

Detection is automatic and silent. `FATHOMSCAN_ACCEL=cpu` forces the fallback
if a card ever misbehaves, `=gpu` refuses to start without one (so a scanning
rig can be made to fail loudly rather than quietly run slow), and
`FATHOMSCAN_WORKERS=n` overrides the thread count.

WHAT IS DELIBERATELY NOT HERE
-----------------------------
An integrated GPU is not used even where one exists and could be driven
through OpenCL or DirectML. The workload here is memory-bandwidth-bound - box
reductions over 12-megapixel frames, FFTs over million-pixel planes - and an
integrated GPU shares the very same DDR4 as the CPU. It brings no bandwidth of
its own to a problem made of bandwidth, and the transfers would be charged
against the same bus twice. The measurements that decided this are in the
2026-08-19 notes: the CPU's own idle cores were worth 2.7x on the same work.

HONESTY ABOUT THE CUDA PATH
---------------------------
It is written against CuPy's numpy-compatible API and is covered by tests that
inject a stand-in module, so the dispatch, the transfers and the equality of
the results are all checked. It has NOT been run on real CUDA hardware, because
this machine has none. Treat the first run on a GPU box as a thing to watch,
not as a thing already proven.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional, Sequence, TypeVar

import numpy as np

log = logging.getLogger(__name__)

T = TypeVar("T")
R = TypeVar("R")

# Threads spawned by the pool carry this prefix so nested calls can recognise
# that they are already inside it and not fan out a second time.
_POOL_PREFIX = "zs-accel"

# Below this many items, spreading the work costs more than it saves.
_MIN_ITEMS = 2


@dataclass(frozen=True)
class Device:
    """What was found, and what it can do."""

    kind: str                    # "cuda" | "cpu"
    name: str                    # human-readable, for the log and the GUI
    workers: int                 # threads for independent work (1 = serial)
    xp: Any                      # the array module: cupy or numpy
    fft: Any = None              # scipy.fft, when it is installed; else None

    @property
    def is_gpu(self) -> bool:
        return self.kind == "cuda"

    def describe(self) -> str:
        bits = []
        if self.workers > 1 and not self.is_gpu:
            bits.append(f"{self.workers} threads")
        if self.fft is not None:
            bits.append("single-precision FFT")
        tail = (", " + ", ".join(bits)) if bits else ""
        return f"{'GPU' if self.is_gpu else 'CPU'}: {self.name}{tail}"


# --------------------------------------------------------------------- detect

def _worker_count() -> int:
    """How many threads to spread independent work over.

    Physical cores, not logical: this work is memory-bound, and a second
    hyperthread on a core shares the same load/store units and buys close to
    nothing. os.cpu_count() reports logical processors on Windows, so halve it
    - wrong only on machines without SMT, where it costs half the gain rather
    than causing a problem.
    """
    override = os.environ.get("FATHOMSCAN_WORKERS")
    if override:
        try:
            return max(1, min(32, int(override)))
        except ValueError:
            log.warning("FATHOMSCAN_WORKERS=%r is not a number; ignoring", override)
    logical = os.cpu_count() or 2
    return max(1, min(8, logical // 2))


def _probe_cuda() -> Optional[tuple[str, Any]]:
    """(name, cupy) if a usable CUDA device is here, else None.

    Importing CuPy and counting devices is not enough: a machine with the
    package but a mismatched or absent driver gets through both and fails on
    the first kernel instead, which would be a crash in the middle of a scan
    rather than a fallback at startup. So a real kernel and a real FFT are run
    here, and any failure at all means "no GPU".
    """
    try:
        import cupy                                          # noqa: PLC0415
    except Exception:                                        # noqa: BLE001
        return None
    try:
        if int(cupy.cuda.runtime.getDeviceCount()) < 1:
            return None
        # Exercise the paths that will actually be used, not just any kernel.
        probe = cupy.arange(64, dtype=cupy.float32).reshape(8, 8)
        spectrum = cupy.fft.rfft2(probe, s=(16, 16))
        back = cupy.fft.irfft2(spectrum, s=(16, 16))
        _ = float(cupy.asnumpy(back).sum())
        _ = float(cupy.asnumpy(probe @ cupy.ones(8, dtype=cupy.float32)).sum())
        props = cupy.cuda.runtime.getDeviceProperties(cupy.cuda.runtime.getDevice())
        raw = props.get("name", b"CUDA device")
        name = raw.decode(errors="replace") if isinstance(raw, bytes) else str(raw)
        return (name, cupy)
    except Exception as exc:                                 # noqa: BLE001
        log.info("CUDA present but unusable (%s); falling back to CPU", exc)
        return None


def _probe_fft() -> Optional[Any]:
    """scipy.fft, if it is installed and really keeps single precision.

    numpy's FFT ALWAYS promotes: rfft2 of a float32 array comes back
    complex128, so every correlation runs in double precision it does not
    need - twice the memory traffic and half the SIMD lanes on work that is
    bandwidth-bound. scipy's pocketfft keeps float32 as complex64 and is
    2.8-3.3x faster here for an agreement of 3e-7 relative, which is float32
    epsilon and well below anything registration can act on.

    The dtype is checked rather than assumed, because a build that quietly
    promoted would cost the accuracy without buying the speed.
    """
    try:
        import scipy.fft                                      # noqa: PLC0415
    except Exception:                                         # noqa: BLE001
        return None
    try:
        probe = np.zeros((8, 8), np.float32)
        if scipy.fft.rfft2(probe, s=(16, 16)).dtype != np.complex64:
            log.info("scipy.fft does not preserve float32 here; using numpy")
            return None
        return scipy.fft
    except Exception as exc:                                  # noqa: BLE001
        log.info("scipy.fft unusable (%s); using numpy", exc)
        return None


def _cpu_name() -> str:
    """A name worth showing. platform.processor() gives "AMD64 Family 23
    Model 104 Stepping 1, AuthenticAMD" on Windows, where the registry has
    "AMD Ryzen 5 5500U with Radeon Graphics" - and this string goes in front
    of the user, not just into a log."""
    try:
        import winreg                                        # noqa: PLC0415
        with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            name = str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
            if name:
                return name
    except Exception:                                        # noqa: BLE001
        pass
    import platform                                          # noqa: PLC0415
    return platform.processor() or platform.machine() or "cpu"


def _detect() -> Device:
    mode = (os.environ.get("FATHOMSCAN_ACCEL") or "auto").strip().lower()
    if mode not in ("auto", "cpu", "gpu"):
        log.warning("FATHOMSCAN_ACCEL=%r not understood; using auto", mode)
        mode = "auto"

    if mode != "cpu":
        found = _probe_cuda()
        if found is not None:
            name, cupy = found
            # Still worth threads: the parts that stay on the host. CuPy keeps
            # float32 through its own FFT, so scipy is only for the host path.
            return Device("cuda", name, _worker_count(), cupy, _probe_fft())
        if mode == "gpu":
            raise RuntimeError(
                "FATHOMSCAN_ACCEL=gpu was set but no usable CUDA device was found. "
                "Unset it to run on the CPU.")

    return Device("cpu", _cpu_name(), _worker_count(), np, _probe_fft())


_device: Optional[Device] = None
_device_lock = threading.Lock()
_pool: Optional[ThreadPoolExecutor] = None
_pool_lock = threading.Lock()


def device() -> Device:
    """The chosen backend, detected once on first use."""
    global _device
    if _device is None:
        with _device_lock:
            if _device is None:
                _device = _detect()
                log.info("compute backend - %s", _device.describe())
    return _device


def describe() -> str:
    return device().describe()


def on_gpu() -> bool:
    return device().is_gpu


def reset_for_test(dev: Optional[Device] = None) -> None:
    """Force a backend, or clear it so the next call detects again.

    Only for tests: nothing in the application should change backend while
    running, because half-processed work would be split across two of them.
    """
    global _device
    shutdown()
    with _device_lock:
        _device = dev


# ----------------------------------------------------------------- array side

def array_module(*arrays: Any) -> Any:
    """numpy or cupy, whichever owns these arrays.

    Dispatching on the ARRAY rather than on the configured device is what lets
    one implementation serve both: a function handed host arrays does host
    work even when a GPU is present, which is what the callers that never
    transfer (small arrays, or arrays about to be written to disk) want.
    """
    dev = device()
    if not dev.is_gpu:
        return np
    xp = dev.xp
    for a in arrays:
        if a is not None and type(a).__module__.split(".")[0] == xp.__name__:
            return xp
    return np


def to_device(a: np.ndarray) -> Any:
    """Put an array where the compute is. A no-op without a GPU."""
    dev = device()
    if not dev.is_gpu or a is None:
        return a
    return dev.xp.asarray(a)


def to_host(a: Any) -> np.ndarray:
    """Bring an array back to numpy, whatever it is now.

    The device is asked about first and `isinstance` only afterwards. The
    other order looks equivalent and is not: it returns anything that merely
    subclasses ndarray untouched, and then a device array that happens to
    subclass it would be handed to the rest of the program still on the
    device, to fail somewhere far from here.
    """
    if a is None:
        return a
    dev = device()
    if dev.is_gpu and type(a).__module__.split(".")[0] == dev.xp.__name__:
        return dev.xp.asnumpy(a)
    if isinstance(a, np.ndarray):
        return a
    return np.asarray(a)


def _host_rfft2(a: np.ndarray, shape: tuple[int, int], dev: "Device"):
    """Forward transform on the host, single precision when that is available."""
    if dev.fft is not None and a.dtype == np.float32:
        return dev.fft.rfft2(a, s=shape)
    return np.fft.rfft2(a, s=shape)


def _host_irfft2(c, shape: tuple[int, int], dev: "Device") -> np.ndarray:
    """Inverse transform on the host, matching _host_rfft2."""
    if dev.fft is not None and c.dtype == np.complex64:
        return dev.fft.irfft2(c, s=shape)
    return np.fft.irfft2(c, s=shape)


def host_rfft2(a: np.ndarray, shape: tuple[int, int]):
    """Public form, for callers holding one spectrum of their own."""
    return _host_rfft2(a, shape, device())


def host_irfft2(c, shape: tuple[int, int]) -> np.ndarray:
    return _host_irfft2(c, shape, device())


def correlate_fft(a: np.ndarray, b: np.ndarray,
                  shape: tuple[int, int]) -> np.ndarray:
    """irfft2(conj(rfft2(a)) * rfft2(b)) - the cross-correlation of a and b.

    The single primitive both registration passes are built from, and the only
    place the GPU is reached for during a scan. Kept as one function so the
    device code is one thing to get right rather than scattered through the
    mosaic, and so the transfers are amortised over a whole correlation
    instead of over each FFT.

    Returns a host array always: the caller slices small windows out of it and
    reads them as floats, which on a device array would be a stall per element.
    """
    dev = device()
    if dev.is_gpu:
        xp = dev.xp
        ga, gb = xp.asarray(a), xp.asarray(b)
        out = xp.fft.irfft2(xp.conj(xp.fft.rfft2(ga, s=shape))
                            * xp.fft.rfft2(gb, s=shape), s=shape)
        return xp.asnumpy(out)
    return _host_irfft2(np.conj(_host_rfft2(a, shape, dev))
                        * _host_rfft2(b, shape, dev), shape, dev)


class Correlator:
    """One array correlated against many, its spectrum computed once.

    The coarse pass matches a field against every neighbor it touches. Its
    own transform does not change between them, so it is taken here and kept -
    on the device, when there is one, so a GPU run does not push the same
    array over the bus once per neighbor.
    """

    __slots__ = ("_shape", "_xp", "_spectrum", "_dev")

    def __init__(self, a: np.ndarray, shape: tuple[int, int]) -> None:
        dev = device()
        self._dev = dev
        self._shape = shape
        self._xp = dev.xp if dev.is_gpu else np
        xp = self._xp
        if xp is np:
            self._spectrum = np.conj(_host_rfft2(a, shape, dev))
        else:
            self._spectrum = xp.conj(xp.fft.rfft2(xp.asarray(a), s=shape))

    def against(self, b: np.ndarray) -> np.ndarray:
        """conj(F(a)) * F(b), inverted - as a host array."""
        xp = self._xp
        if xp is np:
            return _host_irfft2(self._spectrum * _host_rfft2(b, self._shape, self._dev),
                                self._shape, self._dev)
        out = xp.fft.irfft2(self._spectrum * xp.fft.rfft2(xp.asarray(b),
                                                          s=self._shape),
                            s=self._shape)
        return xp.asnumpy(out)


# ------------------------------------------------------------------- threading

def _pool_for(workers: int) -> ThreadPoolExecutor:
    global _pool
    with _pool_lock:
        if _pool is None or getattr(_pool, "_max_workers", 0) != workers:
            if _pool is not None:
                _pool.shutdown(wait=False)
            _pool = ThreadPoolExecutor(max_workers=workers,
                                       thread_name_prefix=_POOL_PREFIX)
        return _pool


def in_pool() -> bool:
    """Whether this thread is already one of the pool's."""
    return threading.current_thread().name.startswith(_POOL_PREFIX)


def parallel_map(fn: Callable[[T], R], items: Iterable[T]) -> list:
    """map(fn, items) over several cores, results IN ORDER.

    Order is not a convenience here, it is the correctness condition. The
    callers sum what comes back, and floating-point addition is not
    associative: summing in completion order would make a registration depend
    on which core happened to finish first, and two runs of the same scan
    could place a tile differently. Collecting in order keeps the result
    bit-identical to the serial one.

    Falls back to a plain loop when there is nothing to gain - one item, one
    worker, or a call from inside the pool, which would otherwise deadlock a
    bounded pool by waiting on tasks queued behind itself.
    """
    seq: Sequence[T] = items if isinstance(items, (list, tuple)) else list(items)
    workers = device().workers
    if workers < 2 or len(seq) < _MIN_ITEMS or in_pool():
        return [fn(x) for x in seq]
    # Always the full size, never sized to this call: a two-neighbor
    # registration followed by a three-channel enhancement would otherwise
    # tear the pool down and build it again between them, and the threads cost
    # more to make than the work they were made for.
    pool = _pool_for(workers)
    return list(pool.map(fn, seq))


def shutdown() -> None:
    """Let the pool's threads go. Safe to call more than once."""
    global _pool
    with _pool_lock:
        if _pool is not None:
            _pool.shutdown(wait=False)
            _pool = None


def available_memory() -> Optional[int]:
    """Bytes of physical memory free now, or None where it cannot be found out."""
    try:
        if sys.platform == "win32":
            import ctypes                                      # noqa: PLC0415

            class _MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = _MS()
            m.dwLength = ctypes.sizeof(_MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return int(m.ullAvailPhys)
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:                                           # noqa: BLE001
        pass
    return None
