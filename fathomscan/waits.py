"""Short sleeps that last as long as asked - no more, never less.

`time.sleep` on this Windows 11 PC wakes only on the 15.6 ms system tick:
Python 3.10 waits with a millisecond timeout and the tick decides when it
returns. Measured 2026-09-29, median of 15 each:

    asked      1     5    12   23.5    50 ms
    got       16    16    16   32      63 ms

A 12 ms focus-sweep lead lasted 16, the 50 ms stage-arrival dwell 63, and a
camera hold-off could run a whole tick long. timeBeginPeriod(1) changed
nothing for this process. A high-resolution waitable timer - what Python 3.11
itself moved to - woke within 0.3-0.5 ms of every request above, so that is
used here where it exists, with time.sleep as the fallback everywhere else.

Only for the scan's short, hot waits: a sleep here cannot be interrupted, so
anything long or user-facing stays on time.sleep.
"""

from __future__ import annotations

import sys
import threading
import time

_HIGH_RESOLUTION = 0x00000002          # CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
_TIMER_ALL_ACCESS = 0x1F0003
_INFINITE = 0xFFFFFFFF

_k32 = None
if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes
    try:
        _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        _k32.CreateWaitableTimerExW.restype = wintypes.HANDLE
        _k32.CreateWaitableTimerExW.argtypes = [
            ctypes.c_void_p, wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
        _k32.SetWaitableTimer.restype = wintypes.BOOL
        _k32.SetWaitableTimer.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(ctypes.c_longlong), wintypes.LONG,
            ctypes.c_void_p, ctypes.c_void_p, wintypes.BOOL]
        _k32.WaitForSingleObject.restype = wintypes.DWORD
        _k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        _k32.CloseHandle.argtypes = [wintypes.HANDLE]
    except (OSError, AttributeError):
        _k32 = None


class _Timer:
    """One thread's timer handle, closed with the thread's locals."""

    def __init__(self):
        self.handle = None
        if _k32 is not None:
            # Windows 10 1803 or later; older systems return NULL and the
            # caller falls back to time.sleep.
            self.handle = _k32.CreateWaitableTimerExW(
                None, None, _HIGH_RESOLUTION, _TIMER_ALL_ACCESS) or None

    def wait(self, seconds: float) -> bool:
        if self.handle is None:
            return False
        due = ctypes.c_longlong(-int(seconds * 1e7))    # relative, 100 ns units
        if not _k32.SetWaitableTimer(self.handle, ctypes.byref(due), 0,
                                     None, None, False):
            return False
        _k32.WaitForSingleObject(self.handle, _INFINITE)     # GIL released
        return True

    def __del__(self):
        if self.handle is not None and _k32 is not None:
            _k32.CloseHandle(self.handle)


_local = threading.local()


def sleep(seconds: float) -> None:
    """Sleep `seconds`: never less, and within ~0.5 ms more where the
    high-resolution timer exists (otherwise as time.sleep does)."""
    if seconds <= 0:
        return
    end = time.perf_counter() + seconds
    timer = getattr(_local, "timer", None)
    if timer is None:
        timer = _local.timer = _Timer()
    if not timer.wait(seconds):
        time.sleep(seconds)
    while time.perf_counter() < end:        # never short, whatever woke us
        pass
