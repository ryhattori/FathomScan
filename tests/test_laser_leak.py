"""The autofocus laser is never left burning, and focus never dies on a limit.

Both bugs were caught in one scan on 2026-08-21 (scan_20260821_163356), with
the focus stage parked ~15 um below the top of a 25 mm travel:

  1. autofocus_once switched the laser on, then hit the tracking-band check
     and returned - but that check sat ABOVE the try whose finally turns the
     beam off. The log shows three "switching it on" against two "switched
     back off": the beam stayed on for the remaining 50 fields.

  2. Every upward sweep probe asked for a z a few microns past 25000.0 and
     move_focus RAISED, failing the whole field's focus. Six fields died
     that way, all reporting "target 25000.0 um is outside travel
     [0.0, 25000.0]" - the overrun invisible because both numbers were
     printed to one decimal.

    python tests/test_laser_leak.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fathomscan.hardware import Scope, ScopeError  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


class FakeAxis:
    def __init__(self, z):
        self.z = z
        self.sent = []

    def get_position(self, _unit):
        return self.z

    def move_absolute(self, value, _unit, wait_until_idle=True):
        self.sent.append(value)
        self.z = value


class FakeStatus:
    def __init__(self, laser_on, in_range=True):
        self.laser_on = laser_on
        self.in_range = in_range
        self.in_focus = True


class FakeHL04:
    """Tracks how many times the beam was commanded on and off."""

    def __init__(self, readable=True):
        self.on = False
        self.enables = 0
        self.disables = 0
        self.readable = readable

    def enable_laser(self):
        self.on = True
        self.enables += 1

    def disable_laser(self):
        self.on = False
        self.disables += 1

    def get_status(self):
        if not self.readable:
            raise RuntimeError("status read failed")
        return FakeStatus(self.on)


class FakeAutofocus:
    def __init__(self, lo, hi):
        self.lo, self.hi = lo, hi
        self.focused = 0

    def get_status(self):
        return FakeStatus(True)

    def focus_once(self, scan=False, timeout=0):
        self.focused += 1


class FakeInfo:
    autofocus = True
    focus_limits_um = (0.0, 25000.0)


def make(z, band=(21265.2, 22265.2), readable=True):
    """A Scope with just enough wired up to exercise these paths."""
    m = Scope.__new__(Scope)
    m.info = FakeInfo()
    m._hl04 = FakeHL04(readable)
    m.autofocus_offset_um = 0.0
    focus = FakeAxis(z)
    af = FakeAutofocus(*band)

    class S:
        focus_axis = focus
        autofocus = af
    m._require = lambda: S()
    m.autofocus_limits = lambda: band
    return m, focus, af


print("== the beam goes off on every exit path ==")

# Focus parked far above the tracking band. recentre_band=False pins this to
# the EARLY-RETURN path, which is what leaked the beam - band recovery is
# covered separately in test_band_recovery.py.
m, focus, af = make(25000.0)
ok, detail = m.autofocus_once(recentre_band=False)
check("out-of-band returns a miss, not a lock", not ok, detail)
check("and says which band", "21265.2" in detail, detail)
check("the beam it switched on is switched back off",
      m._hl04.enables == m._hl04.disables and not m._hl04.on,
      f"{m._hl04.enables} on, {m._hl04.disables} off, now {'on' if m._hl04.on else 'off'}")

# In band and locking normally: still balanced.
m, focus, af = make(21800.0)
ok, _ = m.autofocus_once()
check("a normal lock leaves the beam off",
      ok and not m._hl04.on and m._hl04.enables == m._hl04.disables,
      f"ok={ok} enables={m._hl04.enables} disables={m._hl04.disables}")

# A flaky status read used to mean laser_on() answered False even with the
# beam lit, so the code decided it had never turned it on and walked away.
m, focus, af = make(25000.0, readable=False)
try:
    ok, _ = m.autofocus_once(recentre_band=False)
except Exception as exc:  # noqa: BLE001
    ok = f"raised {exc}"
check("an unreadable sensor still gets the beam turned off",
      m._hl04.disables >= m._hl04.enables and not m._hl04.on,
      f"{m._hl04.enables} on, {m._hl04.disables} off, now {'on' if m._hl04.on else 'off'}")

# A caller that already owns the beam keeps it: autofocus_once must not
# switch off a laser a scan turned on for its own use.
m, focus, af = make(21800.0)
m._hl04.on = True
m.autofocus_once()
check("a beam we did not switch on is left alone", m._hl04.on and m._hl04.disables == 0,
      f"disables={m._hl04.disables} now {'on' if m._hl04.on else 'off'}")

print("\n== focus clips to travel instead of failing the field ==")

m, focus, af = make(24985.0)
sent = m.move_focus(25000.04)          # what a sweep probing upward asks for
check("a hair past the limit is clipped, not refused", abs(sent - 25000.0) < 1e-6,
      f"sent {sent}")
check("and the axis actually moved", focus.sent and abs(focus.sent[-1] - 25000.0) < 1e-6,
      str(focus.sent))

sent = m.move_focus(-3.0)
check("below zero clips to zero", abs(sent - 0.0) < 1e-6, f"sent {sent}")

sent = m.move_focus(12000.0)
check("an in-range target is untouched", abs(sent - 12000.0) < 1e-6, f"sent {sent}")

print("\n== XY still refuses, and says how far out ==")
# Geometry is not a search: silently clipping a corner would shift every tile.
m2 = Scope.__new__(Scope)
try:
    m2._clamp(25000.04, (0.0, 25000.0), "X")
    raised = ""
except ScopeError as exc:
    raised = str(exc)
check("X out of travel raises", bool(raised), raised)
check("the message shows the overrun rather than rounding it away",
      "25000.0400" in raised or "25000.04" in raised, raised)

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All laser/limit checks passed.")
