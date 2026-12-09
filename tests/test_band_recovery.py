"""A sample that moved does not require setting the reference by hand.

2026-08-21: a slide re-seated 3.2 mm from where the reference was taught put
the focus axis outside the HL04 tracking band. Two pieces of code then
deadlocked against each other:

  - autofocus_once refused as soon as it saw focus outside the band, before
    ever trying to recover;
  - find_surface, the routine that recovers a lost surface, clamped its own
    search to that same stale band - so even when reached it could only look
    where the glass was not.

Every field logged "Limit Error (FE)" and the only way out was a manual
reference reset. It should not be: the band is stored as reference_z +/- 500
um in AXIS coordinates and goes stale when the sample moves, but the
REFERENCE does not - the sensor reads objective-to-coverslip distance, and at
focus that is the working distance, a constant.

So the band may be re-centered automatically. set_focus_zero() may NOT: that
is calibration, and a hunt that locked onto the wrong surface would silently
redefine focus by a slide thickness.

    python tests/test_band_recovery.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fathomscan.hardware import Scope  # noqa: E402

# The recovery hunt walks in 20 um steps with a 50 ms settle each; the
# production +/-4 mm span would make this suite crawl. The behavior under
# test is the same at any span.
Scope.RECOVERY_SPAN_UM = 400.0

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


class FakeAxis:
    def __init__(self, z):
        self.z = z

    def get_position(self, _unit):
        return self.z

    def move_absolute(self, value, _unit, wait_until_idle=True):
        self.z = value


class FakeStatus:
    def __init__(self, laser_on=True, in_range=True):
        self.laser_on = laser_on
        self.in_range = in_range
        self.in_focus = True


class FakeHL04:
    def __init__(self):
        self.on = False

    def enable_laser(self):
        self.on = True

    def disable_laser(self):
        self.on = False

    def get_status(self):
        return FakeStatus(self.on)


class FakeAutofocus:
    """Sees glass only within +/- 30 um of `glass_z`, and honours its limits."""

    def __init__(self, axis, glass_z, lo, hi):
        self.axis = axis
        self.glass_z = glass_z
        self.lo, self.hi = lo, hi
        self.zeroed = 0
        self.limit_writes = []

    def get_limit_min(self, _u):
        return self.lo

    def get_limit_max(self, _u):
        return self.hi

    def set_limit_min(self, v, _u):
        self.lo = v
        self.limit_writes.append(("min", v))

    def set_limit_max(self, v, _u):
        self.hi = v
        self.limit_writes.append(("max", v))

    def set_focus_zero(self):
        self.zeroed += 1

    def get_status(self):
        return FakeStatus(True, abs(self.axis.z - self.glass_z) <= 30.0)

    def focus_once(self, scan=False, timeout=0):
        if not self.lo <= self.axis.z <= self.hi:
            raise RuntimeError("Limit Error (FE)")
        if abs(self.axis.z - self.glass_z) > 30.0:
            raise RuntimeError("no surface")
        self.axis.z = self.glass_z


class FakeInfo:
    autofocus = True
    focus_limits_um = (0.0, 25000.0)


def make(z, glass_z, band):
    sc = Scope.__new__(Scope)
    sc.info = FakeInfo()
    sc._hl04 = FakeHL04()
    sc.autofocus_offset_um = 0.0
    axis = FakeAxis(z)
    af = FakeAutofocus(axis, glass_z, *band)

    class S:
        focus_axis = axis
        autofocus = af
    sc.scope = S()
    sc._require = lambda: S()
    return sc, axis, af


print("== the exact 2026-08-21 case ==")
# Reference taught this morning at 21765; slide re-seated, glass now at 24985.
sc, axis, af = make(24985.0, 24985.0, (21265.2, 22265.2))
ok, detail = sc.autofocus_once()
check("it locks instead of demanding a manual reference", ok, detail)
check("the band was re-centered on the glass",
      af.lo <= 24985.0 <= af.hi, f"band now {af.lo:.1f} - {af.hi:.1f}")
check("the reference was NOT silently re-taught", af.zeroed == 0,
      f"set_focus_zero called {af.zeroed}x")
check("focus ended on the glass", abs(axis.z - 24985.0) < 1e-6, f"z {axis.z}")

print("\n== a band that is still good is left alone ==")
sc, axis, af = make(21800.0, 21800.0, (21265.2, 22265.2))
ok, _ = sc.autofocus_once()
check("in-band lock succeeds", ok)
check("no limits were rewritten", not af.limit_writes, str(af.limit_writes))

print("\n== no glass anywhere still asks the user ==")
# Nothing reflective in travel: recovery must fail honestly, not loop.
sc, axis, af = make(24985.0, 99999.0, (21265.2, 22265.2))
ok, detail = sc.autofocus_once()
check("reports a miss", not ok, detail)
check("and says what to do", "set the autofocus reference" in detail, detail)

print("\n== the opt-out still refuses without hunting ==")
sc, axis, af = make(24985.0, 24985.0, (21265.2, 22265.2))
ok, detail = sc.autofocus_once(recentre_band=False)
check("recentre_band=False keeps the old behavior", not ok, detail)
check("and leaves the band untouched", not af.limit_writes, str(af.limit_writes))

print("\n== find_surface can look outside a stale band ==")
sc, axis, af = make(24985.0, 24985.0, (21265.2, 22265.2))
check("band-respecting hunt finds nothing (the glass is outside it)",
      sc.find_surface(respect_band=True) is None)
axis.z = 24985.0
found = sc.find_surface(respect_band=False)
check("travel-wide hunt finds the glass", found is not None and abs(found - 24985.0) < 60.0,
      f"found {found}")


print("\n== the recovery walk locates coarsely before mapping finely ==")
# 2026-08-22 09:23: the +/-4 mm recovery walk probed ~400 points at 20 um /
# 50 ms and took 66 SECONDS to report a window the sensor sees from
# millimeters away (in_range true across 18273-24993 um). Long walks now
# locate at 10x the step first and accelerate the extent mapping once a
# window proves wide; a genuinely narrow window still falls back to the
# original fine walk.
import fathomscan.hardware as _hw
_saved_sleep, _hw.time.sleep = _hw.time.sleep, lambda s: None


class CountingAxis(FakeAxis):
    def __init__(self, z):
        super().__init__(z)
        self.moves = 0

    def move_absolute(self, value, _unit, wait_until_idle=True):
        self.moves += 1
        super().move_absolute(value, _unit, wait_until_idle)


class WindowAF(FakeAutofocus):
    """in_range inside [win_lo, win_hi] only."""

    def __init__(self, axis, lo, hi, win_lo, win_hi):
        super().__init__(axis, (win_lo + win_hi) / 2.0, lo, hi)
        self.win = (win_lo, win_hi)

    def get_status(self):
        return FakeStatus(True, self.win[0] <= self.axis.z <= self.win[1])


def hunt(win_lo, win_hi, start=21000.0):
    sc = Scope.__new__(Scope)
    sc.info = FakeInfo()
    sc._hl04 = FakeHL04()
    sc._hl04.on = True
    sc.autofocus_offset_um = 0.0
    axis = CountingAxis(start)
    af = WindowAF(axis, 0.0, 25000.0, win_lo, win_hi)

    class S:
        focus_axis = axis
        autofocus = af
    sc.scope = S()
    sc._require = lambda: S()
    found = sc.find_surface(span_um=8000.0, respect_band=False)
    return found, axis.moves


# The 09:23 shape: the sensor sees the surface across the whole walk.
found, moves = hunt(17000.0, 25000.0)
check("a mile-wide window is found", found is not None, str(found))
check("in a fraction of the old probe count", moves < 120,
      f"{moves} moves (the fine walk needed ~400+)")

# A narrow window the coarse pass happens to land on.
found, moves = hunt(23000.0 - 15.0, 23000.0 + 15.0)
check("a narrow window on the coarse lattice is found", found is not None
      and abs(found - 23000.0) < 40.0, f"{found} in {moves} moves")

# A narrow window BETWEEN coarse probes: only the fine fallback can see it.
found, moves = hunt(23110.0 - 15.0, 23110.0 + 15.0)
check("a narrow window off the lattice still falls back to the fine walk",
      found is not None and abs(found - 23110.0) < 40.0,
      f"{found} in {moves} moves")

print("\n== a remembered LOCK re-centers the band with no walk at all ==")
# The anchor is a height the servo actually reached and held. An earlier
# version asked instead "is in_range true right here?" - which on this head is
# true across MILLIMETERS, so it was not evidence of anything. On 2026-08-23 it
# accepted 22291 um as "the surface" 526 um above the plane the same scan had
# locked 14 s earlier, opened the band to 18291-25000, and a band that wide no
# longer excludes the other glass surface: the servo settled ~1 mm high and
# Auto focus taught the reference there, where it survived four presses.


def scope_at(z, win_lo, win_hi, laser=True):
    sc = Scope.__new__(Scope)
    sc.info = FakeInfo()
    sc._hl04 = FakeHL04()
    sc._hl04.on = laser
    sc.autofocus_offset_um = 0.0
    axis = CountingAxis(z)
    af = WindowAF(axis, 22750.0, 23250.0, win_lo, win_hi)

    class S:
        focus_axis = axis
        autofocus = af
    sc.scope = S()
    sc._require = lambda: S()
    return sc, axis, af


sc, axis, af = scope_at(22291.0, 17000.0, 25000.0)   # the 2026-08-23 numbers
sc._last_lock_z = 21764.9                            # locked 14 s earlier
af.lo, af.hi = 21303.0, 22303.0
err = sc._recentre_band()
check("recovery succeeds", err is None, str(err))
check("with no axis moves at all", axis.moves == 0, f"{axis.moves} moves")
check("the band is centered on the LOCK, not on where focus drifted to",
      abs((af.lo + af.hi) / 2.0 - 21764.9) < 1.0,
      f"band {af.lo:.1f} - {af.hi:.1f}")
check("and keeps its width, so the other glass surface stays outside it",
      abs((af.hi - af.lo) - 1000.0) < 1.0, f"{af.hi - af.lo:.1f} um wide")
check("in_range being true where focus sits proves nothing here",
      af.lo <= 22291.0 <= af.hi is False or (af.hi - af.lo) < 2000.0,
      f"band {af.lo:.1f} - {af.hi:.1f}")

# No remembered lock (a cold session): it must WALK rather than believe
# in_range where it happens to be standing.
sc, axis, af = scope_at(23000.0, 17000.0, 25000.0, laser=False)
err = sc._recentre_band()
check("with no remembered lock it walks instead", err is None and axis.moves > 2,
      f"err {err}, {axis.moves} moves")
check("and the walk restored the laser it borrowed", sc._hl04.on is False)

print("\n== a second recovery starts where glass was last seen ==")
# A railed servo can leave the axis further from the glass than the
# recovery span reaches. The remembered surface height turns that from a
# miss into a hit.
sc, axis, af = scope_at(22850.0, 22985.0, 23015.0)   # narrow real window
err = sc._recentre_band()
moves1 = axis.moves
check("first recovery walks to the window", err is None, str(err))
axis.z = 22650.0        # out of span of the window; only the memory helps
axis.moves = 0
err = sc._recentre_band()
check("second recovery succeeds from out of span, via the memory",
      err is None, str(err))
check("and cheaply", axis.moves < 25, f"{axis.moves} moves")

print("\n== coarse probes do not pay the fine settle ==")
sleeps = []
_hw.time.sleep = lambda t: sleeps.append(t)
found, moves = hunt(17000.0, 25000.0)
check("the wide window is still found", found is not None, str(found))
check("total settle time is well under the all-fine cost",
      sum(sleeps) < 0.05 * len(sleeps) * 0.7,
      f"{sum(sleeps):.2f}s across {len(sleeps)} sleeps")

print("\n== a freshly homed axis still finds the surface ==")
# 2026-08-23: microscope and PC restarted, so every axis came up with no
# reference position. Homing fixes the fiction, but leaves focus at the home
# end - ~21 mm from the working plane, where a +/-4 mm recovery walk sees
# nothing at all and the user was told to focus by hand. A coarse sweep of the
# whole travel now runs before conceding.
sc, axis, af = scope_at(0.0, 18000.0, 25000.0)     # homed to 0; glass mm-wide
af.lo, af.hi = 21293.3, 22293.3                    # yesterday's band
err = sc._recentre_band()
check("recovery succeeds from the home end", err is None, str(err))
check("focus left the home end for the surface", 18000.0 <= axis.z <= 25000.0,
      f"focus at {axis.z:.1f}")
# Focus outside the band searches around the BAND, not around wherever the
# axis happens to be parked - so this one costs a short walk, not a sweep.
check("cheaply, because the band said where to look", axis.moves < 40,
      f"{axis.moves} moves")

# And when even the band is stale, the whole-travel sweep is the backstop.
sc, axis, af = scope_at(0.0, 18000.0, 25000.0)
af.lo, af.hi = 100.0, 200.0                        # a band nowhere near glass
err = sc._recentre_band()
check("a stale band falls back to sweeping the travel", err is None, str(err))
check("and finds the surface anyway", 18000.0 <= axis.z <= 25000.0,
      f"focus at {axis.z:.1f}")
check("without a fine walk of 25 mm", axis.moves < 300, f"{axis.moves} moves")

# Nothing anywhere in travel is still an honest failure.
sc, axis, af = scope_at(0.0, 90000.0, 95000.0)
err = sc._recentre_band()
check("no surface in travel -> it says so", err is not None and
      "manually" in err, str(err))

print("\n== a railed lock says WHICH axis ran out ==")
# 2026-08-23 13:58: the XY stage was parked at 130.000 / 100.000 mm - the far
# corner of travel, ~100 mm from the slide - so the sensor ranged on the stage
# plate at a distance the 25 mm focus axis could never reach. Every retry
# railed, and all the user was told was "MovementFailedException".
sc, axis, af = scope_at(24985.0, 17000.0, 25000.0)
sc.info.x_limits_um = (0.0, 130000.0)
sc.info.y_limits_um = (0.0, 100000.0)


def at(value):
    return type("Ax", (), {"get_position": lambda self, _u: value})()


class EdgeS:
    focus_axis = axis
    autofocus = af
    x_axis = at(130000.0)
    y_axis = at(100000.0)


sc._require = lambda: EdgeS()
hint = sc._out_of_reach_hint()
check("the focus travel end is named", "top of its travel" in hint, hint)
check("the stage edge is named", "end of X and Y travel" in hint, hint)
check("with the position in mm", "130.0, 100.0 mm" in hint, hint)

# Quiet when both axes sit comfortably inside travel - the slide's own
# coordinates from scan_20260822_102813.
axis.z = 22000.0
EdgeS.x_axis = at(16900.0)
EdgeS.y_axis = at(25300.0)
check("and it stays quiet in the ordinary case", sc._out_of_reach_hint() == "",
      repr(sc._out_of_reach_hint()))

_hw.time.sleep = _saved_sleep

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All band recovery checks passed.")
