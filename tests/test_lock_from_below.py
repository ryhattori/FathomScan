"""The laser must always lock the SAME glass surface.

2026-08-23: the same XY produced coverslip locks 1.26 mm apart within
minutes (21589 and 22849). A slide-plus-coverslip stack gives the sensor two
reflections, and which one the servo grabs depends on where the lock starts -
so "the specimen is N um from the lock" meant nothing, which is how a
poisoned reference got taught twice in one day.

Starting the lock BELOW the lower surface settles it: the servo cannot reach
past a surface it starts beneath.

What this test mainly guards is the way that idea was first implemented and
what it cost. The first version walked up from far below watching for
in_range to switch on, on the theory that only the topmost surface can be
seen from long range. On this head in_range reads true across MILLIMETERS
("sees the coverslip at 4714.7 - 12554.7 um" while the glass sat at 21.6 mm),
so the retreat never terminated, bottomed out 13 mm low, locked onto nothing,
and left the tracking band re-centered in empty space - an 80-second press
that ended with no reference and the axis 7 mm from the sample.

    python tests/test_lock_from_below.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fathomscan.hardware as _hw  # noqa: E402
from fathomscan.hardware import Scope  # noqa: E402

_hw.time.sleep = lambda s: None

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


# The measured rig: coverslip at 21589 with the specimen just above it, the
# slide's own surface 1.26 mm higher. in_range is true EVERYWHERE, as it is
# on this head - so nothing here may navigate by it.
LOWER, UPPER = 21589.0, 22849.0


class Axis:
    def __init__(self, z):
        self.z = z
        self.moves = 0

    def get_position(self, _u):
        return self.z

    def move_absolute(self, v, _u, wait_until_idle=True):
        self.z = float(v)
        self.moves += 1


class Status:
    def __init__(self, in_range=True):
        self.laser_on = True
        self.in_range = in_range
        self.in_focus = in_range


class TwoSurfaceAF:
    """Locks the first surface AT OR ABOVE where the lock starts."""

    def __init__(self, axis, band=(21284.0, 22284.0)):
        self.axis = axis
        self.lo, self.hi = band
        self.locked_surface = None

    def get_status(self):
        return Status(True)              # in_range everywhere, like the HL04

    def get_limit_min(self, _u):
        return self.lo

    def get_limit_max(self, _u):
        return self.hi

    def set_limit_min(self, v, _u):
        self.lo = v

    def set_limit_max(self, v, _u):
        self.hi = v

    def focus_once(self, scan=False, timeout=0):
        if not self.lo <= self.axis.z <= self.hi:
            raise RuntimeError("Limit Error (FE)")
        target = LOWER if self.axis.z <= LOWER else UPPER
        self.locked_surface = 1 if target == LOWER else 2
        self.axis.z = target


class HL04:
    def __init__(self):
        self.on = True

    def get_status(self):
        return Status(True)

    def enable_laser(self):
        self.on = True

    def disable_laser(self):
        self.on = False


class Info:
    autofocus = True
    focus_limits_um = (0.0, 25000.0)


def scope_at(z, band=(21284.0, 22284.0)):
    sc = Scope.__new__(Scope)
    sc.info = Info()
    sc._hl04 = HL04()
    sc.autofocus_offset_um = 0.0
    axis = Axis(z)
    af = TwoSurfaceAF(axis, band)

    class S:
        focus_axis = axis
        autofocus = af
    sc.scope = S()
    sc._require = lambda: S()
    return sc, axis, af


print("== a lock started above the coverslip grabs the WRONG surface ==")
sc, axis, af = scope_at(21700.0)
af.focus_once()
check("from 21700 the naive lock lands on the slide, not the coverslip",
      af.locked_surface == 2, f"surface {af.locked_surface}")

print("\n== starting the lock below it grabs the coverslip, from any start ==")
for start in (21700.0, 22200.0, 21300.0):
    sc, axis, af = scope_at(start)
    ok, detail = sc.lock_from_below(anchor_z=LOWER + 200.0)
    check(f"started at {start:.0f}: locks the coverslip",
          ok and af.locked_surface == 1 and abs(axis.z - LOWER) < 1.0,
          f"ok={ok} surface={af.locked_surface} z={axis.z:.1f} ({detail})")
check("and the lock height was remembered",
      abs(getattr(sc, "_last_lock_z", 0.0) - LOWER) < 1.0,
      str(getattr(sc, "_last_lock_z", None)))
check("in a handful of moves, not a walk", axis.moves <= 3, f"{axis.moves}")

print("\n== it is BOUNDED: no walking off into empty travel ==")
# The 17:14 disaster: the approach must never drive the axis far from where
# it was asked to look, whatever in_range claims.
sc, axis, af = scope_at(21700.0)
sc.lock_from_below(anchor_z=LOWER + 200.0)
check("every height visited stayed near the anchor",
      abs(axis.z - LOWER) < 1000.0, f"{axis.z:.1f}")

print("\n== an anchor outside the band is refused, not chased ==")
sc, axis, af = scope_at(21700.0)
ok, detail = sc.lock_from_below(anchor_z=8600.0)
check("no lock is claimed", not ok, detail)
check("the reason names the band", "tracking band" in detail, detail)
check("and the axis did not move at all", axis.moves == 0, f"{axis.moves}")

print("\n== a lock that lands on the wrong surface is rejected ==")
# A stale anchor must not be laundered into a confident answer.
sc, axis, af = scope_at(21700.0)
ok, detail = sc.lock_from_below(anchor_z=22200.0, accept_um=200.0)
check("the far landing is refused", not ok, detail)
check("the reason gives the distance", "from the expected surface" in detail,
      detail)
check("and focus was put back where it started", abs(axis.z - 21700.0) < 1.0,
      f"{axis.z:.1f}")

print("\n== a failed lock restores the axis too ==")
sc, axis, af = scope_at(21700.0)


def always_fail(scan=False, timeout=0):
    raise RuntimeError("Limit Error (FE)")


af.focus_once = always_fail
ok, detail = sc.lock_from_below(anchor_z=LOWER + 200.0)
check("no lock is claimed", not ok, detail)
check("focus is back at the start", abs(axis.z - 21700.0) < 1.0, f"{axis.z:.1f}")

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All lock-from-below checks passed.")
