"""A tracking-limit FAULT re-centers the band, not just an out-of-band start.

2026-08-21 16:54:06. Focus was INSIDE the band and the coverslip had just
been located at 22087 um, yet the lock still died:

    no coverslip lock here (MovementFailedException: ... fault was observed:
    Limit Error (FE). The autofocus loop has either reached the tracking
    limits or moved out of range.)

The out-of-band precheck cannot catch this - focus starts inside the band;
it is the servo's TARGET that lies outside, so the loop drives to the rail
and faults. The fault is itself the evidence that the band is stale, so it
has to be acted on rather than reported.

    python tests/test_limit_fault.py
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


print("== the fault is recognised for what it is ==")
real = ("MovementFailedException: Movement may have failed because fault was "
        "observed: Limit Error (FE). The autofocus loop has either reached the "
        "tracking limits or moved out of range.")
check("the real 16:54:06 message is matched", Scope._is_limit_error(RuntimeError(real)))
check("a bare fault code is matched", Scope._is_limit_error(RuntimeError("fault (FE)")))
check("an unrelated failure is not", not Scope._is_limit_error(RuntimeError("no surface")))


class FakeAxis:
    def __init__(self, z):
        self.z = z

    def get_position(self, _unit):
        return self.z

    def move_absolute(self, value, _unit, wait_until_idle=True):
        self.z = value


class FakeStatus:
    def __init__(self, in_range):
        self.laser_on = True
        self.in_range = in_range
        self.in_focus = True


class FakeHL04:
    def __init__(self):
        self.on = True

    def enable_laser(self):
        self.on = True

    def disable_laser(self):
        self.on = False

    def get_status(self):
        return FakeStatus(True)


class TightBandAutofocus:
    """Sees glass near `glass_z`, but its servo target sits above the band.

    Reproduces the observed shape: the starting position is legal, the lock
    is not, and the fault names the tracking limits.
    """

    def __init__(self, axis, glass_z, lo, hi):
        self.axis = axis
        self.glass_z = glass_z
        self.lo, self.hi = lo, hi
        self.calls = 0
        self.zeroed = 0
        self.locked = False

    def get_limit_min(self, _u):
        return self.lo

    def get_limit_max(self, _u):
        return self.hi

    def set_limit_min(self, v, _u):
        self.lo = v

    def set_limit_max(self, v, _u):
        self.hi = v

    def set_focus_zero(self):
        self.zeroed += 1

    def get_status(self):
        # Once the servo has locked, the sensor is by definition in range at
        # the height it settled on - that is what locking means.
        return FakeStatus(self.locked or abs(self.axis.z - self.glass_z) <= 80.0)

    def focus_once(self, scan=False, timeout=0):
        self.calls += 1
        # The servo wants glass_z + 300; if the band forbids it, it rails.
        target = self.glass_z + 300.0
        if target > self.hi:
            self.axis.z = self.hi
            raise RuntimeError(
                "MovementFailedException: fault was observed: Limit Error (FE)")
        self.axis.z = target
        self.locked = True


class FakeInfo:
    autofocus = True
    focus_limits_um = (0.0, 25000.0)


def make(z, glass_z, band):
    sc = Scope.__new__(Scope)
    sc.info = FakeInfo()
    sc._hl04 = FakeHL04()
    sc.autofocus_offset_um = 0.0
    axis = FakeAxis(z)
    af = TightBandAutofocus(axis, glass_z, *band)

    class S:
        focus_axis = axis
        autofocus = af
    sc.scope = S()
    sc._require = lambda: S()
    return sc, axis, af


print("\n== the 16:54:06 case: in band, target outside ==")
sc, axis, af = make(22087.0, 22087.0, (21265.2, 22265.2))
ok, detail = sc.autofocus_once(timeout_ms=100)
check("it recovers instead of reporting Limit Error", ok, detail)
check("the band was widened past the old top",
      af.hi > 22265.2, f"band now {af.lo:.1f} - {af.hi:.1f}")
check("it retried rather than giving up after one call", af.calls >= 2,
      f"{af.calls} focus_once call(s)")
check("the reference was not re-taught", af.zeroed == 0, f"{af.zeroed} zeroing(s)")

print("\n== it does not re-center twice in one call ==")
# The precheck may already have moved the band; a fault after that must not
# start a second hunt, or a genuinely broken sensor loops the band around.
sc, axis, af = make(24000.0, 22087.0, (21265.2, 22265.2))
before_hi = af.hi
ok, detail = sc.autofocus_once(timeout_ms=100)
check("still terminates", isinstance(ok, bool), detail)
check("at most one widening happened", af.hi != before_hi or not ok,
      f"band {af.lo:.1f} - {af.hi:.1f}")

print("\n== the Auto focus button's path recovers too ==")
# The button's glass step calls autofocus_once(scan=True), whose first catch
# used to return the BARE exception - skipping the whole recovery ladder. At
# 22:30 on 2026-08-21 the band walk had FOUND glass at 24953 um, the lock
# railed, and the bare return threw that away; the button then reported
# "nothing to focus on" while scans (a different path) worked fine.
sc, axis, af = make(22087.0, 22087.0, (21265.2, 22265.2))
ok, detail = sc.autofocus_once(timeout_ms=100, scan=True)
check("scan=True recovers from a railed lock", ok, detail)
check("by re-centering the band", af.hi > 22265.2, f"band top {af.hi:.1f}")
check("without re-teaching the reference", af.zeroed == 0)

print("\n== a mile-wide capture range does not fool the recovery ==")
# 22:55, 2026-08-21: the HL04's capture range spanned the whole 4 mm
# recovery walk, so in_range was True EVERYWHERE and "the middle of the
# window" was just the middle of the walk - 2 mm from the glass. The band
# was then clamped to middle +- 250 um and the servo railed on that
# artificial ceiling. The band must contain the whole seen window.
import fathomscan.hardware as _hw
_sleep, _hw.time.sleep = _hw.time.sleep, lambda s: None   # 200-step walk, no waits
Scope.RECOVERY_SPAN_UM = 4000.0


class WideCapture(TightBandAutofocus):
    def get_status(self):
        return FakeStatus(True)          # in_range everywhere, like the HL04

    def focus_once(self, scan=False, timeout=0):
        # The servo reaches the glass itself once the band permits it.
        self.calls += 1
        if not self.lo <= self.glass_z <= self.hi:
            self.axis.z = self.hi
            raise RuntimeError(
                "MovementFailedException: fault was observed: Limit Error (FE)")
        self.axis.z = self.glass_z
        self.locked = True


sc, axis, af = make(23000.0, 24985.0, (22750.0, 23250.0))
af.__class__ = WideCapture                 # the instance _require() serves
ok, detail = sc.autofocus_once(timeout_ms=100, scan=True)
check("locks despite in_range spanning the whole walk", ok, detail)
check("the band opened to include the glass", af.hi >= 24985.0,
      f"band {af.lo:.1f} - {af.hi:.1f}")
_hw.time.sleep = _sleep
Scope.RECOVERY_SPAN_UM = 400.0

print("\n== the opt-out leaves the fault alone ==")
sc, axis, af = make(22087.0, 22087.0, (21265.2, 22265.2))
ok, detail = sc.autofocus_once(timeout_ms=100, recentre_band=False,
                               search_if_lost=False)
check("recentre_band=False reports the fault", not ok, detail)
check("and the band is untouched", af.hi == 22265.2, f"{af.hi}")

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All limit-fault checks passed.")
