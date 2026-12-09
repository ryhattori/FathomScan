"""Scope logic checks with a fake Microscope - no hardware.

    python tests/test_hardware.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fathomscan.hardware import ChannelSpec, Scope, ScopeError, ScopeInfo  # noqa: E402

# The recovery hunt walks in 20 um steps with a 50 ms settle each; the
# production +/-4 mm span would make this suite crawl. The behavior under
# test is the same at any span.
Scope.RECOVERY_SPAN_UM = 400.0

FAILURES = []


def check(label, condition, detail=""):
    print(f"  {'PASS' if condition else 'FAIL'}  {label}" + (f"  {detail}" if not condition else ""))
    if not condition:
        FAILURES.append(label)


class FakeFilterChanger:
    def __init__(self, pos=3):
        self.pos = pos
        self.changes = []
        self.queries = 0

    def get_current_filter(self):
        self.queries += 1
        return self.pos

    def change(self, f):
        self.changes.append(f)
        self.pos = f

    def get_number_of_filters(self):
        return 6


class FakeChannel:
    def __init__(self):
        self.on_calls = 0
        self.off_calls = 0
        self.intensity = None

    def set_intensity(self, v):
        self.intensity = v

    def on(self):
        self.on_calls += 1

    def off(self):
        self.off_calls += 1

    def is_on(self):
        return self.on_calls > self.off_calls


class FakeIlluminator:
    def __init__(self):
        self.channels = {}

    def get_channel(self, n):
        return self.channels.setdefault(n, FakeChannel())

    def turn_off(self):
        for c in self.channels.values():
            c.off_calls += 1


class FakeMicroscope:
    def __init__(self, filter_pos=3):
        self.filter_changer = FakeFilterChanger(filter_pos)
        self.illuminator = FakeIlluminator()


def make_scope(filter_pos=3):
    s = Scope()
    s.scope = FakeMicroscope(filter_pos)
    s.info.n_filters = 6
    s._filter_pos = filter_pos
    return s


print("== shared multiband cube: turret must never move ==")
s = make_scope(3)
shared = [ChannelSpec(n, led, 3, 0.1, 30_000) for n, led in (("385", 1), ("473", 2), ("568", 3))]
for _ in range(4):  # four fields
    for spec in shared:
        s.select_channel(spec)
        s.channel_off(spec)

fc = s.scope.filter_changer
check("no turret movement at all", fc.changes == [], f"{fc.changes}")
check("no turret round trips either", fc.queries == 0, f"{fc.queries} queries")
check("each LED switched on once per field",
      all(s.scope.illuminator.get_channel(i).on_calls == 4 for i in (1, 2, 3)),
      str({i: s.scope.illuminator.get_channel(i).on_calls for i in (1, 2, 3)}))
check("each LED switched off again",
      all(s.scope.illuminator.get_channel(i).off_calls == 4 for i in (1, 2, 3)))
check("intensity applied", s.scope.illuminator.get_channel(1).intensity == 0.1)

print("\n== distinct filters: turret moves only when it must ==")
s = make_scope(1)
specs = [ChannelSpec("a", 1, 1, 0.1, 1000), ChannelSpec("b", 2, 2, 0.1, 1000),
         ChannelSpec("c", 3, 2, 0.1, 1000)]
for spec in specs:
    s.select_channel(spec)
fc = s.scope.filter_changer
check("moved once, to filter 2 only", fc.changes == [2], f"{fc.changes}")

print("\n== rejects a filter beyond the turret ==")
s = make_scope(3)
try:
    s.select_channel(ChannelSpec("x", 1, 99, 0.1, 1000))
    check("filter 99 rejected", False, "no exception")
except ScopeError as exc:
    check("filter 99 rejected", "only 6" in str(exc), str(exc))

print("\n== a failed turret move invalidates the cached position ==")
s = make_scope(1)


def boom(_f):
    raise RuntimeError("turret jammed")


s.scope.filter_changer.change = boom
try:
    s.select_channel(ChannelSpec("y", 1, 5, 0.1, 1000))
except ScopeError:
    pass
check("cache cleared after failure, not left stale", s._filter_pos is None, f"{s._filter_pos}")

print("\n== autofocus: laser handling and tracking band ==")


class FakeStatus:
    def __init__(self, laser_on=False, in_range=True, in_focus=True):
        self.laser_on = laser_on
        self.in_range = in_range
        self.in_focus = in_focus


class FakeHl04:
    def __init__(self, laser_on=False):
        self.laser_on_state = laser_on
        self.events = []

    def get_status(self):
        return FakeStatus(laser_on=self.laser_on_state)

    def enable_laser(self):
        self.laser_on_state = True
        self.events.append("on")

    def disable_laser(self):
        self.laser_on_state = False
        self.events.append("off")


class FakeAutofocus:
    def __init__(self, lo=1000.0, hi=2000.0, hl04=None, in_range=True):
        self.lo, self.hi = lo, hi
        self.focus_calls = 0
        self.zero_calls = 0
        self.laser_when_zeroed = None
        self._hl04 = hl04
        self._in_range = in_range

    def get_limit_min(self, unit=None):
        return self.lo

    def get_limit_max(self, unit=None):
        return self.hi

    def set_limit_min(self, value, unit=None):
        self.lo = value

    def set_limit_max(self, value, unit=None):
        self.hi = value

    def set_focus_zero(self):
        self.zero_calls += 1
        # The whole point: record whether the beam was on at this instant.
        self.laser_when_zeroed = self._hl04.laser_on_state if self._hl04 else None

    def focus_once(self, scan=False, timeout=-1):
        self.focus_calls += 1

    def get_status(self):
        return FakeStatus(in_range=self._in_range, in_focus=True)


class FakeAxis:
    def __init__(self, pos):
        self.pos = pos

    def get_position(self, unit=None):
        return self.pos

    def move_absolute(self, pos, unit=None, wait_until_idle=True):
        self.pos = float(pos)


class FakeScopeObj:
    def __init__(self, focus_pos, lo=1000.0, hi=2000.0, hl04=None, in_range=True):
        self.autofocus = FakeAutofocus(lo, hi, hl04, in_range)
        self.focus_axis = FakeAxis(focus_pos)


def af_scope(focus_pos, laser_on=False, lo=1000.0, hi=2000.0, in_range=True):
    sc = Scope()
    hl04 = FakeHl04(laser_on)
    sc.scope = FakeScopeObj(focus_pos, lo, hi, hl04, in_range)
    sc._hl04 = hl04
    sc.info.autofocus = True
    sc.info.focus_limits_um = (0.0, 25_000.0)
    return sc


sc = af_scope(focus_pos=1500.0, laser_on=False)
ok, detail = sc.autofocus_once(timeout_ms=100)
check("focuses when inside the band", ok, detail)
check("focus_once actually called", sc.scope.autofocus.focus_calls == 1)
check("laser was switched on then back off", sc._hl04.events == ["on", "off"], str(sc._hl04.events))
check("laser left OFF - no spot in the live view", not sc._hl04.laser_on_state)

sc = af_scope(focus_pos=1500.0, laser_on=True)
ok, _ = sc.autofocus_once(timeout_ms=100)
check("laser already on: left alone", sc._hl04.events == [], str(sc._hl04.events))
check("stays ON for the next field of a scan", sc._hl04.laser_on_state)

# Out of band used to be a dead end - it refused here and told the user to
# set the reference by hand. That was wrong, and 2026-08-21 showed why: the
# band is stored as reference_z +/- 500 um in AXIS coordinates, so it goes
# stale the moment the sample changes height, while the reference itself does
# not (the sensor reads objective-to-coverslip distance, which at focus is the
# working distance - a constant). The band is geometry the app set itself, so
# the app may re-derive it.
sc = af_scope(focus_pos=9999.0, laser_on=False)
ok, detail = sc.autofocus_once(timeout_ms=100)
check("out of band recovers instead of refusing", ok, detail)
check("the band was re-centered to include the surface",
      sc.scope.autofocus.lo <= sc.scope.focus_axis.get_position(None)
      <= sc.scope.autofocus.hi,
      f"band {sc.scope.autofocus.lo:.1f} - {sc.scope.autofocus.hi:.1f}")
check("the reference was NOT re-taught - that is calibration, not geometry",
      sc.scope.autofocus.zero_calls == 0, f"{sc.scope.autofocus.zero_calls} zeroing(s)")

# The opt-out still refuses, for callers that must not have the band moved.
sc = af_scope(focus_pos=9999.0, laser_on=False)
ok, detail = sc.autofocus_once(timeout_ms=100, recentre_band=False)
check("recentre_band=False refuses when focus is outside the band", not ok)
check("says where focus is and where the band is",
      "9999" in detail and "1000" in detail and "2000" in detail, detail)
check("did not attempt the move", sc.scope.autofocus.focus_calls == 0)

print("\n== out of capture range: retry with the sensor's search sweep ==")


class LostAutofocus(FakeAutofocus):
    """Fails a plain focus_once (no signal), succeeds when asked to search."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.plain_calls = 0
        self.search_calls = 0

    def focus_once(self, scan=False, timeout=-1):
        if scan:
            self.search_calls += 1
            return
        self.plain_calls += 1
        raise RuntimeError("Limit Error (FE): moved out of range")


sc = af_scope(focus_pos=1500.0, laser_on=True)
sc.scope.autofocus = LostAutofocus(1000.0, 2000.0, sc._hl04, True)
ok, detail = sc.autofocus_once(timeout_ms=100)
check("recovers when the surface is out of capture range", ok, detail)
check("tried the plain focus first", sc.scope.autofocus.plain_calls == 1)
check("then retried with the search sweep", sc.scope.autofocus.search_calls == 1)
check("says the search sweep was used", "search sweep" in detail, detail)

sc = af_scope(focus_pos=1500.0, laser_on=True)
sc.scope.autofocus = LostAutofocus(1000.0, 2000.0, sc._hl04, True)
ok, detail = sc.autofocus_once(timeout_ms=100, search_if_lost=False)
check("search can be turned off", not ok and sc.scope.autofocus.search_calls == 0, detail)


class HopelessAutofocus(LostAutofocus):
    def focus_once(self, scan=False, timeout=-1):
        if scan:
            self.search_calls += 1
        else:
            self.plain_calls += 1
        raise RuntimeError("Limit Error (FE)")


sc = af_scope(focus_pos=1500.0, laser_on=True)
sc.scope.autofocus = HopelessAutofocus(1000.0, 2000.0, sc._hl04, True)
ok, detail = sc.autofocus_once(timeout_ms=100)
check("gives up cleanly if the search also fails", not ok)
# Plain lock, the sensor's own search, then - because this fake sensor
# CLAIMS to see glass everywhere - one more search from the hunted height,
# and one final one after the band is re-centered. Four rungs, each tried at
# most once: the `recentred` flag makes the last unrepeatable, so this is
# bounded rather than a loop. A sensor that reports glass but cannot lock is
# broken, and retrying it forever would only hide that.
check("does not loop forever", sc.scope.autofocus.search_calls <= 3,
      f"{sc.scope.autofocus.search_calls} search attempts")
check("reports what was tried",
      "search sweep also failed" in detail or "failed even from" in detail, detail)

print("\n== setting the AF reference requires a live beam ==")
sc = af_scope(focus_pos=5000.0, laser_on=False)
detail = sc.set_autofocus_reference(band_um=500.0)
af = sc.scope.autofocus
check("focus zero was stored", af.zero_calls == 1)
check("LASER WAS ON at the moment zero was captured", af.laser_when_zeroed is True,
      f"laser_when_zeroed={af.laser_when_zeroed}")
check("laser switched back off afterwards", not sc._hl04.laser_on_state)
check("band centered on the current height", (af.lo, af.hi) == (4500.0, 5500.0),
      f"{(af.lo, af.hi)}")
check("reports what it did", "5000" in detail, detail)

sc = af_scope(focus_pos=5000.0, laser_on=True)
sc.set_autofocus_reference()
check("laser already on: left on", sc._hl04.laser_on_state)
check("still captured with the beam live", sc.scope.autofocus.laser_when_zeroed is True)

sc = af_scope(focus_pos=5000.0, laser_on=False, in_range=False)
try:
    sc.set_autofocus_reference()
    check("refuses when the sensor sees no surface", False, "no exception")
except ScopeError as exc:
    check("refuses when the sensor sees no surface", "in_range" in str(exc), str(exc)[:70])
    check("did not store a bogus zero", sc.scope.autofocus.zero_calls == 0)
    check("laser still switched back off", not sc._hl04.laser_on_state)

print("\n== focus offset: sensor locks on glass, images land on the specimen ==")


class OffsetAxis(FakeAxis):
    def move_absolute(self, position, unit=None, **kw):
        self.pos = position


class OffsetScopeObj(FakeScopeObj):
    def __init__(self, focus_pos, sensor_lands_at, hl04):
        super().__init__(focus_pos, 1000.0, 30000.0, hl04, True)
        self.focus_axis = OffsetAxis(focus_pos)
        self._sensor_lands_at = sensor_lands_at
        af = self.autofocus
        original = af.focus_once

        def focus_once(scan=False, timeout=-1):
            original(scan, timeout)
            self.focus_axis.pos = self._sensor_lands_at   # locks onto the coverslip
        af.focus_once = focus_once


def offset_scope(specimen_z, sensor_z):
    sc = Scope()
    hl04 = FakeHl04(True)
    sc.scope = OffsetScopeObj(specimen_z, sensor_z, hl04)
    sc._hl04 = hl04
    sc.info.autofocus = True
    sc.info.focus_limits_um = (0.0, 30_000.0)
    return sc


REFERENCE = 24122.30      # where set_focus_zero was taken; autofocus returns here

sc = offset_scope(24194.53, REFERENCE)
sc.autofocus_once()
check("with no offset, autofocus lands on the reference plane",
      abs(sc.scope.focus_axis.pos - REFERENCE) < 1e-6, f"{sc.scope.focus_axis.pos:.2f}")

sc = offset_scope(24194.53, REFERENCE)
sc.autofocus_offset_um = 40.0
ok, detail = sc.autofocus_once()
check("a positive offset shifts the target by exactly that much",
      abs(sc.scope.focus_axis.pos - (REFERENCE + 40.0)) < 1e-6,
      f"{sc.scope.focus_axis.pos:.2f}")
check("the applied offset is reported", "offset" in detail, detail)

sc = offset_scope(24194.53, REFERENCE)
sc.autofocus_offset_um = -25.0
sc.autofocus_once()
check("a negative offset shifts the other way",
      abs(sc.scope.focus_axis.pos - (REFERENCE - 25.0)) < 1e-6,
      f"{sc.scope.focus_axis.pos:.2f}")

sc = offset_scope(24194.53, REFERENCE)
sc.autofocus_offset_um = 40.0
sc.autofocus_once(apply_offset=False)
check("apply_offset=False ignores it",
      abs(sc.scope.focus_axis.pos - REFERENCE) < 1e-6, f"{sc.scope.focus_axis.pos:.2f}")

print("\n== channel spec validation ==")
for label, kwargs in [
    ("intensity > 1", dict(intensity=1.5)),
    ("intensity < 0", dict(intensity=-0.1)),
    ("led channel 0", dict(led_channel=0)),
    ("filter 0", dict(filter_position=0)),
    ("exposure 0", dict(exposure_us=0)),
]:
    base = dict(name="t", led_channel=1, filter_position=1, intensity=0.1, exposure_us=1000)
    base.update(kwargs)
    try:
        ChannelSpec(**base)
        check(label, False, "accepted invalid value")
    except ValueError:
        check(label, True)

print("\n== an unhomed turret (position 0) is not mistaken for a filter ==")
# The changer reports 0 before it has homed. scan_20260818_171610 logged
# "turret at filter 0 - applied to every channel": had select_channel cached
# that, it would have believed the turret was already in place and never
# moved it, imaging every channel through whatever cube sat in the beam.
s = make_scope(3)
s.scope.filter_changer.pos = 0
check("position 0 reads back as unknown, not as a filter", s.current_filter() is None,
      str(s.current_filter()))
s._filter_pos = s.current_filter()
s.select_channel(ChannelSpec("385", 1, 1, 0.1, 1000))
check("so the first channel really moves the turret to its filter",
      s.scope.filter_changer.changes == [1], str(s.scope.filter_changer.changes))
s.scope.filter_changer.pos = 4
check("a real position still reads back", s.current_filter() == 4)

print("\n== the lock hunts for the coverslip when the sensor cannot see it ==")
# scan_20260818_171610: every field failed with Limit Error from a z that had
# just locked 7 mm away. The sensor's optical capture range is far narrower
# than its travel band, and slide tilt had carried the glass out of view. The
# sensor's own search sweep only covers that narrow window about the current
# height, so the lock has to walk the band asking where the glass IS.


class TiltedSensor(FakeAutofocus):
    """Sees glass only within +/-40 um of `surface`; locks only from there."""

    def __init__(self, axis, surface, lo, hi, hl04):
        super().__init__(lo, hi, hl04, in_range=True)
        self.axis, self.surface = axis, surface
        self.attempts = []

    def _sees(self):
        return abs(self.axis.pos - self.surface) <= 40.0

    def focus_once(self, scan=False, timeout=-1):
        self.attempts.append((round(self.axis.pos, 1), scan))
        if not self._sees():
            raise RuntimeError("Limit Error (FE). The autofocus loop has either "
                               "reached the tracking limits or moved out of range.")
        self.focus_calls += 1
        self.axis.pos = self.surface

    def get_status(self):
        return FakeStatus(in_range=self._sees(), in_focus=self._sees())


MovingAxis = FakeAxis


def tilted_scope(start_z, surface_z, lo=21235.7, hi=22235.7):
    sc = Scope()
    hl04 = FakeHl04(False)
    axis = MovingAxis(start_z)
    obj = FakeScopeObj(start_z, lo, hi, hl04, True)
    obj.focus_axis = axis
    obj.autofocus = TiltedSensor(axis, surface_z, lo, hi, hl04)
    sc.scope, sc._hl04 = obj, hl04
    sc.info.autofocus = True
    sc.info.focus_limits_um = (0.0, 25_000.0)
    return sc, obj.autofocus, axis


# Glass 250 um below where the last lock left focus: direct lock fails, the
# search sweep fails, the hunt finds it.
sc, sensor, axis = tilted_scope(start_z=21745.4, surface_z=21495.0)
ok, detail = sc.autofocus_once()
check("the lock succeeds after hunting", ok, detail)
check("focus ended on the surface", abs(axis.pos - 21495.0) < 1.0, f"{axis.pos:.1f}")
check("it hunted rather than guessing: attempts from more than one height",
      len({a[0] for a in sensor.attempts}) >= 2, str(sensor.attempts))
check("the laser was left off afterwards", not sc._hl04.laser_on_state)

# Glass outside the tracking band AND outside the recovery span: it gives up,
# and says so. The whole-travel sweep added on 2026-08-23 runs first but
# cannot help here - it steps 200 um, and this sensor's window is 80 um wide.
# That is the deliberate trade (a fine sweep of 25 mm is 1250 probes, ~60 s,
# to reach the same answer); the mm-wide window this rig's HL04 actually
# reports is found easily, and that case is covered in test_band_recovery.
sc, sensor, axis = tilted_scope(start_z=21745.4, surface_z=22800.0)
ok, detail = sc.autofocus_once()
check("nothing in travel -> honest failure", not ok)
check("the message says the band was searched", "tracking band" in detail, detail)
check("focus was put back where it started", abs(axis.pos - 21745.4) < 1.0,
      f"{axis.pos:.1f}")

# Glass right here: no hunt, one lock, no wasted moves.
sc, sensor, axis = tilted_scope(start_z=21500.0, surface_z=21495.0)
ok, detail = sc.autofocus_once()
check("a direct lock is still a direct lock", ok and len(sensor.attempts) == 1,
      str(sensor.attempts))

print("\n== a single 'surface' sitting on the band limit is an artefact ==")
# scan_20260819_111728: every failed field logged "sees the coverslip at
# 22274.3 - 22274.3 um" - ONE sample, exactly at the top of the tracking band.
# That is the sensor reporting in_range at its travel extreme, not glass; the
# hunt locked from there and failed, and the tile was imaged blind.


class EdgeArtefactSensor(TiltedSensor):
    """Sees nothing anywhere - except it claims in_range at the band's top."""

    def _sees(self):
        return self.axis.pos >= self.hi - 1.0

    def focus_once(self, scan=False, timeout=-1):
        self.attempts.append((round(self.axis.pos, 1), scan))
        raise RuntimeError("Limit Error (FE)")


sc, _, axis = tilted_scope(start_z=21745.4, surface_z=0.0)
axis2 = axis
sc.scope.autofocus = EdgeArtefactSensor(axis2, 0.0, 21235.7, 22235.7, sc._hl04)
found = sc.find_surface()
check("the hunt does not report the band edge as the coverslip", found is None,
      f"returned {found}")
check("and puts focus back where it started", abs(axis2.pos - 21745.4) < 1.0,
      f"{axis2.pos:.1f}")


print("\n== writing the objective magnification to the HL04 ==")
# set_objective_parameters REPLACES the whole parameter set, so anything not
# sent back is lost. Read-modify-write, touching magnification only.


class _ObjAF(FakeAutofocus):
    """Like the HL04: it keeps its value for a magnification it has no setting
    for, without an error (4.0 left the real one at 5x on 2026-09-30)."""

    SETTINGS = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0)

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.written = None
        self.params = {"magnification": 5.0, "wavelength": 850.0,
                       "some_calibration": 1.234}

    def get_objective_parameters(self, objective):
        class _P:
            def __init__(s, n, v):
                s.name, s.value = n, v
        return [_P(n, v) for n, v in self.params.items()]

    def set_objective_parameters(self, objective, params):
        self.written = (objective, {p.name: p.value for p in params})
        for p in params:
            if p.name != "magnification" or p.value in self.SETTINGS:
                self.params[p.name] = p.value


_os_ = af_scope(focus_pos=1500.0, laser_on=False)
_os_.scope.autofocus = _ObjAF(1000.0, 2000.0, _os_._hl04, True)
_detail = _os_.set_objective_magnification(20.0)
_obj, _got = _os_.scope.autofocus.written
check("written to objective 1", _obj == 1, str(_obj))
check("magnification updated", abs(_got.get("magnification") - 20.0) < 1e-9,
      str(_got.get("magnification")))
check("other parameters preserved, not dropped",
      abs(_got.get("wavelength", 0) - 850.0) < 1e-9
      and abs(_got.get("some_calibration", 0) - 1.234) < 1e-9, str(_got))
check("the cached value follows", abs(_os_.info.magnification - 20.0) < 1e-9,
      str(_os_.info.magnification))
check("and it says what it preserved", "wavelength" in _detail, _detail)

# A 4x objective: the HL04 has no such setting and silently stays put. Read
# back, not assumed - the cache used to claim 4x while the device said 5x.
_detail = _os_.set_objective_magnification(4.0)
check("a magnification the HL04 has no setting for is still sent",
      abs(_os_.scope.autofocus.written[1]["magnification"] - 4.0) < 1e-9)
check("but the cache keeps what the device kept",
      abs(_os_.info.magnification - 20.0) < 1e-9, str(_os_.info.magnification))
check("and says so", "stays at 20x" in _detail and "no 4x setting" in _detail, _detail)


print("\n== HL04 discovery: the packet, the parser, the wire ==")
# The HL04 answers neither ping nor mDNS and its DHCP/link-local address
# CHANGES between sessions (2026-08-12: hours lost to a stale address).
# Discovery is one hand-rolled SNMPv2c sysName request; these pin the bytes
# and prove the loop against a real UDP socket - no hardware, loopback only.
from fathomscan.hardware import (_snmp_extract_name, _snmp_get_sysname,
                                 discover_hl04, list_serial_ports)

_pkt = _snmp_get_sysname()
check("the request is a small BER SEQUENCE", _pkt[0] == 0x30 and len(_pkt) < 64,
      _pkt.hex())
check("SNMP version 2c", _pkt[2:5] == bytes([0x02, 0x01, 0x01]), _pkt.hex())
check("community 'public'", b"public" in _pkt)
check("it asks for sysName.0",
      bytes([0x2B, 6, 1, 2, 1, 1, 5, 0]) in _pkt, _pkt.hex())

# A plausible GetResponse: same OID followed by an OCTET STRING name.
_resp = (b"\x30\x29\x02\x01\x01\x04\x06public\xa2\x1c\x02\x02\x5a\x17"
         b"\x02\x01\x00\x02\x01\x00\x30\x10\x30\x0e"
         b"\x06\x08\x2b\x06\x01\x02\x01\x01\x05\x00"
         b"\x04\x0cPFADT0090160")
check("the name parses out of a response",
      _snmp_extract_name(_resp) == "PFADT0090160", _snmp_extract_name(_resp))
check("garbage parses to empty, not an exception",
      _snmp_extract_name(b"\x00\x01\x02") == "")

import socket as _socket
import threading as _threading
_srv = _socket.socket(_socket.AF_INET, _socket.SOCK_DGRAM)
_srv.bind(("127.0.0.1", 0))
_port = _srv.getsockname()[1]


def _answer():
    try:
        _srv.settimeout(3.0)
        _data, _addr = _srv.recvfrom(2048)
        _srv.sendto(_resp, _addr)
    except Exception:  # noqa: BLE001
        pass


_t = _threading.Thread(target=_answer, daemon=True)
_t.start()
_found = discover_hl04(timeout_s=1.0, targets=[("127.0.0.1", _port)])
_t.join(timeout=3.0)
_srv.close()
check("a responder is found with its address and name",
      _found == [("127.0.0.1", "PFADT0090160")], str(_found))
check("no responders -> empty list, no exception",
      discover_hl04(timeout_s=0.3, targets=[("127.0.0.1", 1)]) == [])

# 2026-10-07: printers answer the SNMP broadcast too; only the head listens on
# its control port. A listener stands in for the head, a closed port for a printer.
from fathomscan.hardware import answers_on_port, verified_hl04  # noqa: E402
_tcp = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
_tcp.bind(("127.0.0.1", 0))
_tcp.listen(4)
_head_port = _tcp.getsockname()[1]
_closed = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
_closed.bind(("127.0.0.1", 0))
_printer_port = _closed.getsockname()[1]
_closed.close()                                  # nothing listens there now
check("a head listening on the port is recognised", answers_on_port("127.0.0.1", _head_port, 0.5))
check("a device refusing the port is not", not answers_on_port("127.0.0.1", _printer_port, 0.5))
check("verified_hl04 keeps only what listens, in order",
      verified_hl04([("127.0.0.1", "PFADT0090160"), ("127.0.0.2", "NPIDE6E44")], _head_port, 0.5)
      == [("127.0.0.1", "PFADT0090160")])
check("no responders, nothing verified", verified_hl04([], _head_port) == [])
_tcp.close()

check("the serial port list is a list and does not raise",
      isinstance(list_serial_ports(), list), str(list_serial_ports()))

print("\n== an unreferenced axis is homed at connect ==")
# 2026-08-23: the microscope and PC were restarted. All three axes reported
# `WR` (no reference position) and positions they had never measured - X
# 130.000 / Y 100.000 mm, both exactly at travel maximum, focus 24935. The
# app believed them, so every autofocus railed against limits computed from
# fiction and the user was told "Limit Error (FE)".


class HomeAxis:
    def __init__(self, homed):
        self.homed = homed
        self.homes = 0

    def is_homed(self):
        return self.homed

    def home(self, wait_until_idle=True):
        self.homes += 1
        self.homed = True


def _scope_with(focus, x, y):
    sc = Scope.__new__(Scope)
    sc.info = ScopeInfo()
    axes = {"focus": HomeAxis(focus), "X": HomeAxis(x), "Y": HomeAxis(y)}

    class S:
        focus_axis = axes["focus"]
        x_axis = axes["X"]
        y_axis = axes["Y"]
    sc._require = lambda: S()
    return sc, axes


sc, axes = _scope_with(False, False, False)
check("all three are reported unreferenced, focus first",
      sc.unhomed_axes() == ["focus", "X", "Y"], str(sc.unhomed_axes()))
done = sc.home_if_needed()
check("and all three are homed", done == ["focus", "X", "Y"], str(done))
check("focus was homed before the lateral axes",
      all(a.homes == 1 for a in axes.values()))

sc, axes = _scope_with(True, True, True)
check("a referenced machine is left alone", sc.home_if_needed() == [])
check("and nothing moved", all(a.homes == 0 for a in axes.values()))

sc, axes = _scope_with(True, False, True)
check("only the unreferenced axis is homed", sc.home_if_needed() == ["X"])
check("the others are not touched",
      axes["focus"].homes == 0 and axes["Y"].homes == 0)

# --- the filter turret ------------------------------------------------------
# Zaber asked whether the X-FCR06 was homed (2026-08-25): it was NOT - WR
# flag, is_homed False, changer reporting 0. The app homed focus, X and Y at
# connect and left the turret out, so the next scan would have commanded a
# filter change from an unknown origin.


def _scope_with_turret(focus, x, y, turret_homed, filters=6):
    sc = Scope.__new__(Scope)
    sc.info = ScopeInfo()
    sc._filter_pos = None
    axes = {"focus": HomeAxis(focus), "X": HomeAxis(x), "Y": HomeAxis(y),
            "turret": HomeAxis(turret_homed)}

    class Changer:
        device = type("D", (), {"get_axis": staticmethod(lambda i: axes["turret"])})()

        @staticmethod
        def get_current_filter():
            # a changer with no reference reports 0, which is not a filter
            return 1 if axes["turret"].homed else 0

        @staticmethod
        def get_number_of_filters():
            return filters

    class S:
        focus_axis = axes["focus"]
        x_axis = axes["X"]
        y_axis = axes["Y"]
        filter_changer = Changer()

    sc.scope = S()
    sc._require = lambda: S()
    return sc, axes


sc, axes = _scope_with_turret(True, True, True, turret_homed=False)
check("an unreferenced turret is reported, after the stage axes",
      sc.unhomed_axes() == ["turret"], str(sc.unhomed_axes()))
check("and it is homed", sc.home_if_needed() == ["turret"])
check("the stage axes were not touched",
      all(axes[k].homes == 0 for k in ("focus", "X", "Y")))
check("the cached filter is re-read AFTER homing, not left at None",
      sc._filter_pos == 1, f"cached {sc._filter_pos}")

sc, axes = _scope_with_turret(False, False, False, turret_homed=False)
check("focus still comes first when everything needs a reference",
      sc.unhomed_axes() == ["focus", "X", "Y", "turret"], str(sc.unhomed_axes()))

sc, axes = _scope_with_turret(True, True, True, turret_homed=True)
check("a referenced turret is left alone", sc.home_if_needed() == [])
check("and it did not move", axes["turret"].homes == 0)

sc, axes = _scope_with(True, True, True)      # a scope with no changer at all
check("a scope without a turret still reports nothing to home",
      sc.unhomed_axes() == [], str(sc.unhomed_axes()))

# The opt-out exists for machines whose focus homes towards the sample.
check("auto-homing defaults on",
      Scope(port="COMX").auto_home is True)
check("and can be turned off",
      Scope(port="COMX", auto_home=False).auto_home is False)

print("\n== a field is ready when the stage is ON target, not when it says idle ==")
# 2026-09-29: the X-ADR reaches its target 80-116 ms after the command and
# reports idle only 198-345 ms after it; frames 50 ms after arrival were as
# sharp as frames at idle. The wait follows the POSITION, then dwells.
import time as _time  # noqa: E402

import fathomscan.hardware as _hw  # noqa: E402


class ArrivingAxis:
    """Reaches its target after `polls` position reads; idle much later."""

    def __init__(self, start, target, polls, stalls=False):
        self.start, self.target, self.polls = start, target, polls
        self.stalls = stalls
        self.reads = 0
        self.idle_waits = 0

    def get_position(self, unit=None):
        self.reads += 1
        if self.stalls:
            return self.start + 0.5 * (self.target - self.start)
        frac = min(1.0, self.reads / self.polls)
        return self.start + frac * (self.target - self.start)

    def wait_until_idle(self):
        self.idle_waits += 1


def _arrival_scope(x_axis, y_axis):
    sc = Scope.__new__(Scope)
    sc.info = ScopeInfo()

    class S:
        pass
    sc.scope = S()
    sc.scope.x_axis, sc.scope.y_axis = x_axis, y_axis
    return sc


xa, ya = ArrivingAxis(0.0, 3049.6, 6), ArrivingAxis(500.0, 500.0, 1)
sc = _arrival_scope(xa, ya)
t = _time.perf_counter()
sc.wait_xy_arrived(3049.6, 500.0)
spent = _time.perf_counter() - t
check("it polls the position until the axis is on target", xa.reads == 6,
      f"{xa.reads} reads")
check("and never waits for the controller's idle", xa.idle_waits == 0
      and ya.idle_waits == 0)
check("then dwells for the image to settle",
      spent >= _hw.ARRIVAL_DWELL_S * 0.9, f"{spent * 1000:.0f} ms")
stuck = ArrivingAxis(0.0, 3049.6, 6, stalls=True)
sc = _arrival_scope(stuck, ArrivingAxis(0.0, 0.0, 1))
sc.wait_xy_arrived(3049.6, 0.0, timeout_s=0.05)
check("an axis that stops short is handed to the controller's idle wait "
      "(which raises if the move failed)", stuck.idle_waits == 1,
      f"{stuck.idle_waits} idle waits")

print("\n== focus: at the target, not idle - and only a target move_focus sent ==")


class MovingFocus(ArrivingAxis):
    def move_absolute(self, target, unit=None, wait_until_idle=True):
        self.start, self.target, self.reads = self.target, target, 0
        if wait_until_idle:
            self.idle_waits += 1

    def move_relative(self, delta, unit=None, wait_until_idle=True):
        self.move_absolute(self.target + delta, unit, wait_until_idle)


def _focus_scope(axis):
    sc = Scope.__new__(Scope)
    sc.info = ScopeInfo()

    class S:
        pass
    sc.scope = S()
    sc.scope.focus_axis = axis
    return sc


fa = MovingFocus(24000.0, 24000.0, 3)
sc = _focus_scope(fa)
sc.move_focus(24015.0, wait=False)
sc.wait_focus_arrived()
check("a commanded move is waited for by position", fa.reads == 3 and fa.idle_waits == 0,
      f"{fa.reads} reads, {fa.idle_waits} idle waits")
sc._focus_target = None                     # e.g. the HL04 moved it since
sc.wait_focus_arrived()
check("an unknown target falls back to the controller's idle",
      fa.idle_waits == 1, f"{fa.idle_waits} idle waits")
sc.scope.x_axis = sc.scope.y_axis = MovingFocus(0.0, 0.0, 1)
sc.move_focus(24030.0, wait=False)
sc.jog(dz_um=5.0)
check("a jog forgets the target, so the next wait is the controller's idle",
      getattr(sc, "_focus_target", None) is None)
sc.info.autofocus = False
sc.move_focus(24030.0, wait=False)
sc.autofocus_once()
check("an autofocus that cannot run moves nothing and forgets nothing",
      sc._focus_target == 24030.0, str(sc._focus_target))

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All hardware checks passed.")
