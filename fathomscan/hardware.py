"""Zaber Nucleus hardware wrapper.

Wraps zaber-motion so the acquisition engine deals in plain micrometers and
named channels rather than device addresses.

Connections default to `direct=False`, which routes through the Zaber Launcher
message router. That means this app can share COM3 with Launcher rather than
requiring it to be closed - verified working against the live chain.

That convenience is not free: EVERY device command then makes an extra hop
through another process. Set `FATHOMSCAN_DIRECT=1` to open the port directly
instead and measure the difference - Launcher must be closed, or the port is
already held and the open fails. The mode in use is logged on connect.

The autofocus head is Zaber's **HL04**, and that is the name used throughout
this application. zaber-motion still calls its provider class
`WdiAutofocusProvider` after the OEM, and the module's MAC address registers to
WDI Wise Device Inc., but the product is the HL04.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Optional

from zaber_motion import Units
from zaber_motion.ascii import Connection
from zaber_motion.microscopy import Microscope, ThirdPartyComponents, WdiAutofocusProvider

from . import waits

log = logging.getLogger(__name__)

UM = Units.LENGTH_MICROMETRES

# A field step is "arrived" once both XY axes read within this of their
# targets, and ready for an exposure this long after - see
# Scope.wait_xy_arrived for the measurement. A move that has not arrived
# within the timeout is handed to the controller's own idle wait instead.
ARRIVAL_TOLERANCE_UM = 1.0
ARRIVAL_DWELL_S = 0.05
ARRIVAL_TIMEOUT_S = 3.0
# The focus axis is "arrived" within this of its target: a tenth of the
# ~+/-5 um depth of field at 4x (Scope.wait_focus_arrived).
FOCUS_ARRIVAL_UM = 0.5
MS = Units.TIME_MILLISECONDS


def _direct_from_env() -> bool:
    """Whether to bypass the Launcher message router.

    Off by default because sharing the port with Launcher is what makes this
    app usable alongside Zaber's own tools. Worth turning on to find out what
    the routing costs: every command pays the extra hop, and a field issues
    a dozen of them.
    """
    return (os.environ.get("FATHOMSCAN_DIRECT", "").strip().lower()
            in ("1", "true", "yes", "on"))


@dataclass
class ChannelSpec:
    """One imaging channel: an LED, a filter cube, and its exposure."""

    name: str
    led_channel: int
    filter_position: int
    # Full illumination and a long exposure at 0 dB gain, rather than a tenth
    # of the light amplified by 36 dB: the gain multiplies read noise with the
    # signal, and the grain that produces reads as poor focus. See
    # tests/test_imaging_defaults.py.
    intensity: float = 1.00
    exposure_us: float = 300_000.0
    enabled: bool = True
    # Camera gain for this channel's exposures. 0 dB unless a channel is so
    # dim that a longer exposure is impractical; see the note above.
    gain_db: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.intensity <= 1.0:
            raise ValueError(f"{self.name}: intensity must be 0..1, got {self.intensity}")
        if self.gain_db < 0.0:
            raise ValueError(f"{self.name}: gain_db must be >= 0, got {self.gain_db}")
        if self.led_channel < 1:
            raise ValueError(f"{self.name}: led_channel must be >= 1, got {self.led_channel}")
        if self.filter_position < 1:
            raise ValueError(f"{self.name}: filter_position must be >= 1, got {self.filter_position}")
        if self.exposure_us <= 0:
            raise ValueError(f"{self.name}: exposure_us must be positive, got {self.exposure_us}")


@dataclass
class LedInfo:
    """An illuminator channel as the hardware describes itself."""

    channel: int
    peak_nm: Optional[float] = None
    fwhm_nm: Optional[float] = None
    flux_max: Optional[float] = None
    active: bool = True

    @property
    def label(self) -> str:
        return f"{self.peak_nm:.0f}" if self.peak_nm else f"ch{self.channel}"

    def describe(self) -> str:
        return f"LED {self.channel} = {self.label} nm" + ("" if self.active else "  [INACTIVE]")


def list_serial_ports() -> list[str]:
    """The machine's actual COM ports, from the registry.

    The port combo used to offer a hard-coded COM3/COM4/COM5 - one more
    development-rig assumption. HKLM\\HARDWARE\\DEVICEMAP\\SERIALCOMM is
    maintained by Windows itself and needs no third-party package. Returns
    [] on any failure (or off Windows); the combo stays editable either way.
    """
    try:
        import winreg
        out = []
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DEVICEMAP\SERIALCOMM") as key:
            i = 0
            while True:
                try:
                    _name, value, _t = winreg.EnumValue(key, i)
                except OSError:
                    break
                out.append(str(value))
                i += 1
        return sorted(out, key=lambda p: (len(p), p))
    except Exception:  # noqa: BLE001
        return []


# SNMPv2c GetRequest for sysName.0 (1.3.6.1.2.1.1.5.0), community "public".
# The HL04 answers neither ping nor mDNS; this broadcast is how Zaber's own
# Launcher finds it. Hand-rolled BER because it is one fixed 40-byte packet
# and a dependency would be heavier than the bytes.
_SYSNAME_OID = bytes([0x2B, 0x06, 0x01, 0x02, 0x01, 0x01, 0x05, 0x00])


def _ber(tag: int, payload: bytes) -> bytes:
    if len(payload) < 0x80:
        return bytes([tag, len(payload)]) + payload
    body = len(payload).to_bytes((len(payload).bit_length() + 7) // 8, "big")
    return bytes([tag, 0x80 | len(body)]) + body + payload


def _snmp_get_sysname(request_id: int = 0x5A17) -> bytes:
    oid = _ber(0x06, _SYSNAME_OID)
    varbind = _ber(0x30, oid + _ber(0x05, b""))            # OID + NULL
    pdu = _ber(0xA0,
               _ber(0x02, request_id.to_bytes(2, "big"))   # request-id
               + _ber(0x02, b"\x00")                        # error-status
               + _ber(0x02, b"\x00")                        # error-index
               + _ber(0x30, varbind))
    return _ber(0x30, _ber(0x02, b"\x01")                   # version 2c
                + _ber(0x04, b"public") + pdu)


def _snmp_extract_name(data: bytes) -> str:
    """The OCTET STRING that follows the sysName OID, best effort.

    The source ADDRESS is the discovery result; the name is a label. So this
    parses loosely: find the OID, take the next OCTET STRING, and fail to ""
    rather than reject a slightly unusual encoder.
    """
    i = data.find(_SYSNAME_OID)
    while i != -1:
        j = i + len(_SYSNAME_OID)
        if j + 2 <= len(data) and data[j] == 0x04:
            length = data[j + 1]
            if length < 0x80 and j + 2 + length <= len(data):
                try:
                    return data[j + 2:j + 2 + length].decode("ascii", "replace")
                except Exception:  # noqa: BLE001
                    return ""
        i = data.find(_SYSNAME_OID, i + 1)
    return ""


def discover_hl04(timeout_s: float = 2.0,
                  targets: Optional[list[tuple[str, int]]] = None
                  ) -> list[tuple[str, str]]:
    """Find HL04 heads on the network: [(address, sysName-or-\"\"), ...].

    Broadcasts the sysName request to the link-local and global broadcast
    addresses (the HL04 sits on DHCP with link-local fallback, so its
    address CHANGES between sessions - see the 2026-08-12 outage notes) and
    collects every responder until the timeout. Anything that answers SNMP
    on this instrument network is a candidate; the caller verifies by
    opening the WDI port. `targets` overrides the destinations for tests.
    """
    import socket
    packet = _snmp_get_sysname()
    dests = targets or [("169.254.255.255", 161), ("255.255.255.255", 161)]
    found: dict[str, str] = {}
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.settimeout(0.25)
        for dest in dests:
            try:
                sock.sendto(packet, dest)
            except OSError as exc:
                log.debug("SNMP broadcast to %s failed: %s", dest, exc)
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                data, (addr, _port) = sock.recvfrom(2048)
            except (TimeoutError, OSError):
                continue
            if addr not in found:
                found[addr] = _snmp_extract_name(data)
                log.info("SNMP responder at %s (%s)", addr,
                         found[addr] or "no name")
    finally:
        sock.close()
    return sorted(found.items())


HL04_PORT = 27
# The head's link-local address on this rig when no DHCP server answers it.
DEFAULT_HL04_HOST = "169.254.66.83"


def answers_on_port(addr: str, port: int = HL04_PORT, timeout_s: float = 0.5) -> bool:
    """Whether `addr` accepts a TCP connection on the HL04's control port.

    SNMP alone cannot tell the head from the office printers that answer the
    same broadcast: on 2026-10-07 the head did not answer at first (it was
    still starting), five printers did, Find put the first printer's address
    in the box, and every launch after that tried the printer first. Only the
    HL04 listens on port 27 - the printers refused it - so a connect that is
    accepted, then closed at once, is the test.
    """
    import socket
    try:
        with socket.create_connection((addr, int(port)), timeout=timeout_s):
            return True
    except OSError:
        return False


def verified_hl04(found: list, port: int = HL04_PORT, timeout_s: float = 0.5) -> list:
    """The responders from discover_hl04() that accept the HL04 port, in the
    order given. Probed together, so a room of printers costs one timeout."""
    from concurrent.futures import ThreadPoolExecutor
    if not found:
        return []
    with ThreadPoolExecutor(max_workers=min(16, len(found))) as pool:
        ok = list(pool.map(lambda item: answers_on_port(item[0], port, timeout_s), found))
    return [item for item, good in zip(found, ok) if good]


@dataclass
class ScopeInfo:
    devices: list[str] = field(default_factory=list)
    n_filters: int = 0
    led_channels: list[int] = field(default_factory=list)
    leds: list[LedInfo] = field(default_factory=list)
    autofocus: bool = False
    magnification: Optional[float] = None
    x_limits_um: tuple[float, float] = (0.0, 0.0)
    y_limits_um: tuple[float, float] = (0.0, 0.0)
    focus_limits_um: tuple[float, float] = (0.0, 0.0)
    homed: list[str] = field(default_factory=list)     # axes homed at connect


class ScopeError(RuntimeError):
    pass


class Scope:
    """Live connection to the microscope. Use as a context manager."""

    def __init__(
        self,
        port: str = "COM3",
        hl04_host: str = DEFAULT_HL04_HOST,
        hl04_port: int = 27,
        direct: Optional[bool] = None,
        auto_home: bool = True,
    ) -> None:
        self.port = port
        # Home axes that report no reference position. Default on: an
        # unreferenced axis reports FICTIONAL positions, and everything above
        # it - the scan grid, the tracking band, the travel clamps - is then
        # arithmetic on fiction. Off is for a machine whose focus axis homes
        # TOWARDS the sample, where an unattended home could drive glass into
        # the objective.
        self.auto_home = bool(auto_home)
        self.hl04_host = hl04_host
        self.hl04_port = hl04_port
        # None means "ask the environment", so the routed/direct question can
        # be answered at the instrument without editing code.
        self.direct = _direct_from_env() if direct is None else bool(direct)
        self._conn: Optional[Connection] = None
        self._hl04: Optional[WdiAutofocusProvider] = None
        self.scope: Optional[Microscope] = None
        self.info = ScopeInfo()
        self._filter_pos: Optional[int] = None
        # Last intensity sent to each lamp, so the value is not re-sent
        # on every exposure and every focus step (see select_channel).
        self._led_intensity: dict[int, float] = {}
        # Optional shift from the reference plane, in micrometers, applied after
        # each autofocus. set_focus_zero() already makes autofocus return to
        # whatever height the reference was set at, so this is only for
        # deliberately imaging away from that plane.
        self.autofocus_offset_um: float = 0.0

    # ---------------------------------------------------------------- lifecycle

    def connect(self, use_autofocus: bool = True) -> ScopeInfo:
        log.info("opening %s %s", self.port,
                 "directly (Launcher must be closed)" if self.direct
                 else "through the Zaber Launcher message router")
        self._conn = Connection.open_serial_port(self.port, direct=self.direct)
        devices = self._conn.detect_devices()
        self.info.devices = [
            f"addr {d.device_address}: {d.name} (SN {d.serial_number})" for d in devices
        ]
        log.info("detected %d devices on %s", len(devices), self.port)

        third_party = None
        if use_autofocus:
            try:
                try:
                    self._hl04 = WdiAutofocusProvider.open_tcp(self.hl04_host,
                                                               self.hl04_port)
                except Exception as first:  # noqa: BLE001
                    # The HL04 sits on DHCP with link-local fallback, so its
                    # address changes between sessions (the configured one is
                    # just where it was LAST time). Ask the network before
                    # giving up - the SNMP broadcast is how Launcher itself
                    # finds it.
                    log.info("HL04 not at %s (%s) - discovering by SNMP "
                             "broadcast", self.hl04_host, first)
                    found = [(a, n) for a, n in discover_hl04()
                             if a != self.hl04_host]
                    # Every responder is tried with a full TCP connect
                    # timeout - about 3.6 s each - so the ORDER decides how
                    # long a miss costs. On 2026-08-25 the sweep answered
                    # with five office printers and spent 14.6 s on them.
                    # The HL04 lives on a link-local address on the
                    # microscope's own adapter, so rank by that: same /16 as
                    # the address that used to work first, then any other
                    # link-local, then routable ones last.
                    head = self.hl04_host.split(".")

                    def rank(item):
                        # By how many leading octets the candidate shares
                        # with the address that used to work, most first.
                        # Two octets is not enough to rank by: a printer at
                        # 169.254.129.0 matches "169.254" just as well as the
                        # unit's neighbor at 169.254.66.90, and would be
                        # tried first for it.
                        addr, _name = item
                        parts = addr.split(".")
                        shared = 0
                        for a, b in zip(parts, head):
                            if a != b:
                                break
                            shared += 1
                        return (-shared, 0 if addr.startswith("169.254.") else 1)

                    found.sort(key=rank)
                    # Only what listens on the HL04 port: a printer answers
                    # the SNMP broadcast too, but refuses port 27. The
                    # configured address and the head's factory link-local
                    # address are asked again as well - the head may simply
                    # have been starting up (2026-10-07: it missed the first
                    # connect, answered 1 min later).
                    retry = [(a, "") for a in dict.fromkeys(
                        (self.hl04_host, DEFAULT_HL04_HOST))
                        if a not in {f[0] for f in found}]
                    others = len(found)
                    found = verified_hl04(found + retry, self.hl04_port)
                    if others and not found:
                        log.info("%d SNMP responder(s), none listening on port "
                                 "%d - not an HL04 among them", others,
                                 self.hl04_port)
                    # And do not sit through an entire print room.
                    if len(found) > self.MAX_HL04_CANDIDATES:
                        log.info("%d SNMP responders; trying the %d most "
                                 "likely and ignoring the rest", len(found),
                                 self.MAX_HL04_CANDIDATES)
                        found = found[:self.MAX_HL04_CANDIDATES]
                    candidates = [a for a, _n in found]
                    if not candidates:
                        raise
                    log.info("trying %d candidate(s): %s", len(candidates),
                             ", ".join(f"{a} ({n})" for a, n in found))
                    last = None
                    for addr in candidates:
                        try:
                            self._hl04 = WdiAutofocusProvider.open_tcp(
                                addr, self.hl04_port)
                            if addr == self.hl04_host:
                                log.info("HL04 answered at %s on a second try "
                                         "(it was probably still starting)", addr)
                            else:
                                log.info("HL04 found at %s - the configured %s "
                                         "is stale; using and remembering the "
                                         "new address", addr, self.hl04_host)
                            self.hl04_host = addr
                            break
                        except Exception as exc:  # noqa: BLE001
                            last = exc
                    else:
                        raise last if last is not None else first
                third_party = ThirdPartyComponents(autofocus=self._hl04.provider_id)
                self.info.autofocus = True
                log.info("HL04 autofocus connected at %s:%d", self.hl04_host, self.hl04_port)
                # Known state: if a previous session's disable was lost - at
                # 22:54 on 2026-08-21 the TCP connection died mid-disable and
                # the beam burned through live view until someone noticed -
                # nothing else ever turns it off. Connect is the one moment
                # every session passes through.
                try:
                    if self.laser_on():
                        self._hl04.disable_laser()
                        log.info("autofocus laser was left ON by a previous "
                                 "session - switched off")
                except Exception as exc:  # noqa: BLE001
                    log.warning("could not check/clear the laser at connect: %s", exc)
            except Exception as exc:  # noqa: BLE001
                log.warning("autofocus unavailable (%s) - continuing without it", exc)
                self._hl04 = None

        self.scope = Microscope.find(self._conn, third_party)

        try:
            self.info.n_filters = self.scope.filter_changer.get_number_of_filters()
        except Exception:  # noqa: BLE001
            self.info.n_filters = 0
        self._filter_pos = self.current_filter()
        self._led_intensity = {}

        self.info.magnification = self._read_magnification()
        self.info.leds = self._probe_leds()
        self.info.led_channels = [led.channel for led in self.info.leds]
        if self.auto_home:
            self.info.homed = self.home_if_needed()
        self.info.x_limits_um = self._axis_limits(self.scope.x_axis)
        self.info.y_limits_um = self._axis_limits(self.scope.y_axis)
        self.info.focus_limits_um = self._axis_limits(self.scope.focus_axis)
        return self.info

    def _turret_axis(self):
        """The filter turret's axis, or None if this scope has no changer.

        Reached through the changer's own device because FilterChanger
        exposes no axis of its own. Guarded throughout: a scope without a
        turret is a normal configuration, not an error.
        """
        try:
            fc = self.scope.filter_changer if self.scope is not None else None
            return fc.device.get_axis(1) if fc is not None else None
        except Exception as exc:  # noqa: BLE001
            log.debug("no reachable filter turret axis: %s", exc)
            return None

    def unhomed_axes(self) -> list[str]:
        """Which axes have no reference position (`WR`), in homing order."""
        s = self._require()
        out = []
        # The turret comes LAST: focus must keep its deliberate first place
        # (see home_if_needed), and a cube changer has nothing to collide
        # with, so when it is homed does not matter.
        pairs = [("focus", s.focus_axis), ("X", s.x_axis), ("Y", s.y_axis)]
        turret = self._turret_axis()
        if turret is not None:
            pairs.append(("turret", turret))
        for label, axis in pairs:
            try:
                if not axis.is_homed():
                    out.append(label)
            except Exception as exc:  # noqa: BLE001
                log.debug("could not read the homed state of %s: %s", label, exc)
        return out

    def home_if_needed(self) -> list[str]:
        """Home any axis that has no reference position. Returns what it homed.

        After a power cycle a Zaber axis reports a position it has not
        measured - the controller's stored count, not where the stage is. On
        2026-08-23 that read as X 130.000 / Y 100.000 mm, both exactly at
        travel maximum, with the focus axis at 24935: plausible numbers,
        entirely fictional, and every autofocus attempt then railed against
        limits computed from them. `WR` (no reference position) is the
        device's own word for it, so ask rather than infer.

        FOCUS IS HOMED FIRST, deliberately: until it has a reference, every
        travel clamp protecting the lateral moves is computed from a number
        the controller never measured. Zaber puts the home sensor at MINIMUM
        travel (see `home`), which on this rig is the retracted end - the
        objective cannot reach the slide from there. On a machine where
        minimum travel carries the objective INTO the sample, homing must not
        be automatic at all; that is what the connect box's checkbox is for.
        """
        s = self._require()
        need = self.unhomed_axes()
        if not need:
            return []
        log.info("no reference position on %s - homing (a power cycle loses it, "
                 "and un-homed positions are fiction)", ", ".join(need))
        axes = {"focus": s.focus_axis, "X": s.x_axis, "Y": s.y_axis}
        turret = self._turret_axis()
        if turret is not None:
            axes["turret"] = turret
        done = []
        for label in need:                     # unhomed_axes() orders these
            try:
                axes[label].home()
                done.append(label)
                log.info("%s axis homed", label)
            except Exception as exc:  # noqa: BLE001
                log.warning("could not home the %s axis: %s", label, exc)
        if "turret" in done:
            # The cached filter was read BEFORE this ran, when the changer
            # reported 0 for "no reference" - so it says None. Left stale,
            # the next select_channel would issue a filter change the turret
            # does not need. Measured on 2026-08-25: an un-homed X-FCR06C-S
            # carrying the WR flag, which is the state that would otherwise
            # have had the app command a move from an unknown origin.
            self._filter_pos = self.current_filter()
            log.info("turret homed - now at filter %s", self._filter_pos)
        return done

    def close(self) -> None:
        for closer, label in ((self._hl04, "autofocus"), (self._conn, "connection")):
            if closer is None:
                continue
            try:
                closer.close()
            except Exception as exc:  # noqa: BLE001
                log.warning("closing %s failed: %s", label, exc)
        self._hl04 = None
        self._conn = None
        self.scope = None

    def __enter__(self) -> "Scope":
        self.connect()
        return self

    def __exit__(self, *exc_info) -> None:
        try:
            self.all_leds_off()
        finally:
            self.close()

    def _require(self) -> Microscope:
        if self.scope is None:
            raise ScopeError("not connected - call connect() first")
        return self.scope

    # ------------------------------------------------------------------ probing

    def _probe_leds(self, max_channels: int = 8) -> list[LedInfo]:
        """Which illuminator channels exist, and what wavelength each one is.

        The X-LCA4 reports 4 axes but unpopulated channels reject `lamp.status`
        with BADCOMMAND, so probing is the only reliable way to know which are
        fitted.

        Each fitted channel reports its own `lamp.wavelength.peak`, so the
        wavelength-to-channel mapping is read from the hardware rather than
        assumed. Assuming it is how images end up labeled with the wrong
        excitation wavelength - a mistake that is invisible in the data and
        expensive to discover later.
        """
        found: list[LedInfo] = []
        try:
            illuminator = self._require().illuminator
        except Exception:  # noqa: BLE001
            return found

        for ch in range(1, max_channels + 1):
            try:
                channel = illuminator.get_channel(ch)
                channel.is_on()
            except Exception:  # noqa: BLE001
                continue

            def read(name: str) -> Optional[float]:
                try:
                    return float(channel.settings.get(name))
                except Exception:  # noqa: BLE001
                    return None

            # FZ = "Fault - Peripheral Inactive". Swapping a lamp between
            # channels leaves the controller configured for the old one; it
            # detects the new lamp but refuses to drive it until activated.
            # Left unnoticed this yields a full run of black images.
            try:
                flags = set(channel.warnings.get_flags())
            except Exception:  # noqa: BLE001
                flags = set()

            found.append(LedInfo(
                channel=ch,
                peak_nm=read("lamp.wavelength.peak"),
                fwhm_nm=read("lamp.wavelength.fwhm"),
                flux_max=read("lamp.flux.max"),
                active="FZ" not in flags,
            ))

        for led in found:
            if not led.active:
                log.warning(
                    "LED channel %d is INACTIVE (FZ). A lamp was changed and the "
                    "controller has not been told to accept it - activate it in "
                    "Zaber Launcher, then reconnect.", led.channel,
                )
        return found

    @staticmethod
    def _axis_limits(axis) -> tuple[float, float]:
        try:
            lo = axis.settings.get("limit.min", UM)
            hi = axis.settings.get("limit.max", UM)
            return (float(lo), float(hi))
        except Exception:  # noqa: BLE001
            return (0.0, 0.0)

    # ----------------------------------------------------------------- position

    def position_um(self) -> tuple[float, float, float]:
        s = self._require()
        return (
            s.x_axis.get_position(UM),
            s.y_axis.get_position(UM),
            s.focus_axis.get_position(UM),
        )

    def focus_um(self) -> float:
        """The focus axis alone: one serial round trip instead of
        position_um's three, for the callers that only want Z."""
        return self._require().focus_axis.get_position(UM)

    def _clamp(self, value: float, limits: tuple[float, float], label: str) -> float:
        lo, hi = limits
        if hi <= lo:
            return value
        if not lo <= value <= hi:
            raise ScopeError(
                # %.1f on both numbers produced "target 25000.0 um is outside
                # travel [0.0, 25000.0]" - an error that reads as a bug in the
                # comparison when the target was really 25000.04. Show enough
                # digits that the overrun is visible.
                f"{label} target {value:.4f} um is outside travel "
                f"[{lo:.4f}, {hi:.4f}] um"
            )
        return value

    def _clamp_focus(self, z_um: float) -> float:
        """Focus targets are CLIPPED to travel, not rejected.

        XY raises, because a corner outside travel means the requested geometry
        is wrong and quietly moving somewhere else would corrupt a scan's tile
        positions. Focus is the opposite: it is a search. A sweep probing
        upward from a sample that happens to sit near the top of travel asks
        for a z a few microns past the limit, and refusing it fails the whole
        field's focus rather than the one probe that could not be taken.

        On 2026-08-21 that cost six fields outright - all reporting "target
        25000.0 um is outside travel [0.0, 25000.0]" while the sample focused
        at ~24985 um, 15 um below a 25 mm limit. Going as far as the axis can
        is the useful answer; the sweep already reports a peak it found at the
        edge of its span.
        """
        lo, hi = self.info.focus_limits_um
        if hi <= lo:
            return z_um
        clipped = min(max(z_um, lo), hi)
        if abs(clipped - z_um) > 0.05:
            log.debug("focus target %.2f um clipped to %.2f um (travel [%.1f, %.1f])",
                      z_um, clipped, lo, hi)
        return clipped

    def move_xy(self, x_um: float, y_um: float, wait: bool = True) -> None:
        """Move both stage axes. Raises rather than clipping an out-of-range target.

        Silently clamping would quietly shift tiles and corrupt a whole scan's
        geometry, so an out-of-range corner is treated as an error.
        """
        s = self._require()
        self._clamp(x_um, self.info.x_limits_um, "X")
        self._clamp(y_um, self.info.y_limits_um, "Y")
        s.x_axis.move_absolute(x_um, UM, wait_until_idle=False)
        s.y_axis.move_absolute(y_um, UM, wait_until_idle=False)
        if wait:
            s.x_axis.wait_until_idle()
            s.y_axis.wait_until_idle()

    def glide_y(self, y_um: float, speed_mm_s: float) -> None:
        """Send Y to `y_um` at `speed_mm_s` (this move only - the device's own speed setting is left as it is),
        without waiting: for imaging on the move, where frames are placed by where the stage was, not where it
        was told to go. Raises rather than clipping an out-of-range target, as move_xy does."""
        s = self._require()
        self._clamp(y_um, self.info.y_limits_um, "Y")
        s.y_axis.move_absolute(y_um, UM, wait_until_idle=False, velocity=float(speed_mm_s),
                               velocity_unit="mm/s")

    def y_um(self) -> float:
        """Y alone, read once - half the traffic of position_um, for following a glide."""
        return float(self._require().y_axis.get_position(UM))

    def wait_xy_near(self, x_um: float, y_um: float, tol_um: float = 30.0,
                     timeout_s: float = ARRIVAL_TIMEOUT_S) -> None:
        """Block until the stage is within `tol_um` of (x_um, y_um), with no dwell - for frames that need no
        sharpness, taken on the move (wait_xy_arrived waits for 1 um and then 50 ms of stillness). Falls back to
        the controller's idle, which raises if the move failed."""
        s = self._require()
        deadline = time.monotonic() + timeout_s
        for axis, target in ((s.x_axis, x_um), (s.y_axis, y_um)):
            while abs(axis.get_position(UM) - target) > tol_um:
                if time.monotonic() > deadline:
                    axis.wait_until_idle()
                    break

    def wait_x_near(self, x_um: float, tol_um: float = 30.0, timeout_s: float = ARRIVAL_TIMEOUT_S) -> None:
        """wait_xy_near for X alone - a move along X with Y already in place reads half as much."""
        s = self._require()
        deadline = time.monotonic() + timeout_s
        while abs(s.x_axis.get_position(UM) - x_um) > tol_um:
            if time.monotonic() > deadline:
                s.x_axis.wait_until_idle()
                break

    def y_max_speed_mm_s(self) -> Optional[float]:
        """The Y axis' own top speed, mm/s, or None if it cannot be read."""
        try:
            return float(self._require().y_axis.settings.get("maxspeed", "mm/s"))
        except Exception:                                          # noqa: BLE001
            return None

    def wait_xy_idle(self) -> None:
        """Block until both stage axes report idle.

        Exists so a caller can issue move_xy(wait=False), do unrelated work -
        the camera's binning switch, which touches no Zaber hardware - and then
        settle. Splitting command from wait is what lets the two overlap.
        """
        s = self._require()
        s.x_axis.wait_until_idle()
        s.y_axis.wait_until_idle()

    def wait_xy_arrived(self, x_um: float, y_um: float,
                        timeout_s: float = ARRIVAL_TIMEOUT_S) -> None:
        """Block until the stage is ON its XY target and the image is still.

        The controller's own "idle" comes far later than the picture needs.
        Measured 2026-09-29 on this X-ADR130B100B, one field step at a time:
        the position reaches the target (within 1 um) 80-116 ms after the
        command, but the axis reports idle only 198-345 ms after it - 120 to
        230 ms spent settling at a position already right to nanometres.
        Frames exposed at each delay after arrival, X and Y gradient energy
        against today's idle + 25 ms, all four directions, 4 repeats each:

            on target        0.65-0.79   the optics are still ringing
            +20 ms           0.98-1.00
            +50 ms           0.99-1.00   as sharp as idle, within noise
            idle             0.99-1.00

        So a field is ready ARRIVAL_DWELL_S after arrival. An axis that stops
        short of its target (a fault, a stall) falls back to the controller's
        idle, which raises if the move failed - exactly what waiting for idle
        always did.
        """
        s = self._require()
        deadline = time.monotonic() + timeout_s
        for axis, target in ((s.x_axis, x_um), (s.y_axis, y_um)):
            while abs(axis.get_position(UM) - target) > ARRIVAL_TOLERANCE_UM:
                if time.monotonic() > deadline:
                    axis.wait_until_idle()
                    break
        waits.sleep(ARRIVAL_DWELL_S)      # time.sleep made 50 ms into 63

    def wait_focus_idle(self) -> None:
        """Block until the focus axis reports idle - the partner of the
        sweep's fire-and-forget final move."""
        self._require().focus_axis.wait_until_idle()

    def wait_focus_arrived(self, timeout_s: float = ARRIVAL_TIMEOUT_S) -> None:
        """Block until the focus axis reads at its last target from move_focus.

        Like wait_xy_arrived, and for the same reason: the X-LDA025A is at
        its target 23 ms after a sweep-sized move but reports idle only at
        89 ms (measured 2026-09-29, 3-40 um moves alike) - two-thirds of the
        wait spent settling at a position already right. Unlike XY, no dwell:
        what is left of the settle is sub-micron in Z, and the sweep's own
        measurements found focus settling blurs nothing (finefocus.sweep).
        Falls back to the controller's idle when the target is unknown - the
        HL04 or a jog moved the axis since - or is not reached in time.
        """
        s = self._require()
        target = getattr(self, "_focus_target", None)
        if target is None:
            s.focus_axis.wait_until_idle()
            return
        deadline = time.monotonic() + timeout_s
        while abs(s.focus_axis.get_position(UM) - target) > FOCUS_ARRIVAL_UM:
            if time.monotonic() > deadline:
                s.focus_axis.wait_until_idle()
                return

    def set_focus_cap(self, z_um: Optional[float], toward_slide: int = 1) -> tuple:
        """Never focus nearer the slide than `z_um` (None: no limit): for an objective with a short working
        distance, a height a little past where it focuses, so nothing can drive it into the coverslip.

        It narrows the focus limits every focus move is clipped to (move_focus, the sweeps, the hunts, jog),
        and the HL04's tracking band, whose every setter keeps inside them - pulled in now too, if it reaches
        past. `toward_slide` is the sign of a move toward the slide (+1 on this rig). The limits it narrows are
        those in force the first time it is called (the axis', or a guard's), so it never widens past them.
        Returns the focus limits now in force."""
        if not hasattr(self, "_uncapped_focus_limits"):
            self._uncapped_focus_limits = tuple(self.info.focus_limits_um)
        lo, hi = self._uncapped_focus_limits
        if z_um is None or hi <= lo:
            limits = (lo, hi)
        elif toward_slide > 0:
            limits = (lo, max(lo, min(hi, float(z_um))))
        else:
            limits = (min(hi, max(lo, float(z_um))), hi)
        self.info.focus_limits_um = limits
        self.focus_cap_um = None if z_um is None else float(z_um)
        if self.scope is not None and getattr(self.info, "autofocus", False):
            band = self.autofocus_limits()
            try:
                if band is not None and toward_slide > 0 and band[1] > limits[1]:
                    self.scope.autofocus.set_limit_max(max(band[0], limits[1]), UM)
                elif band is not None and toward_slide < 0 and band[0] < limits[0]:
                    self.scope.autofocus.set_limit_min(min(band[1], limits[0]), UM)
            except Exception as exc:  # noqa: BLE001
                log.warning("could not pull the tracking band in to the closest focus: %s", exc)
        return limits

    def set_reach(self, x: Optional[tuple] = None, y: Optional[tuple] = None) -> tuple:
        """Keep the stage where the objective in force can go: (low, high) stage micrometers for X and for Y,
        either end None for none, or None for no limit on that axis. A short-working-distance objective hits the
        slide holder's raised edges near the ends of travel (the 10x on 7 Oct 2026, at X 6.4 mm, Y 68.7 mm).

        It narrows the travel limits move_xy and glide_y refuse to go past (they raise, as for travel itself), and
        jog keeps inside them; homing X or Y is refused while they are set. The limits it narrows are those in
        force the first time it is called, so it never widens past the axes' own. Returns (X limits, Y limits)."""
        if not hasattr(self, "_uncapped_xy_limits"):
            self._uncapped_xy_limits = (tuple(self.info.x_limits_um), tuple(self.info.y_limits_um))
        full_x, full_y = self._uncapped_xy_limits

        def narrow(full, want):
            lo, hi = full
            if not want or all(v is None for v in want):
                return tuple(full)
            if hi <= lo:                                    # travel not known: the limits alone
                lo, hi = -1e12, 1e12
            a = lo if want[0] is None else max(lo, float(want[0]))
            b_ = hi if want[1] is None else min(hi, float(want[1]))
            return (a, b_) if b_ > a else tuple(full)
        self.info.x_limits_um = narrow(full_x, x)
        self.info.y_limits_um = narrow(full_y, y)
        on = [bool(w) and not all(v is None for v in w) for w in (x, y)]
        self.reach_um = (x if on[0] else None, y if on[1] else None) if any(on) else None
        return self.info.x_limits_um, self.info.y_limits_um

    def move_focus(self, z_um: float, wait: bool = True) -> float:
        """Move focus, clipped to travel. Returns where it was actually sent."""
        s = self._require()
        target = self._clamp_focus(z_um)
        self._focus_target = None             # moving: known again once sent
        s.focus_axis.move_absolute(target, UM, wait_until_idle=wait)
        self._focus_target = target
        return target

    def jog(self, dx_um: float = 0.0, dy_um: float = 0.0, dz_um: float = 0.0) -> None:
        s = self._require()
        if dz_um:
            self._focus_target = None
        reach = getattr(self, "reach_um", None)
        for ax, delta, limits, on in ((s.x_axis, dx_um, self.info.x_limits_um, bool(reach and reach[0])),
                                      (s.y_axis, dy_um, self.info.y_limits_um, bool(reach and reach[1]))):
            if not delta:
                continue
            if on:
                # Within the objective's reach (set_reach): to a target inside it, as every other move goes - a
                # relative step would carry the lens past it as easily as anywhere else.
                here = ax.get_position(UM)
                target = min(max(here + delta, limits[0]), limits[1])
                if abs(target - (here + delta)) > 0.05:
                    log.info("jog stopped at the objective's reach limit (%.0f um)", target)
                ax.move_absolute(target, UM, wait_until_idle=False)
            else:
                ax.move_relative(delta, UM, wait_until_idle=False)
        if dz_um:
            # To a target inside the focus limits, as every other focus move goes - a relative move would
            # step past a closest-focus limit (set_focus_cap) as easily as anywhere else.
            target = self._clamp_focus(s.focus_axis.get_position(UM) + dz_um)
            s.focus_axis.move_absolute(target, UM, wait_until_idle=False)
        for ax, delta in ((s.x_axis, dx_um), (s.y_axis, dy_um), (s.focus_axis, dz_um)):
            if delta:
                ax.wait_until_idle()

    def home(self, x: bool = True, y: bool = True, focus: bool = False) -> str:
        """Home the selected axes and report what happened.

        Focus is OFF by default on purpose: Zaber documents the home limit
        sensor as sitting at the MINIMUM travel position, so homing the focus
        axis drives it to the bottom of its range. Depending on how the stage is
        mounted that can carry the objective toward the slide.
        """
        s = self._require()
        reach = getattr(self, "reach_um", None)
        if reach and ((x and reach[0]) or (y and reach[1])):
            raise ScopeError(
                "Homing X/Y is refused while this objective has reach limits: homing drives the stage to the end "
                "of its travel, where this objective can hit the slide holder. Home with a long-working-distance "
                "objective, or clear the reach limits first.")
        targets = []
        if focus:
            self._focus_target = None
            targets.append(("focus", s.focus_axis))
        if x:
            targets.append(("X", s.x_axis))
        if y:
            targets.append(("Y", s.y_axis))
        if not targets:
            return "nothing selected"

        done = []
        for label, axis in targets:
            axis.home(wait_until_idle=True)
            done.append(label)
            log.info("homed %s", label)
        self._filter_pos = self.current_filter()
        self._led_intensity = {}
        return "homed " + ", ".join(done)

    def stop(self) -> None:
        """Halt all motion. Safe to call from another thread."""
        s = self.scope
        if s is None:
            return
        for ax in (s.x_axis, s.y_axis, s.focus_axis):
            try:
                ax.stop()
            except Exception as exc:  # noqa: BLE001
                log.warning("stop failed: %s", exc)

    # ---------------------------------------------------------------- autofocus

    def enable_laser(self, on: bool = True) -> None:
        if self._hl04 is None:
            return
        try:
            self._hl04.enable_laser() if on else self._hl04.disable_laser()
        except Exception as exc:  # noqa: BLE001
            log.warning("laser %s failed: %s", "enable" if on else "disable", exc)

    def laser_on(self) -> bool:
        if self._hl04 is None:
            return False
        try:
            return bool(self._hl04.get_status().laser_on)
        except Exception:  # noqa: BLE001
            return False

    def objective_magnification(self, objective: int = 1) -> Optional[float]:
        """Magnification the HL04 is configured for. Cached - see _read_magnification."""
        return self.info.magnification

    def set_objective_magnification(self, magnification: float,
                                    objective: int = 1) -> str:
        """Write the objective's magnification into the HL04.

        Read-modify-write: the objective carries other parameters and
        set_objective_parameters replaces the whole set, so anything not
        sent back would be lost. Only `magnification` is touched; every
        other parameter is passed through exactly as read.

        The docs note this "temporarily switches current objective", so it
        is a deliberate user action, never something a scan does.

        The HL04 takes only the magnifications it has settings for - 1, 2,
        5, 10, 20, 50 and 100x, the same list Zaber Launcher offers - and
        ignores any other value without an error: on 2026-09-30 it took 2.0
        but stayed at 5x when sent 4.0. So the result is read back, and what
        the device kept is what is cached and reported.
        """
        s = self._require()
        if not self.info.autofocus:
            raise ScopeError("no autofocus is connected")
        from zaber_motion.dto.named_parameter import NamedParameter

        try:
            existing = list(s.autofocus.get_objective_parameters(objective))
        except Exception as exc:  # noqa: BLE001
            raise ScopeError(f"could not read objective {objective}: {exc}") from exc

        out, found = [], False
        for p in existing:
            if p.name == "magnification":
                out.append(NamedParameter(name=p.name, value=float(magnification)))
                found = True
            else:
                out.append(NamedParameter(name=p.name, value=p.value))
        if not found:
            out.append(NamedParameter(name="magnification",
                                      value=float(magnification)))
        try:
            s.autofocus.set_objective_parameters(objective, out)
        except Exception as exc:  # noqa: BLE001
            raise ScopeError(f"could not set objective {objective} "
                             f"magnification: {exc}") from exc
        now = self._read_magnification(objective)
        self.info.magnification = float(magnification) if now is None else now
        if now is not None and abs(now - magnification) > 0.01:
            log.info("HL04 objective %d has no %.6gx setting and stays at %.6gx",
                     objective, magnification, now)
            return (f"objective {objective} stays at {now:.6g}x - the HL04 has no "
                    f"{magnification:.6g}x setting")
        kept = ", ".join(p.name for p in existing if p.name != "magnification")
        log.info("HL04 objective %d magnification set to %.2fx%s", objective,
                 magnification, f" (kept {kept})" if kept else "")
        return (f"objective {objective} magnification = {magnification:.2f}x"
                + (f"; preserved {kept}" if kept else ""))

    def _read_magnification(self, objective: int = 1) -> Optional[float]:
        """Query the HL04 for its objective magnification.

        Costs ~50 ms over the network, so it is read once at connect and cached
        in ScopeInfo. Calling this from a UI refresh path froze the window: the
        scan summary refreshes on every table edit and spinbox tick, so dragging
        a value blocked the GUI thread for a second at a time.
        """
        s = self.scope
        if s is None or not self.info.autofocus:
            return None
        try:
            for param in s.autofocus.get_objective_parameters(objective):
                if param.name == "magnification" and param.value:
                    return float(param.value)
        except Exception:  # noqa: BLE001
            return None
        return None

    def autofocus_limits(self) -> Optional[tuple[float, float]]:
        """The band, in micrometers, the autofocus loop is allowed to track in."""
        s = self.scope
        if s is None or not self.info.autofocus:
            return None
        try:
            return (s.autofocus.get_limit_min(UM), s.autofocus.get_limit_max(UM))
        except Exception:  # noqa: BLE001
            return None

    # How far below the anchor the approach starts. Comfortably more than the
    # 1.26 mm between this stack's two glass surfaces would be wrong: it must
    # be LESS, or the approach starts below the lower surface's own capture
    # region and the servo can climb to the upper one anyway. 400 um is well
    # clear of the specimen (~200 um above the coverslip lock) and well short
    # of the next surface.
    # How many SNMP responders to try before giving up on discovery. Each
    # costs a full TCP connect timeout, so an office full of printers would
    # otherwise hold the connection open for minutes.
    MAX_HL04_CANDIDATES = 6

    APPROACH_BELOW_UM = 400.0

    def lock_from_below(self, anchor_z: Optional[float] = None,
                        approach_um: float = APPROACH_BELOW_UM,
                        accept_um: float = 700.0,
                        timeout_ms: int = 20_000) -> tuple[bool, str]:
        """Lock the LOWER glass surface, by starting the lock beneath it.

        A slide-plus-coverslip stack offers the sensor two reflections about
        1.26 mm apart - measured at one XY on 2026-08-23, locks at 21589 and
        22849 - and the specimen sits just above the LOWER one. Which the
        servo grabs depends on where the lock starts, so start it below the
        lower surface and it cannot reach past it.

        The disambiguation is the START POSITION, not the sensor's in_range
        flag. An earlier version walked up from far below watching for
        in_range to switch on, on the theory that only the topmost surface
        can be seen from long range. On this head that is simply false:
        in_range reads true across MILLIMETERS ("sees the coverslip at
        4714.7 - 12554.7 um" while the glass was at 21.6 mm), so the walk
        bottomed out 13 mm low, locked onto nothing, and left the band
        re-centered in empty space - an 80-second press that ended with no
        reference at all (17:14, 2026-08-23). Never navigate by in_range on
        a wide-capture sensor.

        Bounded by construction: one move, one lock, and the focus axis is
        put back if the result is not near the anchor.
        """
        s = self._require()
        if not self.info.autofocus:
            return (False, "no autofocus is connected")
        self._focus_target = None             # the HL04 moves it from here on
        start = s.focus_axis.get_position(UM)
        limits = self.autofocus_limits()
        if anchor_z is None:
            anchor_z = (getattr(self, "_last_lock_z", None)
                        or (0.5 * (limits[0] + limits[1]) if limits else start))
        lo_t, hi_t = self.info.focus_limits_um
        below = anchor_z - approach_um
        if hi_t > lo_t:
            below = max(lo_t, min(hi_t, below))
        if limits is not None and not limits[0] <= below <= limits[1]:
            return (False, f"the approach height {below:.1f} um is outside the "
                           f"tracking band {limits[0]:.1f} - {limits[1]:.1f} um")

        laser_was_on = self.laser_on()
        if not laser_was_on:
            self.enable_laser(True)
            time.sleep(0.3)
        try:
            self.move_focus(below)
            time.sleep(0.05)
            try:
                s.autofocus.focus_once(scan=False, timeout=timeout_ms)
            except Exception as exc:  # noqa: BLE001
                self.move_focus(start)
                return (False, f"the lock failed from {below:.1f} um: {exc}")
            here = s.focus_axis.get_position(UM)
            if abs(here - anchor_z) > accept_um:
                # It climbed past the surface the approach was aimed at -
                # the other reflection, or a stale anchor. Either way this
                # is not the lock that was asked for.
                self.move_focus(start)
                return (False, f"the lock landed at {here:.1f} um, {here - anchor_z:+.0f} "
                               f"um from the expected surface - not using it")
            self._last_lock_z = float(here)
            log.info("locked from below: approached at %.1f um, locked at "
                     "%.1f um", below, here)
            return (True, f"locked the surface at {here:.1f} um "
                          f"(approached from {below:.1f})")
        finally:
            if not laser_was_on:
                self.enable_laser(False)

    def set_autofocus_reference(self, band_um: float = 500.0) -> str:
        """Declare the current focus position to be in focus, and center the
        autofocus tracking band on it.

        Without this the loop refuses to run whenever the focus axis sits
        outside its stored band - which is what happens after changing
        objective, sample, or slide thickness. Focus the sample by eye first,
        then call this.
        """
        s = self._require()
        if not self.info.autofocus:
            raise ScopeError("no autofocus is connected")

        here = s.focus_axis.get_position(UM)
        lo, hi = self.info.focus_limits_um
        low = max(here - band_um, lo if hi > lo else here - band_um)
        high = min(here + band_um, hi if hi > lo else here + band_um)

        # set_focus_zero() stores the offset between what the sensor is reading
        # RIGHT NOW and this focus position. With the laser off there is no
        # reading to anchor to and the stored reference is meaningless - so the
        # beam has to be on for the measurement, then restored.
        turned_on = False
        if not self.laser_on():
            self.enable_laser(True)
            time.sleep(0.3)               # let the beam settle before measuring
            turned_on = True

        try:
            # Inside the try, not above it: raising past the finally would
            # leave the beam on. Same shape as the bug in autofocus_once.
            if turned_on and not self.laser_on():
                raise ScopeError("could not switch the autofocus laser on")
            status = s.autofocus.get_status()
            if not bool(getattr(status, "in_range", False)):
                raise ScopeError(
                    "the autofocus sensor cannot see a surface from this height "
                    "(in_range = False), so there is nothing to reference "
                    "against. Move the focus closer to the sample and retry."
                )
            s.autofocus.set_limit_min(low, UM)
            s.autofocus.set_limit_max(high, UM)
            s.autofocus.set_focus_zero()
        finally:
            if turned_on:
                self.enable_laser(False)

        log.info("autofocus reference set at %.1f um, tracking %.1f - %.1f um",
                 here, low, high)
        return f"reference {here:.1f} um, tracking {low:.1f} - {high:.1f} um"

    def sensor_sees_surface(self) -> Optional[bool]:
        """Is the HL04 detecting a surface from where the focus sits now?

        The travel limits are wider than the sensor's optical capture range, so
        being inside the tracking band is no guarantee the surface is visible.
        This asks the sensor. Returns None if it cannot be determined. The laser
        is turned on only for the measurement if it was off.
        """
        s = self._require()
        if not self.info.autofocus:
            return None
        laser_was_on = self.laser_on()
        try:
            if not laser_was_on:
                self.enable_laser(True)
                time.sleep(0.3)
            return bool(getattr(s.autofocus.get_status(), "in_range", False))
        except Exception as exc:  # noqa: BLE001
            log.debug("could not read autofocus status: %s", exc)
            return None
        finally:
            if not laser_was_on:
                try:
                    self.enable_laser(False)
                except Exception as exc:  # noqa: BLE001
                    log.warning("could not turn the autofocus laser off: %s", exc)

    @staticmethod
    def _is_limit_error(exc: BaseException) -> bool:
        """Is this the HL04 saying it ran into its own tracking limits?

        Matched on the message because zaber-motion raises a generic
        MovementFailedException for every fault; the fault CODE is in the text
        ("fault was observed: Limit Error (FE)").
        """
        text = str(exc)
        return "Limit Error" in text or "(FE)" in text

    # How far either side of the current height a recovery hunt looks.
    #
    # NOT the whole travel. The sensor only reports in_range within a window
    # of tens of micrometers, so the walk cannot step coarser than ~20 um
    # without stepping straight over the glass - and 25 mm at 20 um with a
    # 50 ms settle is over two minutes. +/-4 mm is 400 steps, ~20 s, and
    # comfortably covers the case this exists for: the 2026-08-21 slide that
    # was re-seated 3.2 mm from where the reference was taught. Further out
    # than this, _recentre_band falls back to one coarse sweep of the WHOLE
    # travel - which is what a freshly homed axis needs, sitting 21 mm from
    # the working plane with nothing but home-end air within +/-4 mm.
    RECOVERY_SPAN_UM = 8000.0

    def _out_of_reach_hint(self) -> str:
        """Say so when a lock failed because an axis ran out of travel.

        A railed lock reports "Limit Error (FE)" and nothing else, which is
        true and useless: the same message appears whether the band is
        merely stale or the surface is physically unreachable. 2026-08-23
        13:58 - the XY stage was parked at 130.000 / 100.000 mm, the exact
        far corner of its travel and ~100 mm from the slide, so the sensor
        was ranging on the stage plate at a distance the 25 mm focus axis
        could never reach. Every retry railed, the image hunt found nothing,
        and the user was told "MovementFailedException". Name what the axes
        are actually doing instead - it is one status read.
        """
        bits = []
        try:
            s = self._require()
            z = s.focus_axis.get_position(UM)
            lo, hi = self.info.focus_limits_um
            if hi > lo and (z >= hi - 50.0 or z <= lo + 50.0):
                end = "top" if z >= hi - 50.0 else "bottom"
                bits.append(
                    f"the focus axis is at the {end} of its travel ({z:.0f} of "
                    f"{lo:.0f}-{hi:.0f} um) and the sensor still wants to go "
                    f"further, so the surface is out of its reach")
        except Exception:  # noqa: BLE001
            pass
        try:
            x, y, _z = self.position_um()
            xr, yr = self.info.x_limits_um, self.info.y_limits_um
            at_edge = [n for n, v, (a, b) in (("X", x, xr), ("Y", y, yr))
                       if b > a and (v >= b - 50.0 or v <= a + 50.0)]
            if at_edge:
                bits.append(
                    f"the stage is at the end of {' and '.join(at_edge)} travel "
                    f"({x / 1000.0:.1f}, {y / 1000.0:.1f} mm) - check the "
                    f"objective is actually over the sample")
        except Exception:  # noqa: BLE001
            pass
        return (" - " + "; ".join(bits)) if bits else ""

    def _recentre_band(self, band_um: Optional[float] = None) -> Optional[str]:
        """Move the tracking band onto wherever the coverslip actually is.

        Returns None on success, or a reason string. Re-derives GEOMETRY only:
        set_focus_zero() is deliberately not called, because that is
        calibration - if a hunt locked onto the wrong surface, re-teaching the
        reference would silently redefine focus by a slide thickness. The band
        the app set itself it may fix itself; the reference stays the user's.
        """
        s = self._require()
        limits = self.autofocus_limits()

        here = s.focus_axis.get_position(UM)
        lo_t, hi_t = self.info.focus_limits_um

        # Anchor a new band on a height this sensor has ACTUALLY LOCKED FROM,
        # and keep the band's width. That is the whole recovery in one status
        # read, with no walk.
        #
        # It replaces an "is in_range true right here?" shortcut, which was
        # wrong on this head and did real damage on 2026-08-23. In_range is
        # true across MILLIMETERS here, so "the sensor sees the surface from
        # 22291" was not evidence the surface was at 22291 - it was 526 um
        # above the plane the same scan had locked 14 seconds earlier
        # (21764.9). The shortcut then opened the band to 18291-25000, and a
        # band that wide no longer excludes the OTHER glass surface: the servo
        # settled ~1 mm high, Auto focus hunted +/-700 um around that, and
        # taught the reference there. Every lock afterwards drove to the wrong
        # plane and re-confirmed it - a poisoned reference is self-sustaining,
        # which is exactly why set_focus_zero is never called automatically.
        #
        # A remembered lock cannot do that: it is a height the servo reached
        # and held, and the band keeps the width the caller asked for, so the
        # wrong reflection stays outside it.
        anchor = getattr(self, "_last_lock_z", None)
        if anchor is not None and (hi_t <= lo_t or lo_t <= anchor <= hi_t):
            if band_um is not None:
                half = band_um / 2.0
            elif limits is not None:
                half = max(250.0, (limits[1] - limits[0]) / 2.0)
            else:
                half = 500.0
            low, high = anchor - half, anchor + half
            if hi_t > lo_t:
                low, high = max(low, lo_t), min(high, hi_t)
            try:
                s.autofocus.set_limit_min(low, UM)
                s.autofocus.set_limit_max(high, UM)
            except Exception as exc:  # noqa: BLE001
                return f"the tracking band could not be re-centered: {exc}"
            log.info("tracking band re-centered on the last good lock at "
                     "%.1f um (now %.1f - %.1f um); focus was at %.1f",
                     anchor, low, high, here)
            return None

        # Where to center the walk. Glass last seen beats everything; failing
        # that, a focus sitting OUTSIDE the band is usually parked somewhere
        # arbitrary (at the home end after a power cycle, say - 21 mm from the
        # working plane and hopeless for a +/-4 mm walk), while the band is
        # the user's own statement of where the glass is.
        # Seeds in order of how much they are worth believing, each one a
        # short walk. The CURRENT height comes before the band center: it is
        # where the operator drove to, and on 2026-08-21 the glass was under
        # it while the band was 3.2 mm stale - seeding from the band there
        # searched 21565-21965 for a surface sitting at 24985. The band center
        # earns its place only when focus is somewhere arbitrary, which is the
        # freshly homed case: axis at 0, band 21 mm away, nothing under either.
        seeds: list[float] = []
        for seed in (getattr(self, "_last_surface_z", None), here,
                     None if limits is None or limits[0] <= here <= limits[1]
                     else (limits[0] + limits[1]) / 2.0):
            if seed is None:
                continue
            if any(abs(seed - s0) < self.RECOVERY_SPAN_UM / 2.0 for s0 in seeds):
                continue                      # already covered by an earlier walk
            seeds.append(float(seed))
        found = None
        for seed in seeds:
            found = self.find_surface(span_um=self.RECOVERY_SPAN_UM,
                                      respect_band=False, hint_z=seed)
            if found is not None:
                break
        if found is None and hi_t > lo_t:
            # Last resort before handing the problem back. The coarse locator
            # crosses 25 mm in ~125 probes at 15 ms, so a whole-travel sweep
            # costs a few seconds - cheaper than the "focus it by hand" that
            # used to follow a walk covering only a sixth of the axis.
            log.info("nothing within +/-%.1f mm of %s - sweeping the whole "
                     "travel once before giving up",
                     self.RECOVERY_SPAN_UM / 2000.0,
                     ", ".join(f"{s0:.1f}" for s0 in seeds) or f"{here:.1f}")
            # Coarse and unrefined on purpose. This head's capture range is
            # millimeters wide, so 200 um steps find it comfortably, and the
            # 8 um re-walk that normally follows a miss would cost 1800
            # probes - 90 s of a frozen "focusing..." to reach the same
            # "focus it by hand" the user got instantly before. A head narrow
            # enough to slip through 200 um steps is better served by the
            # honest failure.
            found = self.find_surface(span_um=(hi_t - lo_t) * 2.0,
                                      step_um=200.0, respect_band=False,
                                      refine=False,
                                      hint_z=(lo_t + hi_t) / 2.0)
        if found is None:
            return ("no coverslip was seen anywhere in travel. Focus the sample "
                    "manually, then set the autofocus reference.")
        if band_um is not None:
            half = band_um / 2.0
        elif limits is not None:
            half = max(250.0, (limits[1] - limits[0]) / 2.0)
        else:
            half = 500.0
        lo_t, hi_t = self.info.focus_limits_um
        low, high = found - half, found + half
        # The band must contain the whole window the sensor reported, not
        # just half a band around its middle: with a capture range that can
        # span millimeters, the glass may sit anywhere inside the window,
        # and a band clamped to middle +- 500 um is an artificial ceiling
        # the servo rails on 2 mm short of the surface (22:55, 2026-08-21).
        win = getattr(self, "_last_surface_window", None)
        if win is not None:
            low = min(low, win[0] - 100.0)
            high = max(high, win[1] + 100.0)
        if hi_t > lo_t:
            low, high = max(low, lo_t), min(high, hi_t)
        try:
            s.autofocus.set_limit_min(low, UM)
            s.autofocus.set_limit_max(high, UM)
        except Exception as exc:  # noqa: BLE001
            return f"the tracking band could not be re-centered: {exc}"
        log.info("tracking band re-centered on the coverslip at %.1f um "
                 "(now %.1f - %.1f um)", found, low, high)
        return None


    def find_surface(self, span_um: Optional[float] = None, step_um: float = 20.0,
                     hint_z: Optional[float] = None,
                     respect_band: bool = True,
                     refine: bool = True) -> Optional[float]:
        """Hunt for a height at which the HL04 sees the coverslip.

        The sensor's optical capture range is far narrower than its travel
        band, so a lock that worked 7 mm away can fail here from the very same
        z once slide tilt has carried the glass out of view. Stepping through
        the band asking `in_range` costs status reads, no camera, no laser
        servoing - and returns the middle of the window where the glass was
        seen, which is the best place to lock from. None if nothing was seen.
        Focus is left at the found height (or restored if none).

        `respect_band=False` searches the whole of TRAVEL instead. The band is
        stored as reference_z +/- 500 um in AXIS coordinates, so moving the
        sample re-seats the glass outside it - and then clamping the hunt to
        the band means the one routine that could recover the surface is
        forbidden from looking where the surface now is. That deadlock cost a
        whole afternoon on 2026-08-21: a slide 3.2 mm from where the reference
        was taught, every field reporting Limit Error (FE), and no path back
        except setting the reference by hand.
        """
        s = self._require()
        if not self.info.autofocus:
            return None
        start = s.focus_axis.get_position(UM)
        centre = start if hint_z is None else float(hint_z)
        limits = self.autofocus_limits() if respect_band else None
        lo_travel, hi_travel = self.info.focus_limits_um
        if span_um is None:
            if limits is not None:
                # The whole tracking band by default: it is exactly the region
                # the user declared the glass could be in, and a narrower
                # default is how a hunt misses a surface 250 um away and gives
                # up.
                span_um = limits[1] - limits[0]
            elif hi_travel > lo_travel:
                span_um = 2.0 * (hi_travel - lo_travel)   # certain to cover it
            else:
                span_um = 1000.0
        low, high = centre - span_um / 2.0, centre + span_um / 2.0
        if limits is not None:
            low, high = max(low, limits[0]), min(high, limits[1])
        if hi_travel > lo_travel:
            low, high = max(low, lo_travel), min(high, hi_travel)
        if high <= low:
            return None

        laser_was_on = self.laser_on()
        if not laser_was_on:
            self.enable_laser(True)
            time.sleep(0.3)
        seen: list[float] = []

        def probe(z: float, settle: float = 0.05) -> bool:
            # move_focus already waits for idle; the sleep only guards
            # mechanical ringing. A COARSE probe asks a millimeter-scale
            # question of a sensor whose capture range spans millimeters -
            # tens of microns of ring cannot change its answer, so coarse
            # probes settle briefly and only fine ones pay the full 50 ms.
            self.move_focus(z)
            time.sleep(settle)
            try:
                return bool(getattr(s.autofocus.get_status(), "in_range", False))
            except Exception:  # noqa: BLE001
                return False

        def outward(step: float):
            """Offsets stepping outward from the center by `step`."""
            reach = max(centre - low, high - centre)
            yield 0.0
            k = 1
            while k * step <= reach + 1e-6:
                yield k * step
                yield -k * step
                k += 1

        try:
            # Outward from the center, so the nearest window is found first
            # and the walk stops early in the common case - but reaching all
            # the way to both ends of the band, however off-center we start.
            #
            # On a LONG walk, locate coarsely first. The recovery span is
            # +/-4 mm; at 20 um per probe with a 50 ms settle that is ~400
            # probes, and on 2026-08-22 09:23 it cost 66 SECONDS to report a
            # window the sensor sees from millimeters away (in_range read
            # true across 18273-24993 um - the capture range dwarfs the
            # step). Ten-times-coarser probes find such a window in a couple
            # of seconds; if nothing answers coarsely - a genuinely narrow
            # window, measured as tight as 20 um on this rig - the original
            # fine walk runs unchanged, so the worst case only gains the
            # coarse pass's few seconds.
            plans = ([step_um * 10.0, step_um] if (high - low) > 1500.0
                     else [step_um])
            hit = None
            for step in plans:
                fine = step <= step_um + 1e-9
                for off in outward(step):
                    z = centre + off
                    if not low <= z <= high:
                        continue
                    if probe(z, 0.05 if fine else 0.015):
                        hit = z
                        break
                if hit is not None:
                    break
            if hit is not None:
                z = hit
                off = z - centre
                seen.append(z)
                # Map the window's extent in BOTH directions, then stop.
                # One-way walking under-reported the window: a first hit
                # at the walk's own start, with the far side blocked by a
                # travel limit, recorded a single point - and a single
                # point is exactly what the artefact check (rightly)
                # refuses to lock from, so genuine glass at 24985 um
                # under a 25000 um limit read as "no coverslip".
                # The extent walk accelerates once the window proves
                # wide: after six consecutive in-range fine steps in a
                # direction, the stride grows tenfold. Narrow windows
                # (measured down to 20 um here) are still mapped at fine
                # resolution; the 6.7 mm-wide readings this rig produces
                # stop costing 300+ probes. Overshooting a boundary by
                # one coarse stride only widens the re-centered band a
                # touch, which is already margined and travel-clamped.
                first = 1.0 if off >= 0 else -1.0
                for direction in (first, -first):
                    stride = step_um
                    run = 0
                    z2 = z + direction * stride
                    while low <= z2 <= high:
                        if not probe(z2, 0.05 if stride <= step_um + 1e-9
                                     else 0.015):
                            break
                        seen.append(z2)
                        run += 1
                        if run == 6:
                            stride = step_um * 10.0
                        z2 += direction * stride
        finally:
            if not laser_was_on:
                self.enable_laser(False)
        # A real coverslip is seen across a window several steps wide. A single
        # hit sitting exactly on a band limit is not the glass - it is the
        # sensor reporting in_range at the extreme of its travel (seen on every
        # failed field of scan_20260819_111728: "sees the coverslip at
        # 22274.3 - 22274.3", the top of the band, then the lock failed). Treat
        # that as nothing seen rather than lock from an artefact.
        #
        # But only where the edge is the BAND's. A hit against the end of
        # TRAVEL is not an artefact - the walk simply ran out of axis, which
        # is the ordinary case for a sample sitting 15 um below a 25 mm limit
        # (2026-08-21). Applying the guard there rejects the real coverslip
        # and sends the caller back to "focus it by hand".
        edge = max(step_um, 1e-6)
        lo_is_travel = hi_travel > lo_travel and low <= lo_travel + 1e-6
        hi_is_travel = hi_travel > lo_travel and high >= hi_travel - 1e-6
        # At a TRAVEL end the walk simply ran out of axis, so a normal
        # multi-point window there is real glass (the 2026-08-21 slide at
        # 24985 under a 25000 limit). But a SINGLE point sitting exactly on
        # the limit is still the sensor's edge artefact - the same evening,
        # a stage parked at 25000.0 produced "sees the coverslip at 25000.0
        # - 25000.0", a one-point 'window' that then failed to lock and
        # burned the recovery on a Limit Error. Real coverslips are seen
        # across several steps; one sample is not a surface anywhere.
        multi = len(set(seen)) > 1
        at_limit = bool(seen) and (
            ((not hi_is_travel or not multi) and min(seen) >= high - edge)
            or ((not lo_is_travel or not multi) and max(seen) <= low + edge))
        if not seen or at_limit:
            if at_limit:
                log.info("HL04 reported a surface only at the band limit "
                         "(%.1f um) - ignoring it as an artefact", seen[0])
            # The in-focus window can be NARROWER than the step: measured
            # 2026-08-21, r000_c000's window was <=20 um wide while the center
            # field's was 60 - so a 20 um walk can straddle it entirely, see
            # nothing but the band-limit artefact, and give up on a field that
            # locks perfectly well. Before conceding, re-walk the middle of
            # the band at under half the narrowest window seen on this rig.
            # Only the failure path pays for this.
            fine_step = 8.0
            if refine and step_um > fine_step:
                log.info("no surface at %.0f um steps - re-walking the band "
                         "middle at %.0f um in case the in-focus window fell "
                         "between steps", step_um, fine_step)
                mid_span = min(span_um, (high - low) * 0.6)
                found = self.find_surface(span_um=mid_span, step_um=fine_step,
                                          hint_z=(low + high) / 2.0)
                if found is not None:
                    return found
            try:
                self.move_focus(start)
            except Exception as exc:  # noqa: BLE001
                log.warning("could not return focus to %.1f um: %s", start, exc)
            return None
        found = (min(seen) + max(seen)) / 2.0
        # The window itself, for callers that must SIZE something by it. The
        # HL04's capture range can span millimeters, so in_range across a
        # whole 4 mm recovery walk is normal - and then "the middle" is not
        # where the glass is, it is just the middle of the walk. 2026-08-21
        # 22:55: window 21000-25000, band re-centered 22750-23250 around its
        # middle, servo railed on that artificial ceiling 2 mm short of the
        # actual glass at ~24985.
        self._last_surface_window = (float(min(seen)), float(max(seen)))
        # Remembered so the NEXT recovery starts its search here instead of
        # wherever a railed servo happened to leave the axis - typically
        # within microns of the glass rather than millimeters away.
        self._last_surface_z = float(found)
        self.move_focus(found)
        log.info("HL04 sees the coverslip at %.1f - %.1f um; locking from %.1f",
                 min(seen), max(seen), found)
        return found

    def sensor_range_scan(self, span_um: float = 150.0,
                          step_um: float = 10.0) -> list[str]:
        """Map the heights at which the HL04 can see a surface.

        Steps the focus axis through a window around the present height and
        records `in_range` / `in_focus` at each stop. The band where in_range is
        True is the sensor's capture range on the glass; if it is empty the
        sensor is not detecting anything, and setting a reference there would be
        meaningless. Focus is returned to where it started.
        """
        s = self._require()
        if not self.info.autofocus:
            return ["autofocus is not available"]

        start = s.focus_axis.get_position(UM)
        lo_travel, hi_travel = self.info.focus_limits_um
        low = start - span_um
        high = start + span_um
        if hi_travel > lo_travel:
            low = max(low, lo_travel)
            high = min(high, hi_travel)

        laser_was_on = self.laser_on()
        if not laser_was_on:
            self.enable_laser(True)
            time.sleep(0.3)

        report = [f"sweeping focus {low:.1f} - {high:.1f} um in {step_um:.0f} um steps"]
        seen: list[tuple[float, bool, bool]] = []
        try:
            z = low
            while z <= high + 1e-6:
                self.move_focus(z)
                time.sleep(0.05)
                try:
                    status = s.autofocus.get_status()
                    in_range = bool(getattr(status, "in_range", False))
                    in_focus = bool(getattr(status, "in_focus", False))
                except Exception:  # noqa: BLE001
                    in_range = in_focus = False
                seen.append((z, in_range, in_focus))
                z += step_um
        finally:
            try:
                self.move_focus(start)
            except Exception as exc:  # noqa: BLE001
                log.warning("could not return focus to %.1f um: %s", start, exc)
            if not laser_was_on:
                self.enable_laser(False)

        detected = [z for z, in_range, _ in seen if in_range]
        focused = [z for z, _, in_focus in seen if in_focus]
        report.append("  " + "".join("#" if r else "." for _, r, _ in seen)
                      + "   (# = surface detected)")
        if detected:
            report.append(f"  surface detected from {min(detected):.1f} to "
                          f"{max(detected):.1f} um "
                          f"(capture range {max(detected) - min(detected) + step_um:.0f} um)")
            report.append(f"  midpoint of that window: "
                          f"{(min(detected) + max(detected)) / 2:.1f} um")
        else:
            report.append("  NO SURFACE DETECTED anywhere in this sweep - the sensor "
                          "sees nothing here, so autofocus cannot work. Try a wider "
                          "span, or check the objective and sample are in place.")
        if focused:
            report.append(f"  reports IN FOCUS at {min(focused):.1f} - {max(focused):.1f} um")
        report.append(f"  focus returned to {start:.1f} um")
        return report

    def autofocus_diagnose(self, repeats: int = 5, excursion_um: float = 800.0,
                           cycles: int = 3) -> list[str]:
        """Work out WHY autofocus misbehaves, by measuring rather than guessing.

        Two distinct faults look identical from the outside:

        * the control loop never settles, so each run creeps further - the
          signature is drift when nothing has moved at all;
        * the loop is fine but the sensor picks a different reflection at
          different places - the signature is good repeatability in one spot
          but inconsistent heights on returning to it.

        Only the focus axis and a small XY excursion are used, and the stage is
        put back where it started.
        """
        s = self._require()
        if not self.info.autofocus:
            return ["autofocus is not available"]

        x0, y0, z0 = self.position_um()
        band = self.autofocus_limits()
        report = [f"start: X {x0:.1f}  Y {y0:.1f}  Z {z0:.2f} um"]
        if band:
            report.append(f"tracking band {band[0]:.1f} - {band[1]:.1f} um "
                          f"(headroom above: {band[1] - z0:.1f} um)")
        try:
            params = s.autofocus.get_objective_parameters(1)
            report.append("objective 1: "
                          + ", ".join(f"{p.name}={p.value}" for p in params))
        except Exception as exc:  # noqa: BLE001
            report.append(f"objective parameters unreadable: {exc}")

        laser_was_on = self.laser_on()
        if not laser_was_on:
            self.enable_laser(True)
            time.sleep(0.3)

        try:
            report.append(f"--- {repeats} runs without moving the stage ---")
            heights: list[float] = []
            for i in range(repeats):
                ok, detail = self.autofocus_once(ensure_laser=False)
                z = self.position_um()[2]
                delta = 0.0 if not heights else z - heights[-1]
                heights.append(z)
                report.append(f"  run {i + 1}: ok={ok}  z={z:.2f}  "
                              f"step {delta:+.2f} um  {detail[:44]}")
            if len(heights) > 1:
                drift = heights[-1] - heights[0]
                report.append(f"  drift across {repeats} runs in one spot: {drift:+.2f} um")
                report.append("  => LOOP RUNAWAY - it never settles"
                              if abs(drift) > 15 else
                              "  => loop is stable where it stands")

            report.append(f"--- leave and return, {cycles} times ---")
            homes: list[float] = []
            for i in range(cycles):
                self.move_xy(x0 + excursion_um, y0)
                self.autofocus_once(ensure_laser=False)
                away = self.position_um()[2]
                self.move_xy(x0, y0)
                self.autofocus_once(ensure_laser=False)
                home = self.position_um()[2]
                homes.append(home)
                report.append(f"  cycle {i + 1}: away z={away:.2f}   home z={home:.2f}")
            if len(homes) > 1:
                spread = max(homes) - min(homes)
                report.append(f"  spread of heights at the same spot: {spread:.2f} um")
                report.append("  => NOT REPEATABLE - the sensor is not measuring "
                              "the same surface each time"
                              if spread > 20 else
                              "  => repeatable, so it is following a real surface")
        finally:
            try:
                self.move_xy(x0, y0)
            except Exception as exc:  # noqa: BLE001
                log.warning("could not return to the start position: %s", exc)
            if not laser_was_on:
                self.enable_laser(False)

        return report

    def autofocus_once(self, timeout_ms: int = 10_000, scan: bool = False,
                       ensure_laser: bool = True,
                       apply_offset: bool = True,
                       search_if_lost: bool = True,
                       hunt_band: bool = True,
                       recentre_band: bool = True) -> tuple[bool, str]:
        """Run one autofocus. Returns (in_range, detail).

        The HL04 sensor rejects a focus request outright while its laser is off
        ("InvalidOperationException: Laser is off"), and the laser does not come
        on by itself - so switch it on here rather than making every caller
        remember. A scan enables it once up front and turns it off at the end;
        this covers the one-shot case.

        A False result is not raised as an error: on a sparse slide some fields
        legitimately have nothing to focus on, and aborting a 300-tile scan for
        one empty field would be worse than recording the miss in metadata.
        """
        s = self._require()
        if not self.info.autofocus:
            return (False, "autofocus not available")
        # The HL04 servos the focus axis itself: whatever move_focus last
        # sent is no longer where the axis is going (wait_focus_arrived).
        self._focus_target = None

        # The laser is visible to the camera as a bright ringed spot on the
        # optical axis, so leaving it on after a one-shot focus both confuses
        # the live view and adds a hot spot to every image. Switch it back off
        # if we were the ones who switched it on. A scan enables it up front, so
        # this never fires mid-scan.
        searched = False
        recentred = False
        turned_on = False
        if ensure_laser and not self.laser_on():
            log.info("autofocus laser was off - switching it on for this measurement")
            self.enable_laser(True)
            # Set BEFORE the readback, and before anything that can return.
            # turned_on means "we commanded it on, so we owe it an off" - not
            # "we confirmed it came on". laser_on() returns False when the
            # STATUS READ fails as well as when the beam is off, so tying
            # ownership to a confirmation hands the laser to nobody exactly
            # when the sensor is being flaky.
            turned_on = True
            time.sleep(0.25)          # let the beam settle before measuring

        try:
            if turned_on and not self.laser_on():
                return (False, "could not switch the autofocus laser on")

            # Outside the tracking band the loop fails instantly with a raw
            # Limit Error, which says nothing about what to do. Catch it here
            # and say it.
            #
            # This check MUST sit inside the try. It is the ordinary exit when
            # the focus stage is parked away from the band, and on 2026-08-21
            # it returned past the finally on the first field of a scan and
            # left the beam on for the remaining 50 - visible in the log as
            # three "switching it on" against two "switched back off".
            limits = self.autofocus_limits()
            if limits is not None:
                here = s.focus_axis.get_position(UM)
                if not limits[0] <= here <= limits[1]:
                    # Do NOT give up here. The band is the app's own guard
                    # rail, stored as reference_z +/- band in AXIS coordinates,
                    # so it goes stale the moment the sample changes height -
                    # while the REFERENCE itself does not. The sensor measures
                    # objective-to-coverslip distance, and at focus that is the
                    # objective's working distance, a constant. Moving the
                    # slide changes which axis position focuses, not which
                    # sensor reading means focused.
                    #
                    # So re-center the rail and carry on. Only the geometry is
                    # re-taught; set_focus_zero() is deliberately NOT called,
                    # because that is calibration - if a hunt locked onto the
                    # wrong surface it would silently redefine focus by a slide
                    # thickness. Geometry the app may fix itself; calibration
                    # stays the user's call.
                    if not recentre_band:
                        return (False, (
                            f"focus is at {here:.1f} um but the autofocus may only "
                            f"track between {limits[0]:.1f} and {limits[1]:.1f} um."
                        ))
                    log.info("focus %.1f um is outside the tracking band %.1f - %.1f um "
                             "- hunting for the coverslip across the full travel",
                             here, limits[0], limits[1])
                    err = self._recentre_band()
                    if err is not None:
                        return (False, (
                            f"focus is at {here:.1f} um, outside the tracking band "
                            f"{limits[0]:.1f} - {limits[1]:.1f} um, and {err}"
                        ))
                    recentred = True

            try:
                s.autofocus.focus_once(scan=scan, timeout=timeout_ms)
            except Exception as exc:  # noqa: BLE001
                # The sensor only measures the coverslip within a limited
                # capture range. Approaching from the far side - focus already
                # below the specimen - leaves the glass outside that range and
                # there is no signal to servo on. focus_once(scan=True) sweeps
                # to find the surface first, which recovers exactly that case.
                if scan or not search_if_lost:
                    # This early exit is what scan=True callers - the Auto
                    # focus button's glass step among them - take on ANY
                    # failure, so it must not skip the one recovery that a
                    # Limit Error specifically calls for: the loop drove into
                    # its own tracking rail, and re-centering the band on the
                    # glass gives it room. 2026-08-21 22:30: glass FOUND at
                    # 24953 um, lock railed, and the bare return here threw
                    # the whole recovery ladder away.
                    if (recentre_band and not recentred
                            and self._is_limit_error(exc)):
                        log.info("lock railed (%s) - re-centering the tracking "
                                 "band and retrying once", exc)
                        if self._recentre_band() is None:
                            recentred = True
                            try:
                                s.autofocus.focus_once(scan=scan,
                                                       timeout=timeout_ms)
                                searched = True
                                exc = None
                            except Exception as exc_r:  # noqa: BLE001
                                exc = exc_r
                    if exc is not None:
                        return (False, f"{type(exc).__name__}: {exc}"
                                       f"{self._out_of_reach_hint()}")
                else:
                    # scan=False and search_if_lost=True: the
                    # full ladder - the sensor's own sweep, the
                    # band walk, band recovery - as before. The
                    # early-exit branch above must NOT fall into
                    # this after a successful railed-lock retry.
                    log.info("autofocus found no surface - retrying with the sensor's "
                             "search sweep")
                    try:
                        s.autofocus.focus_once(scan=True, timeout=timeout_ms)
                        searched = True
                    except Exception as exc2:  # noqa: BLE001
                        # The sensor's own sweep only covers its capture range about
                        # the CURRENT height. Slide tilt can carry the coverslip
                        # clean out of that window between one region of the slide
                        # and another - a lock that worked 7 mm away then fails here
                        # from the same z, every field, until someone moves focus.
                        # So walk the tracking band asking the sensor where it sees
                        # glass, and lock from there.
                        #
                        # `hunt_band=False` stops here instead: the band walk plus
                        # its fine re-walk costs ~14 s, and on 2026-08-21 it twice
                        # found a place the sensor "saw glass" that then failed to
                        # lock anyway ("failed even from 22087.2 um") - a caller
                        # with somewhere better to probe (a seed hunting SPREAD
                        # fields, where moving on beats digging in) should not pay
                        # for it.
                        if not hunt_band:
                            return (False, f"{type(exc2).__name__}: {exc2} "
                                           f"(search sweep also failed)"
                                           f"{self._out_of_reach_hint()}")
                        log.info("search sweep saw nothing here - hunting for the "
                                 "coverslip across the tracking band")
                        found = self.find_surface()
                        if found is None and recentre_band and not recentred:
                            # Nothing anywhere in the band is the clearest evidence
                            # there is that the band is in the wrong place. Widen
                            # the hunt past it and move the rail onto the glass.
                            #
                            # LAST, not first: the HL04 reports one fault code for
                            # both causes - "Limit Error (FE). The autofocus loop
                            # has either reached the tracking limits OR moved out
                            # of range" - so acting on the fault directly would
                            # make every ordinary empty field on a sparse slide pay
                            # for a multi-second hunt. By here the cheap recoveries
                            # (the sensor's own sweep, the in-band walk) have all
                            # been tried and the expense is justified.
                            log.info("nothing in the tracking band - widening the "
                                     "hunt past it in case the band is stale")
                            if self._recentre_band() is None:
                                recentred = True
                                found = s.focus_axis.get_position(UM)
                        if found is None:
                            return (False, f"{type(exc2).__name__}: {exc2} (search "
                                           f"sweep also failed, and no surface seen "
                                           f"anywhere in the tracking band)"
                                           f"{self._out_of_reach_hint()}")
                        try:
                            s.autofocus.focus_once(scan=True, timeout=timeout_ms)
                            searched = True
                        except Exception as exc3:  # noqa: BLE001
                            # Glass was located but the lock still railed: the band
                            # brackets the surface yet forbids the servo's target.
                            # Exactly the 2026-08-21 16:54:06 case.
                            if (recentre_band and not recentred
                                    and self._is_limit_error(exc3)):
                                log.info("lock railed from %.1f um where the sensor "
                                         "saw glass - re-centering the band and "
                                         "retrying", found)
                                if self._recentre_band() is None:
                                    recentred = True
                                    try:
                                        s.autofocus.focus_once(scan=True, timeout=timeout_ms)
                                        searched = True
                                        exc3 = None
                                    except Exception as exc4:  # noqa: BLE001
                                        exc3 = exc4
                            if exc3 is not None:
                                return (False, f"{type(exc3).__name__}: {exc3} (failed "
                                               f"even from {found:.1f} um where the "
                                               f"sensor saw glass)"
                                               f"{self._out_of_reach_hint()}")
            # Status must be read before the laser goes off - in_range reports
            # False the moment the beam stops.
            try:
                status = s.autofocus.get_status()
                in_range = bool(getattr(status, "in_range", False))
                in_focus = bool(getattr(status, "in_focus", False))
                detail = f"in range, {'in focus' if in_focus else 'not yet in focus'}"
            except Exception as exc:  # noqa: BLE001
                in_range, detail = True, f"focused, status unavailable ({exc})"
            if searched:
                detail += ", found by search sweep"

            # Remember where a lock that WORKED put the axis. This is the only
            # trustworthy anchor for a later band recovery: unlike in_range -
            # true across millimeters on this head - it is a height the servo
            # actually reached and held. Recorded before the specimen offset,
            # so it is the glass plane the band is meant to bracket.
            if in_range:
                try:
                    self._last_lock_z = float(s.focus_axis.get_position(UM))
                except Exception as exc:  # noqa: BLE001
                    log.debug("could not record the lock height: %s", exc)

            # Step from the glass surface the sensor locked onto to where the
            # specimen actually is.
            if in_range and apply_offset and self.autofocus_offset_um:
                try:
                    here = s.focus_axis.get_position(UM)
                    self.move_focus(here + self.autofocus_offset_um)
                    detail += f", offset {self.autofocus_offset_um:+.1f} um applied"
                except Exception as exc:  # noqa: BLE001
                    return (False, f"offset could not be applied: {exc}")

            return (in_range, detail if in_range else "out of range")
        finally:
            if turned_on:
                self.enable_laser(False)
                # Verify rather than assert: on 2026-08-21 a disable was lost
                # to a dropped TCP connection, this line still printed
                # "switched back off", and the beam burned through live view.
                try:
                    still_on = bool(self._hl04.get_status().laser_on)
                except Exception:  # noqa: BLE001
                    still_on = None
                if still_on:
                    log.warning("autofocus laser did NOT switch off (disable "
                                "lost?) - it will be cleared at the next "
                                "connect, or toggle it manually")
                else:
                    log.info("autofocus laser switched back off")

    # -------------------------------------------------------------- illumination

    def current_filter(self) -> Optional[int]:
        """The turret's position, or None if unknown.

        The changer reports 0 before it has homed. That is not a filter, and
        caching it as one would make select_channel believe the turret is
        already where it needs to be and never move it - the scan would then
        image through whichever cube sat in the beam. Unknown means None.
        """
        try:
            pos = self._require().filter_changer.get_current_filter()
        except Exception:  # noqa: BLE001
            return None
        return pos if pos is not None and pos >= 1 else None

    def select_channel(self, spec: ChannelSpec, settle: bool = True) -> None:
        """Move the filter turret if needed, then switch on this channel's LED.

        The turret position is cached, so a set of channels sharing one
        multiband cube costs no turret traffic at all - not even the round trip
        to ask where it is. This app is the only thing driving the turret during
        a scan, so the cache cannot go stale mid-run; it is re-read on connect.
        """
        s = self._require()
        if self.info.n_filters and spec.filter_position > self.info.n_filters:
            raise ScopeError(
                f"{spec.name}: filter {spec.filter_position} but changer has "
                f"only {self.info.n_filters}"
            )
        led = next((l for l in self.info.leds if l.channel == spec.led_channel), None)
        if led is not None and not led.active:
            raise ScopeError(
                f"{spec.name}: LED channel {spec.led_channel} is inactive "
                f"(FZ - Peripheral Inactive). A lamp was swapped and the "
                f"controller has not accepted it yet, so it will emit nothing. "
                f"Activate the channel in Zaber Launcher, then reconnect."
            )

        if self._filter_pos != spec.filter_position:
            try:
                s.filter_changer.change(spec.filter_position)
                self._filter_pos = spec.filter_position
            except Exception as exc:  # noqa: BLE001
                self._filter_pos = None  # position now unknown
                raise ScopeError(f"{spec.name}: filter change failed: {exc}") from exc

        channel = s.illuminator.get_channel(spec.led_channel)
        # The intensity is a serial round trip, and it is the same value on
        # every field and on every step of a focus sweep - which pulses the
        # lamp per exposure. Sent once and remembered; the cache is only valid
        # because this application is the only thing driving the illuminator
        # while a scan runs, and anything that sets it another way goes through
        # set_channel_intensity() below.
        if self._led_intensity.get(spec.led_channel) != spec.intensity:
            channel.set_intensity(spec.intensity)
            self._led_intensity[spec.led_channel] = spec.intensity
        channel.on()

    def set_channel_intensity(self, led_channel: int, intensity: float) -> None:
        """Set one lamp's intensity now, keeping the cache honest."""
        s = self._require()
        s.illuminator.get_channel(led_channel).set_intensity(intensity)
        self._led_intensity[led_channel] = intensity

    def channel_off(self, spec: ChannelSpec, wait: bool = True) -> None:
        """Switch one lamp off.

        wait=False sends the command without waiting for the controller's
        reply: 0.7 ms instead of ~10 (measured 2026-09-29, 60 rapid cycles
        through the message router, no errors, every lamp reading off
        after). Safe for the NEXT exposure because the X-LCA4 runs commands
        in the order they arrive: the next lamp's "on", which is waited for,
        cannot be answered before this "off" has been carried out. The last
        lamp of a run is switched off by all_leds_off, which does wait.
        """
        try:
            channel = self._require().illuminator.get_channel(spec.led_channel)
            if wait:
                channel.off()
            else:
                channel.generic_command_no_response("lamp off")
        except Exception as exc:  # noqa: BLE001
            log.warning("turning off channel %s failed: %s", spec.name, exc)

    def all_leds_off(self) -> None:
        try:
            if self.scope is not None:
                self.scope.illuminator.turn_off()
        except Exception as exc:  # noqa: BLE001
            log.warning("turn_off failed: %s", exc)

    # ------------------------------------------------------------ camera trigger

    def trigger_camera(self, pulse_width_ms: float = 10.0) -> None:
        """Fire the Zaber digital output wired to the camera (DO 1 on the X-LCA4).

        Only needed when the camera is in hardware-trigger mode; the default
        software-trigger path does not use this.
        """
        s = self._require()
        if s.camera_trigger is None:
            raise ScopeError("no camera trigger configured on the microscope")
        s.camera_trigger.trigger(pulse_width_ms, MS, wait=True)
