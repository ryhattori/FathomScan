"""FLIR / Teledyne camera control via PySpin (Spinnaker).

Driving the camera from the same process as the stage is the whole point of
this application: every frame is grabbed deliberately, one per request, so it
can be written to disk already tagged with the stage position and channel it
came from. That removes the frame-ordering guesswork you get when an external
viewer records a free-running stream.

Default trigger mode is SOFTWARE, which needs no wiring at all. HARDWARE mode
uses the Zaber digital output already wired to the camera's GPIO line.
"""

from __future__ import annotations

import logging
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import waits

try:
    import PySpin
except ImportError as _exc:  # pragma: no cover - depends on the machine
    # Optional AT IMPORT TIME, required to touch a camera. Raising here made
    # the whole application unimportable without Teledyne FLIR's SDK, which
    # is not on PyPI and cannot be redistributed: 36 of the 58 test files
    # import fathomscan.gui, so none of them could run on a machine or a CI
    # runner without it, and nobody could open FathomScan just to look at or
    # re-stitch scans they already had. Every PySpin reference in this module
    # is inside a function, so deferring costs nothing.
    PySpin = None
    _PYSPIN_ERROR = str(_exc)
else:
    _PYSPIN_ERROR = ""

if PySpin is not None:
    SpinnakerError = PySpin.SpinnakerException
else:
    class SpinnakerError(Exception):
        """Stand-in for PySpin's own exception when the SDK is absent.

        The handlers below are written against it, and `except None.X` is an
        AttributeError raised while another exception is in flight - which
        turns a clear camera error into a confusing one. Nothing can raise
        the real type without the SDK, so this simply keeps them valid.
        """


SPINNAKER_HINT = (
    "PySpin is not installed, so no camera can be used.\n\n"
    "Install the Spinnaker SDK from Teledyne FLIR and then the PySpin wheel "
    "matching your Python version and SDK build. FathomScan can still open "
    "and stitch scans that were captured earlier."
)


def _require_pyspin() -> None:
    """Fail with something a user can act on, at the point hardware is needed."""
    if PySpin is None:
        raise CameraError(f"{SPINNAKER_HINT}\n\n({_PYSPIN_ERROR})")

log = logging.getLogger(__name__)

SOFTWARE = "software"
HARDWARE = "hardware"

# The shortest gap allowed between two software triggers.
#
# Firing them back to back FAULTS THE DRIVER AND KILLS THE INTERPRETER - no
# exception, no traceback, the process is simply gone. Measured 2026-08-20 on
# the BFS-U3-123S6M: a 0 ms gap dies on the third grab, 5 ms dies, 8 ms
# survives 12 for 12. This camera exposes neither `TriggerArmed` nor a
# writable `AcquisitionStatusSelector`, so there is nothing to ask - the wait
# has to be enforced here.
#
# A real scan never noticed because saving, LED switching and stage motion
# always separated its grabs. Anything that grabs in a tight loop - a fast
# focus sweep, a preview, a diagnostic - hits it immediately.
#
# It was set to three times that threshold (25 ms) on the reasoning that it
# costs nothing - only the REMAINDER of the interval is ever slept. At 20x it
# was the most expensive wait in a field: a verify sweep grabs back to back,
# and every focus frame waited 25 ms after the previous one had arrived
# (62 ms a frame instead of 37 + the lamp, ~70 ms a field). Re-measured
# 2026-10-08 on the same camera (Spinnaker as installed, 12-bit linear
# output, bin 2, Mono16), dark frames grabbed back to back with this hold-off
# at 25, 15, 12, 10, 8, 6, 4, 2 and 0 ms: 2,000 grabs each at a 15 ms
# exposure and 3,000 each at 0.1 ms with 0 and 4 ms - 22,000 grabs, not one
# fault. Whatever faulted in August does not reproduce; 8 ms, the gap that
# survived then, is kept as the floor.
MIN_TRIGGER_INTERVAL_S = 0.008

# How long after a software trigger, beyond the exposure itself, a frame's
# light is certainly all in (grab's after_exposure). Measured 2026-09-29 on
# an idle camera: a lamp switched off even 3 ms BEFORE the nominal end lost
# nothing - the trigger starts the exposure at once, and "lamp off" takes a
# few milliseconds to act - so 2 ms after is margin on margin.
EXPOSURE_END_MARGIN_S = 0.002

# The ADC depth every capture runs at (Camera._linear_output). The camera's
# factory Default user set - which it boots into, and which this app never
# overrode until 2026-09-30 - runs a 10-bit ADC under a 0.8 gamma curve, so
# every image before then was saved nonlinear: dark at 255 and the first
# steps 255, 444, 617, 773... Measured 2026-09-29 at a tissue field, bin 2,
# 473 nm, dark-subtracted mean against exposure 2.5-20 ms:
#
#                         step    worst departure from a line   readout
#   gamma on,  10-bit     124-189        7.8%                     20.5 ms
#   gamma off, 10-bit      64            8.8%                     20.3 ms
#   gamma off, 12-bit      16            1.1%                     21.8 ms
#
# At 10 bits the dim end sits a few coarse steps above the black clamp and
# its mean is biased; 12 bits is linear to 1% for ~1.5 ms more readout.
ADC_BIT_DEPTH = "Bit12"


class CameraError(RuntimeError):
    pass


@dataclass
class CameraInfo:
    model: str = ""
    serial: str = ""
    width: int = 0
    height: int = 0
    pixel_format: str = ""
    exposure_us: float = 0.0
    gain_db: float = 0.0
    sensor_px_um: float = 0.0     # physical pixel pitch, 0 if unknown
    reverse_x: bool = False       # sensor readout mirrored left-right
    reverse_y: bool = False       # ... and top-bottom
    # What makes a pixel value proportional to light, or not (Camera.
    # _linear_output): the camera's gamma curve (None = unknown) and its ADC
    # depth. In every scan's acquisition.json, so gamma-era data - before
    # 2026-09-30 - can be told from linear data.
    gamma_enabled: Optional[bool] = None
    adc_bit_depth: str = ""
    # The sensor's binning now (set_binning). Width and height stay the full
    # sensor's whatever it is: everything that reads them means the sensor -
    # the field of view from the objective, its sanity check, a scan's pixel
    # counts - and the live view bins as the scan does.
    binning: int = 1


# Spinnaker does not report the physical pixel pitch: the GenICam "PixelSize"
# node is bit depth, and "SensorWidth" counts pixels. The pitch is what turns a
# frame into micrometers of specimen, so it is looked up from the model here.
# Only models whose pitch is certain belong here: a wrong entry silently sets
# the scan geometry, whereas an absent one falls back to the editable field in
# the GUI. Check the data sheet before adding a model.
_SENSOR_PITCH_UM = {
    "BFS-U3-123S6": 3.45,     # Sony IMX253, 4096 x 3000  (the camera on this rig)
    "BFS-U3-120S4": 1.85,     # Sony IMX226, 4000 x 3000
    "BFS-U3-51S5": 3.45,      # Sony IMX250, 2448 x 2048
    "BFS-U3-50S5": 3.45,      # Sony IMX264, 2448 x 2048
    "BFS-U3-32S4": 3.45,      # Sony IMX252, 2048 x 1536
    "BFS-U3-31S4": 3.45,      # Sony IMX265, 2048 x 1536
    "BFS-U3-16S2": 3.45,      # Sony IMX273, 1440 x 1080
    "BFS-U3-200S6": 2.40,     # Sony IMX183, 5472 x 3648
    "BFS-U3-63S4": 2.40,      # Sony IMX178, 3072 x 2048
    "BFS-U3-04S2": 6.90,      # Sony IMX287, 720 x 540
    "BFS-U3-13Y3": 4.80,      # ON Semi PYTHON 1300, 1280 x 1024
}


def sensor_pitch_um(model: str) -> float:
    """Physical pixel pitch in micrometers, or 0.0 if the model is unknown."""
    upper = (model or "").upper()
    for key, pitch in _SENSOR_PITCH_UM.items():
        if key in upper:
            return pitch
    return 0.0


def list_cameras() -> list[tuple[str, str]]:
    """[(model, serial)] without fully opening any camera."""
    _require_pyspin()
    system = PySpin.System.GetInstance()
    try:
        cam_list = system.GetCameras()
        out: list[tuple[str, str]] = []
        try:
            for i in range(cam_list.GetSize()):
                cam = cam_list.GetByIndex(i)
                try:
                    nodemap = cam.GetTLDeviceNodeMap()
                    model = PySpin.CStringPtr(nodemap.GetNode("DeviceModelName"))
                    serial = PySpin.CStringPtr(nodemap.GetNode("DeviceSerialNumber"))
                    out.append((
                        model.GetValue() if PySpin.IsReadable(model) else "?",
                        serial.GetValue() if PySpin.IsReadable(serial) else "?",
                    ))
                finally:
                    del cam
        finally:
            cam_list.Clear()
        return out
    finally:
        system.ReleaseInstance()


class Camera:
    """One Spinnaker camera. Use as a context manager."""

    def __init__(self, serial: Optional[str] = None) -> None:
        self.serial = serial
        self._system = None
        self._cam_list = None
        self._cam = None
        self._acquiring = False
        self.info = CameraInfo()
        # Spinnaker is not safe against concurrent calls on one camera. The live
        # preview and the scan run on different threads, and a reconfigure
        # overlapping a grab takes the whole process down, so every operation
        # that touches the device is serialised here.
        self._lock = threading.RLock()

    # ---------------------------------------------------------------- lifecycle

    def open(self) -> CameraInfo:
        _require_pyspin()
        self._system = PySpin.System.GetInstance()
        self._cam_list = self._system.GetCameras()
        n = self._cam_list.GetSize()
        if n == 0:
            self._teardown()
            raise CameraError("no Spinnaker camera found - check the USB connection")

        if self.serial:
            try:
                self._cam = self._cam_list.GetBySerial(self.serial)
            except Exception as exc:  # noqa: BLE001
                self._teardown()
                raise CameraError(f"camera with serial {self.serial} not found") from exc
        else:
            self._cam = self._cam_list.GetByIndex(0)

        # Spinnaker grants one process exclusive control, and CONFIGURING a
        # camera another client already holds does not raise - it faults the
        # native driver (STATUS_STACK_BUFFER_OVERRUN) and kills the interpreter.
        #
        # DeviceAccessStatus cannot be used to detect this: FLIR's GenTL
        # producer reports "OpenReadWrite" to mean "can be opened read-write",
        # and returns it whether or not anything holds the camera. Checking the
        # process list is crude but it is actually correct.
        conflicts = self._conflicting_clients()
        if conflicts:
            self._teardown()
            raise CameraError(
                f"another Spinnaker application is running ({', '.join(conflicts)}). "
                f"Close it before connecting - two processes configuring one "
                f"camera crashes the driver."
            )
        log.debug("transport access status: %s", self._access_status(self._cam))

        try:
            self._cam.Init()
        except SpinnakerError as exc:
            self._teardown()
            raise CameraError(
                f"could not open the camera ({exc}). If SpinView or another "
                "application has it open, close that first - Spinnaker gives "
                "one process exclusive control."
            ) from exc

        self._clear_stale_stream()
        self._refresh_info()
        log.info("camera opened: %s SN %s", self.info.model, self.info.serial)
        return self.info

    def close(self) -> None:
        try:
            if self._acquiring:
                self.stop()
        except Exception as exc:  # noqa: BLE001
            log.warning("stopping acquisition failed: %s", exc)
        try:
            if self._cam is not None:
                try:
                    self._cam.DeInit()
                except Exception as exc:  # noqa: BLE001
                    log.warning("DeInit failed: %s", exc)
        finally:
            self._teardown()

    def _teardown(self) -> None:
        # PySpin requires every camera reference to be dropped before the
        # system instance is released, or it raises on shutdown.
        self._cam = None
        if self._cam_list is not None:
            try:
                self._cam_list.Clear()
            except Exception:  # noqa: BLE001
                pass
            self._cam_list = None
        if self._system is not None:
            try:
                self._system.ReleaseInstance()
            except Exception:  # noqa: BLE001
                pass
            self._system = None

    def __enter__(self) -> "Camera":
        self.open()
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def _clear_stale_stream(self) -> None:
        """Undo an acquisition left armed by a session that died mid-stream.

        A process killed while streaming leaves the camera armed at the device
        level. `IsStreaming()` only reports the *current* process's view, so it
        reads False while the camera is still locked, and `PixelFormat` stays
        read-only. Writing a locked node faults the driver instead of raising,
        which takes the interpreter down - so this must be cleared at open time.

        `AcquisitionStop` is what actually releases it; no device reset needed.
        """
        cam = self._cam
        if cam is None:
            return
        try:
            if cam.IsStreaming():
                log.warning("camera still streaming at open - ending acquisition")
                cam.EndAcquisition()
        except SpinnakerError as exc:
            log.debug("EndAcquisition at open: %s", exc)

        try:
            if not PySpin.IsWritable(cam.PixelFormat):
                log.warning("camera was left armed by a previous session - issuing AcquisitionStop")
                cam.AcquisitionStop.Execute()
                if PySpin.IsWritable(cam.PixelFormat):
                    log.info("camera recovered")
        except SpinnakerError as exc:
            log.warning("could not clear the stale acquisition: %s", exc)

    # Process-name fragments of applications that take exclusive camera control.
    CONFLICTING_PROCESSES = ("spinview", "spinnakerqt", "flycapture", "blackflyconfig")

    @classmethod
    def _conflicting_clients(cls) -> list[str]:
        """Running processes known to hold a Spinnaker camera exclusively."""
        try:
            # no window of its own: started without a console (pythonw.exe), tasklist flashed one at every
            # camera connection (17 Dec 2026)
            out = subprocess.run(
                ["tasklist", "/FO", "CSV", "/NH"],
                capture_output=True, text=True, timeout=10, check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ).stdout
        except Exception as exc:  # noqa: BLE001
            log.debug("process check unavailable: %s", exc)
            return []

        found: list[str] = []
        for line in out.splitlines():
            name = line.split('","')[0].lstrip('"') if '","' in line else ""
            lowered = name.lower()
            if any(frag in lowered for frag in cls.CONFLICTING_PROCESSES):
                if name not in found:
                    found.append(name)
        return found

    @staticmethod
    def _access_status(cam) -> str:
        """Transport-layer access status, readable without Init().

        Returns e.g. 'ReadWrite' (free), 'OpenReadWrite' (held by someone
        else), 'Busy', 'NoAccess'. Empty string if the node is unavailable.
        """
        try:
            node = PySpin.CEnumerationPtr(cam.GetTLDeviceNodeMap().GetNode("DeviceAccessStatus"))
            if PySpin.IsReadable(node):
                return node.GetCurrentEntry().GetSymbolic()
        except Exception:  # noqa: BLE001
            pass
        return ""

    def _require(self):
        if self._cam is None:
            raise CameraError("camera is not open")
        return self._cam

    def _refresh_info(self) -> None:
        cam = self._require()

        def read(node, default, conv=lambda v: v):
            try:
                return conv(node.GetValue()) if PySpin.IsReadable(node) else default
            except Exception:  # noqa: BLE001
                return default

        # PixelFormat.GetValue() returns the raw enum int; the symbolic name is
        # what belongs in the metadata sidecar.
        try:
            fmt = cam.PixelFormat.GetCurrentEntry().GetSymbolic()
        except Exception:  # noqa: BLE001
            fmt = "?"

        model = read(cam.DeviceModelName, "?")
        self.info = CameraInfo(
            model=model,
            serial=read(cam.DeviceSerialNumber, "?"),
            width=read(cam.Width, 0, int),
            height=read(cam.Height, 0, int),
            pixel_format=fmt,
            exposure_us=read(cam.ExposureTime, 0.0, float),
            gain_db=read(cam.Gain, 0.0, float),
            sensor_px_um=sensor_pitch_um(model),
            reverse_x=read(getattr(cam, "ReverseX", None), False, bool),
            reverse_y=read(getattr(cam, "ReverseY", None), False, bool),
            gamma_enabled=read(getattr(cam, "GammaEnable", None), None, bool),
            adc_bit_depth=self._enum_symbol(getattr(cam, "AdcBitDepth", None)),
        )

    @staticmethod
    def _enum_symbol(node) -> str:
        """An enumeration node's current entry by name, or "" if unreadable."""
        try:
            return str(node.GetCurrentEntry().GetSymbolic())
        except Exception:  # noqa: BLE001
            return ""

    # ------------------------------------------------------------- configuration

    def configure(
        self,
        exposure_us: float = 20_000.0,
        gain_db: float = 0.0,
        pixel_format: str = "Mono16",
        trigger: str = SOFTWARE,
        trigger_line: str = "Line0",
    ) -> CameraInfo:
        """Put the camera into a deterministic, fully manual state."""
        with self._lock:
            return self._configure_locked(exposure_us, gain_db, pixel_format,
                                          trigger, trigger_line)

    def _configure_locked(
        self,
        exposure_us: float,
        gain_db: float,
        pixel_format: str,
        trigger: str,
        trigger_line: str,
    ) -> CameraInfo:
        cam = self._require()
        if self._acquiring:
            raise CameraError("stop acquisition before reconfiguring")

        # Trigger must be off while other trigger nodes are changed.
        self._set_enum(cam.TriggerMode, PySpin.TriggerMode_Off, "TriggerMode")

        # Full sensor, no binning - ALWAYS, not only when asked.
        #
        # Binning and region-of-interest live in the CAMERA and survive both a
        # disconnect and a power cycle. Anything that ever shrinks them - a
        # focus experiment, a diagnostic, another application - leaves this one
        # quietly acquiring a fraction of the sensor, and nothing downstream
        # notices: the metadata still says Mono16, the pixel size is still
        # computed from the configured field of view, the images still look
        # like images. A whole run can be saved at a quarter resolution with
        # every sidecar claiming otherwise. That happened on 2026-08-20.
        #
        # Order matters: binning must go back to 1 BEFORE the width and height
        # are set, because the maximum width depends on the binning in force.
        self._reset_to_full_sensor(cam)
        self._note_full_sensor(cam)

        # PixelFormat is read-only whenever the camera is streaming, and
        # SetIntValue on a locked node faults natively instead of raising, so
        # this must be checked rather than caught.
        if not PySpin.IsWritable(cam.PixelFormat):
            streaming = ""
            try:
                streaming = " (the camera is still streaming)" if cam.IsStreaming() else ""
            except SpinnakerError:
                pass
            raise CameraError(
                f"PixelFormat is locked{streaming}. Disconnect and reconnect the "
                f"camera; if that fails, unplug and replug its USB cable."
            )

        # Look the format up by name on this camera rather than trusting a
        # global constant: the entry list is model-specific and most entries on
        # a mono sensor are present-but-unavailable.
        entry = cam.PixelFormat.GetEntryByName(pixel_format)
        if entry is None or not PySpin.IsReadable(entry):
            available = [
                PySpin.CEnumEntryPtr(e).GetSymbolic()
                for e in cam.PixelFormat.GetEntries()
                if PySpin.IsReadable(PySpin.CEnumEntryPtr(e))
            ]
            raise CameraError(
                f"pixel format {pixel_format!r} is not available on this camera. "
                f"Available: {', '.join(available)}"
            )
        try:
            cam.PixelFormat.SetIntValue(entry.GetValue())
        except SpinnakerError as exc:
            raise CameraError(f"setting PixelFormat failed: {exc}") from exc

        self._linear_output(cam)

        self._set_enum(cam.AcquisitionMode, PySpin.AcquisitionMode_Continuous, "AcquisitionMode")

        # Auto exposure/gain would drift brightness between tiles and ruin a
        # stitched mosaic, so both are forced manual.
        self._set_enum(cam.ExposureAuto, PySpin.ExposureAuto_Off, "ExposureAuto")
        self._set_enum(cam.GainAuto, PySpin.GainAuto_Off, "GainAuto")
        self.set_exposure(exposure_us)
        self.set_gain(gain_db)

        if trigger == SOFTWARE:
            self._set_enum(cam.TriggerSelector, PySpin.TriggerSelector_FrameStart, "TriggerSelector")
            self._set_enum(cam.TriggerSource, PySpin.TriggerSource_Software, "TriggerSource")
            self._set_enum(cam.TriggerMode, PySpin.TriggerMode_On, "TriggerMode")
        elif trigger == HARDWARE:
            self._set_enum(cam.TriggerSelector, PySpin.TriggerSelector_FrameStart, "TriggerSelector")
            source = getattr(PySpin, f"TriggerSource_{trigger_line}", None)
            if source is None:
                raise CameraError(f"unknown trigger line {trigger_line!r}")
            self._set_enum(cam.TriggerSource, source, "TriggerSource")
            self._set_enum(
                cam.TriggerActivation, PySpin.TriggerActivation_RisingEdge, "TriggerActivation"
            )
            self._set_enum(cam.TriggerMode, PySpin.TriggerMode_On, "TriggerMode")
        elif trigger == "free":
            self._set_enum(cam.TriggerMode, PySpin.TriggerMode_Off, "TriggerMode")
        else:
            raise CameraError(f"unknown trigger mode {trigger!r}")

        self._open_the_link(cam)
        self._trigger_mode = trigger
        self._refresh_info()
        return self.info

    def _linear_output(self, cam) -> None:
        """Pixel values proportional to light: gamma off, ADC_BIT_DEPTH.

        Like the link throughput below, these live in the CAMERA and nothing
        here used to write them, so the factory default - a 0.8 gamma over a
        10-bit ADC - shaped every image ever saved. A gamma curve quietly
        breaks everything downstream that assumes light adds and scales:
        the dark pedestal cannot simply be subtracted, a flat-field cannot
        simply divide, seam gains are not gains, and no intensity is a
        measurement. Set on every configure, and read back into the info
        that goes into each scan's acquisition.json.
        """
        gamma = getattr(cam, "GammaEnable", None)
        if gamma is not None and Camera._node_writable(gamma):
            try:
                if bool(gamma.GetValue()):
                    gamma.SetValue(False)
                    log.info("camera gamma switched off - pixel values are "
                             "now proportional to light")
            except Exception as exc:                          # noqa: BLE001
                log.warning("could not switch the camera's gamma off: %s", exc)
        adc = getattr(cam, "AdcBitDepth", None)
        if adc is not None and Camera._node_writable(adc):
            try:
                entry = adc.GetEntryByName(ADC_BIT_DEPTH)
                if entry is None:
                    log.warning("this camera has no %s ADC depth - leaving it "
                                "at %s", ADC_BIT_DEPTH, Camera._enum_symbol(adc))
                elif adc.GetIntValue() != entry.GetValue():
                    was = Camera._enum_symbol(adc)
                    adc.SetIntValue(entry.GetValue())
                    log.info("camera ADC depth %s -> %s", was, ADC_BIT_DEPTH)
            except Exception as exc:                          # noqa: BLE001
                log.warning("could not set the camera's ADC depth: %s", exc)

    def _open_the_link(self, cam) -> None:
        """Take the USB throttle off, and learn how fast the camera can go.

        DeviceLinkThroughputLimit lives in the CAMERA, survives a power cycle,
        and nothing in this app used to write it - so whatever the camera
        happened to boot with governed every capture. On 2026-08-23 it came up
        at 60 MB/s: a 24.6 MB frame then takes 410 ms to transmit, the camera
        reported AcquisitionResultingFrameRate 2.04, and because TriggerOverlap
        is Off a trigger arriving during that readout is DROPPED. The focus
        sweep triggers as fast as it can, so every other grab waited out the
        full 15 s timeout - the scan crawled and every fine focus failed.

        Two defences, because they fail differently: raise the ceiling, and
        never trigger faster than the ceiling that remains allows.
        """
        node = getattr(cam, "DeviceLinkThroughputLimit", None)
        if node is not None and Camera._node_writable(node):
            try:
                top = int(node.GetMax())
                if int(node.GetValue()) < top:
                    was = int(node.GetValue())
                    node.SetValue(top)
                    log.info("camera link throughput raised from %.0f to %.0f "
                             "MB/s (it had come up throttled, which drops "
                             "triggers during readout)", was / 1e6, top / 1e6)
            except Exception as exc:                          # noqa: BLE001
                log.warning("could not raise the link throughput: %s", exc)
        # A trigger during readout is only dropped while overlap is off. Not
        # every model exposes ReadOut, so this is best-effort.
        overlap = getattr(cam, "TriggerOverlap", None)
        self._overlap_readout = False
        if overlap is not None and Camera._node_writable(overlap):
            try:
                entry = overlap.GetEntryByName("ReadOut")
                if entry is not None and PySpin.IsReadable(entry):
                    overlap.SetIntValue(entry.GetValue())
                    self._overlap_readout = True
                    log.debug("TriggerOverlap set to ReadOut - triggers may "
                              "arrive during readout")
            except Exception as exc:                          # noqa: BLE001
                log.debug("TriggerOverlap left as it was: %s", exc)
        self._learn_trigger_interval(cam)

    def _learn_trigger_interval(self, cam) -> None:
        """Hold-off between triggers, from what the camera says it can do.

        The hold-off exists so a trigger never lands while the previous frame
        is still reading out and gets dropped. With TriggerOverlap=ReadOut
        confirmed, the camera ACCEPTS a trigger during readout - dropping it
        is exactly what the setting turns off - so the interval only has to
        clear the exposure itself. That removes ~one readout of waiting per
        frame: at bin 1 that is ~110 ms x 3 channels per field, and the wait
        was being served against the field's clock. Without confirmed
        overlap, the conservative 1.05/fps interval stands.
        """
        self._min_trigger_interval_s = MIN_TRIGGER_INTERVAL_S
        if getattr(self, "_overlap_readout", False):
            # The interval is measured from the previous GRAB END - and a
            # grab only returns once its frame has arrived, which means that
            # exposure AND readout are already over. With overlap confirmed
            # the camera is free to take a trigger from that instant, so only
            # the settling floor remains. An earlier cut used 1.05 x exposure
            # here, which re-counts an exposure that is already finished:
            # measured 2026-08-23, that left ~100 ms of pure waiting between
            # a field's channels (hold-off 131 ms at a 125 ms exposure, all
            # of it after the frame was in hand).
            return
        node = getattr(cam, "AcquisitionResultingFrameRate", None)
        try:
            # GetValue directly rather than PySpin.IsReadable: that is a
            # native call which rejects the stand-in nodes the tests use, and
            # an unreadable real node raises here anyway (unlike a WRITE to a
            # locked node, which faults natively - see _node_writable).
            if node is not None:
                fps = float(node.GetValue())
                if fps > 0:
                    # A little margin: the reported rate is what the camera
                    # can sustain, and triggering exactly at it still races
                    # the last packet of the previous frame.
                    self._min_trigger_interval_s = max(MIN_TRIGGER_INTERVAL_S,
                                                       1.05 / fps)
        except Exception as exc:                              # noqa: BLE001
            log.debug("could not read the resulting frame rate: %s", exc)

    @staticmethod
    def _set_enum(node, value, label: str) -> None:
        try:
            if not PySpin.IsWritable(node):
                raise CameraError(f"{label} is not writable in the current camera state")
            node.SetValue(value)
        except SpinnakerError as exc:
            raise CameraError(f"setting {label} failed: {exc}") from exc

    def set_binning(self, factor: int) -> None:
        """Bin the sensor by `factor`, or 1 for the full frame.

        Acquisition has to stop and restart around it - binning is not a
        runtime-writable node - so this costs about 90 ms each way and is worth
        doing per SWEEP, never per step.

        Measured on brain sections 2026-08-20, sweeping +/-60 um at the 50 ms
        focus exposure. The peak did not move at any binning, and the metric
        got dramatically BETTER rather than worse:

            bin 1  4096x3000  step 376 ms  contrast 1.152
            bin 2  2048x1500  step 198 ms  contrast 4.771
            bin 4  1024x750   step 175 ms  contrast 6.466

        The contrast is the important column. At bin 1 a 50 ms focus frame is
        noise-dominated and 1.152 sits on top of the 1.15 min_contrast gate, so
        sweeps were being REJECTED AS FLAT - which is why fields were reporting
        no peak and escalating to the expensive tier. Binning sums photons, so
        it buys signal exactly where the sweep was starving.
        """
        with self._lock:
            cam = self._require()
            was_acquiring = self._acquiring
            if was_acquiring:
                self._stop_locked()
            try:
                for name in ("BinningHorizontal", "BinningVertical"):
                    node = getattr(cam, name, None)
                    if node is not None and Camera._node_writable(node):
                        node.SetValue(max(1, int(factor)))
                if int(factor) <= 1:
                    # Coming back from binning needs the frame restored too:
                    # the width and height do NOT follow the binning back up.
                    Camera._reset_to_full_sensor(cam)
                    self._note_full_sensor(cam)
                self.info.binning = max(1, int(factor))
                # A binned frame is a quarter the bytes, so the camera can take
                # triggers four times as fast - re-learn rather than keep the
                # full-frame hold-off through the whole sweep.
                self._learn_trigger_interval(cam)
            except Exception as exc:                          # noqa: BLE001
                raise CameraError(f"could not set binning {factor}: {exc}") from exc
            finally:
                if was_acquiring:
                    self._start_locked()

    def reverse(self) -> tuple[bool, bool]:
        """What the sensor is currently doing, left-right and top-bottom."""
        with self._lock:
            cam = self._require()
            out = []
            for name in ("ReverseX", "ReverseY"):
                node = getattr(cam, name, None)
                try:
                    out.append(bool(node.GetValue()) if node is not None else False)
                except Exception:                             # noqa: BLE001
                    out.append(False)
            return (out[0], out[1])

    def set_reverse(self, rx: bool, ry: bool) -> tuple[bool, bool]:
        """Mirror the sensor readout. Returns what the camera reports after.

        Orientation belongs to the APPLICATION, not to the camera's volatile
        state. 2026-08-23: the PC was restarted, the camera lost power, and it
        came back from its boot user set ("Default", both reverses off) - so
        left-right and top-bottom motion in the viewer had swapped from one
        session to the next, silently, with the flip_x/flip_y layout and the
        rotation still calibrated for the old orientation. Nothing in the app
        wrote these nodes, so nothing put them back. Now it does, at every
        open, from the config.

        Like binning, these are not runtime-writable, so acquisition stops and
        restarts around the write (~90 ms each way). Only called at open and
        when the user changes the boxes.
        """
        with self._lock:
            cam = self._require()
            was_acquiring = self._acquiring
            if was_acquiring:
                self._stop_locked()
            try:
                for name, want in (("ReverseX", bool(rx)), ("ReverseY", bool(ry))):
                    node = getattr(cam, name, None)
                    if node is None:
                        log.info("this camera has no %s - orientation left as "
                                 "the sensor delivers it", name)
                        continue
                    if not Camera._node_writable(node):
                        log.warning("%s is not writable right now - the "
                                    "orientation was not changed", name)
                        continue
                    try:
                        if bool(node.GetValue()) != want:
                            node.SetValue(want)
                    except Exception as exc:                  # noqa: BLE001
                        log.warning("could not set %s: %s", name, exc)
            finally:
                if was_acquiring:
                    self._start_locked()
        got_x, got_y = self.reverse()
        self.info.reverse_x, self.info.reverse_y = got_x, got_y
        return (got_x, got_y)

    def set_exposure(self, exposure_us: float) -> None:
        with self._lock:
            self._set_exposure_locked(exposure_us)

    def _set_exposure_locked(self, exposure_us: float) -> None:
        cam = self._require()
        try:
            lo, hi = cam.ExposureTime.GetMin(), cam.ExposureTime.GetMax()
            clamped = min(max(exposure_us, lo), hi)
            if clamped != exposure_us:
                log.warning(
                    "exposure %.0f us clamped to %.0f us (camera range %.0f-%.0f)",
                    exposure_us, clamped, lo, hi,
                )
            cam.ExposureTime.SetValue(clamped)
            self.info.exposure_us = clamped
        except SpinnakerError as exc:
            raise CameraError(f"setting exposure failed: {exc}") from exc
        # The hold-off is a function of the frame rate, and the frame rate is
        # mostly a function of THIS. Learned once at configure it kept a
        # 300 ms imaging exposure's interval through 50 ms focus frames -
        # 350 ms of waiting per sweep step, most of it with the lamp lit.
        self._learn_trigger_interval(cam)

    def set_gain(self, gain_db: float) -> None:
        with self._lock:
            self._set_gain_locked(gain_db)

    def _set_gain_locked(self, gain_db: float) -> None:
        cam = self._require()
        try:
            lo, hi = cam.Gain.GetMin(), cam.Gain.GetMax()
            clamped = min(max(gain_db, lo), hi)
            cam.Gain.SetValue(clamped)
            self.info.gain_db = clamped
        except SpinnakerError as exc:
            raise CameraError(f"setting gain failed: {exc}") from exc

    # -------------------------------------------------------------- acquisition

    def start(self) -> None:
        with self._lock:
            self._start_locked()

    def _start_locked(self) -> None:
        cam = self._require()
        if self._acquiring:
            return
        try:
            cam.BeginAcquisition()
        except SpinnakerError as exc:
            raise CameraError(f"BeginAcquisition failed: {exc}") from exc
        self._acquiring = True

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()

    def _stop_locked(self) -> None:
        if not self._acquiring or self._cam is None:
            self._acquiring = False
            return
        try:
            self._cam.EndAcquisition()
        except SpinnakerError as exc:
            log.warning("EndAcquisition failed: %s", exc)
        finally:
            self._acquiring = False

    def grab(self, timeout_ms: int = 10_000, software_trigger: bool = True,
             after_exposure=None) -> np.ndarray:
        """Capture exactly one frame and return it as a numpy array.

        In software mode this fires the trigger itself. In hardware mode call
        this after (or concurrently with) the Zaber pulse.

        `after_exposure`, if given, is called once the exposure is over but
        before the frame has finished reading out - ~22 ms at bin 2 in which
        the lamp can go off, or the stage be sent on to the next field: this
        sensor has a global shutter, so nothing done after the exposure
        reaches the picture. "Over" is the trigger plus
        the exposure plus EXPOSURE_END_MARGIN_S. That timing is only sound
        because every grab fetches its frame before the next trigger: an
        idle camera starts exposing at once, while one still reading out
        delays the exposure by an amount software cannot see (measured
        2026-09-29: a 473 frame triggered during the previous readout came
        out at 38% of its brightness).
        """
        with self._lock:
            return self._grab_locked(timeout_ms, software_trigger, after_exposure)

    def wait_until_triggerable(self) -> None:
        """Serve out the trigger hold-off NOW, before the caller lights a lamp.

        `grab()` waits for this anyway, but it does so with the illumination
        already on: the lamp is pulsed around the grab, and the wait is
        inside it. On a slow link that turned a 50 us... 50 ms exposure into a
        several-hundred-millisecond pulse of UV on the specimen for no signal
        (user noticed the first scan sweep's pulses were visibly longer,
        2026-08-23). Callers that pulse a lamp should wait here first.
        """
        with self._lock:
            self._wait_until_triggerable()

    def holdoff_remaining_s(self) -> float:
        """How much of the trigger hold-off is left to run: a caller can
        light its lamp just as it ends rather than wait it out lit."""
        last = getattr(self, "_last_grab_end", None)
        if last is None:
            return 0.0
        interval = getattr(self, "_min_trigger_interval_s",
                           MIN_TRIGGER_INTERVAL_S)
        return max(0.0, interval - (time.perf_counter() - last))

    def _wait_until_triggerable(self) -> None:
        """Hold off until this camera can safely take another trigger.

        The interval is learned from AcquisitionResultingFrameRate rather than
        fixed: at the camera's full 500 MB/s it is the 25 ms floor, but a
        throttled link makes a frame take hundreds of milliseconds and a
        trigger inside that window is silently dropped (2026-08-23).
        """
        last = getattr(self, "_last_grab_end", None)
        if last is None:
            return
        interval = getattr(self, "_min_trigger_interval_s",
                           MIN_TRIGGER_INTERVAL_S)
        # perf_counter and waits.sleep, not monotonic and time.sleep: both of
        # those move in 15.6 ms ticks here, so this crash guard could come
        # out anywhere from ~16 to ~41 ms (fathomscan.waits). Now it is
        # exactly the interval - never less.
        remaining = interval - (time.perf_counter() - last)
        if remaining > 0:
            waits.sleep(remaining)

    @staticmethod
    def _node_writable(node) -> bool:
        """Whether a node may be written.

        PySpin.IsWritable is the real check and must be kept: setting a locked
        node faults NATIVELY rather than raising, which kills the interpreter
        instead of producing an exception. It is a native function though, so
        it rejects anything that is not a genuine PySpin node - the fallback
        exists only so this logic can be exercised by tests with stand-in
        objects, and never runs against real hardware.
        """
        try:
            return bool(PySpin.IsWritable(node))
        except Exception:                                     # noqa: BLE001
            return bool(getattr(node, "writable", True))

    def _note_full_sensor(self, cam) -> None:
        """info's width and height from a camera just reset to its full sensor (_reset_to_full_sensor), binning 1:
        what it says from then on whatever the binning (CameraInfo.binning)."""
        try:
            self.info.width = int(cam.Width.GetValue())
            self.info.height = int(cam.Height.GetValue())
        except Exception as exc:                              # noqa: BLE001 - kept as connected
            log.debug("camera: full sensor size not read: %s", exc)
        self.info.binning = 1

    @staticmethod
    def _reset_to_full_sensor(cam) -> None:
        """Undo any binning or ROI left behind by anything else."""
        # Skip nodes already at their target: every write is a USB round
        # trip, and this runs between a focus sweep and the field's first real
        # capture, where its cost is paid in full view.
        for name, want in (("BinningHorizontal", 1), ("BinningVertical", 1),
                           ("OffsetX", 0), ("OffsetY", 0)):
            node = getattr(cam, name, None)
            if node is not None and Camera._node_writable(node):
                try:
                    if int(node.GetValue()) != want:
                        node.SetValue(want)
                except Exception as exc:              # noqa: BLE001
                    log.warning("could not reset %s: %s", name, exc)
        for name in ("Width", "Height"):
            node = getattr(cam, name, None)
            if node is not None and Camera._node_writable(node):
                try:
                    if int(node.GetValue()) != int(node.GetMax()):
                        node.SetValue(node.GetMax())
                except Exception as exc:              # noqa: BLE001
                    log.warning("could not reset %s: %s", name, exc)

    def _grab_locked(self, timeout_ms: int, software_trigger: bool,
                     after_exposure=None) -> np.ndarray:
        cam = self._require()
        if not self._acquiring:
            raise CameraError("call start() before grab()")

        # An after_exposure failure, raised only once this frame is fetched:
        # left in the buffer, it would be handed to the NEXT grab as that
        # grab's picture.
        pending: Optional[BaseException] = None
        hooked = False
        if software_trigger and getattr(self, "_trigger_mode", SOFTWARE) == SOFTWARE:
            self._wait_until_triggerable()
            try:
                t_a = time.perf_counter()
                cam.TriggerSoftware.Execute()
                # when the exposure began, on the host's clock: for placing frames taken on the move
                self.last_trigger_s = (t_a + time.perf_counter()) / 2.0
            except SpinnakerError as exc:
                raise CameraError(f"software trigger failed: {exc}") from exc
            if after_exposure is not None:
                hooked = True
                exposure_s = float(getattr(self.info, "exposure_us", 0.0) or 0.0) / 1e6
                waits.sleep(exposure_s + EXPOSURE_END_MARGIN_S)
                try:
                    after_exposure()
                except Exception as exc:  # noqa: BLE001
                    pending = exc

        try:
            image = cam.GetNextImage(timeout_ms)
        except SpinnakerError as exc:
            # A dropped software trigger is recoverable and must not cost the
            # caller its field. 2026-08-23: a throttled link made every other
            # focus grab time out, each one burning the full 15 s, and the
            # sweep reported "fine focus failed" on field after field. Wait a
            # whole frame period - the camera is idle by then - and trigger
            # once more. A hardware trigger is somebody else's pulse, so
            # there is nothing to re-fire; that case still reports.
            if not (software_trigger
                    and getattr(self, "_trigger_mode", SOFTWARE) == SOFTWARE):
                raise CameraError(
                    f"no frame within {timeout_ms} ms ({exc}). In hardware mode this "
                    "usually means the trigger pulse never reached the camera."
                ) from exc
            if hooked:
                # after_exposure has already switched the lamps - and maybe
                # sent the stage on - for whatever comes next, so a second
                # trigger would expose under the wrong light or in motion.
                self._last_grab_end = time.perf_counter()
                raise CameraError(
                    f"no frame within {timeout_ms} ms ({exc}); not re-triggered, "
                    "the lamps had already moved on") from exc
            log.info("no frame within %d ms - re-triggering once", timeout_ms)
            self._last_grab_end = time.perf_counter()
            self._wait_until_triggerable()
            try:
                t_a = time.perf_counter()
                cam.TriggerSoftware.Execute()
                self.last_trigger_s = (t_a + time.perf_counter()) / 2.0
                image = cam.GetNextImage(timeout_ms)
            except SpinnakerError as exc2:
                raise CameraError(
                    f"no frame within {timeout_ms} ms, twice ({exc2}). The "
                    "camera is not answering its trigger - check the link "
                    "throughput and the exposure."
                ) from exc2

        try:
            if image.IsIncomplete():
                status = image.GetImageStatus()
                raise CameraError(f"incomplete frame (status {status})")
            # Copy before Release: the underlying buffer returns to the pool.
            frame = np.array(image.GetNDArray(), copy=True)
        finally:
            try:
                image.Release()
            except Exception as exc:  # noqa: BLE001
                log.warning("image release failed: %s", exc)
            # Timed from the END of the grab, which is when the camera starts
            # being ready again - timing from the trigger would let a long
            # exposure pay the interval twice.
            self._last_grab_end = time.perf_counter()
        if pending is not None:
            raise pending
        return frame

    def grab_latest(self, timeout_ms: int = 2_000) -> np.ndarray:
        """Grab without triggering - for free-running live preview."""
        return self.grab(timeout_ms=timeout_ms, software_trigger=False)

    # --------------------------------------------------- frames on the move

    def grab_stamped(self, timeout_ms: int = 2_000) -> tuple:
        """The next frame of a free-running stream (configure(trigger="free")) and the camera's own timestamp
        for it, ns on the camera's clock - for placing frames taken on the move, where no host-side time is
        close enough (a software trigger costs ~12 ms a frame; the stream runs at the sensor's own rate)."""
        with self._lock:
            cam = self._require()
            if not self._acquiring:
                raise CameraError("call start() before grab_stamped()")
            try:
                image = cam.GetNextImage(timeout_ms)
            except SpinnakerError as exc:
                raise CameraError(f"no frame within {timeout_ms} ms ({exc})") from exc
            try:
                if image.IsIncomplete():
                    raise CameraError(f"incomplete frame (status {image.GetImageStatus()})")
                frame = np.array(image.GetNDArray(), copy=True)
                stamp = int(image.GetTimeStamp())
            finally:
                try:
                    image.Release()
                except Exception as exc:  # noqa: BLE001
                    log.warning("image release failed: %s", exc)
            return frame, stamp

    def clock_pair(self) -> tuple:
        """(host perf_counter s, camera ns) at the same moment: the camera's clock latched, bracketed by the
        host's. Two pairs map a frame's timestamp onto the host clock the stage positions are read on."""
        with self._lock:
            cam = self._require()
            a = time.perf_counter()
            cam.TimestampLatch.Execute()
            b = time.perf_counter()
            return (a + b) / 2.0, int(cam.TimestampLatchValue.GetValue())

    def frame_rate(self) -> Optional[float]:
        """The frame rate the camera runs at as configured, frames/s (free-running), or None."""
        with self._lock:
            try:
                return float(self._require().AcquisitionResultingFrameRate.GetValue())
            except Exception:                                  # noqa: BLE001
                return None

    def set_adc_bit_depth(self, depth: str) -> bool:
        """The ADC depth by name ("Bit10", "Bit12"), acquisition stopped; False if the camera has no such entry.
        configure() puts ADC_BIT_DEPTH back, so a survey can lower it and the next scan gets its 12 bits."""
        with self._lock:
            cam = self._require()
            adc = getattr(cam, "AdcBitDepth", None)
            if adc is None or not Camera._node_writable(adc):
                return False
            entry = adc.GetEntryByName(depth)
            if entry is None or not PySpin.IsReadable(entry):
                return False
            adc.SetIntValue(entry.GetValue())
            self._refresh_info()
            return True
