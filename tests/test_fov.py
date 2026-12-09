"""The field of view must be right, or the scan steps millimeters between tiles.

One run went out with a 10.3 mm field of view instead of 2.8 mm: tiles landed
7.9 mm apart, most of them off the specimen, and a third of the images were
recorded at a stale focus height. The old plausibility band (0.8-12 um sensor
pixel) let it through by 0.6 um. The camera's real pixel pitch is known, so the
check now compares against that, and the value can be computed outright.

The rig's camera is a Blackfly S BFS-U3-123S6M: Sony IMX253, 4096 x 3000 at
3.45 um. An earlier note recorded 1.85 um, which is the IMX226 in the
BFS-U3-120S4 - a different camera - so these numbers are pinned here.

    python tests/test_fov.py
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

_asked = []
for _n in ("warning", "information", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: _asked.append(a[1:3]) or QMessageBox.Yes))
setattr(QMessageBox, "question",
        staticmethod(lambda *a, **k: _asked.append(a[1:3]) or QMessageBox.No))

from fathomscan.camera import CameraInfo, sensor_pitch_um  # noqa: E402
from fathomscan.gui import MainWindow  # noqa: E402
from fathomscan.hardware import Scope  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


print("== the sensor pitch is known from the model ==")
check("this rig's BFS-U3-123S6M is 3.45 um (IMX253)",
      sensor_pitch_um("Blackfly S BFS-U3-123S6M") == 3.45,
      str(sensor_pitch_um("Blackfly S BFS-U3-123S6M")))
check("the 120S4 it was confused with is 1.85 um (IMX226)",
      sensor_pitch_um("Blackfly S BFS-U3-120S4M") == 1.85)
check("matching is case insensitive", sensor_pitch_um("bfs-u3-51s5") == 3.45)
check("an unknown model reports 0, not a guess", sensor_pitch_um("Acme XYZ") == 0.0)
check("an empty model does not crash", sensor_pitch_um("") == 0.0)

app = QApplication.instance() or QApplication([])
w = MainWindow(restore=False, auto_camera=False, auto_stage=False)


class FakeCamera:
    info = CameraInfo(model="Blackfly S BFS-U3-123S6M", serial="0",
                      width=4096, height=3000, pixel_format="Mono16",
                      sensor_px_um=3.45)


scope = Scope()
scope.info.autofocus = True
scope.info.magnification = 5.0
w.scope = scope
w.camera = FakeCamera()
w.sensor_px.setValue(3.45)

print("\n== computing it from the objective ==")
w.fov_x.setValue(9999.0)
w.fov_y.setValue(9999.0)
w._fov_from_objective()
check("width  = 4096 px x 3.45 um / 5x = 2826.2 um", abs(w.fov_x.value() - 2826.24) < 1.0,
      f"{w.fov_x.value():.1f}")
check("height = 3000 px x 3.45 um / 5x = 2070.0 um", abs(w.fov_y.value() - 2070.0) < 1.0,
      f"{w.fov_y.value():.1f}")

print("\n== the sanity check catches the field of view that ruined the scan ==")
ok, text = w._fov_sanity()
check("the computed value passes", ok, text)

w.fov_x.setValue(10315.74)          # what the bad run actually used
ok, text = w._fov_sanity()
check("10.3 mm is rejected", not ok, text)
check("it says how far out it is", "3.6x too large" in text, text)
check("it gives the right answer", "2826 um" in text, text)

print(f"\n  message: {text}")

print("\n== and a genuinely different camera is not flagged ==")
w.camera.info = CameraInfo(model="Blackfly S BFS-U3-51S5M", serial="0",
                           width=2448, height=2048, sensor_px_um=3.45)
w.sensor_px.setValue(3.45)
w._fov_from_objective()
ok, text = w._fov_sanity()
check("2448 px x 3.45 um / 5x = 1689 um passes", ok, text)
check("that is the arithmetic", abs(w.fov_x.value() - 1689.1) < 1.0, f"{w.fov_x.value():.1f}")

print("\n== a scan will not start where the sensor sees nothing ==")
w.camera.info = FakeCamera.info
w.laser_mode.setCurrentIndex(w.laser_mode.findData("every"))


class SensorScope(Scope):
    """The bad run started at 23951.8 um: inside the 22997-23997 tracking band,
    yet the sensor saw no surface there and every field in row 0 failed."""

    def __init__(self, z, sees):
        super().__init__()
        self.info.autofocus = True
        self._z, self._sees = z, sees

    def sensor_sees_surface(self):
        return self._sees

    def position_um(self):
        return (0.0, 0.0, self._z)


w.scope = SensorScope(23430.0, True)
_asked.clear()
check("surface visible: no question asked", w._prescan_focus_ok() and not _asked)

w.scope = SensorScope(23951.8, False)       # inside the band, sees nothing
_asked.clear()
blocked = not w._prescan_focus_ok()
check("nothing visible: the scan is stopped", blocked)
check("the user is told the height", _asked and "23952" in _asked[0][1], str(_asked))

w.scope = SensorScope(0.0, None)
_asked.clear()
check("status unavailable: no false alarm", w._prescan_focus_ok() and not _asked)


class BrokenScope(SensorScope):
    def sensor_sees_surface(self):
        raise RuntimeError("comms lost")


w.scope = BrokenScope(0.0, None)
check("a failed query does not block the scan", w._prescan_focus_ok())

w.laser_mode.setCurrentIndex(w.laser_mode.findData("off"))
w.scope = SensorScope(999999.0, False)
check("laser off: the check does not apply", w._prescan_focus_ok())

w.scope = None
w.camera = None
w.close()


print("\n== the objective magnification is entered, not detected ==")
# The HL04 reports objective 1's CONFIGURED magnification, cached at connect;
# with 5x/10x/20x on the turret it returned 5x for a 20x and computed a field
# four times too large - every tile step 4x too far, no overlap at all.
import os as _os
_os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication as _QA, QMessageBox as _QMB  # noqa: E402
for _n in ("warning", "information", "question", "critical"):
    setattr(_QMB, _n, staticmethod(lambda *a, **k: _QMB.Yes))
from fathomscan.gui import MainWindow as _MW  # noqa: E402

_app = _QA.instance() or _QA([])
_w = _MW(restore=False, auto_camera=False, auto_stage=False)


class _Cam:
    class info:
        width, height, sensor_px_um = 4096, 3000, 3.45


_w.camera = _Cam()
_w.sensor_px.setValue(3.45)

_w.obj_mag.setValue(5.0)
_w._fov_from_objective()
check("5x gives the 5x field", abs(_w.fov_x.value() - 4096 * 3.45 / 5) < 1.0,
      f"{_w.fov_x.value():.1f}")

_w.obj_mag.setValue(20.0)
_w._fov_from_objective()
check("20x gives a field four times smaller",
      abs(_w.fov_x.value() - 4096 * 3.45 / 20) < 1.0, f"{_w.fov_x.value():.1f}")
check("height follows too", abs(_w.fov_y.value() - 3000 * 3.45 / 20) < 1.0,
      f"{_w.fov_y.value():.1f}")


class _Scope:
    class info:
        magnification = 5.0          # what the HL04 still believes

    def objective_magnification(self, objective=1):
        return 5.0


_w.scope = _Scope()
_w.obj_mag.setValue(10.0)
_w._fov_from_objective()
check("a stale HL04 reading cannot override the typed value",
      abs(_w.fov_x.value() - 4096 * 3.45 / 10) < 1.0, f"{_w.fov_x.value():.1f}")

check("the choice is persisted", _w._config_dict().get("objective_mag") == 10.0,
      str(_w._config_dict().get("objective_mag")))
_w2 = _MW(restore=False, auto_camera=False, auto_stage=False)
_w2._apply_config(_w._config_dict())
check("and restored", abs(_w2.obj_mag.value() - 10.0) < 1e-9,
      f"{_w2.obj_mag.value()}")
check("a restored value counts as the user's, not a default",
      _w2._objective_edited)
_w.scope = None; _w.camera = None
_w2.close(); _w.close()


print("\n== the sweep is REPORTED, not silently rescaled ==")
# An earlier version shrank the span with magnification. That was backwards
# (user, 2026-08-22): the span must cover where focus might BE - section
# thickness, tilt, the ~8-9 um rms surface roughness measured on this rig -
# and none of that shrinks with a bigger objective. Only the SAMPLING needs
# to get finer, that trades against frames per field, so it is stated and
# left to the user.
_w3 = _MW(restore=False, auto_camera=False, auto_stage=False)
_w3.fine_span.setValue(120.0)
_w3.fine_steps.setValue(9)
_w3.obj_mag.setValue(5.0)
_at5 = _w3.fine_span.value()
_w3.obj_mag.setValue(20.0)
check("the span is NOT changed by the objective",
      abs(_w3.fine_span.value() - _at5) < 1e-9,
      f"{_at5} -> {_w3.fine_span.value()}")
check("nor is the step count", _w3.fine_steps.value() == 9)
_hint = _w3.lbl_focus_step.text()
check("the hint states what the sweep resolves", "13.3 um per step" in _hint,
      _hint)
check("and warns when that is coarser than the depth of field",
      "depth of field" in _hint and "raise Steps" in _hint, _hint)
_w3.obj_mag.setValue(5.0)
check("no warning when the sampling suits the objective",
      "depth of field" not in _w3.lbl_focus_step.text(),
      _w3.lbl_focus_step.text())
_w3.fine_steps.setValue(31)
check("the hint follows the step count too",
      "3.9 um per step" in _w3.lbl_focus_step.text(),
      _w3.lbl_focus_step.text())
_w3.close()


print("\n== illumination references are per objective ==")
# The field, its falloff and its decentring all change with the objective,
# so one stored profile cannot serve a 5x and a 20x (user, 2026-08-22).
_w5 = _MW(restore=False, auto_camera=False, auto_stage=False)
_w5.obj_mag.setValue(5.0)
_t5 = _w5._objective_tag()
_w5.obj_mag.setValue(20.0)
_t20 = _w5._objective_tag()
check("each objective gets its own tag", _t5 != _t20, f"{_t5} vs {_t20}")
check("tags are filename-safe", "/" not in _t20 and "." not in _t20, _t20)
check("the path carries both objective and channel",
      _t20 in _w5.flat_reference_path("385").name
      and "ch385" in _w5.flat_reference_path("385").name,
      _w5.flat_reference_path("385").name)
check("a different channel is a different file",
      _w5.flat_reference_path("385") != _w5.flat_reference_path("473"))
check("a different objective is a different file",
      _w5.flat_reference_path("385", _t5)
      != _w5.flat_reference_path("385", _t20))

_w5.obj_mag.setValue(10.0)
_w5._refresh_flat_ref_status()
check("the status names the objective in force",
      "10x" in _w5.lbl_flat_ref.text(), _w5.lbl_flat_ref.text())
check("and says plainly when it is not calibrated",
      "not calibrated" in _w5.lbl_flat_ref.text().lower(),
      _w5.lbl_flat_ref.text())
_w5.close()

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All field-of-view checks passed.")
