"""The tissue's distance from the laser lock is measured, not assumed.

The first locked field used to search for the tissue around a fixed 65 um
below the lock. Where the lock lands depends on the HL04's reference: on
2026-10-02, referenced on the coverslip, the tissue sat 380 um ABOVE it, and
referenced on the tissue the lock settled anywhere from 60 um below to 130 um
above. Now each field that locks and then finds its own peak measures the
distance; the run uses its own figure, else the one recent runs measured here,
else the default - and a remembered figure that has gone stale falls back to
the default rather than costing the field.

    python tests/test_lock_offset.py
"""

import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings and data dir

from synthetic import blurred_field  # noqa: E402
from fathomscan.acquisition import Acquisition, ScanConfig  # noqa: E402
from fathomscan.camera import CameraInfo  # noqa: E402
from fathomscan.hardware import ChannelSpec  # noqa: E402

FAILURES = []
TISSUE = 24265.0


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


class Scope:
    """The lock lands `lock_off` um from the tissue (tissue - lock = -lock_off)."""

    class info:
        autofocus = True
        focus_limits_um = (0.0, 50_000.0)
        devices = []

    def __init__(self, tissue_from_lock, start_z, fails=()):
        self.z = start_z
        self.x = self.y = 0.0
        self.lock_z = TISSUE - tissue_from_lock
        self.fails = set(fails)
        self.tile = None
        self.where = {}
        self.locks = 0

    def move_xy(self, x, y):
        self.x, self.y = x, y
        self.tile = self.where.get((round(x, 3), round(y, 3)))

    def move_focus(self, z, wait=True):
        self.z = float(z)

    def position_um(self):
        return (self.x, self.y, self.z)

    def autofocus_once(self, timeout, scan=False, **kw):
        self.locks += 1
        if self.tile in self.fails:
            return (False, "Limit Error (FE)")
        self.z = self.lock_z
        return (True, "in range, in focus")

    def select_channel(self, spec, settle=True):
        pass

    def channel_off(self, spec):
        pass

    def all_leds_off(self):
        pass

    def enable_laser(self, on=True):
        pass

    def trigger_camera(self, ms):
        pass


class Camera:
    info = CameraInfo(model="Blackfly S BFS-U3-123S6M", serial="1",
                      width=64, height=64, sensor_px_um=3.45)

    def __init__(self, scope):
        self.scope = scope

    def configure(self, **kw):
        pass

    def start(self):
        pass

    def stop(self):
        pass

    def set_exposure(self, us):
        pass

    def grab(self, timeout_ms=0):
        return blurred_field(self.scope.z, TISSUE, size=96, seed=1)


def run(tissue_from_lock, prior=None, start_off=-400.0, fails=()):
    scope = Scope(tissue_from_lock, TISSUE + start_off, fails)
    with tempfile.TemporaryDirectory() as tmp:
        acq = Acquisition(scope, Camera(scope), ScanConfig(
            corner_a=(0.0, 0.0), corner_b=(6000.0, 4000.0), fov_um=(2826.24, 2070.0),
            channels=[ChannelSpec("385", 1, 3, exposure_us=300_000)],
            output_dir=Path(tmp), autofocus=True, settle_ms=0.0, fine_focus=True,
            adaptive_focus=True, laser_af_mode="seed", lock_to_tissue_um=prior))
        scope.where = {(round(t.x_um, 3), round(t.y_um, 3)): t.index for t in acq.grid}
        summary = acq.run()
        recs = list(acq.records)
        jsonl = [json.loads(ln) for ln in
                 next(Path(tmp).rglob("records.jsonl")).read_text().splitlines()]
    errs = [r["actual_z_um"] - TISSUE for r in recs]
    return summary, recs, errs, jsonl


def worst(errs):
    return max(abs(e) for e in errs)


print("== the tissue 380 um ABOVE the lock (the HL04 referenced on the coverslip) ==")
summary, recs, errs, _ = run(+380.0)
print(f"  (no remembered distance: worst field {worst(errs):.0f} um off)")
summary, recs, errs, jsonl = run(+380.0, prior=+380.0)
check("with the distance recent runs measured, every field is in focus",
      worst(errs) < 10.0, f"errors {[round(e) for e in errs]}")
check("the run measures it again itself",
      summary.lock_to_tissue_um is not None and abs(summary.lock_to_tissue_um - 380.0) < 10.0
      and summary.lock_to_tissue_n >= 1,
      f"{summary.lock_to_tissue_um} over {summary.lock_to_tissue_n}")
locked = [r for r in jsonl if r.get("laser_lock_z_um") is not None]
check("and the records say where each locked field's lock landed",
      locked and all(abs(r["laser_lock_z_um"] - (TISSUE - 380.0)) < 1e-6 for r in locked),
      str([r.get("laser_lock_z_um") for r in jsonl][:6]))

print("\n== a remembered distance that has gone stale (re-referenced since) ==")
summary, recs, errs, _ = run(-65.0, prior=+380.0)
check("the first field falls back to the default search and still focuses",
      worst(errs) < 10.0, f"errors {[round(e) for e in errs]}")
check("and the run's own figure replaces the stale one",
      summary.lock_to_tissue_um is not None and abs(summary.lock_to_tissue_um + 65.0) < 10.0,
      str(summary.lock_to_tissue_um))

print("\n== the default still serves a slide that matches it ==")
summary, recs, errs, _ = run(-65.0)
check("tissue 65 um below the lock, nothing remembered: in focus",
      worst(errs) < 10.0, f"errors {[round(e) for e in errs]}")

print("\n== the far start of 2026-10-02 (first field's lock fails, the seed locks elsewhere) ==")
summary, recs, errs, _ = run(+69.0, fails={"r000_c000"})
print(f"  (nothing remembered: the first field still reaches the tissue from the lock, "
      f"{recs[0]['actual_z_um'] - TISSUE:+.1f} um)")
summary, recs, errs, _ = run(+69.0, prior=+69.0, fails={"r000_c000"})
first = recs[0]
check("the first field falls back to the tissue, not to the lock",
      first["tile"] == "r000_c000" and abs(first["actual_z_um"] - TISSUE) < 3.0,
      f"{first['tile']} at {first['actual_z_um'] - TISSUE:+.1f} um")

print("\n== the far start of 16:51: the seed lock landed 163 um below the tissue ==")
summary, recs, errs, _ = run(+163.0, fails={"r000_c000"})
first = recs[0]
check("the first field's sweep follows its slope past the window's edge",
      abs(first["actual_z_um"] - TISSUE) < 10.0
      and "followed the slope" in (first.get("fine_focus_detail") or ""),
      f"{first['actual_z_um'] - TISSUE:+.1f} um: {first.get('fine_focus_detail')}")
check("and every field is in focus", worst(errs) < 10.0, f"errors {[round(e) for e in errs]}")

print("\n== a learned distance pointing the wrong way (the lock came from the other side) ==")
summary, recs, errs, _ = run(+163.0, prior=-150.0, fails={"r000_c000"})
first = recs[0]
check("nothing there, so the first field sweeps from the lock itself and focuses",
      abs(first["actual_z_um"] - TISSUE) < 10.0, f"{first['actual_z_um'] - TISSUE:+.1f} um")

print("\n== a lock that wanders gives no distance at all ==")
acq = Acquisition(Scope(0.0, TISSUE), None, ScanConfig(
    corner_a=(0.0, 0.0), corner_b=(1.0, 1.0), fov_um=(2826.24, 2070.0),
    channels=[ChannelSpec("385", 1, 3)], output_dir=Path(tempfile.gettempdir()),
    lock_to_tissue_um=+380.0))
acq._lock_offsets = [35.6, -179.0]          # the two fields of 2026-10-02 16:53
check("fields 215 um apart: no distance, not even the remembered one",
      acq.lock_to_tissue_um()[0] is None, str(acq.lock_to_tissue_um()))
acq._lock_offsets = [378.0, 384.0, 381.0]
check("fields that agree: their median", abs(acq.lock_to_tissue_um()[0] - 381.0) < 1e-6,
      str(acq.lock_to_tissue_um()))

print("\n== the window remembers the distance from the records, until a new reference ==")
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402
for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))
app = QApplication.instance() or QApplication([])
from fathomscan.gui import MainWindow  # noqa: E402

w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
with tempfile.TemporaryDirectory() as tmp:
    run_dir = Path(tmp) / "scan_x" / "area1"
    run_dir.mkdir(parents=True)
    lines = []
    for i, off in enumerate((372.0, 380.0, 391.0, 385.0)):
        for ch in ("385", "473"):       # one field, two channel records
            lines.append(json.dumps({
                "tile": f"r000_c00{i}", "channel": ch, "actual_x_um": 1000.0 * i,
                "actual_y_um": 0.0, "actual_z_um": TISSUE, "fine_focus_mode": "verify",
                "laser_lock_z_um": TISSUE - off}))
    lines.append(json.dumps({"tile": "r000_c009", "channel": "385", "actual_x_um": 0.0,
                             "actual_y_um": 0.0, "actual_z_um": TISSUE,
                             "fine_focus_mode": "trust", "laser_lock_z_um": None}))
    (run_dir / "records.jsonl").write_text("\n".join(lines) + "\n")
    (run_dir / "acquisition.json").write_text(json.dumps({"config": {"objective_mag": w.obj_mag.value()}}))
    # A scan from a minute ago: the file's time and the clock tick together on
    # Windows, so a reference set "now" could otherwise tie with it.
    then = time.time() - 60.0
    os.utime(run_dir / "records.jsonl", (then, then))
    w._history_seeded = True
    w._harvest_scan_focus(run_dir)
    got = w._recent_scan_lock_offset(at=(1500.0, 0.0))
    check("the median of the fields that locked, once per field",
          got is not None and abs(got - 385.0) < 1e-6 and len(w._scan_lock_log()) == 4,
          f"{got}, {len(w._scan_lock_log())} entries")
    check("not for a slide 70 mm away", w._recent_scan_lock_offset(at=(80000.0, 0.0)) is None)
    keep = list(w._scan_lock_log())
    now = time.time()
    for d in (35.6, -179.0, 120.0, -60.0):
        w._scan_lock_log().append((now, 0.0, 0.0, d, w._objective_tag()))
    check("not when the fields that measured it disagree",
          w._recent_scan_lock_offset(at=(1500.0, 0.0)) is None)
    w._scan_lock_log().clear()
    w._scan_lock_log().extend(keep)
    cfg = w._config_dict()
    w._note_af_reference()
    check("a new HL04 reference voids it", w._recent_scan_lock_offset(at=(1500.0, 0.0)) is None)
    w2 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
    w2._apply_config(w._config_dict())
    check("and the reference time survives a restart",
          abs(getattr(w2, "_af_reference_t", 0.0) - w._af_reference_t) < 1e-3)
    w2.close()
    w._af_reference_t = 0.0
    w.regions = []
    plain = ScanConfig(corner_a=(0.0, 0.0), corner_b=(6000.0, 4000.0),
                       fov_um=(2826.24, 2070.0), channels=[ChannelSpec("385", 1, 3)],
                       output_dir=Path(tmp))
    w.scope = Scope(+385.0, TISSUE)
    acqs = w._acquisitions_for(plain)
    w.scope = None
    check("and a scan from the window is handed it",
          abs((acqs[0].config.lock_to_tissue_um or 0.0) - 385.0) < 1e-6,
          str(acqs[0].config.lock_to_tissue_um))
w.close()

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All lock-offset checks passed.")
