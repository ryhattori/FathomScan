"""The calibration store: per-objective, absent-means-unmeasured, durable.

Born from the release review (2026-08-22): one microscope's measurements
were baked into code as constants, silently wrong on any other machine.

    python tests/test_calibration.py
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fathomscan.calibration import Calibration  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "calibration.json"

    print("== unmeasured means None, never a guess ==")
    cal = Calibration(path)
    c5 = cal.get("5x")
    check("a fresh objective has no fov_scale", c5.fov_scale is None)
    check("nor a rotation", c5.rotation_deg is None)
    check("and reports itself uncalibrated",
          not c5.geometry_calibrated and not c5.rotation_calibrated)
    check("no file is created just by reading", not path.exists())

    print("\n== measurements persist, per objective ==")
    cal.set_value("5x", "fov_scale", 0.9846)
    cal.set_value("5x", "fov_scale_y_ratio", 0.99848)
    cal.set_value("5x", "rotation_deg", 0.20)
    cal.set_value("20x", "rotation_deg", 0.35)
    check("the file now exists", path.exists())

    cal2 = Calibration(path)                       # fresh load from disk
    c5 = cal2.get("5x")
    check("fov_scale round-trips", abs(c5.fov_scale - 0.9846) < 1e-12)
    check("the ratio rides along", abs(c5.fov_scale_y_ratio - 0.99848) < 1e-12)
    check("rotation too", abs(c5.rotation_deg - 0.20) < 1e-12)
    check("objectives do not bleed into each other",
          cal2.get("20x").fov_scale is None
          and abs(cal2.get("20x").rotation_deg - 0.35) < 1e-12)
    check("every write is timestamped",
          c5.when("fov_scale") and c5.when("rotation_deg"),
          str(c5.measured_at))
    check("the objective list is what was written",
          cal2.objectives() == ["20x", "5x"], str(cal2.objectives()))

    print("\n== forgetting really forgets ==")
    cal2.set_value("5x", "rotation_deg", None)
    c5 = Calibration(path).get("5x")
    check("the value is gone", c5.rotation_deg is None)
    check("its timestamp went with it", c5.when("rotation_deg") is None)
    check("the others survived", c5.fov_scale is not None)
    cal2.forget("20x")
    check("a whole objective can be dropped",
          Calibration(path).objectives() == ["5x"])

    print("\n== a corrupt file is quarantined, not fatal ==")
    path.write_text("{ not json", encoding="utf-8")
    cal3 = Calibration(path)
    check("loading survives", cal3.get("5x").fov_scale is None)
    check("the wreck is kept for the user",
          path.with_suffix(".json.broken").exists())

    print("\n== unknown fields in the file are preserved on rewrite ==")
    path.unlink(missing_ok=True)
    path.write_text(json.dumps({
        "version": 1, "future_setting": {"a": 1},
        "objectives": {"5x": {"fov_scale": 0.99, "measured_at": {},
                              "future_field": 7}}}), encoding="utf-8")
    cal4 = Calibration(path)
    cal4.set_value("5x", "rotation_deg", 0.1)
    kept = json.loads(path.read_text(encoding="utf-8"))
    check("top-level extras survive", kept.get("future_setting") == {"a": 1})
    check("objective extras survive",
          kept["objectives"]["5x"].get("future_field") == 7)

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All calibration checks passed.")
