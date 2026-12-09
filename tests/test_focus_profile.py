"""Focus sampling follows the objective above 5x, and nothing changes up to 5x.

ScanConfig.focus_profile() derives the verify step, its extensions, the trust
tolerance, the full sweep's step count and the empty-field test's averaging
from the objective's magnification. At 4x/5x (and with no objective given) it
must return the settings exactly as given - every scan before 2026-10-06 ran on
them. At 10x it must return what was measured on the instrument that day.

The empty-field test (specimen_smoothness) gains `bin_px`: averaged first, a
field whose structure is many pixels wide (nuclei at 10x) is seen, while white
noise - glass - still reads as noise.

    python tests/test_focus_profile.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from fathomscan.acquisition import ScanConfig, specimen_bin_for  # noqa: E402
from fathomscan.finefocus import SPECIMEN_SMOOTHNESS, has_specimen, specimen_smoothness  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


def cfg(mag, steps=5, tol=4.0, span=120.0):
    return ScanConfig(corner_a=(0.0, 0.0), corner_b=(1.0, 1.0), fov_um=(1.0, 1.0), channels=[],
                      output_dir=Path("."), fine_focus_span_um=span, fine_focus_steps=steps,
                      adaptive_tol_um=tol, objective_mag=mag)


print("focus profile per objective")
legacy = {"scale": 1.0, "verify_step_um": 15.0, "verify_extensions": 2, "tol_um": 4.0, "steps": 5,
          "specimen_bin": 1, "verify_min_contrast": 1.06, "trust": True, "smooth_um": 0.0}
for mag in (None, 2.0, 4.0, 5.0):
    check(f"{mag}x: the settings exactly as given", cfg(mag).focus_profile() == legacy,
          str(cfg(mag).focus_profile()))
check("4x keeps a user's own steps and tolerance",
      cfg(4.0, steps=9, tol=7.0).focus_profile()["steps"] == 9
      and cfg(4.0, steps=9, tol=7.0).focus_profile()["tol_um"] == 7.0)
p10 = cfg(10.0).focus_profile()
check("10x: what was measured on 2026-10-06/07",
      p10["verify_step_um"] == 4.0 and p10["verify_extensions"] == 7 and p10["tol_um"] == 2.0
      and p10["steps"] == 13 and p10["specimen_bin"] == 2, str(p10))
check("10x: the verify flatness gate follows the shorter step", p10["verify_min_contrast"] == 1.01,
      str(p10["verify_min_contrast"]))
check("10x: no field is trusted unswept", p10["trust"] is False)
check("10x: the verify reach stays about +/-30 um",
      28.0 <= p10["verify_step_um"] * (1 + p10["verify_extensions"]) <= 33.0)
check("10x: more steps asked for than the profile needs are kept",
      cfg(10.0, steps=21).focus_profile()["steps"] == 21)
p20 = cfg(20.0).focus_profile()
check("20x is finer still", p20["verify_step_um"] < p10["verify_step_um"]
      and p20["tol_um"] < p10["tol_um"] and p20["steps"] > p10["steps"])
check("the weak-peak clamp is off by default (2026-10-07)", ScanConfig.focus_smooth_um == 0.0)
check("up to 5x a clamp that is asked for is used", ScanConfig(corner_a=(0.0, 0.0), corner_b=(1.0, 1.0), fov_um=(1.0, 1.0), channels=[], output_dir=Path("."),
                     focus_smooth_um=3.0, objective_mag=4.0).focus_profile()["smooth_um"] == 3.0)
check("above 5x there is no weak-peak clamp", p10["smooth_um"] == 0.0 and p20["smooth_um"] == 0.0)
check("the span is never changed by the objective",
      cfg(10.0, span=200.0).focus_profile()["steps"] == 21)

print("empty-field test with averaging")
rng = np.random.default_rng(20261006)
noise = rng.poisson(400.0, size=(1500, 2048)).astype(np.float32)
for b in (1, 2, 4):
    v = specimen_smoothness(noise, bin_px=b)
    check(f"white noise still reads as noise averaged {b}x{b}", v < SPECIMEN_SMOOTHNESS, f"{v:+.3f}")
# dim nuclei ~12 px across under strong shot noise: what 10x makes of a thalamus
yy, xx = np.mgrid[0:1500, 0:2048].astype(np.float32)
cells = np.zeros((1500, 2048), np.float32)
for cy, cx in rng.uniform((0, 0), (1500, 2048), size=(1200, 2)):
    y0, y1, x0, x1 = int(max(cy - 15, 0)), int(min(cy + 15, 1500)), int(max(cx - 15, 0)), int(min(cx + 15, 2048))
    cells[y0:y1, x0:x1] += 300.0 * np.exp(-((yy[y0:y1, x0:x1] - cy) ** 2 + (xx[y0:y1, x0:x1] - cx) ** 2) / (2 * 4.0 ** 2))
field = rng.poisson(400.0 + cells).astype(np.float32)
v1, v2 = specimen_smoothness(field), specimen_smoothness(field, bin_px=2)
check("coarse dim structure is missed pixel by pixel", v1 < SPECIMEN_SMOOTHNESS, f"{v1:+.3f}")
check("and seen when averaged 2x2 first", v2 >= SPECIMEN_SMOOTHNESS, f"{v2:+.3f}")
check("has_specimen passes the averaging through", has_specimen(field, bin_px=2) and not has_specimen(field))
check("the averaging per objective: 1 to 5x, 2 at 10x, 4 at 20x (one rule for scans and buttons)",
      [specimen_bin_for(m) for m in (None, 4.0, 5.0, 10.0, 20.0)] == [1, 1, 1, 2, 4]
      and cfg(20.0).focus_profile()["specimen_bin"] == 4 and cfg(10.0).focus_profile()["specimen_bin"] == 2)

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All focus profile checks passed.")
