"""flatpost: deripple and refinement conditioning.

    python tests/test_flatpost.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401

import numpy as np  # noqa: E402

from fathomscan.flatpost import (REFINE_BOUNDS, deripple, refine_correction,
                                 ripple_rms)  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


GY, GX = 29, 40
yy, xx = np.mgrid[0:GY, 0:GX]
beam = 0.3 + 0.7 * np.exp(-(((xx - GX / 2) / (GX * 0.45)) ** 2
                            + ((yy - GY / 2) / (GY * 0.45)) ** 2))
imaging = 1.0 - 0.25 * np.clip(np.hypot((xx - GX / 2) / GX, (yy - GY / 2) / GY) - 0.3, 0, 1)
ripple = 1.0 + 0.05 * np.sin(2 * np.pi * xx / 9.0) * np.cos(2 * np.pi * yy / 7.0)

print("== deripple removes the walk-period ripple, keeps the real field ==")
flat = beam * imaging * ripple
out = deripple(flat, imaging)
check("ripple drops by at least 3x",
      ripple_rms(out) < ripple_rms(flat) / 3,
      f"{ripple_rms(flat):.2f}% -> {ripple_rms(out):.2f}%")
truth = beam * imaging
err = np.abs(out / out.mean() - truth / truth.mean()) / (truth / truth.mean())
check("the ripple-free field survives to a few percent",
      float(np.median(err)) < 0.03, f"median {float(np.median(err)):.4f}")
check("overall scale preserved", abs(out.mean() / flat.mean() - 1) < 1e-6)

print("\n== the imaging factor's LOW-frequency errors cancel ==")
wrong = imaging * (1.0 + 0.2 * (xx / GX - 0.5))          # a big stale tilt
out2 = deripple(flat, wrong)
d = np.abs(out2 - out) / np.maximum(out, 1e-6)
check("a 20% stale tilt in the imaging profile changes the result under 2%",
      float(d.max()) < 0.02, f"worst {float(d.max()):.4f}")

print("\n== a wrong-shaped imaging profile degrades to a no-op, not a crash ==")
out3 = deripple(flat, np.ones((5, 7)))
check("still returns a same-shaped flat", out3.shape == flat.shape)

print("\n== refinement conditioning smooths and caps ==")
base = beam.copy()
spike = np.ones_like(base)
spike[10, 10] = 3.0                                       # one absurd cell
spike[:, 0] = 0.3                                         # an edge overshoot
refined = base * spike
out4 = refine_correction(refined, base)
corr = out4 / (base / base.mean()) * base.mean()
c = out4 * base.mean() / base
check("the absurd cell is capped", float(c.max()) <= REFINE_BOUNDS[1] * base.max() / base.min() * 1.001)
check("the edge overshoot is capped at the lower bound",
      float((out4[:, 0] / base[:, 0] * (base.mean() / out4.mean())).min())
      >= REFINE_BOUNDS[0] * 0.98)
check("mean normalised", abs(out4.mean() - 1.0) < 1e-6, str(out4.mean()))

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All flatpost checks passed.")
