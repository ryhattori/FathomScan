"""Measure what a stage move actually costs, repeatably.

The number that matters for a tile scan is not top speed but the wall-clock
cost of a SHORT move - one field step - because that is what is paid 300 times
a slide. This measures exactly what the acquisition loop pays:
move_absolute(wait_until_idle=True), plus the position error left behind, so a
tuning change that buys speed by giving up accuracy cannot look like a win.

    python tools/motion_bench.py                 # both axes, default distances
    python tools/motion_bench.py x 1900          # one axis, one distance
"""
from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fathomscan.hardware import Scope
from zaber_motion import Units

UM = Units.LENGTH_MICROMETRES

# The steps a real scan makes, plus a short hop and a long traverse to separate
# fixed cost from travel.
FIELD_STEPS = (100.0, 1900.0, 2540.0)
LONG = 40000.0


def move_cost(ax, home_um: float, distance: float, n: int = 6,
              limits: tuple = (0.0, 1e9)) -> dict:
    """Median wall-clock cost of a there-and-back move, and the error left.

    The direction is whichever one fits: Y sits at 72 mm of 100 mm travel, so
    a 40 mm probe has to go DOWN or it is rejected as out of range - and a
    benchmark that dies two thirds of the way through a tuning sweep is worse
    than no benchmark.
    """
    lo, hi = limits
    if home_um + distance <= hi - 1.0:
        signed = distance
    elif home_um - distance >= lo + 1.0:
        signed = -distance
    else:
        return {"median_ms": float("nan"), "min_ms": float("nan"),
                "max_ms": float("nan"), "spread_ms": float("nan"),
                "worst_error_um": float("nan"), "skipped": "no room"}
    times, errors = [], []
    for i in range(n):
        target = home_um + signed if i % 2 == 0 else home_um
        t = time.perf_counter()
        ax.move_absolute(target, UM, wait_until_idle=True)
        times.append((time.perf_counter() - t) * 1000.0)
        errors.append(abs(ax.get_position(UM) - target))
    ax.move_absolute(home_um, UM, wait_until_idle=True)
    return {
        "median_ms": statistics.median(times),
        "min_ms": min(times),
        "max_ms": max(times),
        "spread_ms": max(times) - min(times),
        "worst_error_um": max(errors),
    }


def bench(sc: Scope, which=("x", "y"), distances=FIELD_STEPS, n: int = 6,
          include_long: bool = True) -> dict:
    m = sc.scope
    axes = {"x": m.x_axis, "y": m.y_axis, "focus": m.focus_axis}
    out = {}
    limits = {"x": sc.info.x_limits_um, "y": sc.info.y_limits_um,
              "focus": sc.info.focus_limits_um}
    for name in which:
        ax = axes[name]
        home = ax.get_position(UM)
        rows = {}
        for d in list(distances) + ([LONG] if include_long else []):
            rows[d] = move_cost(ax, home, d, n, limits=limits[name])
        out[name] = rows
    return out


def report(result: dict, label: str = "") -> None:
    if label:
        print(f"--- {label} ---")
    for axis, rows in result.items():
        print(f"  {axis} axis")
        for d, r in rows.items():
            if r.get("skipped"):
                print(f"    {d/1000:7.2f} mm  skipped ({r['skipped']})")
                continue
            print(f"    {d/1000:7.2f} mm  {r['median_ms']:7.1f} ms  "
                  f"(spread {r['spread_ms']:5.1f})   "
                  f"worst error {r['worst_error_um']:.3f} um")


def field_step_cost(result: dict) -> float:
    """The one number to optimise: a 1.9 mm X step plus a 1.9 mm Y step."""
    total = 0.0
    for axis in ("x", "y"):
        rows = result.get(axis, {})
        if 1900.0 in rows:
            total += rows[1900.0]["median_ms"]
    return total


if __name__ == "__main__":
    which = (sys.argv[1],) if len(sys.argv) > 1 else ("x", "y")
    dists = (float(sys.argv[2]),) if len(sys.argv) > 2 else FIELD_STEPS
    sc = Scope(port="COM3")
    sc.connect(use_autofocus=False)
    try:
        res = bench(sc, which, dists, include_long=len(sys.argv) <= 2)
        report(res)
        if len(which) == 2:
            print(f"\n  1.9 mm X + 1.9 mm Y = {field_step_cost(res):.0f} ms")
    finally:
        sc.close()
