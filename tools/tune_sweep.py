"""Find the servo stiffness that settles fastest without losing accuracy.

Zaber's "simple tuning" exposes one knob, Stiffness, from 0 (Smooth) to 1
(Stiff). This stage shipped at 0.0 on every axis - the softest available - which
is why a 1.9 mm step spends half a second settling.

Everything is written to the LIVE paramset only. The startup paramset is P_1
and is left untouched, so a power cycle restores the factory tuning no matter
what happens here; on top of that, any failure restores LIVE from DEFAULT
before exiting. A tuning that moves faster but lands less accurately is not an
improvement, so position error is measured alongside every timing.

    python tools/tune_sweep.py x
    python tools/tune_sweep.py x 0.0 0.3 0.5 0.7 0.85 1.0
"""
from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fathomscan.hardware import Scope
from zaber_motion import Units
from zaber_motion.ascii import ServoTuner, ServoTuningParamset as PS
from zaber_motion.dto.ascii.servo_tuning_param import ServoTuningParam

UM = Units.LENGTH_MICROMETRES
STEPS = (0.0, 0.3, 0.5, 0.7, 0.85, 1.0)
DISTANCE = 1900.0            # one field step
REPEATS = 8


def set_stiffness(ax, value: float) -> None:
    ServoTuner(ax).set_simple_tuning(
        PS.LIVE, [ServoTuningParam("Stiffness", value)], load_inertia=0.0)


def restore(ax) -> None:
    ServoTuner(ax).load_paramset(PS.LIVE, PS.DEFAULT)


def measure(ax, home: float, limits: tuple, n: int = REPEATS) -> dict:
    lo, hi = limits
    signed = DISTANCE if home + DISTANCE <= hi - 1 else -DISTANCE
    times, errors = [], []
    for i in range(n):
        target = home + signed if i % 2 == 0 else home
        t = time.perf_counter()
        ax.move_absolute(target, UM, wait_until_idle=True)
        times.append((time.perf_counter() - t) * 1000.0)
        errors.append(abs(ax.get_position(UM) - target))
    ax.move_absolute(home, UM, wait_until_idle=True)
    return {"median": statistics.median(times), "min": min(times),
            "max": max(times), "worst_err": max(errors)}


def main(axis_name: str, values) -> None:
    sc = Scope(port="COM3")
    sc.connect(use_autofocus=False)
    m = sc.scope
    ax = {"x": m.x_axis, "y": m.y_axis, "focus": m.focus_axis}[axis_name]
    limits = {"x": sc.info.x_limits_um, "y": sc.info.y_limits_um,
              "focus": sc.info.focus_limits_um}[axis_name]
    home = ax.get_position(UM)
    print(f"{axis_name} axis at {home:.1f} um, limits {limits}")
    print(f"{DISTANCE/1000:.2f} mm step, {REPEATS} moves per setting\n")
    print(f"  {'stiffness':>10s} {'median ms':>10s} {'min':>8s} {'max':>8s} "
          f"{'worst err um':>13s} {'fc Hz':>8s}")
    results = []
    try:
        for value in values:
            set_stiffness(ax, value)
            time.sleep(0.3)                     # let the new gains take effect
            pid = ServoTuner(ax).get_pid_tuning(PS.LIVE)
            r = measure(ax, home, limits)
            results.append((value, r, pid.fc))
            print(f"  {value:10.2f} {r['median']:10.1f} {r['min']:8.1f} "
                  f"{r['max']:8.1f} {r['worst_err']:13.3f} {pid.fc:8.1f}")
    except Exception as exc:
        print(f"\n  !! {type(exc).__name__}: {exc}")
        print("  restoring factory tuning")
        restore(ax)
        raise
    finally:
        if results:
            best = min(results, key=lambda r: r[1]["median"])
            base = results[0][1]["median"]
            print(f"\n  fastest: stiffness {best[0]:.2f} at "
                  f"{best[1]['median']:.1f} ms "
                  f"({base / best[1]['median']:.2f}x vs stiffness "
                  f"{results[0][0]:.2f}), worst error "
                  f"{best[1]['worst_err']:.3f} um")
        restore(ax)
        print("  LIVE restored to DEFAULT (factory)")
        sc.close()


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "x"
    vals = [float(v) for v in sys.argv[2:]] or list(STEPS)
    main(name, vals)
