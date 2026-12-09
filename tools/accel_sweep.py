"""With the servo stiffened, how much does acceleration still buy?

X shipped at 2000 mm/s^2 accel and 1000 decel where Y has 6000 and 2000 - and
at a 1.9 mm step the move never reaches maxspeed, so it is entirely accel and
decel. This sweeps them together with the stiffness held at its best value,
and re-checks position error each time.

Restores factory tuning AND the original accel/decel on exit, whatever happens.

    python tools/accel_sweep.py x 0.85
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
ACC = Units.ACCELERATION_MILLIMETRES_PER_SECOND_SQUARED
DISTANCES = (100.0, 1900.0, 2540.0)
REPEATS = 8

# (accel, decel) in mm/s^2. First entry is the factory pair for X.
PAIRS = [(2000, 1000), (6000, 2000), (10000, 10000), (20000, 20000), (40000, 40000)]


def measure(ax, home, limits, distance, n=REPEATS):
    lo, hi = limits
    signed = distance if home + distance <= hi - 1 else -distance
    times, errors = [], []
    for i in range(n):
        target = home + signed if i % 2 == 0 else home
        t = time.perf_counter()
        ax.move_absolute(target, UM, wait_until_idle=True)
        times.append((time.perf_counter() - t) * 1000.0)
        errors.append(abs(ax.get_position(UM) - target))
    ax.move_absolute(home, UM, wait_until_idle=True)
    return statistics.median(times), max(errors)


def main(axis_name: str, stiffness: float) -> None:
    sc = Scope(port="COM3")
    sc.connect(use_autofocus=False)
    m = sc.scope
    ax = {"x": m.x_axis, "y": m.y_axis, "focus": m.focus_axis}[axis_name]
    limits = {"x": sc.info.x_limits_um, "y": sc.info.y_limits_um,
              "focus": sc.info.focus_limits_um}[axis_name]
    home = ax.get_position(UM)
    orig_accel = ax.settings.get("accel", ACC)
    orig_decel = ax.settings.get("motion.decelonly", ACC)
    print(f"{axis_name} axis, stiffness {stiffness}, "
          f"factory accel {orig_accel:.0f} decel {orig_decel:.0f} mm/s^2\n")
    try:
        ServoTuner(ax).set_simple_tuning(
            PS.LIVE, [ServoTuningParam("Stiffness", stiffness)], load_inertia=0.0)
        time.sleep(0.3)
        head = "  " + "".join(f"{d/1000:>9.2f}mm" for d in DISTANCES)
        print(f"  {'accel/decel':>16s}{head}   worst err")
        rows = []
        for accel, decel in PAIRS:
            try:
                ax.settings.set("accel", accel, ACC)
                ax.settings.set("motion.accelonly", accel, ACC)
                ax.settings.set("motion.decelonly", decel, ACC)
            except Exception as exc:
                print(f"  {accel}/{decel}: rejected ({str(exc)[:50]})")
                continue
            time.sleep(0.2)
            cells, worst = "", 0.0
            for d in DISTANCES:
                med, err = measure(ax, home, limits, d)
                cells += f"{med:11.1f}"
                worst = max(worst, err)
            rows.append((accel, decel, cells, worst))
            print(f"  {f'{accel}/{decel}':>16s}{cells}   {worst:9.3f} um")
    finally:
        try:
            ax.settings.set("accel", orig_accel, ACC)
            ax.settings.set("motion.accelonly", orig_accel, ACC)
            ax.settings.set("motion.decelonly", orig_decel, ACC)
            ServoTuner(ax).load_paramset(PS.LIVE, PS.DEFAULT)
            print("\n  accel/decel and tuning restored to factory")
        except Exception as exc:
            print(f"\n  !! RESTORE FAILED: {exc}")
        sc.close()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "x",
         float(sys.argv[2]) if len(sys.argv) > 2 else 0.85)
