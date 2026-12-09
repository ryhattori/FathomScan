"""Apply the measured-optimal motion settings to the XY stage.

Measured 2026-08-20 on the X-ADR130B100B. A 1.9 mm field step, median of 8:

    factory (stiffness 0.0, tolerance 250 nm)   X 861 ms   Y 478 ms
    stiffness 0.85                              X 351 ms   Y 351 ms
    stiffness 0.85 + settle tolerance 1000 nm   X 223 ms   Y 223 ms

Two independent levers, and they are NOT the same kind of change:

  Stiffness raises servo bandwidth (fc 261 -> 665 Hz on X), so the stage really
  does settle sooner. Strictly better for imaging - less residual motion, not
  more. The stage shipped at 0.0, the SOFTEST setting available, on every axis.

  Settle tolerance decides when the controller DECLARES itself settled. Relaxing
  250 -> 1000 nm could in principle mean exposing while the stage still moves,
  so it was checked rather than assumed: position sampled for 500 ms after
  wait_until_idle returned shows 0.0 nm of drift, and final position error is
  0.000 um in every configuration. 1000 nm is also still inside the stage's own
  500 nm repeatability spec territory and well under one 690 nm pixel.

Acceleration was swept from 2000 to 40000 mm/s^2 and made NO measurable
difference - a 1.9 mm move never approaches maxspeed, and the cost is settling,
not travel. It is left at factory.

maxspeed is LEFT AT THE FACTORY 100 mm/s, deliberately. Raising it to 200 was
tried and reverted: it is worth exactly nothing for a tile scan (a 1.9 mm step
measures 223 ms at 100, 200 and 750 alike, because a move must exceed 7.5 mm
before the cap binds at all), it helps only long traverses, and on 2026-08-20 a
113 mm traverse stalled the X axis. That stall is best explained by the axis
being unreferenced after a power cycle and driving into its hard stop rather
than by the speed - but a setting worth zero is not worth carrying any doubt
for, so it stays at factory.

The focus axis gets ONE change and not the servo tuning: stiffness made no
difference to it at any value, but its `cloop.settle.period` shipped at 50 ms
where X and Y use 25, and halving it takes a 10 um sweep step from 135.8 ms to
77.7 ms with 0.000 um of position error. A focus sweep is seven such steps, so
that is ~400 ms per swept field.

    python tools/apply_tuning.py            # apply, including to startup
    python tools/apply_tuning.py --live     # this power cycle only
    python tools/apply_tuning.py --revert   # back to factory
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fathomscan.hardware import Scope
from zaber_motion import Units
from zaber_motion.ascii import ServoTuner, ServoTuningParamset as PS
from zaber_motion.dto.ascii.servo_tuning_param import ServoTuningParam

MM_S = Units.VELOCITY_MILLIMETRES_PER_SECOND

STIFFNESS = 0.85          # 1.0 measured no faster; 0.85 keeps margin
TOLERANCE_NM = 1000.0
AXES = ("x", "y")         # servo tuning: focus measured no benefit
FOCUS_SETTLE_MS = 25.0    # but its settle period was twice X and Y's


def apply(persist: bool = True, revert: bool = False) -> None:
    sc = Scope(port="COM3")
    sc.connect(use_autofocus=False)
    m = sc.scope
    axes = {"x": m.x_axis, "y": m.y_axis}
    try:
        for name in AXES:
            ax = axes[name]
            tuner = ServoTuner(ax)
            if revert:
                tuner.load_paramset(PS.LIVE, PS.DEFAULT)
                ax.settings.set("cloop.settle.tolerance", 250.0)
                if persist:
                    tuner.load_paramset(PS.P_1, PS.DEFAULT)
                print(f"  {name}: factory tuning and 250 nm tolerance restored")
                continue
            tuner.set_simple_tuning(
                PS.LIVE, [ServoTuningParam("Stiffness", STIFFNESS)],
                load_inertia=0.0)
            ax.settings.set("cloop.settle.tolerance", TOLERANCE_NM)
            time.sleep(0.2)
            fc = tuner.get_pid_tuning(PS.LIVE).fc
            if persist:
                # The startup paramset is what survives a power cycle. Without
                # this the stage silently reverts to the slow tuning and the
                # next scan is twice as long with nothing to show why.
                tuner.load_paramset(PS.P_1, PS.LIVE)
            print(f"  {name}: stiffness {STIFFNESS}, tolerance "
                  f"{TOLERANCE_NM:.0f} nm, fc now {fc:.0f} Hz"
                  + ("  (also written to startup paramset P_1)" if persist else ""))
        # the focus axis, settle period only
        focus = m.focus_axis
        if revert:
            focus.settings.set("cloop.settle.period", 50.0)
            print("  focus: settle period back to 50 ms")
        else:
            focus.settings.set("cloop.settle.period", FOCUS_SETTLE_MS)
            print(f"  focus: settle period {FOCUS_SETTLE_MS:.0f} ms "
                  f"(was 50; a 10 um step goes 136 -> 78 ms)")
    finally:
        sc.close()


if __name__ == "__main__":
    args = set(sys.argv[1:])
    apply(persist="--live" not in args, revert="--revert" in args)
    print("\nrevert any time with:  python tools/apply_tuning.py --revert")
    print("full setting backup:   examples/device_settings_backup.json")
