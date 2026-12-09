"""Adaptive focus: pay for sweeps only where the answer is not already known.

The tissue's offset from the laser lock varies slowly across a slide, so a
full-width sweep at every field re-buys what the neighbors already measured.
The tiers - learn, verify, trust - must converge to near-zero sweeping on a
well-behaved slide, and escalate straight back to the full sweep on the first
surprise. Every field must still end up in focus; the saving is never allowed
to cost sharpness.

    python tests/test_adaptive.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from synthetic import blurred_field  # noqa: E402
from fathomscan.adaptivefocus import AdaptiveFocus  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


FULL_SPAN, FULL_STEPS = 120.0, 9

print("== nothing known: learn with the full sweep ==")
a = AdaptiveFocus(FULL_SPAN, FULL_STEPS)
plan = a.plan(0.0, 0.0)
check("mode is learn", plan.mode == "learn", plan.mode)
check("with the full span and steps",
      plan.span_um == FULL_SPAN and plan.steps == FULL_STEPS,
      f"{plan.span_um}, {plan.steps}")

print("\n== one neighbor: verify with a short sweep near its answer ==")
a.observe(0.0, 0.0, -12.0)
plan = a.plan(2261.0, 0.0)
check("mode is verify", plan.mode == "verify", plan.mode)
check("centered on the neighbor's height", abs(plan.target_um + 12.0) < 1e-9,
      str(plan.target_um))
check("the sweep is much narrower than full", plan.span_um <= FULL_SPAN / 2,
      f"{plan.span_um} vs {FULL_SPAN}")
# Five samples, not three: with three the best one sits at an END of the sweep
# for any truth not nearest the middle - a quarter of the time even when the
# prediction is good - and every such "edge hit" cost a full sweep AND reset
# the agreement streak, so the no-sweep tier never engaged. Half of every field
# in scan_20260819_125408 escalated, 36% of them for exactly this reason.
check("at least five steps, so a good prediction is not read as an edge hit",
      plan.steps >= 5, str(plan.steps))

print("\n== agreement builds trust; trust means no sweep at all ==")
x = 2261.0
for i in range(3):
    plan = a.plan(x, 0.0)
    check(f"still verifying ({i + 1}/3)", plan.mode == "verify", plan.mode)
    a.observe(x, 0.0, plan.target_um + 2.0, predicted_um=plan.target_um)
    x += 2261.0
plan = a.plan(x, 0.0)
check("after three agreements it trusts", plan.mode == "trust", plan.mode)
check("a trusted field sweeps nothing", plan.span_um == 0 and plan.steps == 0,
      f"{plan.span_um}, {plan.steps}")
check("but still carries the offset to apply", abs(plan.target_um) > 1.0,
      str(plan.target_um))

print("\n== trust is re-verified on a cadence, not forever ==")
modes = []
for i in range(6):
    x += 2261.0
    plan = a.plan(x, 0.0)
    modes.append(plan.mode)
    if plan.mode == "verify":
        a.observe(x, 0.0, plan.target_um + 1.0, predicted_um=plan.target_um)
check("a verify appears within the cadence", "verify" in modes[:5], str(modes))
check("trust resumes after it", modes.count("trust") >= 3, str(modes))

print("\n== a miss resets trust ==")
b = AdaptiveFocus(FULL_SPAN, FULL_STEPS)
b.observe(0.0, 0.0, -12.0)
for i in range(3):
    p = b.plan(i * 2000.0 + 2000.0, 0.0)
    b.observe(i * 2000.0 + 2000.0, 0.0, p.target_um + 1.0, predicted_um=p.target_um)
check("trusting now", b.plan(9000.0, 0.0).mode == "trust")
b._trusted_since_verify = 99                    # force the next to verify
p = b.plan(9000.0, 0.0)
check("cadence forced a verify", p.mode == "verify", p.mode)
b.observe(9000.0, 0.0, p.target_um + 40.0, predicted_um=p.target_um)
check("a 40 um miss drops back to verify", b.plan(11000.0, 0.0).mode == "verify",
      b.plan(11000.0, 0.0).mode)

print("\n== an edge hit tears trust down entirely ==")
c = AdaptiveFocus(FULL_SPAN, FULL_STEPS)
for i in range(4):
    c.observe(i * 2000.0, 0.0, -12.0, predicted_um=-12.0)
check("trusting", c.plan(8000.0, 0.0).mode == "trust")
c.observe(8000.0, 0.0, -30.0, predicted_um=-12.0, at_edge=True)
check("after an edge hit it verifies again", c.plan(10000.0, 0.0).mode == "verify")

print("\n== an empty field teaches nothing and breaks nothing ==")
d = AdaptiveFocus(FULL_SPAN, FULL_STEPS)
for i in range(4):
    d.observe(i * 2000.0, 0.0, -12.0, predicted_um=-12.0)
before = d._streak
d.observe(8000.0, 0.0, None)
check("a declined sweep leaves the streak alone", d._streak == before,
      f"{d._streak} vs {before}")
check("and records no point", len(d.points) == 4, str(len(d.points)))

print("\n== the prediction follows a tilted slide ==")
e = AdaptiveFocus(FULL_SPAN, FULL_STEPS)
# Offset drifts 1 um per mm in x, over two rows so the plane is fittable.
for row in range(2):
    for col in range(5):
        x_um, y_um = col * 2000.0, row * 1600.0
        e.observe(x_um, y_um, -10.0 - 0.001 * x_um)
pred = e.predict(10000.0, 800.0)
check("extrapolates the gradient", abs(pred - (-20.0)) < 2.5, f"{pred:.1f} vs -20.0")

print("\n== far-away knowledge is not pretended to be local ==")
f = AdaptiveFocus(FULL_SPAN, FULL_STEPS)
f.observe(0.0, 0.0, -12.0)
check("a field 20 mm away learns from scratch",
      f.plan(20000.0, 0.0).mode == "learn", f.plan(20000.0, 0.0).mode)

print("\n== inside a scan: sweeps vanish, sharpness does not ==")
from fathomscan.acquisition import Acquisition, ScanConfig  # noqa: E402
from fathomscan.camera import CameraInfo  # noqa: E402
from fathomscan.hardware import ChannelSpec  # noqa: E402

LOCK_Z = 1000.0
TRUE_OFFSET = -12.0            # tissue sits 12 um under the laser lock


class Scope:
    class info:
        autofocus = True
        focus_limits_um = (0.0, 50_000.0)
        devices = []

    def __init__(self):
        self.x = self.y = 0.0
        self.z = LOCK_Z
        self.pulses = 0
        self.frames = 0

    def best_z(self):
        # A gentle tilt, ~0.9 um per field - inside the 5 um tolerance.
        return LOCK_Z + TRUE_OFFSET - 0.0004 * self.x

    def move_xy(self, x, y):
        self.x, self.y = x, y

    def move_focus(self, z, wait=True):
        self.z = float(z)

    def position_um(self):
        return (self.x, self.y, self.z)

    def autofocus_once(self, timeout=0, scan=False, **kw):
        self.z = LOCK_Z
        return (True, "in range")

    def select_channel(self, spec, settle=True):
        self.pulses += 1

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
                      width=96, height=96, sensor_px_um=3.45)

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
        # Frames measure the sweep work directly (a lamp pulse per frame did
        # too, while the lamp is pulsed - this does not depend on that).
        self.scope.frames += 1
        return blurred_field(self.scope.z, self.scope.best_z(), size=96, seed=1)


def run(adaptive):
    scope = Scope()
    with tempfile.TemporaryDirectory() as tmp:
        cfg = ScanConfig(
            corner_a=(0.0, 0.0), corner_b=(9000.0, 4500.0),
            fov_um=(2826.24, 2070.0),
            channels=[ChannelSpec("385", 1, 1, exposure_us=300_000)],
            output_dir=Path(tmp), autofocus=True, settle_ms=0.0,
            fine_focus=True, fine_focus_steps=9, fine_focus_span_um=120.0,
            adaptive_focus=adaptive)
        acq = Acquisition(scope, Camera(scope), cfg)
        summary = acq.run()
        errs = [abs(r["actual_z_um"] - (LOCK_Z + TRUE_OFFSET - 0.0004 * r["actual_x_um"]))
                for r in acq.records]
        return scope.frames, max(errs), summary.n_images, acq

full_pulses, full_err, n, _ = run(adaptive=False)
adaptive_pulses, adaptive_err, n2, acq = run(adaptive=True)
print(f"  frames: {full_pulses} full-sweep-everywhere, {adaptive_pulses} adaptive")
print(f"  worst focus error: {full_err:.1f} um full, {adaptive_err:.1f} um adaptive")
check("both scans imaged every field", n == n2 and n > 6, f"{n} vs {n2}")
check("adaptive cuts the sweep work by more than half",
      adaptive_pulses < full_pulses * 0.5, f"{adaptive_pulses} vs {full_pulses}")
check("without losing focus", adaptive_err < 6.0, f"{adaptive_err:.1f} um")
modes = [r["fine_focus_mode"] for r in acq.records]
# The first field must be MEASURED, never predicted - there is nothing yet to
# predict from. "seeded" is that measurement taken by the run's image seed,
# which sweeps this very field moments earlier; re-sweeping it cost a full
# pass for a 2.5 um correction (2026-08-23).
check("the first field was measured, not predicted",
      modes[0] in ("learn", "seeded"), modes[0])
check("later fields were trusted", "trust" in modes, str(modes))
check("the modes are recorded per tile", all(m for m in modes), str(modes))

print("\n== focus rides the stage's travel to a predicted field ==")
# With Scope.wait_focus_arrived the scan sends focus to the next field's
# predicted height while the stage is still traveling (_preposition_focus).
# Nothing about the focusing may change - the same heights, shifts and tiers
# - only when the axis gets there.


class SplitScope(Scope):
    """Splits XY command from wait, so each next field is pre-moved; the
    surface is bumpy enough that verify sweeps really move."""

    def __init__(self):
        super().__init__()
        self.log = []

    def best_z(self):
        return (LOCK_Z + TRUE_OFFSET - 0.0004 * self.x
                + 7.0 * np.sin(self.x / 1300.0) * np.cos(self.y / 900.0))

    def move_xy(self, x, y, wait=True):
        self.log.append(("xy", round(x, 1), round(y, 1)))
        super().move_xy(x, y)

    def move_focus(self, z, wait=True):
        self.log.append(("z", float(z), wait))
        super().move_focus(z)

    def wait_xy_idle(self):
        pass

    def wait_xy_arrived(self, x, y):
        self.log.append(("arrived", round(x, 1), round(y, 1)))


class PreposScope(SplitScope):
    def wait_focus_arrived(self):
        self.log.append(("z_arrived",))


def run_split(scope_cls):
    scope = scope_cls()
    with tempfile.TemporaryDirectory() as tmp:
        cfg = ScanConfig(
            corner_a=(0.0, 0.0), corner_b=(12000.0, 6000.0),
            fov_um=(2826.24, 2070.0),
            channels=[ChannelSpec("385", 1, 1, exposure_us=300_000)],
            output_dir=Path(tmp), autofocus=True, settle_ms=0.0,
            fine_focus=True, fine_focus_steps=9, fine_focus_span_um=120.0,
            adaptive_focus=True)
        acq = Acquisition(scope, Camera(scope), cfg)
        acq.run()
    return scope, acq


def outcome(acq):
    return [(r["tile"], round(r["actual_z_um"], 6), r["fine_focus_mode"],
             None if r["fine_focus_shift_um"] is None
             else round(r["fine_focus_shift_um"], 6)) for r in acq.records]


plain_scope, plain = run_split(SplitScope)
pre_scope, pre = run_split(PreposScope)
check("the same heights, shifts and tiers as without it",
      outcome(plain) == outcome(pre),
      str([(a, b) for a, b in zip(outcome(plain), outcome(pre)) if a != b][:3]))
modes = [r["fine_focus_mode"] for r in pre.records]
check("the run exercised both trusted and verified fields",
      "trust" in modes and any(m.startswith("verify") for m in modes), str(modes))

# Which fields had their focus sent while the stage was still on its way:
# a no-wait focus move between the field's XY command and its arrival.
sent_early = {}
for scope_, into in ((plain_scope, {}), (pre_scope, sent_early)):
    pending = None
    for e in scope_.log:
        if e[0] == "xy":
            pending = (e[1], e[2])
            into.pop(pending, None)      # only moves after its LAST command
        elif e[0] == "z" and pending is not None and e[2] is False:
            into[pending] = e[1]
        elif e[0] == "arrived":
            pending = None
    if scope_ is plain_scope:
        check("without the arrival wait, focus waits for the stage", not into,
              str(list(into.items())[:3]))
predicted = [r for r in pre.records
             if r["fine_focus_mode"] == "trust"
             or r["fine_focus_mode"].startswith("verify")]
check("every predicted field had its focus sent during the travel",
      all((round(r["target_x_um"], 1), round(r["target_y_um"], 1)) in sent_early
          for r in predicted),
      f"{len(sent_early)} sent early for {len(predicted)} predicted")
trusted = [r for r in pre.records if r["fine_focus_mode"] == "trust"]
check("a trusted field is captured at the height sent during the travel",
      all(abs(sent_early[(round(r["target_x_um"], 1), round(r["target_y_um"], 1))]
              - r["actual_z_um"]) < 1e-9 for r in trusted),
      str([(r["tile"], r["actual_z_um"]) for r in trusted][:3]))

print("\n== a steeply drifting mount does not make the tiers thrash ==")
# What the real slide did (scan_20260818_165724): the tissue sat 40-90 um
# below the laser lock and that depth drifted ~40 um across a handful of
# fields. A verify window sized from neighbors' scatter alone was too narrow,
# the truth kept landing at its edge, and 21 of 48 fields escalated to the
# full sweep - all the cost of adaptive focus and none of the saving.


class DriftScope(Scope):
    def best_z(self):
        # Deep, and drifting 8 um per field along x, 5 um per row.
        return LOCK_Z - 60.0 - 0.0035 * self.x - 0.003 * self.y


scope = DriftScope()
with tempfile.TemporaryDirectory() as tmp:
    cfg = ScanConfig(
        corner_a=(0.0, 0.0), corner_b=(11000.0, 3300.0), fov_um=(2826.24, 2070.0),
        channels=[ChannelSpec("385", 1, 1)], output_dir=Path(tmp),
        autofocus=True, settle_ms=0.0, fine_focus=True,
        fine_focus_steps=9, fine_focus_span_um=120.0, adaptive_focus=True)
    acq = Acquisition(scope, Camera(scope), cfg)
    acq.run()
    modes = [r["fine_focus_mode"] for r in acq.records]
    n = len(modes)
    escalated = sum("escalated" in m for m in modes)
    print(f"  {n} fields: {sum(m == 'learn' for m in modes)} learn, "
          f"{sum(m == 'verify' for m in modes)} verify, "
          f"{sum(m == 'trust' for m in modes)} trust, {escalated} escalated")
    # The first few fields on a steep gradient may legitimately escalate: the
    # miss history that sizes the verify window is empty until they run. What
    # must not happen is escalating all the way through - the previous
    # behavior was 21 of 48. Once the run has settled, escalation is rare.
    settled = modes[n // 3:]
    late_escalations = sum("escalated" in m for m in settled)
    check("after settling, escalation is the exception, not the rule",
          late_escalations <= 1, f"{late_escalations} of {len(settled)} late fields "
                                 f"escalated: {settled}")
    check("and it does reach the no-sweep tier", "trust" in modes, str(modes))
    errs = [abs(r["actual_z_um"] - (LOCK_Z - 60.0 - 0.0035 * r["actual_x_um"]
                                    - 0.003 * r["actual_y_um"]))
            for r in acq.records]
    check("and every field is still in focus", max(errs) < 6.0,
          f"worst {max(errs):.1f} um")
    # The tissue sits 60 um below the lock. Every field must end down there,
    # whether it got there from a lock (a big move) or from its neighbors (a
    # small one) - fine_focus_shift_um is how far the field moved from where it
    # started, not an offset from the coverslip, so the height is what to check.
    check("the deep tissue plane was found, not the coverslip",
          all(r["actual_z_um"] < LOCK_Z - 40.0 for r in acq.records),
          str([round(r["actual_z_um"] - LOCK_Z, 1) for r in acq.records][:8]))

print("\n== a flat verify sweep escalates instead of pretending it checked ==")
# scan_20260819_110053: every c001 tile's narrow verify saw a 1.14x curve,
# declined to move, and was left at the predicted height - 20-40 um off - as
# though confirmed. The whole column came out soft. A verify that sees no
# peak has learned nothing; only the full sweep may say "nothing here".


class SharpDropScope(Scope):
    """Focus is sharp only inside a narrow +/-8 um well that sits 30 um away
    from where the neighbors' prediction points, so a short verify window
    around the prediction sees a flat curve."""

    def best_z(self):
        return LOCK_Z + TRUE_OFFSET - (30.0 if 4000.0 < self.x < 6500.0 else 0.0)


class SharpDropCamera(Camera):
    def grab(self, timeout_ms=0):
        # Very steep falloff: 1 px of blur per 2 um, so 15 um off is a flat mush.
        return blurred_field(self.scope.z, self.scope.best_z(), sigma_per_um=0.5,
                             size=96, seed=1)


scope = SharpDropScope()
with tempfile.TemporaryDirectory() as tmp:
    cfg = ScanConfig(
        corner_a=(0.0, 0.0), corner_b=(9000.0, 0.0), fov_um=(2826.24, 2070.0),
        channels=[ChannelSpec("385", 1, 1)], output_dir=Path(tmp),
        autofocus=True, settle_ms=0.0, fine_focus=True,
        fine_focus_steps=9, fine_focus_span_um=120.0, adaptive_focus=True)
    acq = Acquisition(scope, SharpDropCamera(scope), cfg)
    acq.run()
    errs = [(r["tile"], r["fine_focus_mode"],
             abs(r["actual_z_um"] - (LOCK_Z + TRUE_OFFSET
                                     - (30.0 if 4000.0 < r["actual_x_um"] < 6500.0 else 0.0))))
            for r in acq.records]
    print("  " + ", ".join(f"{t}:{m}:{e:.0f}um" for t, m, e in errs))
    check("no field is left more than 8 um off focus", max(e for _, _, e in errs) < 8.0,
          f"worst {max(e for _, _, e in errs):.1f} um")
    in_well = [(t, m, e) for (t, m, e), r in zip(errs, acq.records)
               if 4000.0 < r["actual_x_um"] < 6500.0]
    # What this guards is the OUTCOME: a verify that saw a flat curve must not
    # shrug and leave the field at the (wrong) predicted height. Originally the
    # only correct route was escalation to the full sweep, and the check named
    # it. The lazy verify added a second correct route - extending itself step
    # by step until the well is inside its span - so the assertion is on the
    # focus error, with escalation still accepted.
    check("the field in the well was found, by escalation or extension",
          in_well and all(e < 8.0 for _, _, e in in_well),
          str([(t, m, round(e, 1)) for t, m, e in in_well]))

print("\n== a sudden step in the slide is caught, not trusted through ==")


class SteppyScope(Scope):
    def best_z(self):
        # 25 um step past x = 5 mm - a fold or a chip in the section.
        return LOCK_Z + TRUE_OFFSET - (25.0 if self.x > 5000.0 else 0.0)


scope = SteppyScope()
with tempfile.TemporaryDirectory() as tmp:
    cfg = ScanConfig(
        corner_a=(0.0, 0.0), corner_b=(9000.0, 0.0), fov_um=(2826.24, 2070.0),
        channels=[ChannelSpec("385", 1, 1)], output_dir=Path(tmp),
        autofocus=True, settle_ms=0.0, fine_focus=True,
        fine_focus_steps=9, fine_focus_span_um=120.0, adaptive_focus=True)
    acq = Acquisition(scope, Camera(scope), cfg)
    acq.run()
    errs = [abs(r["actual_z_um"] - (LOCK_Z + TRUE_OFFSET
                                    - (25.0 if r["actual_x_um"] > 5000.0 else 0.0)))
            for r in acq.records]
    check("every field is in focus despite the step", max(errs) < 6.0,
          f"worst {max(errs):.1f} um")

print("\n== the focus work per field, in sweep steps ==")
# Measured on the instrument: 399 ms per sweep step, 2.02 s of move and settle,
# 1.93 s of captures. So the sweep steps are the part worth counting, and an
# escalation to the full sweep costs nine of them.
STEP_S, FIXED_S = 0.399, 2.02 + 1.93


class CountingScope(Scope):
    """Counts the sweeps a scan actually runs."""

    def __init__(self, drift=True):
        super().__init__()
        self.drift = drift

    def best_z(self):
        # A slide whose specimen depth wanders, as a real one does.
        return LOCK_Z + TRUE_OFFSET - (0.0035 * self.x + 0.003 * self.y
                                       if self.drift else 0.0)


scope = CountingScope()
cam = Camera(scope)
with tempfile.TemporaryDirectory() as tmp:
    cfg = ScanConfig(
        corner_a=(0.0, 0.0), corner_b=(11000.0, 3300.0), fov_um=(2826.24, 2070.0),
        channels=[ChannelSpec("385", 1, 1)], output_dir=Path(tmp),
        autofocus=True, settle_ms=0.0, fine_focus=True,
        fine_focus_steps=9, fine_focus_span_um=120.0, adaptive_focus=True)
    acq = Acquisition(scope, cam, cfg)
    acq.run()
    fields = len({r["tile"] for r in acq.records})
    modes = [r["fine_focus_mode"] for r in acq.records]
    pulses = cam.grabs if hasattr(cam, "grabs") else None

tiers = {m: modes.count(m) for m in sorted(set(modes))}
escalated = sum(v for k, v in tiers.items() if "escalated" in k)
trusted = sum(v for k, v in tiers.items() if k == "trust")
print(f"  {fields} fields: {tiers}")
print(f"  escalated {100 * escalated / fields:.0f}%   no sweep at all {100 * trusted / fields:.0f}%")
check("escalation is now the exception, not half the fields",
      escalated <= 0.2 * fields, f"{escalated} of {fields}")
check("and the no-sweep tier actually engages, which is where the time goes",
      trusted >= 0.25 * fields, f"{trusted} of {fields} fields needed no sweep")
errs = [abs(r["actual_z_um"] - (LOCK_Z + TRUE_OFFSET - 0.0035 * r["actual_x_um"]
                               - 0.003 * r["actual_y_um"]))
        for r in acq.records]
check("with focus no worse for it", max(errs) < 6.0, f"worst {max(errs):.1f} um")

print("\n== a weak peak cannot wipe the trust the strong fields built ==")
# The 2026-08-23 whole-slide run: 43 of 146 verifies were weak peaks - the
# app itself clamped their applied height toward the prediction - yet each
# one reset the agreement streak. 65% of fields verified, 30% trusted, and
# the streak read 0 even at scan end. A measurement the caller discounted
# for MOVING the stage must not be believed for BREAKING trust either.
wk = AdaptiveFocus(FULL_SPAN, FULL_STEPS, tol_um=10.0)
for i in range(4):
    wk.observe(i * 2000.0, 0.0, 100.0, predicted_um=100.0)
check("strong agreements built trust", wk.plan(8000.0, 0.0).mode == "trust")
wk.observe(8000.0, 0.0, 130.0, predicted_um=100.0, weak=True)
check("a weak 30 um miss leaves the streak standing",
      wk._streak >= 3, str(wk._streak))
check("and the next field is still trusted",
      wk.plan(10000.0, 0.0).mode == "trust", wk.plan(10000.0, 0.0).mode)
check("but the weak miss never entered the miss ledger",
      all(abs(m) < 25.0 for m in wk._misses), str(list(wk._misses)))

wk.observe(10000.0, 0.0, 135.0, predicted_um=100.0)
check("a STRONG 35 um miss still resets trust", wk._streak == 0,
      str(wk._streak))

print("\n== a weak peak that AGREES still counts toward trust ==")
ag = AdaptiveFocus(FULL_SPAN, FULL_STEPS, tol_um=10.0)
ag.observe(0.0, 0.0, 100.0, predicted_um=100.0)
ag.observe(2000.0, 0.0, 104.0, predicted_um=100.0, weak=True)
ag.observe(4000.0, 0.0, 98.0, predicted_um=100.0, weak=True)
check("weak agreements finished the streak", ag._streak >= 3, str(ag._streak))

print("\n== audits that keep passing earn longer trusted runs ==")
# Probes step 1 mm so every prediction stays within the model's 12 mm reach
# of the measured frontier - the first version of this test wandered out of
# reach and read "learn" as a zero-length trusted run.
cd = AdaptiveFocus(FULL_SPAN, FULL_STEPS, tol_um=10.0)
for i in range(3):
    cd.observe(i * 1000.0, 0.0, 100.0, predicted_um=100.0)
base = cd.verify_every
x = 3000.0
run1 = 0
while cd.plan(x, 0.0).mode == "trust":
    run1 += 1
    x += 1000.0
check("the first trusted run is the base cadence (building the streak "
      "passes no audits)", run1 == base, f"{run1} vs {base}")
cd.observe(x, 0.0, 100.0, predicted_um=100.0)     # the audit, clean and strong
x += 1000.0
run2 = 0
while cd.plan(x, 0.0).mode == "trust":
    run2 += 1
    x += 1000.0
check("one clean audit doubles the next run", run2 == base * 2,
      f"{run2} vs {base * 2}")
cd.observe(x, 0.0, 140.0, predicted_um=100.0)     # a strong miss
check("a strong miss drops back to the base cadence",
      cd._cadence() == base, str(cd._cadence()))

print("\n== after earned trust, one clean verify re-qualifies ==")
# Whole-slide 2026-08-23: every strong miss - a fold, a section edge - tore
# trust down and charged THREE rebuild verifies, and ~13 such events made
# that rebuild tax most of the run's 77 verifies. First qualification stays
# strict; re-qualification after an isolated miss needs one agreement.
rq = AdaptiveFocus(FULL_SPAN, FULL_STEPS, tol_um=10.0)
for i in range(3):
    rq.observe(i * 1000.0, 0.0, 100.0, predicted_um=100.0)
check("trusting at full strength", rq.plan(3000.0, 0.0).mode == "trust")
rq.observe(4000.0, 0.0, 140.0, predicted_um=100.0)      # isolated strong miss
# The next field sweeps - as a verify, or as a learn when the miss's own
# recorded point widens the local spread past the promotion threshold.
# Either way exactly ONE sweep stands between the miss and renewed trust.
check("the miss forces a sweep", rq.plan(5000.0, 0.0).mode in ("verify", "learn"),
      rq.plan(5000.0, 0.0).mode)
rq.observe(5000.0, 0.0, 138.0, predicted_um=140.0)      # ONE clean agreement
check("one agreement re-earns trust", rq.plan(6000.0, 0.0).mode == "trust",
      rq.plan(6000.0, 0.0).mode)

# A second miss before strength is back demands the full course again.
rq.observe(7000.0, 0.0, 180.0, predicted_um=140.0)      # miss again, quickly
rq.observe(8000.0, 0.0, 181.0, predicted_um=180.0)      # one agreement...
check("...is no longer enough after back-to-back misses",
      rq.plan(9000.0, 0.0).mode != "trust", rq.plan(9000.0, 0.0).mode)
rq.observe(9000.0, 0.0, 181.0, predicted_um=181.0)
rq.observe(10000.0, 0.0, 181.0, predicted_um=181.0)
check("the full course re-earns it", rq.plan(11000.0, 0.0).mode == "trust",
      rq.plan(11000.0, 0.0).mode)

# An at_edge is model failure whatever came before: full course, no shortcut.
rq.observe(12000.0, 0.0, 181.0, predicted_um=181.0, at_edge=True)
rq.observe(13000.0, 0.0, 181.0, predicted_um=181.0)
check("one agreement cannot shortcut past an edge hit",
      rq.plan(14000.0, 0.0).mode != "trust", rq.plan(14000.0, 0.0).mode)

# A fresh model has never earned anything to shortcut back to.
fr = AdaptiveFocus(FULL_SPAN, FULL_STEPS, tol_um=10.0)
fr.observe(0.0, 0.0, 100.0, predicted_um=140.0)         # miss before any trust
fr.observe(1000.0, 0.0, 100.0, predicted_um=100.0)
check("an untested model still needs the full course",
      fr.plan(2000.0, 0.0).mode != "trust", fr.plan(2000.0, 0.0).mode)

print("\n== a successful escalation is not double-punished ==")
# The call site used to pass at_edge=result.at_edge OR ESCALATED, so a field
# that escalated and then measured a clean interior peak WITHIN tolerance
# still wiped the streak - after already paying for the full sweep. The model
# now only hears the final result's own at_edge; agreement is agreement.
es = AdaptiveFocus(FULL_SPAN, FULL_STEPS, tol_um=10.0)
for i in range(3):
    es.observe(i * 2000.0, 0.0, 100.0, predicted_um=100.0)
es.observe(6000.0, 0.0, 104.0, predicted_um=100.0, at_edge=False)
check("an escalated-but-agreeing field keeps the streak", es._streak >= 4,
      str(es._streak))
es.observe(8000.0, 0.0, 104.0, predicted_um=100.0, at_edge=True)
check("a genuine at_edge still resets everything",
      es._streak == 0 and es._cadence() == es.verify_every,
      f"streak {es._streak}, cadence {es._cadence()}")

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All adaptive focus checks passed.")


print()
print("== weak measurements are smoothed onto the neighbors' surface ==")
# The user's proposal (2026-08-21): neighbor-to-neighbor focus was jumping
# +17/-13/+2/-16 um in a random walk no real surface follows - weak-peaked
# verify sweeps reporting noise - and every jump is a focus DIFFERENCE the
# seam then blends across. Weak measurements are clamped toward the
# prediction; strong ones outrank any model; the margin scales with the
# setting; 0 disables.
from fathomscan.acquisition import smooth_focus  # noqa: E402

check("a weak peak far off the surface is clamped to the margin",
      smooth_focus(21800.0, 21775.0, 1.2, 6.0) == 21781.0,
      str(smooth_focus(21800.0, 21775.0, 1.2, 6.0)))
check("and from below too",
      smooth_focus(21750.0, 21775.0, 1.2, 6.0) == 21769.0,
      str(smooth_focus(21750.0, 21775.0, 1.2, 6.0)))
check("a weak peak within the margin is untouched",
      smooth_focus(21779.0, 21775.0, 1.2, 6.0) == 21779.0)
check("a STRONG peak is honoured in full however far it sits",
      smooth_focus(21810.0, 21775.0, 1.9, 6.0) == 21810.0)
check("no prediction means nothing to clamp toward",
      smooth_focus(21810.0, None, 1.2, 6.0) == 21810.0)
check("0 disables", smooth_focus(21810.0, 21775.0, 1.2, 0.0) == 21810.0)

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)}")
    import sys as _s
    _s.exit(1)
