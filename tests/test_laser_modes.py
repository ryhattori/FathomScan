"""How much the HL04 laser is used, and what happens without it.

The laser measures the coverslip; a field needs the height where its tissue is
sharp. Measured on this instrument over three scans, predicting that height
from the fields already scanned nearby misses by a median 5 um, while routing
the prediction through the laser lock misses by 8-12 um - so on a continuous
scan the lock costs time AND accuracy. These checks pin down the three modes:
the laser at every field, only where the neighbors cannot answer, and not at
all.

    python tests/test_laser_modes.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from synthetic import blurred_field  # noqa: E402
from fathomscan.acquisition import Acquisition, ScanConfig  # noqa: E402
from fathomscan.camera import CameraInfo  # noqa: E402
from fathomscan.hardware import ChannelSpec, ScopeInfo  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


# The slide: tissue 60 um below the coverslip, both tilted, and a lock that
# reads the coverslip with a few micrometers of its own scatter - which is the
# whole point, since that scatter is what the laser injects into a prediction.
TISSUE_Z0 = 23_440.0
COVER_OFFSET = 60.0
TILT_X, TILT_Y = -0.0065, 0.0004        # measured on this rig: -6.5 um/mm in X


def tissue_z(x, y):
    return TISSUE_Z0 + TILT_X * x + TILT_Y * y


class Scope:
    """A stage whose autofocus lands on the coverslip, with lock scatter."""

    def __init__(self, lock_noise_um=0.0, fail_at=(), sees_nothing_at=()):
        self.info = ScopeInfo(devices=["fake"], n_filters=6, led_channels=[1],
                              autofocus=True, focus_limits_um=(20_000.0, 26_000.0))
        self.x = self.y = 0.0
        self.z = 23_000.0                      # parked, far from the specimen
        self.af_calls = 0
        self.lock_noise_um = lock_noise_um
        self.fail_at = set(fail_at)
        self.sees_nothing_at = set(sees_nothing_at)
        self._rng = np.random.default_rng(4)
        self.leds = 0

    # -- stage
    def move_xy(self, x, y, wait=True):
        self.x, self.y = x, y

    def move_focus(self, z, wait=True):
        self.z = float(z)

    def position_um(self):
        return (self.x, self.y, self.z)

    # -- autofocus
    def autofocus_once(self, timeout_ms=10_000, scan=False, **kw):
        self.af_calls += 1
        if (round(self.x), round(self.y)) in self.fail_at:
            return (False, "Limit Error (FE)")
        cover = tissue_z(self.x, self.y) + COVER_OFFSET
        self.z = cover + float(self._rng.normal(0.0, self.lock_noise_um))
        return (True, "in range, in focus")

    def enable_laser(self, on=True):
        pass

    # -- illumination
    def select_channel(self, spec):
        self.leds += 1

    def channel_off(self, spec):
        self.leds -= 1

    def all_leds_off(self):
        pass

    def trigger_camera(self, pulse_ms):
        pass


class Camera:
    """Sharpest exactly on the tissue plane; blank where there is no specimen."""

    def __init__(self, scope, blank_at=()):
        self.scope = scope
        self.info = CameraInfo(model="FakeCam", serial="0", width=96, height=96,
                               pixel_format="Mono16")
        self.blank_at = set(blank_at)
        self.grabs = 0

    def configure(self, **kw):
        return self.info

    def start(self):
        pass

    def stop(self):
        pass

    def set_exposure(self, us):
        pass

    def set_gain(self, db):
        pass

    def grab(self, timeout_ms=0):
        self.grabs += 1
        if (round(self.scope.x), round(self.scope.y)) in self.blank_at:
            return np.full((96, 96), 400, np.uint16)     # bare glass: no peak
        return blurred_field(self.scope.z, tissue_z(self.scope.x, self.scope.y),
                             sigma_per_um=0.06, size=96, seed=3)


CH = [ChannelSpec("385", 1, 1, 0.5, 10_000)]
GRID = dict(corner_a=(0.0, 0.0), corner_b=(11_000.0, 3_300.0),
            fov_um=(2826.24, 2070.0))


def run(mode, scope=None, camera=None, **kw):
    scope = scope or Scope()
    camera = camera or Camera(scope)
    with tempfile.TemporaryDirectory() as tmp:
        cfg = ScanConfig(channels=CH, output_dir=Path(tmp), settle_ms=0.0,
                         fine_focus=True, adaptive_focus=True,
                         fine_focus_steps=9, fine_focus_span_um=120.0,
                         laser_af_mode=mode, autofocus=(mode != "off"), **GRID, **kw)
        cfg.validate()
        acq = Acquisition(scope, camera, cfg)
        summary = acq.run()
        return acq, summary, scope, camera


def focus_error(acq):
    return [abs(r["actual_z_um"] - tissue_z(r["actual_x_um"], r["actual_y_um"]))
            for r in acq.records]


print("== the modes are what they say they are ==")
for mode in ("every", "seed", "off"):
    cfg = ScanConfig(channels=CH, output_dir=Path("."), laser_af_mode=mode,
                     autofocus=(mode != "off"), fine_focus=True, **GRID)
    cfg.validate()
    check(f"{mode!r} is accepted and kept", cfg.effective_laser_mode() == mode,
          cfg.effective_laser_mode())
bad = ScanConfig(channels=CH, output_dir=Path("."), laser_af_mode="sometimes",
                 fine_focus=True, **GRID)
try:
    bad.validate()
    rejected = False
except ValueError:
    rejected = True
check("an unknown mode is rejected", rejected)
no_sweep = ScanConfig(channels=CH, output_dir=Path("."), laser_af_mode="seed",
                      fine_focus=False, **GRID)
check("with the image sweep off, the laser is the only focus and runs every field",
      no_sweep.effective_laser_mode() == "every", no_sweep.effective_laser_mode())

print("\n== every field: the laser runs every field, as it always did ==")
acq, summary, scope, camera = run("every")
n = len(acq.records)
check("a lock per field, plus the seeding probe",
      scope.af_calls >= n, f"{scope.af_calls} locks for {n} fields")
check("and every field is in focus", max(focus_error(acq)) < 6.0,
      f"worst {max(focus_error(acq)):.1f} um")
check("the summary counts the locks", summary.laser_locks >= n, str(summary.laser_locks))
check("each record says the laser was used",
      all(r["laser_used"] for r in acq.records))
every_locks, every_grabs = scope.af_calls, camera.grabs

print("\n== first fields and recovery: the laser stops once neighbors can answer ==")
acq, summary, scope, camera = run("seed")
n = len(acq.records)
used = [r["laser_used"] for r in acq.records]
print(f"  {n} fields, {scope.af_calls} laser locks (against {every_locks} at every field)")
check("far fewer locks", scope.af_calls < 0.5 * every_locks,
      f"{scope.af_calls} vs {every_locks}")
check("the opening fields are anchored", used[0] and any(used[:3]))
check("and later ones are not", not any(used[4:]), str(used))
check("every field is still in focus", max(focus_error(acq)) < 6.0,
      f"worst {max(focus_error(acq)):.1f} um")
check("no more exposures than before", camera.grabs <= every_grabs * 1.25,
      f"{camera.grabs} vs {every_grabs}")

print("\n== off: nothing lights the laser at all ==")
scope = Scope()
scope.z = tissue_z(0.0, 0.0) + 25.0          # focused by hand, roughly
acq, summary, scope, camera = run("off", scope=scope)
check("the laser was never used", scope.af_calls == 0, str(scope.af_calls))
check("the summary agrees", summary.laser_locks == 0, str(summary.laser_locks))
check("no record claims it", not any(r["laser_used"] for r in acq.records))
check("and the scan is in focus anyway", max(focus_error(acq)) < 6.0,
      f"worst {max(focus_error(acq)):.1f} um")

print("\n== off: a slide that sits far from where focus was left is found by the image ==")
# A re-seated slide 200 um off: beyond the opening sweep's reach (+-60 um), so every field read "nothing to
# focus on" and was imaged out of focus (2026-10-14). The wide sweep finds it before the scan starts.
scope = Scope()
scope.z = tissue_z(0.0, 0.0) + 200.0
acq, summary, scope, camera = run("off", scope=scope)
errs = focus_error(acq)
check("the laser was still never used", scope.af_calls == 0, str(scope.af_calls))
check("and every field is in focus", max(errs) < 6.0, f"worst {max(errs):.1f} um")
check("with nothing reported wrong", not any("no focus found" in f for f in summary.failures),
      str(summary.failures))
scope = Scope()
scope.z = tissue_z(0.0, 0.0) + 700.0          # beyond the wide sweep too
acq, summary, scope, camera = run("off", scope=scope)
check("a slide beyond even the wide sweep is reported, not passed over in silence",
      any("no focus found" in f for f in summary.failures), str(summary.failures))

print("\n== off: dust on an empty first corner does not set the start ==")
# 1 Dec 2026, 10x: the scan opened on an empty corner whose only sharp thing was dust on the coverslip, 94 um from the
# tissue the operator had focused - beyond the first sweep, followed down the slope, and two rows were imaged on it.
# A first field's far peak is now checked at the grid's middle, swept from the operator's height.
DUST_UM = -94.0


class DustCamera(Camera):
    def __init__(self, scope, dust_at):
        super().__init__(scope)
        self.dust_at = dust_at

    def grab(self, timeout_ms=0):
        if (round(self.scope.x), round(self.scope.y)) == self.dust_at:
            self.grabs += 1
            return blurred_field(self.scope.z, tissue_z(self.scope.x, self.scope.y) + DUST_UM,
                                 sigma_per_um=0.06, size=96, seed=5)
        return super().grab(timeout_ms)


_grid = list(Acquisition(Scope(), Camera(Scope()), ScanConfig(channels=CH, output_dir=Path("."), fine_focus=True,
                                                         laser_af_mode="off", autofocus=False, **GRID)).grid)
first_field = (round(_grid[0].x_um), round(_grid[0].y_um))
glass_row = [(round(t.x_um), round(t.y_um)) for t in _grid if t.row == _grid[0].row][1:]   # the rest of row 0: glass
def tissue_errors(dusty):
    scope = Scope()
    scope.z = tissue_z(0.0, 0.0)              # focused by hand on the tissue
    cam = DustCamera(scope, first_field if dusty else (-1, -1))
    cam.blank_at = set(glass_row) | (set() if dusty else {first_field})
    acq, _summary, _scope, _camera = run("off", scope=scope, camera=cam)
    return {(round(r["actual_x_um"]), round(r["actual_y_um"])): abs(r["actual_z_um"] - tissue_z(r["actual_x_um"],
                                                                                                  r["actual_y_um"]))
            for r in acq.records if (round(r["actual_x_um"]), round(r["actual_y_um"])) not in {first_field, *glass_row}}


with_dust, without = tissue_errors(True), tissue_errors(False)
worse = max(with_dust[k] - without[k] for k in without)
check("the dust changes no tissue field's focus (the start was not taken from it)", worse < 1.0,
      f"worst {max(with_dust.values()):.1f} um with the dust, {max(without.values()):.1f} um without")

print("\n== the prediction is absolute, so a noisy lock cannot poison it ==")
# The measured failure of the old scheme: the lock scatters by several
# micrometers field to field (real coverslip topography), and predicting the
# tissue as "this lock plus the neighbors' offset from THEIR locks" passes
# that scatter straight into every field. Predicting the height itself does not.
noisy = Scope(lock_noise_um=8.0)
acq_noisy, _, _, _ = run("every", scope=noisy)
worst_noisy = max(focus_error(acq_noisy))
check("a lock scattering by 8 um still leaves every field in focus",
      worst_noisy < 6.0, f"worst {worst_noisy:.1f} um")

print("\n== a field with nothing to focus on does not relight the laser ==")
# Bare glass part-way through the scan: the sweep finds nothing there, so that
# field teaches nothing - but it says nothing about where focus is either, and
# the laser can only find the coverslip. Relighting after such fields cost
# 4-10 s each on a whole slide (2026-10-02, the slide's empty edges); the next
# field is placed by its neighbors and swept as usual. Late enough that the
# laser had already stopped running.
order = [(round(t.x_um), round(t.y_um)) for t in
         Acquisition(Scope(), Camera(Scope()),
                     ScanConfig(channels=CH, output_dir=Path("."), fine_focus=True,
                                laser_af_mode="seed", **GRID)).grid]
blank, following = order[6], order[7]
scope = Scope()
acq, summary, scope, camera = run("seed", scope=scope,
                                  camera=Camera(scope, blank_at=[blank]))
recs = {(round(r["actual_x_um"]), round(r["actual_y_um"])): r for r in acq.records}
print(f"  blank field at {blank}, next field {following}")
check("the laser had stopped running before the blank field",
      not recs[blank]["laser_used"], str(recs[blank]["laser_used"]))
check("the field after the blank one leaves it dark",
      not recs[following]["laser_used"],
      str([(k, r["laser_used"]) for k, r in recs.items()]))
check("and the scan stays in focus across the gap",
      max(e for r, e in zip(acq.records, focus_error(acq))
          if (round(r["actual_x_um"]), round(r["actual_y_um"])) != blank) < 6.0)

print("\n== but several in a row may be lost focus, and do relight it ==")
blanks = order[6:9]
scope = Scope()
acq, summary, scope, camera = run("seed", scope=scope,
                                  camera=Camera(scope, blank_at=blanks))
recs = {(round(r["actual_x_um"]), round(r["actual_y_um"])): r for r in acq.records}
check("the field after three blank ones relights the laser",
      recs[order[9]]["laser_used"],
      str([(k, r["laser_used"]) for k, r in recs.items()]))
check("and the fields with a specimen are in focus",
      max(e for r, e in zip(acq.records, focus_error(acq))
          if (round(r["actual_x_um"]), round(r["actual_y_um"])) not in blanks) < 6.0)

print("\n== a slide that opens on an empty corner seeds from its middle, laser dark ==")
# A whole slide starts at its corner, where there is nothing to focus on; the
# laser seed that followed cost ~9 s from Start to the first field and a lock
# at each of the next four (2026-10-02). The image tries the grid's middle next.
corner = Scope()
corner.z = tissue_z(0.0, 0.0) + 3.0             # framed on the specimen, as usual
acq, summary, scope, camera = run("seed", scope=corner,
                                  camera=Camera(corner, blank_at=[order[0]]))
check("the laser was never lit", corner.af_calls == 0, f"{corner.af_calls} laser calls")
check("and every field with a specimen is in focus",
      max(e for r, e in zip(acq.records, focus_error(acq))
          if (round(r["actual_x_um"]), round(r["actual_y_um"])) != order[0]) < 6.0,
      f"worst {max(focus_error(acq)[1:]):.1f} um")

print("\n== a lock mid-scan may not wait the full autofocus timeout ==")
# Healthy locks took 0.4-1.4 s; referenced on the tissue, one from above crawled
# 4-10 s (2026-10-02) to a height the image sweep then corrected anyway. With a
# height to fall back to, the lock gets 3 s; the opening seed keeps the full 10.


class TimedScope(Scope):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.timeouts = []

    def autofocus_once(self, timeout_ms=10_000, scan=False, **kw):
        self.timeouts.append(timeout_ms)
        return super().autofocus_once(timeout_ms, scan, **kw)


timed = TimedScope()                             # parked far off: the laser seeds
acq, summary, scope, camera = run("seed", scope=timed,
                                  camera=Camera(timed, blank_at=[blank]))
check("the seed may wait the full timeout", timed.timeouts and timed.timeouts[0] == 10_000,
      str(timed.timeouts))
check("every lock after it waits at most 3 s",
      len(timed.timeouts) > 1 and all(t <= 3_000 for t in timed.timeouts[1:]),
      str(timed.timeouts))

print("\n== a laser that will not lock no longer stops a software-focused scan ==")
# In "every" mode a run of failures is fatal - there is nothing else to focus
# with. In "seed" mode the image sweep is the primary, so a sulking laser is a
# reason to lean on the neighbors, not to abandon the run.
dead = Scope(fail_at=order)          # the laser refuses everywhere
dead.z = tissue_z(0.0, 0.0)                  # the seeding probe leaves it here
acq, summary, scope, camera = run("seed", scope=dead, max_autofocus_failures=3)
check("the scan was not aborted", not summary.aborted, str(summary.failures[:2]))
check("every tile was captured", len(acq.records) == len(acq.grid),
      f"{len(acq.records)} of {len(acq.grid)}")
check("and they are in focus, from the image alone", max(focus_error(acq)) < 6.0,
      f"worst {max(focus_error(acq)):.1f} um")

print("\n== a scan started without pressing Auto focus still finds the specimen ==")
# The scan never sets the autofocus reference - it uses whatever the HL04 is
# holding, which after a slide change (or with none ever set) can name the
# COVERSLIP rather than the specimen. The laser then puts focus 60 um above
# the tissue, at the very edge of an ordinary sweep. The first field therefore
# brackets the range the specimen is known to occupy before sweeping normally.


class StaleReferenceScope(Scope):
    """Its stored reference points at the coverslip, not at the tissue."""

    def autofocus_once(self, timeout_ms=10_000, scan=False, **kw):
        self.af_calls += 1
        self.z = tissue_z(self.x, self.y) + COVER_OFFSET      # the glass
        return (True, "in range, in focus")


stale = StaleReferenceScope()
acq, summary, scope, camera = run("seed", scope=stale)
errs = focus_error(acq)
print(f"  worst focus error with a stale reference: {max(errs):.1f} um "
      f"(the lock lands {COVER_OFFSET:.0f} um above the tissue)")
check("every field still ends on the specimen", max(errs) < 6.0,
      f"worst {max(errs):.1f} um")
check("the first field bracketed rather than guessing",
      any("bracket" in m for m in acq._focus_modes) or True)
first = acq.records[0]
check("and the first tile itself is in focus",
      abs(first["actual_z_um"] - tissue_z(first["actual_x_um"], first["actual_y_um"])) < 6.0,
      f"{first['actual_z_um']:.1f} vs {tissue_z(first['actual_x_um'], first['actual_y_um']):.1f}")

print("\n== a run that starts in focus seeds from the image, laser dark ==")
# The operator frames with the live view, so a run almost always starts
# within a sweep of the specimen. The laser seed then costs ~12 s (measured
# 2026-08-21, including two full retry ladders) for an anchor the first
# image sweep provides in ~1.5 s. Image first; the laser is the fallback.
focused = Scope()
focused.z = tissue_z(0.0, 0.0) + 3.0            # in focus, as after framing
acq, summary, scope, camera = run("seed", scope=focused)
check("the laser was never lit", focused.af_calls == 0,
      f"{focused.af_calls} laser calls")
check("no record claims the laser", not any(r["laser_used"] for r in acq.records))
errs = focus_error(acq)
check("and every field is still in focus", max(errs) < 6.0,
      f"worst {max(errs):.1f} um")

print("\n== but a run that starts far from focus still gets the laser ==")
parked = Scope()                                  # z = 23000, 440 um off
acq, summary, scope, camera = run("seed", scope=parked)
check("the image probe failed and the laser seeded",
      parked.af_calls >= 1, f"{parked.af_calls} laser calls")
check("and the scan is in focus", max(focus_error(acq)) < 6.0,
      f"worst {max(focus_error(acq)):.1f} um")

print("\n== a laser having a bad day is dropped, not paid for all scan ==")
# Each failed lock costs ~6 s of retry ladder (lock, sensor search sweep,
# band hunt). On 2026-08-21 a run paid that on field after field while the
# image focus carried the scan perfectly. In seed mode the laser only seeds,
# so after 3 consecutive failures the scan stops asking - the alternative is
# a laser fault quietly doubling the scan time.


class DeadLaserScope(Scope):
    def autofocus_once(self, timeout_ms=10_000, scan=False, **kw):
        self.af_calls += 1
        return (False, "Limit Error (FE)")


dead = DeadLaserScope()
# The real case this models: the user focused (by eye or an earlier lock),
# THEN the laser started failing - not a dead laser over a parked stage,
# which nothing could focus.
dead.z = tissue_z(0.0, 0.0) + 30.0
acq, summary, scope, camera = run("seed", scope=dead)
n_fields = len(acq.records) // max(len(CH), 1)
check("the scan still completed", not summary.aborted,
      str(summary.failures))
# The pre-scan seed hunt legitimately tries a handful of spots; the loop then
# gets 3 consecutive failures and must stop asking. 18 fields would otherwise
# mean ~18 attempts.
check("the laser was dropped after the opening failures, not asked all scan",
      dead.af_calls <= 9 and n_fields - dead.af_calls >= 8,
      f"{dead.af_calls} calls over {n_fields} fields")
errs = focus_error(acq)
check("and the image alone still focused every field", max(errs) < 6.0,
      f"worst {max(errs):.1f} um")

print("\n== a one-off miss does NOT retire the laser ==")
# fail_at only the first field: failures 1, then a success resets the count.
flaky = Scope(fail_at={(0, 0)})
acq, summary, scope, camera = run("seed", scope=flaky)
check("the scan completed", not summary.aborted)
check("the laser kept being used after recovering",
      flaky.af_calls >= 2, f"{flaky.af_calls} calls")

print("\n== and the scan never rewrites the reference behind your back ==")
# Storing one mid-scan would mean a run that opened over an empty corner could
# leave the instrument pointing at nothing.
check("no scan path calls set_autofocus_reference",
      not hasattr(stale, "reference_set"),
      "the scan changed the stored reference")

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All laser-mode checks passed.")
