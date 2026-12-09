"""Auto focus must recover from a wrong plane by itself.

2026-08-23, four presses running: the laser locked near the wrong glass
surface, the outward hunt found a sharp glint +7 um from the lock - the
coverslip itself - and STOPPED, because the first bracketed peak used to win
by search order. The reference was taught there, and every later press
re-confirmed it: lock at the wrong plane, hunt +/-700 um around the lock,
find the same glass. The user pressed Auto focus and "it did not focus on
sample", with the sample right there ~1 mm away.

Three defences, all arbitrated by measurement rather than trust:
  - a bracketed peak inside the coverslip's own depth of field no longer ends
    the hunt - it is remembered and used only if nothing better exists;
  - recent IMAGE-VERIFIED heights (scan tiles, earlier good presses) are a
    history the laser cannot poison; when a press disagrees with them, the
    historical plane is swept in the SAME press and the sharper peak wins;
  - the comparison is same-field/same-lamp/same-exposure, so the scores are
    directly comparable, and history that is merely stale loses it.

    python tests/test_af_autonomy.py
"""

import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))

from fathomscan.finefocus import FineFocusResult  # noqa: E402
from fathomscan.gui import MainWindow  # noqa: E402
from fathomscan.hardware import ChannelSpec  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


app = QApplication.instance() or QApplication([])

LOCK = 22836.4          # where the laser parks the axis (the wrong surface)
GLASS = 22844.0         # a sharp glint right at the glass, peak 0.0054
SPEC = ChannelSpec("385", 1, 1, 1.0, 300_000)


class FakeScope:
    def __init__(self, tissue_z=None, x=44835.0, y=37616.0, glass_sigma=12.0,
                 tissue_sigma=15.0, tissue2_z=None):
        self.x, self.y, self.z = x, y, 22836.4
        self.tissue_z = tissue_z
        self.tissue2_z = tissue2_z
        self.glass_sigma = glass_sigma
        self.tissue_sigma = tissue_sigma
        self.references = []
        self.info = type("I", (), {"focus_limits_um": (0.0, 25000.0)})()
        self._laser = False

    def position_um(self):
        return (self.x, self.y, self.z)

    def move_focus(self, z):
        self.z = float(z)
        return self.z

    def select_channel(self, spec):
        pass

    def channel_off(self, spec):
        pass

    def laser_on(self):
        return self._laser

    def enable_laser(self, on=True):
        self._laser = bool(on)

    def set_autofocus_reference(self, band_um):
        self.references.append(self.z)
        return f"reference {self.z:.1f} um"

    def sharpness(self, z):
        import math
        s = 0.001                                       # empty-field floor
        s += 0.0054 * math.exp(-((z - GLASS) / self.glass_sigma) ** 2 / 2.0)
        if self.tissue_z is not None:
            s += 0.0107 * math.exp(-((z - self.tissue_z)
                                     / self.tissue_sigma) ** 2 / 2.0)
        if self.tissue2_z is not None:
            s += 0.0107 * math.exp(-((z - self.tissue2_z)
                                     / self.tissue_sigma) ** 2 / 2.0)
        return s


def fake_fine_focus(win):
    """Sweep the fake world exactly the way finefocus does, coarsely."""
    def sweep(spec, params):
        sc = win.scope
        centre = sc.z
        span, steps = params["span_um"], int(params["steps"])
        zs = [centre - span / 2.0 + span * i / (steps - 1) for i in range(steps)]
        scores = [sc.sharpness(z) for z in zs]
        best = max(range(steps), key=lambda i: scores[i])
        med = sorted(scores)[steps // 2]
        contrast = scores[best] / med if med > 0 else 1.0
        at_edge = best in (0, steps - 1)
        if contrast < params["min_contrast"]:
            sc.move_focus(centre)
            return FineFocusResult(start_z=centre, best_z=centre, zs=zs,
                                   scores=scores, moved=False, at_edge=at_edge,
                                   contrast=contrast, detail="flat")
        sc.move_focus(zs[best])
        return FineFocusResult(start_z=centre, best_z=zs[best], zs=zs,
                               scores=scores, moved=True, at_edge=at_edge,
                               contrast=contrast, detail="peak")
    return sweep


def press(tissue_z, history, glass_sigma=12.0, lock_delta=None, **scope_kw):
    w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
    w.scope = FakeScope(tissue_z, glass_sigma=glass_sigma, **scope_kw)
    w.camera = object()                 # only truthiness is consulted here
    w._do_fine_focus = fake_fine_focus(w)
    w.laser_calls = 0
    w.sweeps = 0
    inner = w._do_fine_focus

    def counting(spec, params):
        w.sweeps += 1
        return inner(spec, params)
    w._do_fine_focus = counting

    def to_glass(anchor_z=None):
        w.laser_calls += 1
        w.scope.move_focus(LOCK)
        return (True, "in range", LOCK, LOCK, True)
    w._do_go_to_glass = to_glass
    # Every sweep records whether the beam was lit while it scored.
    w.lit_sweeps = 0
    _sweep = w._do_fine_focus

    def watching(spec, params):
        if w.scope.laser_on():
            w.lit_sweeps += 1
        return _sweep(spec, params)
    w._do_fine_focus = watching
    params = {"exposure_us": 50_000.0, "gain_db": 0.0, "pixel_format": "Mono16",
              "span_um": 120.0, "steps": 9, "min_contrast": 1.15,
              "settle_s": 0.0, "limits": (0.0, 25000.0),
              "glass_zone_um": 40.0, "history": history,
              "lock_delta": lock_delta}
    out = w._do_auto_focus(SPEC, params, 500.0)
    return w, out


print("== history plane first: the fast path skips the laser entirely ==")
# Measured 16:19-16:23 on 2026-08-23: the lock lands anywhere within
# hundreds of um of the glass (once 660 um above the sample, next press
# 300 um below), and hunting from it cost 20-50 s per press - while 64
# verified fields at this XY already knew the plane. One sweep there now
# settles it, laser untouched.
w, out = press(tissue_z=21780.0, history={"z": 21780.0, "n": 120, "age_h": 0.5})
check("the fast path was taken", out.get("history_fast") is True, str(out))
check("the laser was never consulted", w.laser_calls == 0,
      f"{w.laser_calls} lock(s)")
check("the reference was stored at the tissue",
      w.scope.references and abs(w.scope.references[-1] - 21780.0) < 10.0,
      str(w.scope.references))
check("to polish-grade accuracy (5 um grid)",
      abs(w.scope.z - 21780.0) < 6.0, f"{w.scope.z:.1f}")

print("\n== an empty remembered plane falls back to the full ladder ==")
w, out = press(tissue_z=LOCK + 215.0, history={"z": 21780.0, "n": 120, "age_h": 0.5})
check("the fast path declined (nothing at the remembered plane)",
      not out.get("history_fast"), str(out.get("history_fast")))
check("the laser ladder ran instead", w.laser_calls == 1,
      f"{w.laser_calls} lock(s)")
check("and found the tissue past the glass glint",
      out["fine"] is not None and abs(out["fine"].best_z - (LOCK + 215.0)) < 10.0,
      f"{out['fine'].best_z:.1f}" if out["fine"] else "none")
check("without re-sweeping the plane already found empty",
      not out.get("history_won"), str(out.get("history_won")))
check("focus ended on the winner",
      abs(w.scope.z - out["fine"].best_z) < 1e-6, f"{w.scope.z:.1f}")

print("\n== twin peaks within noise: the remembered plane breaks the tie ==")
# 16:47, 2026-08-23: two sharpness peaks 112 um apart, 0.00481 vs 0.00474 -
# within noise of each other. Press 1 crowned the good one, presses 2 and 3
# flipped to the twin and were visibly soft. Sharpness is silent at a few
# per cent; 60+ verified measurements at the near plane are not.
w, out = press(tissue_z=21784.0, history={"z": 21796.0, "n": 67, "age_h": 0.4},
               tissue_sigma=30.0, tissue2_z=21896.0)
check("the near peak was chosen, not the twin the sweep wandered to",
      out["fine"] is not None and abs(out["fine"].best_z - 21784.0) < 10.0,
      f"{out['fine'].best_z:.1f}" if out["fine"] else "none")
check("and NOT the far twin", out["fine"] is not None
      and abs(out["fine"].best_z - 21896.0) > 60.0,
      f"{out['fine'].best_z:.1f}" if out["fine"] else "none")
check("still without the laser", w.laser_calls == 0, str(w.laser_calls))

# A genuinely sharper far plane is a real difference and must still win.
w, out = press(tissue_z=21896.0, history={"z": 21796.0, "n": 67, "age_h": 0.4},
               tissue_sigma=30.0)
check("a clearly sharper far peak still wins the press",
      out["fine"] is not None and abs(out["fine"].best_z - 21896.0) < 10.0,
      f"{out['fine'].best_z:.1f}" if out["fine"] else "none")

print("\n== the polish pass really runs ==")
# Its +/-20 um window sits ON a peak, where top/median is ~1.03x - the 1.05
# refinement gate silently rejected every polish on 2026-08-23 16:47 and
# references were taught from the 25-um coarse parabola.
from fathomscan.gui import POLISH_MIN_CONTRAST  # noqa: E402
check("the polish gate asks only 'not perfectly flat'",
      POLISH_MIN_CONTRAST <= 1.02, str(POLISH_MIN_CONTRAST))
w, out = press(tissue_z=21783.0, history={"z": 21796.0, "n": 67, "age_h": 0.4},
               tissue_sigma=45.0)
check("the stored plane sits on the polish grid, not the coarse parabola",
      out["fine"] is not None and abs(out["fine"].best_z - 21783.0) < 6.0,
      f"{out['fine'].best_z:.1f}" if out["fine"] else "none")

print("\n== a remembered lock offset makes the laser path one sweep ==")
# With lock_from_below the lock names the same surface every press, so the
# specimen's offset from it (+195/+300 um measured) is a sample property.
# Jump there, verify once, done - no seven-window hunt.
w, out = press(tissue_z=LOCK + 215.0, history=None, lock_delta=250.0)
check("the laser ran once", w.laser_calls == 1, f"{w.laser_calls}")
check("the specimen was found from the remembered offset",
      out["fine"] is not None and abs(out["fine"].best_z - (LOCK + 215.0)) < 6.0,
      f"{out['fine'].best_z:.1f}" if out["fine"] else "none")
check("in a couple of sweeps, not a hunt", w.sweeps <= 4, f"{w.sweeps} sweeps")
check("and the reference was stored", bool(w.scope.references),
      str(w.scope.references))

# A wrong remembered offset must not mislead - the direct look fails and the
# hunt runs as before.
w, out = press(tissue_z=LOCK + 215.0, history=None, lock_delta=-600.0)
check("a stale offset falls through to the hunt and still finds the tissue",
      out["fine"] is not None and abs(out["fine"].best_z - (LOCK + 215.0)) < 6.0,
      f"{out['fine'].best_z:.1f}" if out["fine"] else "none")

print("\n== the lock-offset memory itself ==")
wd = MainWindow(restore=False, auto_camera=False, auto_stage=False)
check("empty memory proposes nothing", wd._recent_lock_delta() is None)
for d in (195.2, 300.5, 215.0):
    wd._lock_delta_log().append((time.time(), d, wd._objective_tag()))
check("the median of the measured offsets is remembered",
      wd._recent_lock_delta() == 215.0, str(wd._recent_lock_delta()))
wd._lock_delta_log().clear()
wd._lock_delta_log().append((time.time() - 60 * 3600, 215.0, wd._objective_tag()))
check("a 60-hour-old offset is too stale", wd._recent_lock_delta() is None)

print("")
print("== no history: the widened second pass reaches the tissue ==")
# This tissue sits 1056 um below the lock. The hunt used to reach 700 um,
# so it could not get there and settled for the glass glint at GLASS - a
# focus 1064 um wrong, recorded here as "the residual limitation the
# history exists to close". COARSE_SEARCH_WIDE_UM closes it: when the
# near windows bracket nothing the hunt carries on to 1600 um and finds
# the specimen. The glass fallback still stands for tissue beyond that.
w, out = press(tissue_z=21780.0, history=None)
check("something was still stored",
      w.scope.references, str(w.scope.references))
check("and it is the TISSUE now, not the glass glint 1064 um away",
      abs(w.scope.references[-1] - 21780.0) < 25.0,
      f"{w.scope.references[-1]:.1f} (glass is at {GLASS:.1f})")

print("\n== the rival must test the proposal, not wander back to the glass ==")
# 16:07, 2026-08-23: the historical-plane sweep started at the proposal,
# flank-followed 282 um upward, converged onto the glass plane the press was
# doubting - and "won" as the historical plane. A broad glass shoulder is
# enough to bait the follow; the rival must be discarded when it ends in the
# glass zone (the basin limit is the belt-and-braces behind it).
w, out = press(tissue_z=None, history={"z": 22600.0, "n": 39, "age_h": 0.9},
               glass_sigma=60.0)
check("the escaped rival was discarded, not crowned",
      not out.get("history_won"), str(out.get("history_won")))
check("so the laser-derived plane stands (on the broad glass ridge), "
      "not the crowned escape",
      w.scope.references and abs(w.scope.references[-1] - GLASS) < 80.0,
      str(w.scope.references))

print("\n== a marginal winner does not overrule a well-backed plane ==")
# 17:21, 2026-08-23, the real curve: the sweep peaked at 21853.8 (0.01212)
# while the remembered plane 21796.9 - 77 verified measurements - scored
# 0.00944 there. 28% is a real difference to the metric and a soft image to
# the eye; the user corrected by hand to 21790, within 7 um of the memory.
_first = FineFocusResult(
    start_z=21796.9, best_z=21853.8, moved=True, at_edge=False, contrast=1.28,
    zs=[21696.9, 21721.9, 21746.9, 21771.9, 21796.9, 21821.9, 21846.9,
        21871.9, 21896.9],
    scores=[0.00378, 0.00475, 0.00568, 0.00774, 0.00944, 0.01137, 0.01212,
            0.01190, 0.01055])
strong = {"z": 21796.9, "n": 77, "age_h": 0.0}
z = MainWindow._prior_override(_first, strong, _first)
check("the remembered plane is kept", z is not None and abs(z - 21796.9) < 1.0,
      str(z))

# A sample that really moved reads far lower at the remembered plane.
_moved = FineFocusResult(
    start_z=21796.9, best_z=21896.9, moved=True, at_edge=False, contrast=3.0,
    zs=_first.zs,
    scores=[0.00100, 0.00110, 0.00130, 0.00180, 0.00378, 0.00700, 0.01000,
            0.01212, 0.01100])
check("but a genuinely moved plane still wins",
      MainWindow._prior_override(_moved, strong, _moved) is None)

# Thin history must not steer at all.
check("a thin history does not invoke the prior",
      MainWindow._prior_override(_first, {"z": 21796.9, "n": 4, "age_h": 0.0},
                                 _first) is None)
# Nor a candidate that already agrees, nor one far enough to be another plane.
_close = replace(_first, best_z=21806.0)
check("agreement needs no override",
      MainWindow._prior_override(_first, strong, _close) is None)
_far = replace(_first, best_z=22100.0)
check("a plane 300 um away is a different plane, not a bias",
      MainWindow._prior_override(_first, strong, _far) is None)

print("\n== the beam must be dark while any image is scored ==")
# The HL04 beam shows in the camera as a bright ringed spot on the optical
# axis, sharpest at the GLASS. A press that holds it on through the image
# sweeps measures the laser's focus, not the specimen's - which is what
# 2026-08-23 17:46 did: peak 105 um above tissue the same instrument's SCAN
# (beam off) focused at 21791-21804, and by 2.1x. Scans were never affected.
w, out = press(tissue_z=21780.0, history={"z": 21780.0, "n": 120, "age_h": 0.5})
check("the fast path scored every sweep in the dark", w.lit_sweeps == 0,
      f"{w.lit_sweeps} sweep(s) with the beam lit")
check("and left the beam off", not w.scope.laser_on())

w, out = press(tissue_z=LOCK + 215.0, history=None, lock_delta=250.0)
check("the laser path also sweeps in the dark", w.lit_sweeps == 0,
      f"{w.lit_sweeps} sweep(s) with the beam lit")
check("having used the laser for the lock", w.laser_calls == 1,
      str(w.laser_calls))

print("\n== the flank-follow must not defeat the prior it is checked against ==")
# 17:38:58, 2026-08-23, straight after a scan whose own tiles focused at
# ~21797: the first sweep peaked at its edge, the follow walked to 21897, the
# followed sweep peaked at 21910 - and the memory (97 measurements) was
# scored against THAT climbed window's maximum instead of its own. 111 um
# high, soft image. The question is only ever "inside the sweep centered on
# the memory, is the memory nearly as sharp as the best it saw?".
_centred = FineFocusResult(
    start_z=21797.0, best_z=21897.0, moved=True, at_edge=True, contrast=1.3,
    zs=[21697.0, 21722.0, 21747.0, 21772.0, 21797.0, 21822.0, 21847.0,
        21872.0, 21897.0],
    scores=[0.00382, 0.00487, 0.00563, 0.00784, 0.00957, 0.01149, 0.01183,
            0.01205, 0.01210])
_climbed = FineFocusResult(          # the followed sweep, 100 um higher
    start_z=21897.0, best_z=21910.0, moved=True, at_edge=False, contrast=1.3,
    zs=[21797.0, 21822.0, 21847.0, 21872.0, 21897.0, 21922.0, 21947.0,
        21972.0, 21997.0],
    scores=[0.00957, 0.01149, 0.01183, 0.01205, 0.01260, 0.01240, 0.01180,
            0.01100, 0.01000])
strong97 = {"z": 21797.0, "n": 97, "age_h": 0.0}
check("the memory is kept, judged inside its own sweep",
      MainWindow._prior_override(_centred, strong97, _climbed) == 21797.0,
      str(MainWindow._prior_override(_centred, strong97, _climbed)))

print("\n== on a RAMP the near-peak rule must stand aside ==")
# 17:31, 2026-08-23, the real curve: monotonic from 0.00382 at 21696.9 to
# 0.01205 at 21871.9. The near-peak rule took the highest sample within 60 um
# of the memory - 21846.9, fifty micrometers UP THE RAMP - and logged it as
# "the one at the remembered plane". Soft image, again. A twin is a LOCAL
# MAXIMUM; a ramp has none, and belongs to the strong-prior rule instead.
_ramp = FineFocusResult(
    start_z=21796.9, best_z=21871.9, moved=True, at_edge=False, contrast=1.26,
    zs=[21696.9, 21721.9, 21746.9, 21771.9, 21796.9, 21821.9, 21846.9,
        21871.9, 21896.9],
    scores=[0.00382, 0.00487, 0.00563, 0.00784, 0.00957, 0.01149, 0.01183,
            0.01205, 0.01110])
check("the near-peak rule finds no twin on a ramp",
      MainWindow._near_peak_override(_ramp, 21796.9, _ramp) is None,
      str(MainWindow._near_peak_override(_ramp, 21796.9, _ramp)))
check("so the strong prior decides, and keeps the remembered plane",
      MainWindow._prior_override(_ramp, {"z": 21796.9, "n": 76, "age_h": 0.5},
                                 _ramp) == 21796.9,
      str(MainWindow._prior_override(_ramp,
                                     {"z": 21796.9, "n": 76, "age_h": 0.5},
                                     _ramp)))

# The twin case must still work: a real local maximum beside the memory.
_twin = FineFocusResult(
    start_z=21796.0, best_z=21896.0, moved=True, at_edge=False, contrast=1.3,
    zs=[21746.0, 21771.0, 21796.0, 21821.0, 21846.0, 21871.0, 21896.0,
        21921.0, 21946.0],
    scores=[0.00400, 0.00460, 0.00481, 0.00430, 0.00410, 0.00450, 0.00474,
            0.00440, 0.00400])
check("but a genuine near twin is still preferred",
      MainWindow._near_peak_override(_twin, 21796.0, _twin) == 21796.0,
      str(MainWindow._near_peak_override(_twin, 21796.0, _twin)))

print("\n== the camera is set up once per press, not once per sweep ==")
# configure + bin-down + start + stop + bin-up per sweep is ~0.5-0.7 s of
# plumbing, and a press runs two to four sweeps with identical settings.
import fathomscan.gui as _g  # noqa: E402


class CountCam:
    def __init__(self):
        self.configures = self.bins = self.starts = self.stops = 0

    def configure(self, **kw):
        self.configures += 1

    def set_binning(self, f):
        self.bins += 1

    def start(self):
        self.starts += 1

    def stop(self):
        self.stops += 1


wc = MainWindow(restore=False, auto_camera=False, auto_stage=False)
wc.scope = FakeScope(21780.0)
wc.camera = CountCam()
_params = {"exposure_us": 50_000.0, "gain_db": 0.0, "pixel_format": "Mono16",
           "span_um": 120.0, "steps": 9, "min_contrast": 1.15,
           "settle_s": 0.0, "limits": (0.0, 25000.0)}
_saved_sweep = _g.finefocus_sweep
_g.finefocus_sweep = lambda **kw: FineFocusResult(
    start_z=kw["centre_z"], best_z=kw["centre_z"], zs=[kw["centre_z"]],
    scores=[1.0], moved=True, contrast=2.0)
try:
    check("the hold takes", wc._hold_focus_camera(_params) is True)
    wc._do_fine_focus(SPEC, _params)
    wc._do_fine_focus(SPEC, _params)
    wc._do_fine_focus(SPEC, _params)
    wc._release_focus_camera()
finally:
    _g.finefocus_sweep = _saved_sweep
cam = wc.camera
check("one configure for three sweeps", cam.configures == 1, str(cam.configures))
check("one bin-down and one bin-up", cam.bins == 2, str(cam.bins))
check("one start, one stop", (cam.starts, cam.stops) == (1, 1),
      f"{cam.starts}/{cam.stops}")

# Outside a hold, a lone sweep still sets itself up and cleans up.
wc.camera = CountCam()
_g.finefocus_sweep = lambda **kw: FineFocusResult(
    start_z=kw["centre_z"], best_z=kw["centre_z"], zs=[kw["centre_z"]],
    scores=[1.0], moved=True, contrast=2.0)
try:
    wc._do_fine_focus(SPEC, _params)
finally:
    _g.finefocus_sweep = _saved_sweep
cam = wc.camera
check("a lone sweep still owns its setup",
      (cam.configures, cam.bins, cam.starts, cam.stops) == (1, 2, 1, 1),
      f"{cam.configures}/{cam.bins}/{cam.starts}/{cam.stops}")

print("\n== the history proposal itself ==")
w2 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
run = Path(os.environ["FATHOMSCAN_DATA_DIR"]) / "out" / "scan_20990101_000000" / "area1"
run.mkdir(parents=True, exist_ok=True)
lines = [json.dumps({"tile": "t", "fine_focus_mode": "trust",
                     "actual_x_um": 44835.0, "actual_y_um": 37616.0,
                     "actual_z_um": 22900.0})]
for i in range(12):
    lines.append(json.dumps({"tile": f"r{i}",
                             "fine_focus_mode": "learn" if i == 0 else "verify",
                             "actual_x_um": 44835.0, "actual_y_um": 37616.0,
                             "actual_z_um": 21770.0 + (i % 5)}))
(run / "records.jsonl").write_text("\n".join(lines), encoding="utf-8")
(run / "acquisition.json").write_text(json.dumps({"config": {"objective_mag": w2.obj_mag.value()}}))
w2.out_dir.setText(str(run.parent.parent))
w2.scope = FakeScope(None, x=44835.0, y=37616.0)
hist = w2._recent_verified_focus()
check("seeded from the scan's records.jsonl", hist is not None, str(hist))
check("the median ignores [trust] fields (no sweep ran there)",
      hist is not None and abs(hist["z"] - 21772.0) < 3.0, str(hist))
w2.scope.x, w2.scope.y = 54835.0, 37616.0          # 10 mm away, same holder
mid = w2._recent_verified_focus()
check("10 mm away still proposes, flagged as far",
      mid is not None and mid.get("far") is True, str(mid))
w2.scope.x, w2.scope.y = 9936.0, 14964.0           # 42 mm: the 16:07 geometry
far = w2._recent_verified_focus()
check("42 mm away still proposes (the sweep arbitrates; a wrong slot "
      "just loses it)", far is not None and abs(far["z"] - 21772.0) < 3.0,
      str(far))
w2.scope.x, w2.scope.y = 120000.0, 90000.0         # off the holder entirely
check("beyond the holder's reach there is no proposal",
      w2._recent_verified_focus() is None)

print("\n== a few fields from one bad scan cannot outvote a real scan ==")
# The 16:07 press verbatim: an aborted scan had "learned" 3 fields at the
# poisoned plane 2 mm from the press, and they outvoted 36 good fields 42 mm
# away purely by proximity. Votes now pool, with a floor.
bad = run.parent / "area2"
bad.mkdir(parents=True, exist_ok=True)
bad_lines = [json.dumps({"tile": f"b{i}", "fine_focus_mode": "learn",
                         "actual_x_um": 12256.0, "actual_y_um": 14964.0,
                         "actual_z_um": 22582.4}) for i in range(3)]
(bad / "records.jsonl").write_text("\n".join(bad_lines), encoding="utf-8")
(bad / "acquisition.json").write_text(json.dumps({"config": {"objective_mag": w2.obj_mag.value()}}))
w2._history_seeded = False
w2._focus_history.clear()
w2.scope.x, w2.scope.y = 9936.0, 14964.0
mixed = w2._recent_verified_focus()
check("the median lands on the real scan's plane, not the 3 bad fields "
      "next door", mixed is not None and abs(mixed["z"] - 21772.0) < 3.0,
      str(mixed))
check("with all votes counted", mixed is not None and mixed["n"] == 15,
      str(mixed))

print("\n== and 3 bad fields ALONE propose nothing at all ==")
w2._history_seeded = True
w2._focus_history.clear()
for i in range(3):
    w2._focus_history.append((time.time(), 12256.0, 14964.0, 22582.4, w2._objective_tag()))
check("below the vote floor there is no proposal",
      w2._recent_verified_focus() is None)

old = time.time() - 60 * 3600
os.utime(run / "records.jsonl", (old, old))
os.utime(bad / "records.jsonl", (old, old))
w2._history_seeded = False
w2._focus_history.clear()
w2.scope.x, w2.scope.y = 44835.0, 37616.0
check("and a 60-hour-old scan is too stale to vote",
      w2._recent_verified_focus() is None)

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All auto-focus autonomy checks passed.")
