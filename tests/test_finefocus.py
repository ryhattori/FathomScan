"""Image-based fine focus must find the sharpest height - and know when not to.

The HL04 places the coverslip; the tissue underneath it sits at a depth that
varies with the mounting medium, which is how the 2026-08-17 scan locked on all
67 fields and still produced visibly soft images. This search runs on synthetic
fields whose true best height is known, so the answer can be checked rather
than eyeballed.

    python tests/test_finefocus.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from synthetic import blurred_field  # noqa: E402
from fathomscan.finefocus import parabolic_peak, sharpness, sweep  # noqa: E402

FAILURES = []
rng = np.random.default_rng(20260817)


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


class FakeStage:
    def __init__(self, z=0.0, best_z=0.0, **kw):
        self.z = z
        self.best_z = best_z
        self.kw = kw
        self.visited = []

    def move(self, z):
        self.z = float(z)
        self.visited.append(self.z)

    def grab(self):
        return blurred_field(self.z, self.best_z, **self.kw)


print("== sharpness ranks blur correctly ==")
sharp = sharpness(blurred_field(0.0, 0.0))
soft = sharpness(blurred_field(30.0, 0.0))
softer = sharpness(blurred_field(60.0, 0.0))
check("in focus beats 30 um out", sharp > soft, f"{sharp:.4f} vs {soft:.4f}")
check("30 um out beats 60 um out", soft > softer, f"{soft:.4f} vs {softer:.4f}")
check("an empty frame scores 0", sharpness(np.zeros((64, 64), np.uint16)) == 0.0)
try:
    sharpness(np.zeros((4, 4, 3), np.uint16))
    check("a non-2D frame is rejected", False, "no error raised")
except ValueError:
    check("a non-2D frame is rejected", True)

print("\n== brightness does not masquerade as focus ==")
bright = blurred_field(0.0, 0.0).astype(np.float32) * 3.0
check("tripling brightness barely changes the score",
      abs(sharpness(bright) - sharp) / sharp < 0.10,
      f"{sharpness(bright):.4f} vs {sharp:.4f}")

print("\n== the sweep finds a known best height ==")
for true_offset in (-20.0, -7.0, 0.0, 11.0, 22.0):
    stage = FakeStage(z=1000.0, best_z=1000.0 + true_offset, seed=3)
    res = sweep(stage.move, stage.grab, centre_z=1000.0, span_um=60.0, steps=9,
                settle_s=0.0)
    err = res.best_z - (1000.0 + true_offset)
    check(f"offset {true_offset:+.0f} um found within 4 um",
          res.moved and abs(err) < 4.0,
          f"landed {res.best_z - 1000.0:+.1f} um, error {err:+.1f}")

print("\n== it leaves the stage where it decided ==")
stage = FakeStage(z=500.0, best_z=515.0, seed=5)
res = sweep(stage.move, stage.grab, centre_z=500.0, span_um=60.0, steps=9, settle_s=0.0)
check("the final move is to the reported height", abs(stage.z - res.best_z) < 1e-9,
      f"stage at {stage.z:.2f}, reported {res.best_z:.2f}")
check("shift_um reports the correction", abs(res.shift_um - (res.best_z - 500.0)) < 1e-9)

print("\n== a small piece of tissue in a corner still gets focused ==")
# The failure this guards: scored over the whole field (or its center), a
# small piece of tissue is outvoted by the empty glass around it, the score
# barely moves through the sweep, and the search either declines or lands on
# whatever debris happened to be sharpest. Only the specimen may vote.
from fathomscan.finefocus import GRID, specimen_mask  # noqa: E402


class SparseStage(FakeStage):
    """Glass everywhere but one corner: tissue in ~6% of the field, and a
    speck of debris in the middle whose best focus is 30 um AWAY from the
    tissue's, to tempt a whole-field score onto the wrong answer."""

    def grab(self):
        r = np.random.default_rng(int(abs(self.z) * 1000) % 100000)
        field = 300.0 + r.normal(0, 4.0, (256, 256))               # glass + noise
        tissue = blurred_field(self.z, self.best_z, size=64, seed=8, contrast=1.0)
        field[192:256, 0:64] = tissue[:64, :64]                   # bottom-left corner
        speck = blurred_field(self.z, self.best_z + 30.0, size=24, seed=9,
                              contrast=0.6)
        field[116:140, 116:140] = speck[:24, :24]                 # dead center
        return np.clip(field, 0, 65535).astype(np.uint16)


sparse = SparseStage(z=500.0, best_z=515.0)
one = sparse.grab()
mask = specimen_mask(one)
check("the mask finds the tissue's corner",
      mask[GRID - 1, 0], f"corner block excluded; mask sum {mask.sum()}")
check("and does not call the empty glass specimen",
      mask.sum() <= GRID * GRID * 0.35, f"{mask.sum()} of {GRID * GRID} blocks")

res = sweep(sparse.move, sparse.grab, centre_z=500.0, span_um=80.0, steps=9,
            settle_s=0.0)
check("it moves", res.moved, res.detail)
check("to the tissue, not the debris",
      abs(res.best_z - 515.0) < 4.0,
      f"landed {res.best_z:.1f}: tissue at 515.0, debris at 545.0")

print("\n== dense uniform tissue is all specimen, not mostly glass ==")
# scan_20260819_110053: a striatum - dense, even, bright (block contrast 0.13
# at 12,700 counts) - with one blown-out blob. The purely relative mask kept
# only the blob's 15 blocks, which sit at a different height from the rest,
# so the sweep measured a flat curve there and declined; the whole column came
# out soft. Tissue at double-digit-percent contrast is tissue regardless of
# what the brightest blocks are doing.
from fathomscan.finefocus import GLASS_CONTRAST  # noqa: E402

dense = blurred_field(0.0, 0.0, size=256, seed=5, contrast=1.0).astype(np.float32)
# Block contrast ~0.13 at ~9000 counts, as the real striatum measured.
dense = 9000.0 + (dense - dense.mean()) * (0.13 * 9000.0 / max(dense.std(), 1.0))
blob = blurred_field(0.0, 0.0, size=64, seed=6, contrast=3.0).astype(np.float32)
dense[0:64, 96:160] = 9000.0 + (blob[:64, :64] - blob.mean()) * (0.6 * 9000.0 / max(blob.std(), 1.0))
mask = specimen_mask(np.clip(dense, 0, 65535).astype(np.uint16))
check("the even tissue is kept, not only the hot patch",
      mask.sum() >= GRID * GRID * 0.8, f"{mask.sum()} of {GRID * GRID} blocks kept")
check("the glass floor is an absolute number, not just relative",
      0.03 < GLASS_CONTRAST < 0.10, str(GLASS_CONTRAST))
# And genuinely empty glass still reads as empty next to a bright corner.
glass = 300.0 + np.random.default_rng(3).normal(0, 4.0, (256, 256))
glass[192:256, 0:64] = blurred_field(0.0, 0.0, size=64, seed=8)[:64, :64]
mask = specimen_mask(np.clip(glass, 0, 65535).astype(np.uint16))
check("glass around a tissue corner is still excluded",
      mask.sum() <= GRID * GRID * 0.35, f"{mask.sum()} of {GRID * GRID}")

print("\n== a field with nothing to focus on is left alone ==")


class FlatStage(FakeStage):
    """Bare glass: no structure, so the sharpness curve is noise."""

    def grab(self):
        return np.full((256, 256), 300, np.uint16) + \
            rng.integers(0, 3, (256, 256)).astype(np.uint16)


flat = FlatStage(z=800.0)
res = sweep(flat.move, flat.grab, centre_z=800.0, span_um=60.0, steps=7, settle_s=0.0)
check("it refuses to move", not res.moved, res.detail)
check("and returns the stage to where it started", abs(flat.z - 800.0) < 1e-9,
      f"{flat.z:.2f}")
# On pure noise the argmax lands anywhere, including an edge, and the message
# then (rightly) suggests the focus may lie outside the sweep. Either verdict
# is honest; what matters is that it explains itself and did not move.
check("the reason is reported",
      "nothing to focus on" in res.detail or "wider span" in res.detail, res.detail)

print("\n== a peak at the edge of the sweep is flagged ==")
stage = FakeStage(z=0.0, best_z=80.0, seed=7)       # far outside a 40 um sweep
res = sweep(stage.move, stage.grab, centre_z=0.0, span_um=40.0, steps=7, settle_s=0.0)
check("at_edge is set", res.at_edge, f"best {res.best_z:+.1f}")
check("the message says to widen the sweep", "wider span" in res.detail, res.detail)

print("\n== travel limits are respected ==")
stage = FakeStage(z=100.0, best_z=100.0, seed=9)
res = sweep(stage.move, stage.grab, centre_z=100.0, span_um=60.0, steps=9,
            settle_s=0.0, limits=(90.0, 110.0))
check("no step outside the limits", all(90.0 <= z <= 110.0 for z in stage.visited),
      f"{min(stage.visited):.1f} - {max(stage.visited):.1f}")

stage = FakeStage(z=100.0, best_z=100.0, seed=9)
res = sweep(stage.move, stage.grab, centre_z=100.0, span_um=60.0, steps=9,
            settle_s=0.0, limits=(99.0, 101.0))
check("a sweep that cannot fit reports so, without moving",
      not res.moved and "travel" in res.detail, res.detail)

print("\n== bad arguments are rejected ==")
for label, kw in (("fewer than 3 steps", {"steps": 2}),
                  ("a zero span", {"span_um": 0.0}),
                  ("a negative span", {"span_um": -10.0})):
    try:
        sweep(lambda z: None, lambda: None, centre_z=0.0, settle_s=0.0, **kw)
        check(label + " is rejected", False, "no error raised")
    except ValueError:
        check(label + " is rejected", True)

print("\n== the parabolic fit beats the coarse grid ==")
zs = [0.0, 10.0, 20.0, 30.0, 40.0]
scores = [0.1, 0.5, 0.9, 0.6, 0.2]
peak = parabolic_peak(zs, scores, 2)
check("the peak lands between samples", 20.0 < peak < 25.0, f"{peak:.2f}")
check("an edge index falls back to that sample", parabolic_peak(zs, scores, 0) == 0.0)
check("a flat triple falls back to the sample",
      parabolic_peak([0.0, 1.0, 2.0], [0.5, 0.5, 0.5], 1) == 1.0)

print("\n== an abort stops the sweep ==")
stage = FakeStage(z=0.0, best_z=0.0, seed=11)
calls = {"n": 0}


def abort_after_two():
    calls["n"] += 1
    return calls["n"] > 2


res = sweep(stage.move, stage.grab, centre_z=0.0, span_um=60.0, steps=9,
            settle_s=0.0, should_abort=abort_after_two)
check("it stops early without raising", len(res.scores) <= 3, f"{len(res.scores)} frames")

print("\n== dropped frames do not break it ==")


class DroppingStage(FakeStage):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.n = 0

    def grab(self):
        self.n += 1
        return None if self.n % 3 == 0 else super().grab()


drop = DroppingStage(z=200.0, best_z=205.0, seed=13)
res = sweep(drop.move, drop.grab, centre_z=200.0, span_um=60.0, steps=11, settle_s=0.0)
check("it still finds the peak", res.moved and abs(res.best_z - 205.0) < 6.0,
      f"{res.best_z:.1f}, {res.detail}")

print("\n== the curve renders for the log ==")
lines = res.curve()
check("one line per measurement plus a summary", len(lines) == len(res.scores) + 1,
      f"{len(lines)} lines, {len(res.scores)} scores")
check("the sharpest sample is marked", sum("<- best" in ln for ln in lines) == 1)
check("the interpolated peak is reported",
      any("interpolated peak" in ln for ln in lines), str(lines[-1]))
print("\n".join(lines))

print("\n== a gap between sections costs two frames, not five ==")
# Whole-slide runs cross empty glass between brain sections. A lazy verify
# there used to pay its three opening frames and then up to two EXTENSIONS -
# chasing the largest noise sample past the window's edge - before declaring
# the field empty. Verify sweeps are centered on a prediction, so two
# specimen-free frames AT the predicted height are a gap, decided cheaply.
from fathomscan.finefocus import sweep_lazy  # noqa: E402


class GlassRig:
    """Every frame is empty glass, whatever the height."""

    def __init__(self):
        self.z = 0.0
        self.grabs = 0
        self.rng = np.random.default_rng(7)

    def move(self, z):
        self.z = float(z)

    def grab(self):
        self.grabs += 1
        return (300.0 + self.rng.normal(0, 4.0, (128, 128))).astype(np.float32)


rig = GlassRig()
res = sweep_lazy(move=rig.move, grab=rig.grab, centre_z=100.0,
                 settle_s=0.0, early_empty=True)
check("declared empty", res.empty, res.detail)
check("after exactly two frames", rig.grabs == 2, str(rig.grabs))
check("and focus returned to the prediction", rig.z == 100.0, str(rig.z))

# Without the flag (learn-style callers) the full opening trio still runs,
# but the extensions no longer chase noise on a field with no specimen.
rig2 = GlassRig()
res2 = sweep_lazy(move=rig2.move, grab=rig2.grab, centre_z=100.0,
                  settle_s=0.0)
check("without the flag it is still declared empty", res2.empty, res2.detail)
check("in three frames - extensions do not chase noise on blank glass",
      rig2.grabs == 3, str(rig2.grabs))


class TissueRig(GlassRig):
    """Real tissue, in focus near z=100."""

    def grab(self):
        self.grabs += 1
        return blurred_field(self.z, 100.0, size=128, seed=3)


rig3 = TissueRig()
res3 = sweep_lazy(move=rig3.move, grab=rig3.grab, centre_z=100.0,
                  settle_s=0.0, early_empty=True)
check("real tissue is never early-emptied", not res3.empty, res3.detail)
check("and the sweep ran its full course", rig3.grabs >= 3, str(rig3.grabs))

print("\n== a tissue edge: dim blocks with a faint layer of their own do not outvote the section ==")
# 2026-09-30, a brain slide: at a fifth of the fields FathomScan settled
# 20-40 um off, the same height every run. Most masked blocks there were dim
# (3,700-4,600 counts against 6,000-14,000 for the section) and their energy
# peaked ~33 um away, in faint structure of another layer; scored per block
# and by the median block, the dim majority decided. Saved frames showed the
# section sharp only where every standard focus measure agreed.
from synthetic import gaussian_blur  # noqa: E402
from fathomscan.finefocus import _blocks, _gradient_energy, sweep_mask  # noqa: E402


def texture(z, best, seed, size=256, sigma_per_um=0.06):
    """Unit-variance speckle in focus, blurred in proportion to defocus -
    blurred_field without its clip at zero, so it can sit on any level."""
    r = np.random.default_rng(seed)
    base = gaussian_blur(r.random((size, size)).astype(np.float32), 1.2)
    base = (base - base.mean()) / (base.std() + 1e-9)
    return gaussian_blur(base, abs(z - best) * sigma_per_um)[:size, :size]


class EdgeStage(FakeStage):
    """The section in 3 of 8 block columns, bright and sharp at best_z; the
    rest dim, with faint texture of its own sharp 33 um away."""

    def grab(self):
        field = 4000.0 + 900.0 * texture(self.z, self.best_z + 33.0, 12)
        field[:, :96] = 12000.0 + 3000.0 * texture(self.z, self.best_z, 11)[:, :96]
        r = np.random.default_rng(int(abs(self.z) * 100) % 100000)
        return np.clip(field + r.normal(0, 30.0, field.shape), 0, 65535).astype(np.uint16)


def median_score(frame, mask):
    """The pre-2026-09-30 score: each block normalised by its own brightness,
    the field scored by the median block."""
    a = frame.astype(np.float32)
    eb = _blocks(_gradient_energy(a)).mean(axis=(2, 3))
    mb = _blocks(a).mean(axis=(2, 3))
    den = np.maximum(mb, max(float(a.mean()) * 0.5, 1.0))
    sel = mask & (mb > 0)
    return float(np.median(eb[sel] / den[sel] ** 2))


edge = EdgeStage(z=0.0, best_z=0.0)
zs_e = np.arange(-30.0, 61.0, 3.0)
frames_e = []
for z in zs_e:
    edge.z = float(z)
    frames_e.append(edge.grab())
mask_e = specimen_mask(frames_e[list(zs_e).index(0.0)])
check("the dim blocks pass as specimen, as they did on the slide",
      mask_e.sum() >= GRID * GRID * 0.9, f"{mask_e.sum()} of {GRID * GRID}")
old_peak = zs_e[int(np.argmax([median_score(f, mask_e) for f in frames_e]))]
check("the old median score is fooled by the dim layer (what this guards)",
      old_peak > 20.0, f"old peak {old_peak:+.0f} um")
new_peak = zs_e[int(np.argmax([sharpness(f, mask=mask_e) for f in frames_e]))]
check("the score peaks on the section", abs(new_peak) <= 4.0, f"peak {new_peak:+.0f} um")
for start in (0.0, 30.0):
    edge = EdgeStage(z=start, best_z=0.0)
    res = sweep(edge.move, edge.grab, centre_z=start, span_um=120.0, steps=9, settle_s=0.0)
    check(f"a full sweep from {start:+.0f} um lands on the section",
          res.moved and abs(res.best_z) < 4.0, f"{res.best_z:+.1f} um: {res.detail}")
edge = EdgeStage(z=8.0, best_z=0.0)
res = sweep_lazy(edge.move, edge.grab, centre_z=8.0, step_um=15.0, settle_s=0.0, lead_s=0.0)
check("so does a verify sweep from a prediction 8 um off",
      res.moved and abs(res.best_z) < 4.0, f"{res.best_z:+.1f} um: {res.detail}")

print("\n== one bright block at another depth cannot decide the field ==")
# Why the median existed: pooled, a fiber or a reflection holding most of a
# field's gradient energy would pull focus to its own depth. sweep_mask sets
# such a block aside on the frame it chooses the mask on.


class FibreStage(FakeStage):
    """Even tissue sharp at best_z, and in one block a feature far brighter
    than the section, sharp 30 um away."""

    def __init__(self, *a, amp=20000.0, **k):
        super().__init__(*a, **k)
        self.amp = amp

    def grab(self):
        field = 6000.0 + 900.0 * texture(self.z, self.best_z, 21)
        field[96:128, 128:160] = 6000.0 + self.amp * texture(self.z, self.best_z + 30.0, 22, size=32)
        r = np.random.default_rng(int(abs(self.z) * 100) % 100000)
        return np.clip(field + r.normal(0, 30.0, field.shape), 0, 65535).astype(np.uint16)


fib = FibreStage(z=0.0, best_z=0.0, amp=20000.0)
zs_f = np.linspace(-60.0, 60.0, 9)
frames_f = []
for z in zs_f:
    fib.z = float(z)
    frames_f.append(fib.grab())
plain = specimen_mask(frames_f[4])
unguarded = zs_f[int(np.argmax([sharpness(f, mask=plain) for f in frames_f]))]
check("unguarded, the bright block would win (what the guard is for)",
      unguarded > 20.0, f"{unguarded:+.0f} um")
for amp in (20000.0, 40000.0):
    fib = FibreStage(z=0.0, best_z=0.0, amp=amp)
    res = sweep(fib.move, fib.grab, centre_z=0.0, span_um=120.0, steps=9, settle_s=0.0)
    check(f"with the guard the sweep stays on the tissue (feature x{amp / 900:.0f})",
          res.moved and abs(res.best_z) < 4.0, f"{res.best_z:+.1f} um: {res.detail}")
from fathomscan.finefocus import _reduce, _score_tables  # noqa: E402
even = _reduce(EdgeStage(z=0.0, best_z=0.0).grab())
check("a section's own blocks are never set aside",
      sweep_mask(even, _score_tables(even)).sum() == specimen_mask(even).sum())

print("\n== grab_then: the next known height is sent during the readout ==")
# The frame is the one at the height the axis stood at WHEN IT WAS EXPOSED;
# grab_then then sends the axis on, as the acquisition's lamp-off hook does.


class OverlapStage(FakeStage):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.sent = []                                  # move_nowait calls, in order
        self.then_sent = []                             # heights sent from inside a grab

    def move_nowait(self, z):
        self.sent.append(float(z))
        self.z = float(z)
        self.visited.append(self.z)

    def grab_then(self, z):
        frame = self.grab()
        self.then_sent.append(float(z))
        self.move_nowait(z)
        return frame


for label, run in (
        ("lazy", lambda st, gt: sweep_lazy(st.move, st.grab, centre_z=100.0, step_um=6.0,
                                           max_extensions=4, settle_s=0.0, lead_s=0.0,
                                           move_nowait=st.move_nowait, grab_then=gt)),
        ("full", lambda st, gt: sweep(st.move, st.grab, centre_z=100.0, span_um=60.0, steps=9,
                                      settle_s=0.0, lead_s=0.0, move_nowait=st.move_nowait,
                                      grab_then=gt))):
    for true_z in (92.0, 100.0, 109.0):
        plain = OverlapStage(z=100.0, best_z=true_z, seed=4)
        over = OverlapStage(z=100.0, best_z=true_z, seed=4)
        r0 = run(plain, None)
        r1 = run(over, over.grab_then)
        check(f"{label}, peak at {true_z:g}: the same answer with the overlap",
              abs(r0.best_z - r1.best_z) < 1e-9 and r0.zs == r1.zs,
              f"{r0.best_z:.2f} vs {r1.best_z:.2f}; {r0.zs} vs {r1.zs}")
        during = over.sent[:-1] if over.sent and abs(over.sent[-1] - r1.best_z) < 1e-9 else over.sent
        check(f"{label}, peak at {true_z:g}: no height moved to twice (the move to the answer aside)",
              len(during) == len(set(during)), str(over.sent))
        check(f"{label}, peak at {true_z:g}: the known heights went out from the readout",
              len(over.then_sent) >= (2 if label == "lazy" else len(r1.zs) - 1), str(over.then_sent))

print("\n== the compiled focus score is np.gradient to the bit ==")
import fathomscan.finefocus as _ff  # noqa: E402

if _ff._compiled_energy() is None:
    print("  (numba not installed - the numpy path is the only one)")
else:
    krng = np.random.default_rng(12)
    for shape in ((750, 1024), (1500, 2048), (2, 2), (3, 7), (31, 2)):
        a = (krng.random(shape) * 20000 + 500).astype(np.float32)
        gy, gx = np.gradient(a)
        want = gx * gx + gy * gy
        got = _ff._gradient_energy(a)
        check(f"gradient energy {shape} bit-identical", np.array_equal(want.view(np.uint32), got.view(np.uint32)))
    frame = blurred_field(3.0, 0.0, seed=7)
    reduced = _ff._reduce(frame)
    with_kernel = _ff._score_tables(reduced)
    saved, _ff._energy_kernel, _ff._energy_failed = _ff._energy_kernel, None, True
    try:
        numpy_only = _ff._score_tables(reduced)
    finally:
        _ff._energy_kernel, _ff._energy_failed = saved, False
    check("the score tables are identical with and without it",
          all(np.array_equal(x, y) for x, y in zip(with_kernel[:2], numpy_only[:2]))
          and with_kernel[2] == numpy_only[2])

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All fine focus checks passed.")
