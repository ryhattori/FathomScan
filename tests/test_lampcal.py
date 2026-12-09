"""lampcal: the per-run lamp refinement, and when it must stay out.

The refinement medians each field's shape over a finished run, so it sees
the lamp only where the specimen fills the frames. A channel whose stain
leaves much of each frame as glass - 568 on the 2026-09-30 slide, a cell lit
in half the fields - measures where its tissue lies instead: its refinement
took that scan's seams from 3.5% to 25% mismatch. So such a channel is left
alone and the log says why, while a channel lit everywhere (385) is refined
exactly as before.

    python tests/test_lampcal.py
"""

import logging
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings and data dir

import numpy as np  # noqa: E402
import tifffile  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))

from fathomscan import lampcal  # noqa: E402
from fathomscan.gui import MainWindow  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


class Grab(logging.Handler):
    """Every log line, to check what the user is told."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


grab = Grab()
logging.getLogger().addHandler(grab)
logging.getLogger().setLevel(logging.INFO)

# A lopsided lamp like the rig's, and a stored reference with one corner 30%
# wrong: local structure, which is what the refinement is there to fix.
H, W = 192, 256
DARK, GLASS = 16.0, 60.0                  # linear camera: dark, bare glass
yy, xx = np.mgrid[0:H, 0:W] / np.array([H, W])[:, None, None]
lamp = 0.45 + 0.8 * np.exp(-((xx - 0.38) / 0.55) ** 2 - ((yy - 0.45) / 0.6) ** 2)
lamp /= lamp.mean()
GY, GX = 29, 40                           # the stored references' own grid
cy, cx = np.mgrid[0:GY, 0:GX] / np.array([GY - 1, GX - 1])[:, None, None]
truth = lampcal._resample(lamp, (GY, GX)).astype(np.float64)
truth /= truth.mean()
defect = 1.0 + 0.30 * np.exp(-(((cx - 0.85) / 0.14) ** 2 + ((cy - 0.2) / 0.18) ** 2))
start = (truth * defect).astype(np.float32)
PEAK = np.unravel_index(np.argmax(defect), defect.shape)


def texture(rng, sigma=5.0):
    t = gaussian_filter(rng.standard_normal((H, W)), sigma)
    return t / t.std()


def covered(rng, n):
    """Tissue lit in every cell of every field, as 385 is."""
    return [DARK + lamp * 2500 * (1 + 0.15 * texture(rng)) for _ in range(n)]


def sparse(rng, n):
    """A stain in blobs over 20-80% of each field, glass elsewhere, as 568."""
    out = []
    for _ in range(n):
        blob = texture(rng, 14)
        keep = blob > np.quantile(blob, 1 - rng.uniform(0.2, 0.8))
        out.append(DARK + lamp * np.where(keep, 1200 * (1 + 0.3 * texture(rng)), GLASS))
    return out


def save_run(folder, frames, ch):
    for i, f in enumerate(frames):
        tifffile.imwrite(str(Path(folder) / f"r{i // 10:03d}_c{i % 10:03d}_ch{ch}.tif"),
                         np.clip(f, 0, 65535).astype(np.uint16))


def refine(frames, label="", gate=True):
    """refine_from_frames on these frames, saved as a run's tiles."""
    keep = lampcal.MIN_COVERAGE
    if not gate:
        lampcal.MIN_COVERAGE = 0.0
    try:
        with tempfile.TemporaryDirectory() as d:
            save_run(d, frames, "1")
            return lampcal.refine_from_frames(sorted(Path(d).glob("*.tif")), start,
                                              label=label)
    finally:
        lampcal.MIN_COVERAGE = keep


def error(ref):
    """Rms error against the true lamp, %, less its best-fit plane: the
    refinement divides its own plane out on purpose, so the rest is its job."""
    e = np.log(ref / ref.mean()) - np.log(truth)
    basis = np.stack([np.ones(e.size), cy.ravel(), cx.ravel()], 1)
    coef, *_ = np.linalg.lstsq(basis, e.ravel(), rcond=None)
    return float(100 * (e.ravel() - basis @ coef).std())


def corner(ref):
    """The reference over the truth at the corner the stored one got wrong."""
    return float((ref / ref.mean())[PEAK] / truth[PEAK])


def refusals():
    return [line for line in grab.lines if "not refined" in line]


print("== a channel lit in every field is refined, exactly as before ==")
cov = covered(np.random.default_rng(7), 64)
got = refine(cov, "385 nm")
check("it is refined", got is not None)
check("the corner the stored reference had 28% wrong comes back within 5%",
      got is not None and abs(corner(got[0]) - 1) < 0.05,
      f"{corner(start):.3f} -> {corner(got[0]):.3f}" if got else "")
check("and the error it is there to fix falls",
      got is not None and error(got[0]) < error(start),
      f"{error(start):.1f}% -> {error(got[0]):.1f}%" if got else "")
ungated = refine(cov, gate=False)
check("the coverage test changes nothing when it passes",
      got is not None and ungated is not None and np.array_equal(got[0], ungated[0])
      and got[1:] == ungated[1:])
check("and logs nothing", not refusals(), str(refusals()))

print("\n== bare-glass fields beyond the section do not count against it ==")
glassy = refine(cov + [DARK + lamp * GLASS] * 40)
check("still refined, and identically - an all-glass field adds nothing",
      glassy is not None and got is not None and np.array_equal(glassy[0], got[0]))

print("\n== a minority of partial fields - a tissue edge - does not stop it ==")
edge = list(cov)
part = sparse(np.random.default_rng(70), len(edge))
for k in range(0, len(edge), 7):
    edge[k] = part[k]
check("refined with one field in seven partly glass", refine(edge) is not None)

print("\n== a sparse channel is left alone, and the log says why ==")
grab.lines.clear()
thin = sparse(np.random.default_rng(8), 64)
check("not refined", refine(thin, "568 nm") is None)
said = refusals()
check("one line says so, naming the channel", len(said) == 1 and "568 nm" in said[0],
      str(said))
check("with the coverage it found and the coverage it needs",
      len(said) == 1 and "of the 64 field(s) holding specimen" in said[0]
      and "80% needed" in said[0], str(said))

print("\n== ...because refined, it would have been made worse ==")
forced = refine(thin, gate=False)
check("forced through, the refinement moves the reference away from the lamp",
      forced is not None and error(forced[0]) > 2 * error(start),
      f"{error(start):.1f}% -> {error(forced[0]):.1f}%" if forced else "refused")

print("\n== part of the frame that is never lit counts, even when the rest is ==")
# A dim corner below LIT_COUNTS in every field: the cells at its edge are lit
# only where the tissue happens to be bright, and their median is biased.
grab.lines.clear()
dim = [np.where(lamp < 0.8, np.minimum(f, 500.0), f) for f in cov]
check("refused with a sixth of the frame never lit", refine(dim, "385 nm") is None)
check("and says so", any("385 nm" in line for line in refusals()), str(refusals()))

print("\n== after a scan, the window refines 385 and leaves 568 alone ==")
app = QApplication.instance() or QApplication([])
w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w._run_async = lambda fn, done, *a: done("", fn(*a))      # on this thread
tag = w._objective_tag()
refs = {ch: w.flat_reference_path(ch, tag) for ch in ("385", "568")}
for p in refs.values():
    np.save(str(p), start)
before = {ch: p.read_bytes() for ch, p in refs.items()}
grab.lines.clear()
with tempfile.TemporaryDirectory() as run:
    save_run(run, cov, "385")
    save_run(run, thin, "568")
    w._auto_refine_flat(run)
kept = {ch: p.with_name(p.name + ".previous") for ch, p in refs.items()}
check("385's reference is refined", refs["385"].read_bytes() != before["385"])
check("with the one it replaced kept as .previous",
      kept["385"].exists() and kept["385"].read_bytes() == before["385"])
check("568's reference is untouched", refs["568"].read_bytes() == before["568"])
check("and nothing was set aside for it", not kept["568"].exists())
check("the log names 568 as not refined",
      any("568 nm" in line for line in refusals()), str(refusals()))
check("and 385 as refined",
      any(line.startswith("flat refined from this run: 385 nm") for line in grab.lines))

print("\n== a full-resolution reference stays smooth through the refinement ==")
# Uniform-slide profiles are stored at the camera's own resolution
# (2026-10-02). The refinement measures its correction on GRID cells - 4 px
# here, 32 px on the rig. Grown to the reference by nearest neighbor and
# smoothed over 1.5 of the REFERENCE's cells - 1.5 px - it left a step at every
# cell edge in the stored file: 2.2% between neighboring pixels here, where
# the lamp itself changes by at most 0.7%.


def steps(ref):
    """The largest change between neighboring pixels, %."""
    lg = np.log(np.asarray(ref, np.float64))
    return 100 * max(np.abs(np.diff(lg, axis=0)).max(), np.abs(np.diff(lg, axis=1)).max())


full = lampcal.grow(start, (H, W))
np.save(str(refs["385"]), full)
with tempfile.TemporaryDirectory() as run:
    save_run(run, cov, "385")
    w._auto_refine_flat(run)
after = np.load(str(refs["385"]))
fine_truth = lamp / lamp.mean()
check("it is refined, and kept at full resolution", after.shape == (H, W), str(after.shape))
check("without a step at each correction cell",
      steps(after) < 1.5, f"{steps(after):.2f}% between neighboring pixels")
check("and the corner the stored reference had 28% wrong comes back within 5%",
      abs(float((after / after.mean())[PEAK[0] * H // GY, PEAK[1] * W // GX]
                / fine_truth[PEAK[0] * H // GY, PEAK[1] * W // GX]) - 1) < 0.05)

print("\n== a reference measured on a uniform slide is not refined from a run ==")
# A run measures the lamp only through its specimen. On 2026-10-02 it "found"
# a 14.7% residual in a uniform-slide 385 nm reference, and the refined one
# made two later scans' row seams worse (1.00 -> 0.97 of the fields beside them).
np.save(str(refs["385"]), full)
w._note_flat_reference_source(refs["385"], w.UNIFORM_SLIDE, "test")
check("the note is written beside it",
      w.flat_reference_source(refs["385"]).get("source") == w.UNIFORM_SLIDE)
before = refs["385"].read_bytes()
grab.lines.clear()
with tempfile.TemporaryDirectory() as run:
    save_run(run, cov, "385")
    w._auto_refine_flat(run)
check("left exactly as measured", refs["385"].read_bytes() == before)
check("and the log says why",
      any("385 nm" in line and "uniform slide" in line for line in refusals()), str(refusals()))
w._refresh_flat_ref_status()
check("the status says where it came from", "uniform slide" in w.lbl_flat_ref.text(),
      w.lbl_flat_ref.text())
w._clear_flat_reference()
check("Forget removes the note with the reference",
      not refs["385"].exists() and not refs["385"].with_suffix(".json").exists())
w.close()

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All lampcal checks passed.")
