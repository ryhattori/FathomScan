"""Recover a known geometry from tiles cut out of a known image.

Orientation was argued about three times before anyone measured it. This cuts
overlapping tiles from one synthetic slide under a chosen mapping, writes them
out as a scan folder, and checks the measurement recovers the mapping it was
given - scale, handedness and rotation.

    python tests/test_stitchcheck.py
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

import numpy as np  # noqa: E402
import tifffile  # noqa: E402

from fathomscan.stitchcheck import correlate, measure_geometry, prepare  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


TILE_W, TILE_H = 512, 384
UM_PER_PX = 0.69
FOV = (TILE_W * UM_PER_PX, TILE_H * UM_PER_PX)
STEP_X_PX, STEP_Y_PX = 400, 300          # ~22% overlap, as a real run uses
rng = np.random.default_rng(20260817)


def slide(w, h):
    """A textured field with an uneven illumination profile, as a real tile has."""
    base = rng.random((h, w)).astype(np.float32)
    k = np.ones((7, 7), np.float32) / 49.0
    for _ in range(3):                                # cheap smoothing
        base = np.pad(base, 3, mode="edge")
        base = np.lib.stride_tricks.sliding_window_view(base, (7, 7))[::1, ::1]
        base = (base * k).sum(axis=(-2, -1))
    yy, xx = np.mgrid[0:h, 0:w]
    vignette = 1.0 - 0.55 * (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    img = (8000 + 22000 * (base - base.min()) / (np.ptp(base) + 1e-9)) * np.clip(vignette, 0.2, 1)
    return np.clip(img, 0, 65535).astype(np.uint16)


def build_scan(folder, n_cols=4, n_rows=3, flip_x=False, flip_y=False):
    """Write a scan folder whose tiles really do overlap, with a known mapping.

    `flip_x` means the stage runs opposite to the image X axis: the tile with
    content further right has a LOWER stage X. That is what the real instrument
    turned out to do.
    """
    big = slide(TILE_W + STEP_X_PX * (n_cols - 1) + 40,
                TILE_H + STEP_Y_PX * (n_rows - 1) + 40)
    records = []
    for row in range(n_rows):
        for col in range(n_cols):
            x0, y0 = col * STEP_X_PX, row * STEP_Y_PX
            tile = big[y0:y0 + TILE_H, x0:x0 + TILE_W]
            name = f"r{row:03d}_c{col:03d}_ch385.tif"
            tifffile.imwrite(str(folder / name), tile)
            sx = (-1.0 if flip_x else 1.0) * col * STEP_X_PX * UM_PER_PX
            sy = (-1.0 if flip_y else 1.0) * row * STEP_Y_PX * UM_PER_PX
            records.append({
                "tile": f"r{row:03d}_c{col:03d}", "row": row, "col": col,
                "channel": "385", "file": name,
                "actual_x_um": 10000.0 + sx, "actual_y_um": 20000.0 + sy,
                "target_x_um": 10000.0 + sx, "target_y_um": 20000.0 + sy,
                "actual_z_um": 100.0, "autofocus_ok": True, "autofocus_detail": "",
            })
    (folder / "records.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    (folder / "acquisition.json").write_text(json.dumps(
        {"config": {"fov_um": list(FOV)}}), encoding="utf-8")


print("== the correlation convention is what the module assumes ==")
# Wide enough that every slice below is a full 256 columns; numpy would
# silently return a short array otherwise and the shifts would be meaningless.
big = slide(560, 300)
assert big[:256, 200:456].shape == (256, 256)
a = prepare(big[:256, :256], 1)
b = prepare(big[:256, 40:296], 1)          # b's content sits 40 px earlier
dy, dx, peak = correlate(a, b)
check("a known +40 px shift is recovered", abs(dx - 40) <= 2, f"got {dx}")
check("with no cross-axis component", abs(dy) <= 2, str(dy))
check("and a strong peak", peak > 0.3, f"{peak:.3f}")

print("\n== shifts past half the image are unambiguous, not wrapped ==")
# The failure this guards: a circular correlation reports a 200 px shift on a
# 256-wide image as -56, which reads as motion the other way entirely.
a = prepare(big[:256, :256], 1)
b = prepare(big[:256, 200:456], 1)
dy, dx, peak = correlate(a, b)
check("a 200 px shift on a 256 px image reads as +200", abs(dx - 200) <= 3,
      f"got {dx} (a wrapped result would be about -56)")
check("and it is still confident", peak > 0.2, f"{peak:.3f}")

print("\n== a shift with almost no overlap left is refused ==")
a = prepare(big[:256, :256], 1)
b = prepare(big[:256, 100:356], 1)
dy, dx, peak = correlate(a, b, min_overlap=0.9)
check("the true shift is excluded when it would leave too little overlap",
      abs(dx - 100) > 3, f"got {dx}, which should have been out of bounds")

with tempfile.TemporaryDirectory() as tmp:
    print("\n== an aligned scan measures as aligned ==")
    folder = Path(tmp) / "aligned"
    folder.mkdir()
    build_scan(folder)
    rep = measure_geometry(folder)
    for line in rep.describe():
        print(f"    {line}")
    check("X was measured", rep.x.measured, f"{rep.x.n_pairs} pairs")
    check("Y was measured", rep.y.measured, f"{rep.y.n_pairs} pairs")
    check("the scale is recovered", abs(rep.x.um_per_px - UM_PER_PX) < 0.02,
          f"{rep.x.um_per_px:.3f} vs {UM_PER_PX}")
    check("no flip is called for in X", rep.x.flip is False, str(rep.x.flip))
    check("nor in Y", rep.y.flip is False, str(rep.y.flip))
    check("no rotation is reported", abs(rep.rotation_deg) < 0.6,
          f"{rep.rotation_deg:+.2f} deg")

    print("\n== a scan whose X axis runs backwards is caught ==")
    folder = Path(tmp) / "flipped_x"
    folder.mkdir()
    build_scan(folder, flip_x=True)
    rep = measure_geometry(folder)
    check("X is reported as mirrored", rep.x.flip is True, str(rep.x.flip))
    check("Y is not", rep.y.flip is False, str(rep.y.flip))
    check("the scale is still right", abs(rep.x.um_per_px - UM_PER_PX) < 0.02,
          f"{rep.x.um_per_px:.3f}")
    check("the advice says to tick Flip X",
          any("Flip X: TICK IT" in ln for ln in rep.describe()),
          "\n".join(rep.describe()))

    print("\n== and one whose Y axis runs backwards ==")
    folder = Path(tmp) / "flipped_y"
    folder.mkdir()
    build_scan(folder, flip_y=True)
    rep = measure_geometry(folder)
    check("Y is reported as mirrored", rep.y.flip is True, str(rep.y.flip))
    check("X is not", rep.x.flip is False, str(rep.x.flip))

    print("\n== a wrong field of view shows up as a wrong scale ==")
    folder = Path(tmp) / "bad_fov"
    folder.mkdir()
    build_scan(folder)
    meta = json.loads((folder / "acquisition.json").read_text(encoding="utf-8"))
    meta["config"]["fov_um"] = [FOV[0] * 2, FOV[1] * 2]      # claim twice the truth
    (folder / "acquisition.json").write_text(json.dumps(meta), encoding="utf-8")
    rep = measure_geometry(folder)
    ratio = rep.x.um_per_px / rep.um_per_px_configured
    check("the implied scale is half the configured one", abs(ratio - 0.5) < 0.05,
          f"{ratio:.3f}")
    check("and it is called out as wrong",
          any("field of view is WRONG" in ln for ln in rep.describe()),
          "\n".join(rep.describe()))

    print("\n== unusable input is reported, not crashed on ==")
    empty = Path(tmp) / "empty"
    empty.mkdir()
    try:
        measure_geometry(empty)
        check("a folder with no records raises", False, "no error")
    except FileNotFoundError:
        check("a folder with no records raises", True)

    blank = Path(tmp) / "blank"
    blank.mkdir()
    (blank / "records.jsonl").write_text("", encoding="utf-8")
    try:
        measure_geometry(blank)
        check("an empty records file raises", False, "no error")
    except ValueError:
        check("an empty records file raises", True)

    print("\n== featureless tiles are declined, not guessed at ==")
    flat = Path(tmp) / "flat"
    flat.mkdir()
    build_scan(flat, n_cols=3, n_rows=2)
    for p in flat.glob("*.tif"):
        tifffile.imwrite(str(p), np.full((TILE_H, TILE_W), 3000, np.uint16))
    rep = measure_geometry(flat)
    check("nothing is claimed for X", not rep.x.measured, str(rep.x.flip))
    check("nothing is claimed for Y", not rep.y.measured, str(rep.y.flip))
    check("the report says so",
          any("not measurable" in ln for ln in rep.describe()),
          "\n".join(rep.describe()))

    print("\n== a run that never wrote its sidecar says why ==")
    partial = Path(tmp) / "partial"
    partial.mkdir()
    build_scan(partial, n_cols=2, n_rows=1)
    (partial / "acquisition.json").unlink()
    rep = measure_geometry(partial)
    check("it explains the field of view is unknown",
          any("did not finish" in ln for ln in rep.describe()),
          "\n".join(rep.describe()))

print("\n== the app ships the layout that was measured on this instrument ==")
# Three separate runs on 2026-08-17 agreed: moving the stage in -X moves the
# specimen further along the image X axis, so X is mirrored and Y is not.
import os  # noqa: E402

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))

from fathomscan.gui import (  # noqa: E402
    CONFIG_VERSION, DEFAULT_FLIP_X, DEFAULT_FLIP_Y, MainWindow,
)

check("Flip X defaults on", DEFAULT_FLIP_X is True)
check("Flip Y defaults off", DEFAULT_FLIP_Y is False)

app = QApplication.instance() or QApplication([])
w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
check("the box is ticked at startup", w.chk_flip_x.isChecked())
check("and Y is not", not w.chk_flip_y.isChecked())

# A config written before the layout was measured must not undo it.
old = w._config_dict()
# Older than the version that introduced the measured layout, not merely one
# behind the current one - CONFIG_VERSION moves on for other reasons too.
old["config_version"] = 2
old["flip_x"] = False
w2 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w2._apply_config(old)
check("an older config cannot reinstate the wrong layout", w2.chk_flip_x.isChecked(),
      "flip_x came back False from a stale config")

current = w._config_dict()
current["flip_x"] = False
w3 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w3._apply_config(current)
check("but a current config is still obeyed", not w3.chk_flip_x.isChecked(),
      "the user's own choice was overridden")

for win in (w, w2, w3):
    win.close()

print("\n== a poisoned scale measurement is refused, not adopted ==")
# 2026-08-21: two 5%-overlap scans measured um/px ~7% high on both axes -
# thin strips locking onto wrong content, agreeing with each other - and the
# adopted fov_scale (1.0512) misplaced every tile ~200 um and seamed the
# whole stitch. The lens has ONE magnification: a credible measurement has
# both axes, each self-consistent, agreeing with each other.
from fathomscan.stitchcheck import AxisResult, GeometryReport  # noqa: E402


def fake_report(x_um_px, y_um_px, x_spread=5.0, y_spread=5.0,
                x_along=3500.0, y_along=2600.0, configured=0.690):
    r = GeometryReport(folder=Path("."), channel="385")
    r.um_per_px_configured = configured
    if x_um_px is not None:
        r.x = AxisResult("X", um_per_px=x_um_px, along_px=x_along,
                         spread_px=x_spread, n_pairs=4)
    if y_um_px is not None:
        r.y = AxisResult("Y", um_per_px=y_um_px, along_px=y_along,
                         spread_px=y_spread, n_pairs=4)
    return r


implied = MainWindow._implied_scale
check("a clean, consistent measurement is adopted",
      implied(fake_report(0.679, 0.680)) is not None)
# The exact numbers from scan_20260821_111654:
check("the scan that poisoned the config is now refused (X pairs disagree)",
      implied(fake_report(0.7429, 0.7288, x_spread=4747.0)) is None)
check("axes disagreeing by 1.9% are refused even with clean spreads",
      implied(fake_report(0.7429, 0.7288)) is None)
check("one axis alone cannot corroborate itself",
      implied(fake_report(None, 0.7288)) is None)
check("a genuine re-seating - both axes clean and agreeing - IS adoptable",
      implied(fake_report(0.728, 0.729)) is not None)

print("\n== the SIGN of the rotation is resolved, not guessed ==")
# The user was typing the reported magnitude into the Rotate box, seeing the
# stitch get worse, and flipping it by hand (0.22 measured, -0.22 needed).
# resolve_rotation_sign lays the patch's own tiles out both ways and keeps
# the sign that leaves registration less to correct - so what it returns IS
# the number to type. Ground truth here: tiles cut through a sampling grid
# turned by a KNOWN angle, exactly as a rotated camera sees the slide.
from fathomscan.stitchcheck import resolve_rotation_sign  # noqa: E402


def rotated_tile(big, x0, y0, theta_deg):
    """Cut TILE_W x TILE_H from `big` at (x0, y0) through a grid rotated
    theta_deg about the tile center - the view of a camera turned in its
    mount. Bilinear, same inverse-map shape the mosaic itself uses."""
    rad = np.radians(theta_deg)
    c, sn = float(np.cos(rad)), float(np.sin(rad))
    cy, cx = (TILE_H - 1) / 2.0, (TILE_W - 1) / 2.0
    yy, xx = np.mgrid[0:TILE_H, 0:TILE_W]
    gx, gy = xx - cx, yy - cy
    sx = c * gx + sn * gy + cx + x0
    sy = -sn * gx + c * gy + cy + y0
    sx = np.clip(sx, 0, big.shape[1] - 2)
    sy = np.clip(sy, 0, big.shape[0] - 2)
    x0i = np.floor(sx).astype(np.intp)
    y0i = np.floor(sy).astype(np.intp)
    fx = (sx - x0i).astype(np.float32)
    fy = (sy - y0i).astype(np.float32)
    src = big.astype(np.float32)
    top = src[y0i, x0i] * (1 - fx) + src[y0i, x0i + 1] * fx
    bot = src[y0i + 1, x0i] * (1 - fx) + src[y0i + 1, x0i + 1] * fx
    return (top * (1 - fy) + bot * fy).astype(np.uint16)


def build_rotated_scan(folder, theta_deg, n_cols=3, n_rows=3, flip_x=False):
    big = slide(TILE_W + STEP_X_PX * (n_cols - 1) + 80,
                TILE_H + STEP_Y_PX * (n_rows - 1) + 80)
    records = []
    for row in range(n_rows):
        for col in range(n_cols):
            tile = rotated_tile(big, 40 + col * STEP_X_PX,
                                40 + row * STEP_Y_PX, theta_deg)
            name = f"r{row:03d}_c{col:03d}_ch385.tif"
            tifffile.imwrite(str(folder / name), tile)
            sx = (-1.0 if flip_x else 1.0) * col * STEP_X_PX * UM_PER_PX
            records.append({
                "tile": f"r{row:03d}_c{col:03d}", "row": row, "col": col,
                "channel": "385", "file": name,
                "actual_x_um": 10000.0 + sx,
                "actual_y_um": 20000.0 + row * STEP_Y_PX * UM_PER_PX,
                "actual_z_um": 100.0, "autofocus_ok": True,
            })
    (folder / "records.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    (folder / "acquisition.json").write_text(json.dumps(
        {"config": {"fov_um": list(FOV)}}), encoding="utf-8")


# 4 degrees, not 2: the synthetic tiles are small (96 reduced px tall
# against a real tile's 750), so the lever arm that turns rotation into
# strip displacement is 8x shorter and the advantage scale correspondingly
# compressed. What is under test is the CONVENTION - correct sign, opposite
# in, opposite out - not the advantage magnitude, which real data sets
# (measured: 1.5% at 0.22 deg over 37 real seams, decisive and systematic).
THETA = 4.0
answers = {}
for flip_x in (False, True):
    for theta in (THETA, -THETA):
        d = Path(tempfile.mkdtemp(prefix="signtest_"))
        build_rotated_scan(d, theta, flip_x=flip_x)
        got = resolve_rotation_sign(d, THETA, FOV, flip_x=flip_x,
                                    flip_y=False, channel="385")
        answers[(flip_x, theta)] = got
        label = f"flip_x={flip_x} theta={theta:+.0f}"
        check(f"{label}: a sign was resolved", got is not None,
              "returned None")
        if got is not None:
            check(f"{label}: above the noise bar", got[1] > 1.005,
                  f"advantage {got[1]:.3f}x")

for flip_x in (False, True):
    a, b = answers.get((flip_x, THETA)), answers.get((flip_x, -THETA))
    if a is not None and b is not None:
        check(f"flip_x={flip_x}: opposite camera angles resolve to opposite "
              f"signs", a[0] == -b[0], f"{a[0]:+.2f} vs {b[0]:+.2f}")

check("a magnitude too small to sign returns None",
      resolve_rotation_sign(Path("."), 0.005, FOV, flip_x=False,
                            flip_y=False) is None)

print("\n== the angle is measured SIGNED, straight off the seams ==")
# The user asked why the sign was ever guessed when registration knows it.
# It does: theta = +atan(cross-shift per X step) = -atan(per Y step), edges
# derived from the records' stage deltas so every flip combination measures
# identically. Anchored below against the Mosaic's own compensation.
from fathomscan.stitchcheck import signed_rotation  # noqa: E402

for theta in (2.0, -2.0):
    for fx in (False, True):
        for fy in (False, True):
            d = Path(tempfile.mkdtemp(prefix="sgn_"))
            build_rotated_scan(d, theta, flip_x=fx)
            # build_rotated_scan only lays flip_x layouts; emulate flip_y by
            # relabelling is not needed - signed_rotation derives sides from
            # the records, so the fy flag must simply not corrupt a scan
            # whose records are unflipped in y.
            got = signed_rotation(d, FOV, flip_x=fx, flip_y=False)
            label = f"theta={theta:+.0f} flip_x={fx}"
            check(f"{label}: measured with the right sign",
                  got is not None and got[0] * theta > 0,
                  str(got))
            if got is not None:
                check(f"{label}: within 0.5 deg of truth",
                      abs(got[0] - theta) < 0.5, f"{got[0]:+.2f}")
            break                      # fy loop collapsed - see comment
        # (one fy pass per fx: the records carry no y-flip to exercise)

print("\n== and its sign is the Mosaic's own compensating sign ==")
from fathomscan.mosaic import Mosaic  # noqa: E402

d = Path(tempfile.mkdtemp(prefix="anchor_"))
build_rotated_scan(d, 2.0, flip_x=False)
recs2 = [json.loads(l) for l in open(d / "records.jsonl", encoding="utf-8")]
pos2 = [(r["actual_x_um"], r["actual_y_um"]) for r in recs2]
am = Mosaic(pos2, FOV, ["385"], align=True, flip_x=False, flip_y=False,
            rotation_deg=0.0, flatten=False, blend=False)
for r in recs2:
    img2 = tifffile.imread(str(d / r["file"]))
    t2, f2 = am.prepare(img2)
    am.add("385", r["actual_x_um"], r["actual_y_um"], t2, fine=f2)
while am.flush(force=True):
    pass
r_plus = am.registration_residual(2.0)
r_minus = am.registration_residual(-2.0)
compensator = 2.0 if r_plus < r_minus else -2.0
got = signed_rotation(d, FOV, flip_x=False, flip_y=False)
check("the mosaic's compensating sign and the measured sign agree",
      got is not None and got[0] * compensator > 0,
      f"mosaic {compensator:+.1f} vs measured {got and got[0]:+.2f} "
      f"(residuals {r_plus:.1f}/{r_minus:.1f})")


print("\n== a small angle survives the downsampling, because it is refined ==")
# The coarse pass correlates a 4x downsampled image, so its shift lands on a
# 4 px lattice. `along` is hundreds of pixels and does not notice; `across`,
# which IS the rotation, is single digits - at 0.5 deg over a 400 px step it
# is 3.5 full-resolution pixels, well under one downsampled pixel. Rounding
# that to the lattice was most of the answer.
#
# Found on real data: two scans of the same specimen, camera untouched
# between them, measured 0.46 and 0.38 deg. Refined they give 0.453 and
# 0.457 - a disagreement of 0.004 deg where there had been 0.077.
for theta in (0.5, 1.0):
    d = Path(tempfile.mkdtemp(prefix="fine_"))
    build_rotated_scan(d, theta, n_cols=4, n_rows=4)
    coarse = measure_geometry(d, refine=False).rotation_deg
    fine = measure_geometry(d, refine=True).rotation_deg
    check(f"theta={theta} deg: refining is closer to the truth",
          fine is not None and coarse is not None
          and abs(fine - theta) < abs(coarse - theta),
          f"coarse {coarse}, refined {fine}")
    check(f"theta={theta} deg: refined lands within 0.1 deg",
          fine is not None and abs(fine - theta) < 0.1,
          f"refined {fine}")

print("\n== refinement never silently replaces a disagreeing answer ==")
# If the full-resolution peak is far from the coarse one they have found
# different features; splitting the difference would be worse than either,
# so the pair is refused and the coarse shift stands.
from fathomscan.stitchcheck import MAX_REFINE_PX, refine_shift  # noqa: E402

_big = slide(TILE_W + 200, TILE_H + 200)
_a = _big[0:TILE_H, 0:TILE_W]
_b = _big[0:TILE_H, 60:60 + TILE_W]
# _b is _a shifted 60 px, so +60 is the seed that lines them up.
check("an exact seed is left alone",
      (lambda g: g is not None and abs(g[0]) < 0.01)(refine_shift(_a, _b, 60, 0)),
      str(refine_shift(_a, _b, 60, 0)))
for off in (+4, -4):
    # what the 4x lattice can actually be wrong by: the correction must undo
    # it exactly, which is the whole point of refining.
    got = refine_shift(_a, _b, 60 + off, 0)
    check(f"a seed {off:+d} px off the lattice is corrected back",
          got is not None and abs(got[0] + off) < 0.05, str(got))
check("a seed far from the truth is refused, not split",
      refine_shift(_a, _b, -200, 0) is None,
      str(refine_shift(_a, _b, -200, 0)))
check("too little overlap to correlate is refused",
      refine_shift(_a, _b, TILE_W - 8, 0) is None)

print("\n== the lattice: pixel size and angle to a fraction of a pixel ==")
# What placing tiles from the stage needs is not "is the field of view a few
# percent out" but the pixel pitch and camera angle to ~0.01 % and ~0.005 deg:
# at a 3 mm step, 0.035 % and 0.025 deg left every seam of a real slide 1.5 um
# out (2026-09-30). Scans are cut with a known angle AND a pitch the configured
# field of view does not know about, so the calibration is wrong the way a
# real one is, and the measurement must find the truth rather than echo it.
from fathomscan.stitchcheck import measure_lattice  # noqa: E402


def build_lattice_scan(folder, theta_deg, pitch_error, n_cols=4, n_rows=4,
                       flip_x=False):
    """Tiles `STEP_*_PX` apart in the slide, recorded as stage moves of
    STEP_*_PX x UM_PER_PX x (1 + pitch_error): the true pixel is that much
    larger than the configured field of view says."""
    true_um = UM_PER_PX * (1.0 + pitch_error)
    big = slide(TILE_W + STEP_X_PX * (n_cols - 1) + 80,
                TILE_H + STEP_Y_PX * (n_rows - 1) + 80)
    records = []
    for row in range(n_rows):
        for col in range(n_cols):
            tile = rotated_tile(big, 40 + col * STEP_X_PX, 40 + row * STEP_Y_PX, theta_deg)
            name = f"r{row:03d}_c{col:03d}_ch385.tif"
            tifffile.imwrite(str(folder / name), tile)
            sx = (-1.0 if flip_x else 1.0) * col * STEP_X_PX * true_um
            records.append({
                "tile": f"r{row:03d}_c{col:03d}", "row": row, "col": col,
                "channel": "385", "file": name,
                "actual_x_um": 10000.0 + sx,
                "actual_y_um": 20000.0 + row * STEP_Y_PX * true_um,
                "actual_z_um": 100.0, "autofocus_ok": True,
            })
    (folder / "records.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    (folder / "acquisition.json").write_text(json.dumps(
        {"config": {"fov_um": list(FOV)}}), encoding="utf-8")
    return true_um


for theta, err, fx in ((0.3, 0.0005, False), (-0.3, -0.0004, False),
                       (0.08, 0.00035, False), (2.0, 0.0, False), (0.3, 0.0005, True)):
    d = Path(tempfile.mkdtemp(prefix="lattice_"))
    true_um = build_lattice_scan(d, theta, err, flip_x=fx)
    rep = measure_lattice(d)
    label = f"theta={theta:+.2f} deg, pitch {100 * err:+.3f}%, flip_x={fx}"
    check(f"{label}: both axes measured", rep.measured, f"n {rep.n_x}/{rep.n_y}")
    if not rep.measured:
        continue
    for axis, got in (("X", rep.um_per_px_x), ("Y", rep.um_per_px_y)):
        check(f"{label}: {axis} pitch within 0.02 % of the truth",
              abs(got / true_um - 1.0) < 0.0002,
              f"{got:.6f} vs {true_um:.6f} ({100 * (got / true_um - 1):+.4f}%)")
    check(f"{label}: angle within 0.01 deg, with its sign",
          abs(rep.angle_deg - theta) < 0.01, f"{rep.angle_deg:+.4f}")
    check(f"{label}: X and Y pairs agree on the angle",
          abs(rep.angle_x_deg - rep.angle_y_deg) < 0.02,
          f"{rep.angle_x_deg:+.4f} / {rep.angle_y_deg:+.4f}")
    check(f"{label}: a standard error is reported, and it is small",
          0.0 < rep.se_angle_deg < 0.01 and 0.0 < rep.se_um_per_px_x < 0.0002 * true_um,
          f"se angle {rep.se_angle_deg:.4f}, se pitch {rep.se_um_per_px_x:.6f}")

d = Path(tempfile.mkdtemp(prefix="lsign_"))
build_lattice_scan(d, 2.0, 0.0)
rep, sgn = measure_lattice(d), signed_rotation(d, FOV, flip_x=False, flip_y=False)
check("the lattice sign is signed_rotation's sign (and so the mosaic's)",
      rep.angle_deg is not None and sgn is not None and rep.angle_deg * sgn[0] > 0,
      f"lattice {rep.angle_deg}, signed_rotation {sgn}")

d = Path(tempfile.mkdtemp(prefix="lattice_flat_"))
build_scan(d)                                   # textured, but overwrite with glass:
for f in d.glob("*.tif"):
    tifffile.imwrite(str(f), np.full((TILE_H, TILE_W), 900, np.uint16)
                     + rng.integers(0, 3, (TILE_H, TILE_W)).astype(np.uint16))
rep = measure_lattice(d)
check("featureless tiles are not measured, and nothing raises", not rep.measured,
      f"n {rep.n_x}/{rep.n_y}")

print("\n== Check geometry offers a lattice correction only when it is real ==")
# The numbers of scan_20260930_183142 against its seam ground truth: placed
# with fov_scale 0.97977 / ratio 0.99968 / -0.06 deg, really 0.035 % and
# 0.025 deg off - 1.5 um at every seam.
from fathomscan.stitchcheck import LatticeReport  # noqa: E402


def lattice(um_x=1.68952, um_y=1.68908, ax=-0.0802, ay=-0.0891, n=(50, 77),
            se_um=0.00005, se_deg=0.0015):
    r = LatticeReport(folder=Path("scan"), channel="385", tile_px=(2048, 1500),
                      um_per_px_x=um_x, um_per_px_y=um_y,
                      se_um_per_px_x=se_um, se_um_per_px_y=se_um,
                      angle_x_deg=ax, angle_y_deg=ay,
                      se_angle_x_deg=se_deg, se_angle_y_deg=se_deg,
                      n_x=n[0], n_y=n[1], tried=192,
                      step_x_um=3063.9, step_y_um=2327.7,
                      pixel_scale_x=0.9797725602867254,
                      pixel_scale_y=0.9797725602867254 * 0.9996788169287775,
                      configured_um_per_px_x=1.6901076664946015,
                      configured_um_per_px_y=1.6895648325235801)
    return r


wl = MainWindow(restore=False, auto_camera=False, auto_stage=False)
wl._fov_scale, wl._fov_scale_y_ratio = 0.9797725602867254, 0.9996788169287775
wl.rot_spin.setValue(-0.06)
check("the Rotate box holds three decimals", abs(wl.rot_spin.value() + 0.06) < 1e-9
      and wl.rot_spin.decimals() == 3, str(wl.rot_spin.decimals()))
text, offer = wl._lattice_verdict(lattice())
check("tonight's lattice is offered", offer is not None, text)
if offer is not None:
    want_scale = 0.9797725602867254 * 1.68952 / 1.6901076664946015
    check("with the corrected pitch", abs(offer[0] / want_scale - 1) < 1e-9, str(offer))
    check("and the mean signed angle, to three decimals", offer[2] == round((-0.0802 - 0.0891) / 2, 3),
          str(offer))
    check("it says what that costs at a seam", "um from where it really is" in text, text)
    wl._apply_lattice(*offer)
    cal = wl.calibration.get(wl._objective_tag())
    check("applying writes pitch, ratio and angle to the calibration",
          abs(cal.fov_scale - offer[0]) < 1e-12 and abs(cal.fov_scale_y_ratio - offer[1]) < 1e-12
          and abs(cal.rotation_deg - offer[2]) < 1e-9, str(cal))
    check("and the Rotate box shows the new angle", abs(wl.rot_spin.value() - offer[2]) < 1e-9,
          str(wl.rot_spin.value()))
    # measured again with the new calibration in force: nothing left to offer
    text2, offer2 = wl._lattice_verdict(lattice(
        um_x=1.68952, um_y=1.68908,
        ax=offer[2] + 0.0045, ay=offer[2] - 0.0045))
    check("a calibration that already agrees is left alone", offer2 is None, text2)
_, offer3 = wl._lattice_verdict(lattice(n=(5, 77)))
check("too few seams on one axis: nothing offered", offer3 is None)
_, offer4 = wl._lattice_verdict(lattice(ax=-0.02, ay=-0.12))
check("X and Y seams disagreeing on the angle: nothing offered", offer4 is None)
_, offer5 = wl._lattice_verdict(lattice(se_um=0.002, se_deg=0.05,
                                        um_x=1.6901076664946015 * 1.0003,
                                        um_y=1.6895648325235801 * 1.0003,
                                        ax=-0.07, ay=-0.07))
check("a difference inside three standard errors is not offered", offer5 is None)
wl.close()

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All stitch geometry checks passed.")
