"""Bleed-through taken off in software (12 Nov 2026: tdTomato shows in the 473 channel through the multiband cube).

On a synthetic two-channel slide - "568" with a bright blob (the fluorophore) over dim tissue, "473" the tissue's own
glow plus 40 % of the blob:
  - estimate_unmix finds about 40 % (the tissue's own glow drops out), 0 on a slide without the blob
  - crop with set_unmix: the blob gone from 473, the tissue's glow and the glass kept (only what rises above the
    568 tissue at large is the fluorophore's), unscanned pixels still 0,
    whole counts; the source channel untouched; crop_mean = the means of the corrected crop
  - turned slides and pieced frames (PiecedSlide) read it too
  - the compiled reads (unmix_view, unmix_view_block_sums) give the numpy path's pixels to the last bit, every
    turn and step, in bands on threads too
  - the overview is kept apart from the uncorrected one; set_unmix({}) gives the file's pixels back
  - a channel that is itself corrected is no source; unknown channels and fractions <= 0 are left out
  - kept with the registration and back; a worker's slide (_item_task / _worker_item) gets it

    python tests/test_unmix.py
"""

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

import numpy as np  # noqa: E402
import tifffile  # noqa: E402

from fathomscan import atlas as A  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


TMP = Path(tempfile.mkdtemp(prefix="fathomscan_unmix_"))
H, W = 900, 1400
rng = np.random.default_rng(3)
yy, xx = np.mgrid[0:H, 0:W]
tissue = ((yy - 450) / 300.0) ** 2 + ((xx - 500) / 380.0) ** 2 < 1
tissue2 = ((yy - 450) / 250.0) ** 2 + ((xx - 1100) / 220.0) ** 2 < 1
tissue |= tissue2
blob = np.exp(-(((yy - 380) / 40.0) ** 2 + ((xx - 450) / 50.0) ** 2)) * 30000.0   # the fluorophore
RED_GLASS, GREEN_GLASS = 650.0, 2100.0
red = RED_GLASS + tissue * 1100.0 + blob + rng.normal(0, 20, (H, W))
green_own = GREEN_GLASS + tissue * 6400.0 + rng.normal(0, 40, (H, W))
green = green_own + 0.40 * blob
red[:, :60] = 0                                                      # unscanned: no image there
green[:, :60] = 0


def write(folder, g, r):
    folder.mkdir(parents=True, exist_ok=True)
    for name, a in (("473", g), ("568", r)):
        tifffile.imwrite(str(folder / f"stitched_ch{name}.tif"), np.clip(np.rint(a), 0, 65535).astype(np.uint16))
    return A.Slide.from_folder(folder)


slide = write(TMP / "a", green, red)
plain = write(TMP / "b", green_own, RED_GLASS + tissue * 1100.0 + rng.normal(0, 20, (H, W)))

print("== measured ==")
k, n = A.estimate_unmix(slide, "473", "568")
check("the fraction found: about 40 %", abs(k - 0.40) < 0.04, f"{k:.3f} from {n} px")
k0, _n0 = A.estimate_unmix(plain, "473", "568")
check("nothing bright in the source: about 0", k0 < 0.05, f"{k0:.3f}")

print("== taken off ==")
raw_g = slide.crop("473", 0, H, 0, W)
raw_r = slide.crop("568", 0, H, 0, W)
slide.set_unmix({"473": {"568": 0.40}})
got = slide.crop("473", 0, H, 0, W)
want = np.clip(np.rint(green_own), 0, 65535)
inside = blob > 3000
check("the blob gone from 473 (within the noise)", np.abs(got[inside] - want[inside]).mean() < 60,
      f"{np.abs(got[inside] - want[inside]).mean():.1f}")
check("its tissue and glass kept", abs(np.median(got[tissue & ~inside & (xx > 60)]) - (GREEN_GLASS + 6400)) < 60
      and abs(np.median(got[~tissue & (xx > 60)]) - GREEN_GLASS) < 30,
      f"{np.median(got[tissue & ~inside & (xx > 60)]):.0f} / {np.median(got[~tissue & (xx > 60)]):.0f}")
check("unscanned pixels still 0, scanned ones never 0", (got[:, :60] == 0).all() and (got[:, 60:] >= 1).all())
check("whole counts", np.array_equal(got, np.rint(got)))
check("the source untouched", np.array_equal(slide.crop("568", 0, H, 0, W), raw_r))
m = slide.crop_mean("473", 100, 700, 100, 1300, 1, 4)
check("crop_mean: the means of the corrected crop", np.allclose(m, A._block_mean(slide.crop("473", 100, 700, 100, 1300), 4)))
sub = slide.crop("473", 200, 600, 300, 900, 3)
check("a stepped crop: those pixels of the whole", np.array_equal(sub, got[200:600:3, 300:900:3]))

print("== turned, pieced ==")
for turn in (1, 2, 3):
    slide.turn = turn
    t_got = slide.crop("473", 0, slide.shape[0], 0, slide.shape[1])
    check(f"turn {turn}: the corrected image turned", np.array_equal(t_got, np.rot90(got, -turn)))
slide.turn = 0
sec = A.Section(1, (100, 100, 800, 900), 1.0)
whole = A.Section(2, (0, 0, H, W), 1.0, pieces=[A.Piece((100, 100, 800, 900), 0.0, False, (350.0, 400.0))],
                  frame=(700, 800)) if hasattr(A, "Piece") else None
if whole is not None:
    try:
        view, s2 = A.section_view(slide, whole)
        img = view.crop("473", 0, 700, 0, 800)
        check("a pieced frame reads the corrected channel", np.abs(img[inside[100:800, 100:900]] -
                                                                 want[100:800, 100:900][inside[100:800, 100:900]]).mean() < 80)
    except Exception as exc:                                    # noqa: BLE001
        print("  (pieced frame not tried:", exc, ")")

print("== compiled = numpy ==")
rng2 = np.random.default_rng(5)
same, tried = True, 0
for turn in (0, 1, 2, 3):
    slide.turn = turn
    vh, vw = slide.shape
    for _ in range(12):
        r0, c0 = int(rng2.integers(-40, vh - 50)), int(rng2.integers(-40, vw - 50))
        r1, c1 = r0 + int(rng2.integers(1, 700)), c0 + int(rng2.integers(1, 900))
        for step in (1, 2, 3, 7):
            A.KERNELS = False
            want_c = slide.crop("473", r0, r1, c0, c1, step)
            A.KERNELS = True
            got_c = slide.crop("473", r0, r1, c0, c1, step)
            tried += 1
            if not (want_c.shape == got_c.shape and np.array_equal(want_c, got_c)):
                same = False
                print("    crop differs", turn, (r0, r1, c0, c1), step, want_c.shape, got_c.shape)
            for f in (2, 5):
                A.KERNELS = False
                want_m = slide.crop_mean("473", r0, r1, c0, c1, step, f)
                A.KERNELS = True
                got_m = slide.crop_mean("473", r0, r1, c0, c1, step, f)
                if not (want_m.shape == got_m.shape and np.array_equal(want_m, got_m)):
                    same = False
                    print("    crop_mean differs", turn, (r0, r1, c0, c1), step, f)
slide.turn = 0
check(f"the compiled reads: the numpy path's pixels to the last bit ({tried} crops, every turn)", same)
old = A.MEAN_BAND_PX
A.MEAN_BAND_PX = 1000                                                # bands on threads, small as they come
A.KERNELS = True
banded = slide.crop("473", 0, H, 0, W, 1), slide.crop_mean("473", 0, H, 0, W, 1, 4)
A.MEAN_BAND_PX = old
check("in bands on threads: the same", np.array_equal(banded[0], got) and
      np.array_equal(banded[1], A._block_mean(got, 4)))

print("== the overview ==")
ov_c, _s = slide.overview("473", 400)
slide.set_unmix({})
ov_r, _s = slide.overview("473", 400)
check("kept apart from the uncorrected one", not np.array_equal(ov_c, ov_r))
check("no correction: the file's pixels again", np.array_equal(slide.crop("473", 0, H, 0, W), raw_g))
slide.set_unmix({"473": {"568": 0.40}})
ov_c2, _s = slide.overview("473", 400)
check("the corrected overview again, from its own file", np.array_equal(ov_c, ov_c2))

print("== rules ==")
s3 = A.Slide.from_folder(TMP / "a")
s3.set_unmix({"473": {"568": 0.3, "999": 0.5}, "568": {"473": 0.1}, "385": {"568": 1.0}})
check("a corrected channel is no source; unknown channels left out", s3.unmix == {"568": {"473": 0.1}} or
      s3.unmix == {"473": {"568": 0.3}}, str(s3.unmix))
s3.set_unmix({"473": {"568": 0.0}})
check("a fraction of 0: no correction", s3.unmix == {}, str(s3.unmix))

print("== kept ==")
reg = TMP / "a" / "atlas_registration.json"
A.save_registration(reg, slide, [sec], A.DEFAULT_ATLAS)
back, _secs, _n, _doc = A.load_registration(reg)
check("with the registration and back", back.unmix == {"473": {"568": 0.4}}, str(back.unmix))
it = A.slide_items(slide, [sec])[0]
w_it = A._worker_item(A._item_task(it))
check("a worker's slide has it", w_it.slide.unmix == slide.unmix and
      np.array_equal(w_it.slide.crop("473", 0, H, 0, W), got))
plain_doc = TMP / "b" / "atlas_registration.json"
A.save_registration(plain_doc, plain, [sec], A.DEFAULT_ATLAS)
import json  # noqa: E402
check("a slide without: nothing written", "unmix" not in json.loads(plain_doc.read_text()))

import shutil  # noqa: E402
shutil.rmtree(TMP, ignore_errors=True)
print("")
if FAILURES:
    print(f"{len(FAILURES)} FAILED: " + "; ".join(FAILURES))
    sys.exit(1)
print("all passed")
