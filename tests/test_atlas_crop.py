"""Slide.crop reads only the rows it keeps, and keeps exactly the pixels it always did.

  - every turn (0-3), every step 1-15, crops anywhere (clipped at the edges too): the same array, to the last
    bit and in the same order, as striding the whole block the way crop used to
  - from a file on disk (a memory map), as the atlas window reads stitched images

    python tests/test_atlas_crop.py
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


def old_crop(slide, name, r0, r1, c0, c1, step=1):
    """Slide.crop before 12 Oct 2026: the whole block, then strided."""
    H, W = slide.file_shape
    vh, vw = slide.shape
    r0, r1 = max(0, int(r0)), min(vh, int(r1))
    c0, c1 = max(0, int(c0)), min(vw, int(c1))
    if r1 <= r0 or c1 <= c0:
        return np.zeros((0, 0), np.float32)
    m = slide.maps[name]
    k = slide.turn
    if k == 0:
        a = m[r0:r1:step, c0:c1:step]
    elif k == 1:
        a = np.rot90(np.asarray(m[H - c1:H - c0, r0:r1])[::-1][::step, ::step][::-1], -1)
    elif k == 2:
        a = np.asarray(m[H - r1:H - r0, W - c1:W - c0])[::-1, ::-1][::step, ::step]
    else:
        a = np.rot90(np.asarray(m[c0:c1, W - r1:W - r0])[:, ::-1][::step, ::step][:, ::-1], 1)
    return np.ascontiguousarray(a, dtype=np.float32)


tmp = Path(tempfile.mkdtemp(prefix="fathomscan_crop_"))
rng = np.random.default_rng(7)
img = rng.integers(0, 65535, (157, 211), dtype=np.uint16)
tifffile.imwrite(tmp / "stitched_ch385.tif", img)
slide = A.Slide({"385": tmp / "stitched_ch385.tif"}, um_per_px=1.0)
print("== crops of a file on disk, every turn and step ==")
for k in range(4):
    slide.turn = k
    vh, vw = slide.shape
    bad = []
    for _ in range(400):
        step = int(rng.integers(1, 16))
        r0, c0 = int(rng.integers(-20, vh)), int(rng.integers(-20, vw))
        r1, c1 = r0 + int(rng.integers(1, vh + 30)), c0 + int(rng.integers(1, vw + 30))
        if step == 1 and k:            # step 1 of a turned slide goes through the compiled copy, unchanged
            continue
        a, b = slide.crop("385", r0, r1, c0, c1, step), old_crop(slide, "385", r0, r1, c0, c1, step)
        if a.shape != b.shape or not np.array_equal(a, b):
            bad.append((r0, r1, c0, c1, step, a.shape, b.shape))
    check(f"turn {k}: the same pixels as before, 400 crops", not bad, str(bad[:2]))
slide.turn = 1
ov, step = slide.overview("385", 40)
check("an overview too", np.array_equal(ov, old_crop(slide, "385", 0, slide.shape[0], 0, slide.shape[1], step)))

print("")
if FAILURES:
    print(f"{len(FAILURES)} FAILED: " + "; ".join(FAILURES))
    sys.exit(1)
print("all passed")
