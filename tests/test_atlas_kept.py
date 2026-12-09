"""The arrays kept from a section's pixels (atlas._kept_key): the 3-D rebuild's shrunk sections stay kept across a
change to the atlas module (KEPT_MEAN_VERSION), the others do not; each still follows its files and its section.

  - a "mean" key is the same with the module's file changed, and changes with KEPT_MEAN_VERSION
  - a "stack" key changes with the module's file
  - both change with the section's box and with the image file

    python tests/test_atlas_kept.py
"""

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import tifffile  # noqa: E402

from fathomscan import atlas as A  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="fs_kept_"))
    img = tmp / "stitched_ch385.tif"
    tifffile.imwrite(str(img), (np.arange(200 * 300) % 4000).astype(np.uint16).reshape(200, 300))
    slide = A.Slide({"385": img}, 1.7, 0)
    sec = A.Section(1, (10, 20, 150, 260), 1.0)
    mean = {"kind": "mean", "channels": ["385"], "f": 4}
    stack = {"kind": "stack", "channels": ["385"], "um": 20.0, "sub": 3}

    def keys(s=sec):
        return A._kept_key(slide, s, mean)[0], A._kept_key(slide, s, stack)[0]

    print("\n== the module changed ==")
    m0, s0 = keys()
    fake = tmp / "atlas.py"
    fake.write_text("# another version of the module\n")
    real = A.__file__
    A.__file__ = str(fake)
    try:
        m1, s1 = keys()
    finally:
        A.__file__ = real
    check("the rebuild's shrunk sections stay kept", m1 == m0)
    check("the other kept arrays do not", s1 != s0)
    version = A.KEPT_MEAN_VERSION
    A.KEPT_MEAN_VERSION = version + 1
    try:
        check("the shrunk sections follow KEPT_MEAN_VERSION", keys()[0] != m0)
    finally:
        A.KEPT_MEAN_VERSION = version

    print("\n== the section and the file changed ==")
    m2, s2 = keys(A.Section(1, (10, 20, 150, 250), 1.0))
    check("another box: both kept apart", m2 != m0 and s2 != s0)
    other = tmp / "other" / "stitched_ch385.tif"                # (the slide holds its file mapped: not rewritten)
    other.parent.mkdir()
    tifffile.imwrite(str(other), (np.arange(200 * 300) % 3000).astype(np.uint16).reshape(200, 300))
    slide2 = A.Slide({"385": other}, 1.7, 0)
    m3, s3 = A._kept_key(slide2, sec, mean)[0], A._kept_key(slide2, sec, stack)[0]
    check("another image file: both kept apart", m3 != m0 and s3 != s0)

    if FAILURES:
        print(f"\nFAILED: {len(FAILURES)}")
        for f in FAILURES:
            print("  -", f)
        sys.exit(1)
    print("\nall passed")


if __name__ == "__main__":
    main()
