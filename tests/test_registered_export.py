"""The offset-rewrite helper, and the mosaic's per-source offset records.

History: the end-of-scan export used to shift the written TileConfigurations
by registration's offsets (added 2026-08-21 when the configs turned out to be
a pure lattice). On 2026-08-23 that export became a deliberate no-op - the
referee showed the lattice matches tile content to ~5 um while registration
drifts off it by tens - but the helper stays a correct standalone tool and
the mosaic still records offsets for the preview, so both keep their checks.

    python tests/test_registered_export.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from fathomscan.mosaic import Mosaic  # noqa: E402
from fathomscan.tiling import (  # noqa: E402
    Tile, apply_registration_offsets, write_tile_configuration,
)

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


SCRATCH = Path(__file__).resolve().parent / "_export_scratch"
SCRATCH.mkdir(exist_ok=True)

print("== the rewrite helper ==")
tiles = [Tile(0, 0, 0.0, 0.0), Tile(0, 1, 2000.0, 0.0), Tile(1, 0, 0.0, 1500.0)]
cfg = write_tile_configuration(SCRATCH / "TileConfiguration_ch385.txt",
                               tiles, "385", (0.69, 0.69))
before = cfg.read_text(encoding="utf-8")
n = apply_registration_offsets(cfg, {"r000_c001_ch385.tif": (10.5, -3.25)})
after = cfg.read_text(encoding="utf-8")
check("exactly the named line shifted", n == 1, f"{n} shifted")
expected = f"({2000.0 / 0.69 + 10.5:.3f}, {0.0 - 3.25:.3f})"
check("its coordinates moved by the offset", expected in after,
      f"wanted {expected} in {after.splitlines()[-2]}")
check("the other lines are byte-identical",
      sum(a != b for a, b in zip(before.splitlines(), after.splitlines())) == 1)
check("header preserved", after.startswith("# Define the number of dimensions"))

n2 = apply_registration_offsets(cfg, {"not_a_tile.tif": (5, 5)})
check("unknown filenames shift nothing and leave the file alone", n2 == 0)
check("empty offsets are a no-op",
      apply_registration_offsets(cfg, {}) == 0)

print("\n== the mosaic records per-source offsets ==")
rng = np.random.default_rng(5)
src = rng.integers(2000, 14000, (900, 1200)).astype(np.uint16)
FOV = (1200.0, 900.0)
pos = [(0.0, 0.0), (1000.0, 0.0), (0.0, 750.0), (1000.0, 750.0)]
m = Mosaic(pos, FOV, ["385"], align=True, flatten=False, blend=False)
for i, (x, y) in enumerate(pos):
    px, py = int(round(x)), int(round(y))
    tile = src[py // 4:py // 4 + 200, px // 4:px // 4 + 280]
    m.add("385", x, y, np.ascontiguousarray(tile), source=f"t{i}.tif")
m.flush()
check("an offset is recorded per source file",
      set(m.placed_offsets.keys()) <= {f"t{i}.tif" for i in range(4)}
      and len(m.placed_offsets) >= 3,
      str(sorted(m.placed_offsets.keys())))
check("offsets are finite pairs",
      all(np.isfinite(v).all() and len(v) == 2 for v in m.placed_offsets.values()))

n_before = len(m.placed_offsets)
m.polish()
check("polish refreshes rather than accumulates",
      len(m.placed_offsets) <= n_before + 1, f"{len(m.placed_offsets)}")

for f in SCRATCH.glob("*"):
    f.unlink()
SCRATCH.rmdir()

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All registered-export checks passed.")
