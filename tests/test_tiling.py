"""Offline checks for the tile geometry. Run with any Python 3.9+, no deps.

    python tests/test_tiling.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fathomscan.tiling import (  # noqa: E402
    compute_grid,
    pixel_size_from_fov,
    write_tile_configuration,
)

FAILURES = []


def check(label, condition, detail=""):
    if condition:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label}  {detail}")
        FAILURES.append(label)


print("== single tile when both corners coincide ==")
g = compute_grid((0.0, 0.0), (0.0, 0.0), (2000.0, 1400.0), 0.2)
check("one tile", len(g) == 1, f"got {len(g)}")
check("1x1", (g.n_rows, g.n_cols) == (1, 1), f"got {g.n_rows}x{g.n_cols}")

print("\n== overlap is a MINIMUM, never violated ==")
for span in (5000.0, 9999.0, 10000.0, 10001.0, 23456.7):
    for req in (0.0, 0.1, 0.2, 0.35):
        g = compute_grid((0.0, 0.0), (span, span), (2000.0, 1400.0), req)
        check(
            f"span={span} req={req:.2f} -> actual x={g.overlap_x:.4f}",
            g.overlap_x >= req - 1e-9 and g.overlap_y >= req - 1e-9,
            f"x={g.overlap_x} y={g.overlap_y}",
        )

print("\n== tiles cover the requested span exactly ==")
g = compute_grid((10_000.0, 5_000.0), (32_000.0, 27_000.0), (2250.0, 1410.0), 0.2)
xs = sorted({t.x_um for t in g})
ys = sorted({t.y_um for t in g})
check("first x is corner a", abs(xs[0] - 10_000.0) < 1e-6, f"{xs[0]}")
check("last x is corner b", abs(xs[-1] - 32_000.0) < 1e-6, f"{xs[-1]}")
check("first y is corner a", abs(ys[0] - 5_000.0) < 1e-6, f"{ys[0]}")
check("last y is corner b", abs(ys[-1] - 27_000.0) < 1e-6, f"{ys[-1]}")
check("tile count consistent", len(g) == g.n_rows * g.n_cols, f"{len(g)}")
print(f"  info: {g.summary()}")

print("\n== reversed corners work (b before a) ==")
g2 = compute_grid((32_000.0, 27_000.0), (10_000.0, 5_000.0), (2250.0, 1410.0), 0.2)
check("same tile count either direction", len(g2) == len(g), f"{len(g2)} vs {len(g)}")

print("\n== serpentine snakes, raster does not ==")
g = compute_grid((0.0, 0.0), (8000.0, 4000.0), (2000.0, 1400.0), 0.2, serpentine=True)
row0 = [t.col for t in g if t.row == 0]
row1 = [t.col for t in g if t.row == 1]
check("row 0 ascending", row0 == sorted(row0), f"{row0}")
check("row 1 descending", row1 == sorted(row1, reverse=True), f"{row1}")

g = compute_grid((0.0, 0.0), (8000.0, 4000.0), (2000.0, 1400.0), 0.2, serpentine=False)
row1 = [t.col for t in g if t.row == 1]
check("raster row 1 ascending", row1 == sorted(row1), f"{row1}")

print("\n== travel saved by serpentine ==")


def travel(grid):
    total = 0.0
    prev = None
    for t in grid:
        if prev is not None:
            total += abs(t.x_um - prev.x_um) + abs(t.y_um - prev.y_um)
        prev = t
    return total


snake = travel(compute_grid((0.0, 0.0), (20_000.0, 20_000.0), (2250.0, 1410.0), 0.2, serpentine=True))
raster = travel(compute_grid((0.0, 0.0), (20_000.0, 20_000.0), (2250.0, 1410.0), 0.2, serpentine=False))
check("serpentine travels less", snake < raster, f"snake={snake:.0f} raster={raster:.0f}")
print(f"  info: snake {snake / 1000:.1f} mm vs raster {raster / 1000:.1f} mm")

print("\n== pixel size ==")
ps = pixel_size_from_fov((2250.0, 1410.0), (1920, 1200))
check("x um/px", abs(ps[0] - 1.171875) < 1e-6, f"{ps[0]}")
check("y um/px", abs(ps[1] - 1.175) < 1e-6, f"{ps[1]}")

print("\n== TileConfiguration.txt ==")
g = compute_grid((10_000.0, 5_000.0), (14_000.0, 8_000.0), (2250.0, 1410.0), 0.2)
with tempfile.TemporaryDirectory() as td:
    out = write_tile_configuration(Path(td) / "TileConfiguration.txt", list(g), "385", ps)
    text = out.read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    check("has dim = 2", "dim = 2" in text)
    check("one line per tile", len([ln for ln in lines if ";" in ln]) == len(g), f"{len(lines)}")
    check("filenames tagged with channel", "_ch385.tif" in text)
    coords = []
    for ln in lines:
        if ";" not in ln:
            continue
        x, y = ln.split("(")[1].rstrip(")").split(",")
        coords.append((float(x), float(y)))
    check("origin normalised to 0", abs(min(c[0] for c in coords)) < 1e-6 and abs(min(c[1] for c in coords)) < 1e-6)
    check("coords in pixels not um", max(c[0] for c in coords) > 1000, f"{max(c[0] for c in coords):.1f}")
    print(f"  info: first tile line -> {[ln for ln in lines if ';' in ln][0]}")

print("\n== rejects nonsense input ==")
for bad, kwargs in [
    ("overlap 1.0", dict(min_overlap=1.0)),
    ("overlap negative", dict(min_overlap=-0.1)),
]:
    try:
        compute_grid((0.0, 0.0), (100.0, 100.0), (10.0, 10.0), **kwargs)
        check(bad, False, "no exception raised")
    except ValueError:
        check(bad, True)

try:
    compute_grid((0.0, 0.0), (100.0, 100.0), (0.0, 10.0), 0.2)
    check("zero fov", False, "no exception raised")
except ValueError:
    check("zero fov", True)

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All tiling checks passed.")
