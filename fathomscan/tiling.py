"""Tile grid geometry and Fiji stitching output.

Pure geometry - no hardware dependencies, so this module is testable offline.

All stage coordinates are in micrometers. The two corners supplied by the user
are the CENTERS of the first and last tiles, which is what you get by driving
the stage until the top-left of your specimen is centered in the field of view,
then again for the bottom-right.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Iterator, Sequence


@dataclass(frozen=True)
class Tile:
    """One field of view in the grid."""

    row: int
    col: int
    x_um: float
    y_um: float

    @property
    def index(self) -> str:
        return f"r{self.row:03d}_c{self.col:03d}"


@dataclass(frozen=True)
class GridSpec:
    """A computed tile grid covering the region between two corners."""

    tiles: tuple[Tile, ...]
    n_rows: int
    n_cols: int
    step_x_um: float
    step_y_um: float
    fov_x_um: float
    fov_y_um: float
    overlap_x: float
    overlap_y: float

    def __len__(self) -> int:
        return len(self.tiles)

    def __iter__(self) -> Iterator[Tile]:
        return iter(self.tiles)

    @property
    def area_mm2(self) -> float:
        width = (self.n_cols - 1) * self.step_x_um + self.fov_x_um
        height = (self.n_rows - 1) * self.step_y_um + self.fov_y_um
        return (width / 1000.0) * (height / 1000.0)

    def summary(self) -> str:
        return (
            f"{self.n_cols} x {self.n_rows} tiles ({len(self.tiles)} positions), "
            f"step {self.step_x_um:.1f} x {self.step_y_um:.1f} um, "
            f"actual overlap {self.overlap_x * 100:.1f}% x {self.overlap_y * 100:.1f}%, "
            f"area {self.area_mm2:.2f} mm^2"
        )


def _axis_positions(a: float, b: float, fov: float, min_overlap: float) -> tuple[list[float], float, float]:
    """Positions along one axis, from tile center `a` to tile center `b`.

    Returns (centers, step, actual_overlap_fraction).

    The requested overlap is a MINIMUM: the step is shrunk so the tiles divide
    the span evenly, which can only increase overlap, never reduce it below the
    requested value. That keeps stitching seams safe at the far edge of a scan
    where a rounded-down step would otherwise accumulate a gap.
    """
    if not 0.0 <= min_overlap < 1.0:
        raise ValueError(f"min_overlap must be in [0, 1), got {min_overlap}")
    if fov <= 0:
        raise ValueError(f"fov must be positive, got {fov}")

    span = abs(b - a)
    max_step = fov * (1.0 - min_overlap)

    if span <= 1e-9:
        return [a], 0.0, 1.0

    n = int(math.ceil(span / max_step)) + 1
    step = span / (n - 1)
    direction = 1.0 if b >= a else -1.0
    centres = [a + direction * step * i for i in range(n)]
    actual_overlap = 1.0 - (step / fov)
    return centres, step, actual_overlap


def compute_grid(
    corner_a: tuple[float, float],
    corner_b: tuple[float, float],
    fov_um: tuple[float, float],
    min_overlap: float = 0.20,
    serpentine: bool = True,
) -> GridSpec:
    """Build the tile grid between two opposing corners (both tile centers).

    `serpentine` reverses alternate rows so the stage snakes rather than flying
    back to the start of each row. The ADR stages are direct-drive with no
    leadscrew backlash, so this costs nothing in positional repeatability and
    saves a large amount of travel on a wide scan.
    """
    xs, step_x, ov_x = _axis_positions(corner_a[0], corner_b[0], fov_um[0], min_overlap)
    ys, step_y, ov_y = _axis_positions(corner_a[1], corner_b[1], fov_um[1], min_overlap)

    tiles: list[Tile] = []
    for row, y in enumerate(ys):
        cols = range(len(xs))
        if serpentine and row % 2 == 1:
            cols = reversed(cols)
        for col in cols:
            tiles.append(Tile(row=row, col=col, x_um=xs[col], y_um=y))

    return GridSpec(
        tiles=tuple(tiles),
        n_rows=len(ys),
        n_cols=len(xs),
        step_x_um=step_x,
        step_y_um=step_y,
        fov_x_um=fov_um[0],
        fov_y_um=fov_um[1],
        overlap_x=ov_x,
        overlap_y=ov_y,
    )


def default_filename(tile: Tile, channel: str) -> str:
    return f"{tile.index}_ch{channel}.tif"


def write_tile_configuration(
    path: Path,
    tiles: Sequence[Tile],
    channel: str,
    pixel_size_um: tuple[float, float],
    invert_x: bool = False,
    invert_y: bool = False,
    filename_fn: Callable[[Tile, str], str] = default_filename,
) -> Path:
    """Write a Fiji Grid/Collection `TileConfiguration.txt` for one channel.

    Fiji expects PIXEL coordinates, not stage micrometers, so stage positions
    are divided by the pixel size. Coordinates are made relative to the minimum
    so the grid starts at (0, 0).

    Stage axes do not necessarily share a handedness with image axes - if a
    stitch comes out mirrored or transposed, flip `invert_x` / `invert_y`
    rather than rewiring anything upstream.
    """
    if not tiles:
        raise ValueError("no tiles to write")

    sx = -1.0 if invert_x else 1.0
    sy = -1.0 if invert_y else 1.0

    px = [(t.x_um / pixel_size_um[0]) * sx for t in tiles]
    py = [(t.y_um / pixel_size_um[1]) * sy for t in tiles]
    x0, y0 = min(px), min(py)

    lines = [
        "# Define the number of dimensions we are working on",
        "dim = 2",
        "",
        "# Define the image coordinates (in pixels)",
    ]
    for tile, x, y in zip(tiles, px, py):
        lines.append(f"{filename_fn(tile, channel)}; ; ({x - x0:.3f}, {y - y0:.3f})")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def apply_registration_offsets(path: Path,
                               offsets_px: dict[str, tuple[float, float]]) -> int:
    """Shift a written TileConfiguration by per-file registration offsets.

    The scan writes the config from STAGE positions - a pure lattice - and
    registration's corrections previously lived only in FathomScan's own
    render, so Fiji/BigStitcher always restarted from uncorrected positions
    (measured 2026-08-21: every config on disk was an exact lattice, even
    when the log said "19 refined at fine resolution").

    `offsets_px` is keyed by the FILENAME each line names, values in the
    same full-resolution image pixels the file uses. Lines without an offset
    are kept as written - a partial registration must not shift half the
    grid. Returns how many lines were shifted.
    """
    if not path.exists() or not offsets_px:
        return 0
    out, shifted = [], 0
    pat = re.compile(r"^(.+?); ; \((-?[\d.]+), (-?[\d.]+)\)\s*$")
    for line in path.read_text(encoding="utf-8").splitlines():
        m = pat.match(line)
        if m and m.group(1) in offsets_px:
            ox, oy = offsets_px[m.group(1)]
            out.append(f"{m.group(1)}; ; ({float(m.group(2)) + ox:.3f}, "
                       f"{float(m.group(3)) + oy:.3f})")
            shifted += 1
        else:
            out.append(line)
    if shifted:
        path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return shifted


def pixel_size_from_fov(fov_um: tuple[float, float], image_px: tuple[int, int]) -> tuple[float, float]:
    """Micrometers per pixel, from field of view and image dimensions.

    This is the calculation Zaber Launcher's FoV helper describes: divide the
    field of view by the image width/height in pixels.
    """
    if image_px[0] <= 0 or image_px[1] <= 0:
        raise ValueError(f"image dimensions must be positive, got {image_px}")
    return (fov_um[0] / image_px[0], fov_um[1] / image_px[1])


def grid_to_dict(grid: GridSpec) -> dict:
    """Serialisable form of the grid, for the acquisition metadata sidecar."""
    return {
        "n_rows": grid.n_rows,
        "n_cols": grid.n_cols,
        "n_tiles": len(grid.tiles),
        "step_x_um": grid.step_x_um,
        "step_y_um": grid.step_y_um,
        "fov_x_um": grid.fov_x_um,
        "fov_y_um": grid.fov_y_um,
        "overlap_x": grid.overlap_x,
        "overlap_y": grid.overlap_y,
        "area_mm2": grid.area_mm2,
        "tiles": [asdict(t) for t in grid.tiles],
    }
