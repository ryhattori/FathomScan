"""Regions of interest picked off an overview image.

The working pattern this supports: sweep the slide once, dim and fast, to see
where the sections actually are; draw rectangles round the ones worth having;
then scan only those, at full exposure, each stitched on its own.

That beats scanning a whole slide because most of a slide is empty. A 25 x 75 mm
slide at 5x is some 400 fields; four sections might be forty.

Coordinates here are stage micrometers throughout. Converting from where the
rectangle was drawn on screen is the mosaic's job, since it owns that mapping.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional


@dataclass(frozen=True)
class Region:
    """A rectangle on the slide, in stage micrometers."""

    name: str
    x0_um: float
    y0_um: float
    x1_um: float
    y1_um: float

    def __post_init__(self) -> None:
        if self.width_um <= 0 or self.height_um <= 0:
            raise ValueError(
                f"{self.name}: a region needs a positive size, got "
                f"{self.width_um:.1f} x {self.height_um:.1f} um")

    @property
    def width_um(self) -> float:
        return abs(self.x1_um - self.x0_um)

    @property
    def height_um(self) -> float:
        return abs(self.y1_um - self.y0_um)

    @property
    def area_mm2(self) -> float:
        return (self.width_um / 1000.0) * (self.height_um / 1000.0)

    def centre(self) -> tuple[float, float]:
        return ((self.x0_um + self.x1_um) / 2.0, (self.y0_um + self.y1_um) / 2.0)

    def corners(self, fov_um: tuple[float, float],
                usable_fraction: float = 1.0) -> tuple[tuple[float, float],
                                                       tuple[float, float]]:
        """The two tile CENTERS that a grid over this region runs between.

        The drawn rectangle is what the user wants imaged, and a tile centered
        on its edge would spend half its field outside. So the centers are
        inset by half a field - unless the region is smaller than one field, in
        which case a single tile on the middle covers it.

        Half the USABLE field, not half the frame: with a crop only the
        central `usable_fraction` is painted, so insetting by the full half
        leaves a (1 - usable) x fov / 2 strip of the drawn region unpainted
        on every edge - 424 um in x at the 0.70 crop that exposed this
        (2026-08-26). The region the user drew is the region that must come
        out, whatever fraction of each frame is used to cover it.
        """
        f = float(usable_fraction) if 0.0 < float(usable_fraction) <= 1.0 else 1.0
        fov_um = (fov_um[0] * f, fov_um[1] * f)
        half_w, half_h = fov_um[0] / 2.0, fov_um[1] / 2.0
        lo_x, hi_x = min(self.x0_um, self.x1_um), max(self.x0_um, self.x1_um)
        lo_y, hi_y = min(self.y0_um, self.y1_um), max(self.y0_um, self.y1_um)
        cx, cy = self.centre()
        ax = cx if self.width_um <= fov_um[0] else lo_x + half_w
        bx = cx if self.width_um <= fov_um[0] else hi_x - half_w
        ay = cy if self.height_um <= fov_um[1] else lo_y + half_h
        by = cy if self.height_um <= fov_um[1] else hi_y - half_h
        return ((ax, ay), (bx, by))

    def describe(self, fov_um: Optional[tuple[float, float]] = None,
                 min_overlap: float = 0.20,
                 usable_fraction: float = 1.0) -> str:
        """One line for the area list. `min_overlap` must be the SCAN's.

        It was left at compute_grid's 0.20 default while scans ran the
        configured value, so the readout advertised 48 tiles for a region
        that then scanned as 35 (2026-08-22) - the same area described two
        different sizes depending on who asked.
        """
        text = (f"{self.name}: {self.width_um / 1000:.2f} x "
                f"{self.height_um / 1000:.2f} mm ({self.area_mm2:.2f} mm2)")
        if fov_um:
            from .tiling import compute_grid                    # noqa: PLC0415
            a, b = self.corners(fov_um, usable_fraction)
            text += f", {len(compute_grid(a, b, fov_um, min_overlap))} tiles"
        return text

    def to_dict(self) -> dict:
        return {"name": self.name, "x0_um": self.x0_um, "y0_um": self.y0_um,
                "x1_um": self.x1_um, "y1_um": self.y1_um}

    @staticmethod
    def from_dict(d: dict) -> "Region":
        return Region(name=d["name"], x0_um=float(d["x0_um"]),
                      y0_um=float(d["y0_um"]), x1_um=float(d["x1_um"]),
                      y1_um=float(d["y1_um"]))


def next_name(existing: Iterable[Region]) -> str:
    """area1, area2, ... skipping any already taken.

    These become folder names under the output directory, so they are what
    the user sees when looking for one area's images.
    """
    taken = {r.name for r in existing}
    i = 1
    while f"area{i}" in taken:
        i += 1
    return f"area{i}"


def from_drag(x_a: float, y_a: float, x_b: float, y_b: float,
              name: str, min_um: float = 1.0) -> Region:
    """A region from two dragged corners, in either order."""
    x0, x1 = sorted((float(x_a), float(x_b)))
    y0, y1 = sorted((float(y_a), float(y_b)))
    if (x1 - x0) < min_um or (y1 - y0) < min_um:
        raise ValueError(f"that rectangle is only {x1 - x0:.0f} x {y1 - y0:.0f} um - "
                         f"drag a larger one")
    return Region(name=name, x0_um=x0, y0_um=y0, x1_um=x1, y1_um=y1)


def total_area_mm2(regions: Iterable[Region]) -> float:
    return sum(r.area_mm2 for r in regions)


def summarise(regions: list[Region], fov_um: Optional[tuple[float, float]] = None,
              min_overlap: float = 0.20) -> str:
    if not regions:
        return "no regions - the whole marked area will be scanned"
    lines = [f"{len(regions)} region(s), {total_area_mm2(regions):.2f} mm2 total"]
    lines.extend("  " + r.describe(fov_um, min_overlap) for r in regions)
    return "\n".join(lines)
