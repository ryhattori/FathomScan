"""Focus plane fitted from a few manually focused points.

A slide is flat to within a fraction of the depth of field over a few
millimeters, so three focused points define the focal plane across the whole
scan. This is a robust alternative to per-field autofocus: it needs no laser,
adds no time per field, and cannot wander off onto the wrong glass surface.

    plane = fit_plane([(x1, y1, z1), (x2, y2, z2), (x3, y3, z3)])
    z = plane_z(plane, x, y)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

Point = tuple[float, float, float]


@dataclass(frozen=True)
class FocusPlane:
    """z = a*x + b*y + c, with all values in micrometers."""

    a: float
    b: float
    c: float
    n_points: int
    residual_um: float

    def z_at(self, x: float, y: float) -> float:
        return self.a * x + self.b * y + self.c

    def tilt_um_per_mm(self) -> tuple[float, float]:
        """Slope in each axis, in micrometers of focus per millimeter of travel."""
        return (self.a * 1000.0, self.b * 1000.0)

    def describe(self) -> str:
        tx, ty = self.tilt_um_per_mm()
        return (f"{self.n_points} points, tilt {tx:+.2f} / {ty:+.2f} um per mm, "
                f"residual {self.residual_um:.2f} um")

    def to_tuple(self) -> tuple[float, float, float]:
        return (self.a, self.b, self.c)


def fit_plane(points: Sequence[Point]) -> FocusPlane:
    """Least-squares plane through focused points. Needs at least three.

    Three points give an exact fit; more are averaged, and the residual reports
    how well a plane actually describes them - a large residual means the slide
    is not flat, or a point was focused on the wrong feature.
    """
    if len(points) < 3:
        raise ValueError(f"need at least 3 focus points, got {len(points)}")

    arr = np.asarray(points, dtype=float)
    if arr.shape[1] != 3:
        raise ValueError("focus points must be (x, y, z) triples")

    design = np.column_stack([arr[:, 0], arr[:, 1], np.ones(len(arr))])
    if np.linalg.matrix_rank(design) < 3:
        raise ValueError(
            "focus points are collinear - they must not lie on one line, "
            "so spread them across the region rather than along one edge"
        )

    coeffs, *_ = np.linalg.lstsq(design, arr[:, 2], rcond=None)
    predicted = design @ coeffs
    residual = float(np.abs(predicted - arr[:, 2]).max())
    return FocusPlane(a=float(coeffs[0]), b=float(coeffs[1]), c=float(coeffs[2]),
                      n_points=len(arr), residual_um=residual)


def plane_from_tuple(values: Optional[Sequence[float]]) -> Optional[FocusPlane]:
    if not values or len(values) < 3:
        return None
    return FocusPlane(a=float(values[0]), b=float(values[1]), c=float(values[2]),
                      n_points=0, residual_um=0.0)
