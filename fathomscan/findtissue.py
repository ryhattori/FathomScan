"""Find the tissue on the slides before scanning them, and plan the areas that hold it.

A quick survey replaces setting corners by hand. One channel, a short exposure, the focus left where it is and
no autofocus: a 4x frame is good enough to tell tissue from glass even a little out of focus. The survey looks
at a sparse set of fields first (every field, or every other one in a checkerboard), learns from them where glass
ends and tissue begins, and then looks only where that can still change the answer: next to a field whose
tissue runs over its edge, outside the box the tissue already found fills. Fields inside the box are scanned
anyway, so they need no look.

What it plans, by default, is one box per searched area - the tissue of one slide - padded by a margin: the
atlas reads each scanned area as one slide of a series, so a slide must stay one area. `split=True` plans one
box per separate group of sections instead (the empty glass between groups is not scanned).

Tissue is the same as the atlas's (atlas.find_sections): brighter than an Otsu level on the log of the smoothed
image, holes filled, pieces closer than a few hundred micrometers joined, and dropped if too small (dust) or
too long and thin (the bright edge of a coverslip, a scratch).

Coordinates are stage micrometers. Frames arrive as the camera gives them; `flip_x` / `flip_y` are the window's
stitch flips (a frame's column runs along +X unless flip_x, its row along +Y unless flip_y), exactly as the
mosaic places tiles.

This module holds no hardware: the window moves the stage, takes each frame and hands it to `Survey.add`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
from scipy import ndimage

MAP_UM = 40.0                # the tissue map's pixel; a section edge is placed to about this
SURVEY_OVERLAP = 0.03        # survey fields only need to leave no gaps
EDGE_BAND = 0.04             # tissue this close to a frame's edge (fraction of the frame) runs over it
MIN_TISSUE_PX = 6            # a frame holds tissue when at least this many map pixels are tissue
MIN_CONTRAST = 0.25          # log units: tissue this much brighter than glass, or nothing was found
THRESHOLD_FRAMES = 300       # the level between glass and tissue is learnt from at most this many frames
EARLY_SAME = 0.05            # an area planned early is kept if the final level is within this of its own
# A slide whose glass glows far brighter than the others' (21 Oct 2026, slot 2: its glass 2.5x theirs) is all above the
# level learnt from every slide at once: the whole searched area was taken for tissue and scanned, label and all. Its
# own level (the same split, of its own map) is used where it is this many times the common one; a slide below it
# keeps the common level (its own would cut the end off a slide whose sections are dim against bright ones).
OWN_LEVEL_ABOVE = 1.3
                             # (run C's maps: within 5% no box edge moved more than 80 um; 10% lower, 640)
HIST_BINS, HIST_TOP = 2048, 12.0     # (on the move: from all of them, counted as they come - log1p of 0-160,000)
MARGIN_UM = 200.0            # the planned boxes reach this far past the tissue
MIN_AREA_MM2 = 0.3           # smaller bright pieces are dust
MIN_SIDE_MM = 0.6            # narrower ones are fibers, scratches, coverslip edges
MAX_ASPECT = 5.0             # and so are pieces longer than this times their width
LONG_THICK_MM = 1.0          # - when also nowhere thicker than this (a column of sections is long, not thin)
# - or when at least RIM_LONG_MM long and narrower than RIM_NARROW_MM: a coverslip's rim (12 Oct 2026: 29-36 mm long,
# 1.8-2.4 mm across, up to 1.7 mm at its thickest - as thick as a section with its ventricles - while every section
# was at least 4.9 mm across, so a column of them that touch is never this narrow)
RIM_LONG_MM = 12.0
RIM_NARROW_MM = 3.0
MIN_THICK_MM = 0.4           # and pieces nowhere thicker than this: a rim, a curled fiber, a scratch
# And a haze: mountant glowing beside the sections (slide 2 of 12 Oct, pointed out by the user), bright enough to pass
# the threshold but with no edge - it fades in over a millimeter or more, where a section's edge steps up from the
# glass within a field's pixel or two. The upper quartile of the brightness gradient along a piece's outline, in
# thresholds per mm: the haze 0.5, the bluntest section of 52 (a dim one) 9.2, the median 18.
MIN_EDGE_PER_MM = 3.0
JOIN_UM = 300.0              # a torn section stays one piece
# A small bright piece far from every section is a speck - dust, a crumb of mounting medium at the coverslip's
# end - not tissue: on the four E7 slides (9 Oct 2026) every such piece was, while the small fragments of torn
# sections all lay within a millimeter of a section. Planned around, a speck would stretch a slide's box by
# millimeters. It is drawn on the overview (magenta) and left out.
SPECK_MM2 = 1.5              # pieces smaller than this
# What else is bright and is not tissue, seen on the first run on the rig (12 Oct 2026, the four E7 slides searched
# a little past their coverslips): the thin bright rim along each coverslip's edge, and the slide's frosted label
# end, which fills the search's whole width. The rim is thinner than any section, so it goes when the mask is
# opened by THIN_UM (whatever of a section is that thin comes back if it lies within NEAR_UM of the rest); the label
# end is found as a band across the searched area (end_bands) and blanked.
THIN_UM = 400.0
NEAR_UM = 400.0
# And a piece of any size within EDGE_NEAR_UM of the searched area's border with no other piece within LONE_GAP_UM:
# on slide 1 of E7 a 2 x 3 mm curl of mountant in the coverslip's corner, bright as tissue. Sections lie in rows
# with the others.
EDGE_NEAR_UM = 1000.0
LONE_GAP_UM = 3000.0         # alone: no other piece within this (the curl was 4.8 mm from any section; sections
                             # in a row lie 0.3-1.5 mm apart)
SPECK_GAP_UM = 1500.0        # further than this from every larger piece are specks


@dataclass
class Cell:
    """One survey field: its area, place in that area's grid, and stage center."""
    area: int
    row: int
    col: int
    x_um: float
    y_um: float
    visited: bool = False
    thumb: Optional[np.ndarray] = None       # the frame, reduced, flat-divided (camera orientation)
    edges: frozenset = frozenset()           # stage directions its tissue runs over: (dc, dr) pairs


@dataclass
class TissueBox:
    """A planned scan area (stage um), and what it holds."""
    name: str
    x0_um: float
    y0_um: float
    x1_um: float
    y1_um: float
    area: int                                 # the searched area it came from
    tissue_mm2: float
    pieces: int
    at_edge: tuple = ()                       # sides where the tissue reaches the searched area's edge

    @property
    def area_mm2(self) -> float:
        return (self.x1_um - self.x0_um) * (self.y1_um - self.y0_um) / 1e6

    def as_tuple(self) -> tuple:
        return (self.x0_um, self.y0_um, self.x1_um, self.y1_um)


def grid_centres(lo: float, hi: float, fov: float, overlap: float = SURVEY_OVERLAP) -> list:
    """Field centers along one axis that cover [lo, hi] with at least `overlap` of a field shared, spread evenly
    from a field's half-width inside each end (a span narrower than a field gets one field in the middle)."""
    span = hi - lo
    if span <= fov:
        return [(lo + hi) / 2.0]
    n = int(math.ceil((span - fov) / (fov * (1.0 - overlap)) - 1e-9)) + 1
    step = (span - fov) / (n - 1)
    return [lo + fov / 2.0 + i * step for i in range(n)]


def otsu(values: np.ndarray, bins: int = 256) -> float:
    """atlas.otsu: the level that best splits `values` in two."""
    hist, edges = np.histogram(values, bins=bins)
    centres = (edges[:-1] + edges[1:]) / 2
    w = np.cumsum(hist)
    m = np.cumsum(hist * centres)
    total = w[-1]
    w1 = total - w
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (m[-1] * w / total - m) ** 2 / (w * w1 / total)
    between[~np.isfinite(between)] = 0
    return float(centres[int(np.argmax(between))])


def otsu_hist(hist: np.ndarray, centres: np.ndarray) -> float:
    """otsu() from a histogram already counted."""
    w = np.cumsum(hist).astype(np.float64)
    m = np.cumsum(hist * centres)
    total = w[-1]
    w1 = total - w
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (m[-1] * w / total - m) ** 2 / (w * w1 / total)
    between[~np.isfinite(between)] = 0
    return float(centres[int(np.argmax(between))])


def _hist_median(hist: np.ndarray, centres: np.ndarray) -> float:
    c = np.cumsum(hist)
    return float(centres[int(np.searchsorted(c, c[-1] / 2.0))])


def reduce_frame(frame: np.ndarray, factor: int) -> np.ndarray:
    """Block mean by `factor` (the frame's edge rows/columns that do not fill a block are dropped)."""
    f = np.asarray(frame, np.float32)
    if factor <= 1:
        return f
    h, w = (f.shape[0] // factor) * factor, (f.shape[1] // factor) * factor
    return f[:h, :w].reshape(h // factor, factor, w // factor, factor).mean(axis=(1, 3))


class Survey:
    """The survey's plan and what it has seen. The window asks `next_position()` for where to look, takes a frame
    there and gives it to `add()`, until `next_position()` returns None; then `plan()` gives the boxes.

    search: the areas to search, (x0, y0, x1, y1) stage um each - a slide's coverslip, say.
    field_um: what one frame covers (the window's measured field).
    every: 1 looks at every field first; 2 at every other one, in a checkerboard (half the fields, and a
        piece of tissue smaller than one field that lies wholly inside a field not looked at can be missed).
    flat: the lamp profile at the frame's own size (or any size: it is reduced to the thumbnail), or None.
    dark: the dark level to subtract (a frame or a number), or None.
    """

    def __init__(self, search: Sequence[tuple], field_um: tuple, *, flip_x: bool = False, flip_y: bool = False,
                 every: int = 2, overlap: float = SURVEY_OVERLAP, flat: Optional[np.ndarray] = None,
                 dark=None, margin_um: float = MARGIN_UM, split: bool = False,
                 names: Optional[Sequence[str]] = None) -> None:
        if not search:
            raise ValueError("nothing to search: give at least one area")
        # what each searched area is called - its planned areas are named after it (slot2; slot2_1, slot2_2 when
        # split), or area1, area2, ... in order when not given
        self.names = list(names) if names else None
        self.search = [(min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])) for b in search]
        self.fov = (float(field_um[0]), float(field_um[1]))
        self.flip_x, self.flip_y = bool(flip_x), bool(flip_y)
        self.every = max(1, int(every))
        self.margin_um = float(margin_um)
        self.split = bool(split)
        self.flat_src, self.dark_src = flat, dark
        self._flat: Optional[np.ndarray] = None
        self._dark = None
        self.cells: list = []
        self.grid: dict = {}                                   # (area, row, col) -> Cell
        for a, (x0, y0, x1, y1) in enumerate(self.search):
            xs = grid_centres(x0, x1, self.fov[0], overlap)
            ys = grid_centres(y0, y1, self.fov[1], overlap)
            for r, y in enumerate(ys):
                cols = range(len(xs)) if r % 2 == 0 else range(len(xs) - 1, -1, -1)   # serpentine
                for c in cols:
                    cell = Cell(a, r, c, xs[c], y)
                    self.cells.append(cell)
                    self.grid[(a, r, c)] = cell
        self.shape = {a: (len(grid_centres(b[1], b[3], self.fov[1], overlap)),
                          len(grid_centres(b[0], b[2], self.fov[0], overlap))) for a, b in enumerate(self.search)}
        self._first = [c for c in self.cells if (c.row + c.col) % self.every == 0]
        self._queue: list = []
        self.phase = "first"                                   # first -> grow -> done
        self.threshold: Optional[float] = None                 # on the flat-divided thumbnails
        self.contrast = 0.0
        self.found = True
        self._um_per_thumb: Optional[tuple] = None
        self._extent: dict = {}                                # area -> tissue box seen so far
        self.specks: dict = {}                                 # area -> pieces left out as specks (plan())
        self.not_tissue: dict = {}                             # area -> bright but no section's shape (plan())
        self.bands: dict = {}                                  # area -> sides with a bright band blanked (plan())
        self.lone: dict = {}                                   # area -> pieces alone at the border, left out (plan())
        self._kept: dict = {}                                  # area -> the pieces planned around (plan())
        self._planned_extent: dict = {}                        # area -> the planned tissue's box (plan())
        self.order: list = []                                  # cells in the order they were looked at
        self.glide_log: list = []                              # a survey without stopping: each strip's timing

    # ------------------------------------------------------------------ where to look

    @property
    def n_planned(self) -> int:
        return len(self._first)

    @property
    def n_visited(self) -> int:
        return len(self.order)

    def next_position(self, at: Optional[tuple] = None) -> Optional[tuple]:
        """The next stage position (x, y) to look at, or None when the survey is done. `at` is where the stage
        is now (the nearest cell left is taken next while growing)."""
        cell = self._next_cell(at)
        if cell is None:
            return None
        self._pending = cell
        return (cell.x_um, cell.y_um)

    def _next_cell(self, at) -> Optional[Cell]:
        if self.phase == "first":
            for c in self._first:
                if not c.visited:
                    return c
            self._start_growing()
        if self.phase == "grow":
            self._queue = [c for c in self._queue if not c.visited and self._worth_a_look(c)]
            if not self._queue:
                self._recheck()
            if not self._queue:
                self.phase = "done"
                return None
            if at is None:
                return self._queue[0]
            return min(self._queue, key=lambda c: (c.x_um - at[0]) ** 2 + (c.y_um - at[1]) ** 2)
        return None

    def _recheck(self) -> None:
        """Growth has stopped. While growing, a field was skipped when the tissue seen so far already covered
        it - but that tissue counted every bright pixel, specks too. Plan for real now and look again at every
        field next to tissue that the planned tissue does not cover."""
        self.plan()
        self._extent = dict(self._planned_extent)
        for c in self.cells:
            if c.visited and (0, 0) in c.edges:
                self._enqueue_from(c)
        self._queue = [c for c in self._queue if not c.visited and self._worth_a_look(c)]

    # ------------------------------------------------------------------ without stopping

    def strips(self, overlap: float = SURVEY_OVERLAP) -> list:
        """The survey without stopping: strips along Y, one per column of fields, (area, x, y_from, y_to) - the
        centers of a strip's first and last frames - snaking within each area. The stage glides along each
        while the camera takes frames as fast as it can; `add_at` places each where the stage was."""
        out = []
        for a, (x0, y0, x1, y1) in enumerate(self.search):
            ys = grid_centres(y0, y1, self.fov[1], overlap)
            for k, x in enumerate(grid_centres(x0, x1, self.fov[0], overlap)):
                lo, hi = ys[0], ys[-1]
                out.append((a, x, lo, hi) if k % 2 == 0 else (a, x, hi, lo))
        return out

    def add_at(self, frame: Optional[np.ndarray], x_um: float, y_um: float, area: int,
               thumb: Optional[np.ndarray] = None) -> Cell:
        """A frame taken at stage (x_um, y_um) while gliding over `area` - wherever it fell. `thumb`: the frame
        already reduced by `_thumb` (taken on the move, placed once the strip's positions are known)."""
        cell = Cell(area, -1, -1, float(x_um), float(y_um), visited=True,
                    thumb=thumb if thumb is not None else self._thumb(frame))
        self._count(cell.thumb)
        self.cells.append(cell)
        self.order.append(cell)
        return cell

    def _count(self, thumb: np.ndarray) -> None:
        """Into the running histogram the level is learnt from (a survey without stopping): the log of the
        smoothed frame, HIST_BINS bins over 0 to HIST_TOP - so finish() has nothing left to read."""
        v = np.log1p(self._smooth(thumb))
        h, _ = np.histogram(v, bins=HIST_BINS, range=(0.0, HIST_TOP))
        self._hist = h if getattr(self, "_hist", None) is None else self._hist + h

    @staticmethod
    def _level_from_hist(hist: np.ndarray) -> tuple:
        """(threshold, contrast) from the running histogram, as _start_growing finds them from the values."""
        edges = np.linspace(0.0, HIST_TOP, HIST_BINS + 1)
        centres = (edges[:-1] + edges[1:]) / 2
        level = otsu_hist(hist, centres)
        k = int(np.searchsorted(centres, level, side="right"))
        lo, hi = hist[:k], hist[k:]
        contrast = (_hist_median(hi, centres[k:]) - _hist_median(lo, centres[:k])) \
            if lo.sum() and hi.sum() else 0.0
        return float(np.expm1(level)), float(contrast)

    def finish(self) -> None:
        """The frames are all in (a survey without stopping): learn the level between glass and tissue."""
        hist = getattr(self, "_hist", None)
        if hist is None or not hist.sum():
            self._start_growing()
        else:
            self.threshold, self.contrast = self._level_from_hist(hist)
            self.found = self.contrast >= MIN_CONTRAST
        self.phase = "done"
        self._queue = []

    # ------------------------------------------------------------------ what was seen

    def add(self, frame: np.ndarray, x_um: Optional[float] = None, y_um: Optional[float] = None) -> Cell:
        """A frame taken at the position `next_position` gave (or at the cell nearest (x_um, y_um))."""
        cell = getattr(self, "_pending", None)
        if x_um is not None and y_um is not None:
            cell = min(self.cells, key=lambda c: (c.x_um - x_um) ** 2 + (c.y_um - y_um) ** 2)
        if cell is None:
            raise ValueError("add() needs a position: call next_position() first")
        self._pending = None
        cell.thumb = self._thumb(frame)
        cell.visited = True
        self.order.append(cell)
        if self.phase == "grow":
            self._classify(cell)
            self._enqueue_from(cell)
        return cell

    def _thumb(self, frame: np.ndarray) -> np.ndarray:
        f = np.asarray(frame, np.float32)
        if self._um_per_thumb is None:
            # reduce to about MAP_UM / 2 per pixel - fine enough for the map, small enough to keep every frame
            um = self.fov[0] / f.shape[1]
            self._factor = max(1, int(MAP_UM / 2.0 / um))
            t_shape = (f.shape[0] // self._factor, f.shape[1] // self._factor)
            self._um_per_thumb = (self.fov[0] / t_shape[1], self.fov[1] / t_shape[0])
            self._frame_shape = f.shape
            if self.dark_src is not None:
                d = self.dark_src
                self._dark = reduce_frame(d, self._factor) if np.ndim(d) == 2 and np.shape(d) == f.shape \
                    else float(np.median(d))
            if self.flat_src is not None:
                fl = np.asarray(self.flat_src, np.float32)
                k = fl.shape[1] / t_shape[1]
                if abs(k - round(k)) < 1e-6 and round(k) >= 1:
                    fl = reduce_frame(fl, int(round(k)))[:t_shape[0], :t_shape[1]]
                else:
                    ys = np.linspace(0, fl.shape[0] - 1, t_shape[0]).astype(np.intp)
                    xs = np.linspace(0, fl.shape[1] - 1, t_shape[1]).astype(np.intp)
                    fl = fl[np.ix_(ys, xs)]
                fl = fl / max(float(np.median(fl)), 1e-6)
                self._flat = np.maximum(fl, 0.05)
        t = reduce_frame(f, self._factor)
        if self._dark is not None:
            t = t - self._dark
        if self._flat is not None and self._flat.shape == t.shape:
            t = t / self._flat
        return np.maximum(t, 0.0)

    def _smooth(self, t: np.ndarray) -> np.ndarray:
        return ndimage.gaussian_filter(t, max(0.7, 20.0 / self._um_per_thumb[0]))

    def _start_growing(self) -> None:
        seen = [c for c in self.cells if c.visited]
        if not seen:
            self.phase = "done"
            return
        # the level from at most THRESHOLD_FRAMES frames spread over the whole survey: a survey without
        # stopping takes some 1,500, and all of them made this 2.6 s for the same level
        sample = seen[::max(1, len(seen) // THRESHOLD_FRAMES)]
        vals = np.concatenate([np.log1p(self._smooth(c.thumb)).ravel() for c in sample])
        level = otsu(vals)
        lo, hi = vals[vals <= level], vals[vals > level]
        self.contrast = float(np.median(hi) - np.median(lo)) if lo.size and hi.size else 0.0
        self.threshold = float(np.expm1(level))
        self.found = self.contrast >= MIN_CONTRAST
        if not self.found:
            # glass only (or tissue everywhere): no split worth trusting, nothing to grow from
            self.phase = "done"
            return
        for c in seen:
            self._classify(c)
        self.phase = "grow"
        for c in seen:
            self._enqueue_from(c)

    def _tissue(self, cell: Cell) -> np.ndarray:
        return self._smooth(cell.thumb) > self.threshold

    def _classify(self, cell: Cell) -> None:
        m = ndimage.binary_opening(self._tissue(cell), iterations=1)
        if m.sum() < MIN_TISSUE_PX:
            cell.edges = frozenset()
            return
        self._grow_extent(cell, m)
        h, w = m.shape
        bh, bw = max(1, int(round(EDGE_BAND * h))), max(1, int(round(EDGE_BAND * w)))
        top, bottom = m[:bh].any(), m[-bh:].any()
        left, right = m[:, :bw].any(), m[:, -bw:].any()
        # camera directions -> stage grid directions (dc along +X, dr along +Y)
        sx = -1 if self.flip_x else 1
        sy = -1 if self.flip_y else 1
        dirs = set()
        horiz = ([-sx] if left else []) + ([sx] if right else [])
        vert = ([-sy] if top else []) + ([sy] if bottom else [])
        for dc in horiz:
            dirs.add((dc, 0))
        for dr in vert:
            dirs.add((0, dr))
        corners = ((m[:bh, :bw].any(), -sx, -sy), (m[:bh, -bw:].any(), sx, -sy),
                   (m[-bh:, :bw].any(), -sx, sy), (m[-bh:, -bw:].any(), sx, sy))
        for hit, dc, dr in corners:
            if hit:
                dirs.add((dc, dr))
        cell.edges = frozenset(dirs) | {(0, 0)}               # (0, 0): this field holds tissue

    def _enqueue_from(self, cell: Cell) -> None:
        for dc, dr in cell.edges:
            if (dc, dr) == (0, 0):
                continue
            nb = self.grid.get((cell.area, cell.row + dr, cell.col + dc))
            if nb is not None and not nb.visited and nb not in self._queue:
                self._queue.append(nb)

    def _worth_a_look(self, cell: Cell) -> bool:
        """A field is worth a look unless the box its tissue would join already covers all of it - it will be
        scanned anyway. (With split boxes every field next to tissue is looked at: it may join two groups.)"""
        if self.split:
            return True
        box = self._tissue_extent(cell.area)
        if box is None:
            return True
        x0, y0, x1, y1 = box
        hw, hh = self.fov[0] / 2.0, self.fov[1] / 2.0
        return not (cell.x_um - hw >= x0 and cell.x_um + hw <= x1 and cell.y_um - hh >= y0 and cell.y_um + hh <= y1)

    def _tissue_extent(self, area: int) -> Optional[tuple]:
        """The stage box the tissue seen so far in `area` fills (frames' tissue pixels, unfiltered)."""
        return self._extent.get(area)

    def _grow_extent(self, cell: Cell, m: np.ndarray) -> None:
        rr, cc = np.nonzero(m)
        if rr.size < MIN_TISSUE_PX:
            return
        px, py = self._stage_of(cell, cc, rr)
        box = (float(px.min()), float(py.min()), float(px.max()), float(py.max()))
        old = self._extent.get(cell.area)
        self._extent[cell.area] = box if old is None else (min(old[0], box[0]), min(old[1], box[1]),
                                                           max(old[2], box[2]), max(old[3], box[3]))

    def _stage_of(self, cell: Cell, cols: np.ndarray, rows: np.ndarray) -> tuple:
        h, w = cell.thumb.shape
        ux, uy = self._um_per_thumb
        sx = -1.0 if self.flip_x else 1.0
        sy = -1.0 if self.flip_y else 1.0
        return (cell.x_um + sx * (np.asarray(cols) + 0.5 - w / 2.0) * ux,
                cell.y_um + sy * (np.asarray(rows) + 0.5 - h / 2.0) * uy)

    # ------------------------------------------------------------------ the map and the plan

    def tissue_map(self, area: int) -> tuple:
        """(image, seen, origin) of one searched area: the flat-divided frames painted on a MAP_UM grid at their
        stage places (rows along +Y, columns along +X), where frames were seen, and the stage (x, y) of pixel
        (0, 0)'s corner."""
        x0, y0, x1, y1 = self.search[area]
        hw, hh = self.fov[0] / 2.0, self.fov[1] / 2.0
        cells = [c for c in self.cells if c.area == area]
        gx0 = min(min(c.x_um for c in cells) - hw, x0)
        gy0 = min(min(c.y_um for c in cells) - hh, y0)
        gx1 = max(max(c.x_um for c in cells) + hw, x1)
        gy1 = max(max(c.y_um for c in cells) + hh, y1)
        W = int(math.ceil((gx1 - gx0) / MAP_UM))
        H = int(math.ceil((gy1 - gy0) / MAP_UM))
        img = np.zeros((H, W), np.float32)
        seen = np.zeros((H, W), bool)
        sx = -1.0 if self.flip_x else 1.0
        sy = -1.0 if self.flip_y else 1.0
        for c in cells:
            if not c.visited:
                continue
            h, w = c.thumb.shape
            ux, uy = self._um_per_thumb
            j0 = max(0, int(math.floor((c.x_um - hw - gx0) / MAP_UM)))
            j1 = min(W, int(math.ceil((c.x_um + hw - gx0) / MAP_UM)))
            i0 = max(0, int(math.floor((c.y_um - hh - gy0) / MAP_UM)))
            i1 = min(H, int(math.ceil((c.y_um + hh - gy0) / MAP_UM)))
            X = gx0 + (np.arange(j0, j1) + 0.5) * MAP_UM
            Y = gy0 + (np.arange(i0, i1) + 0.5) * MAP_UM
            tc = np.floor(sx * (X - c.x_um) / ux + w / 2.0).astype(np.intp)
            tr = np.floor(sy * (Y - c.y_um) / uy + h / 2.0).astype(np.intp)
            okc, okr = (tc >= 0) & (tc < w), (tr >= 0) & (tr < h)
            if not okc.any() or not okr.any():
                continue
            jj, ii = np.arange(j0, j1)[okc], np.arange(i0, i1)[okr]
            patch = c.thumb[np.ix_(tr[okr], tc[okc])]
            sub = img[np.ix_(ii, jj)]
            img[np.ix_(ii, jj)] = np.where(seen[np.ix_(ii, jj)], np.maximum(sub, patch), patch)
            seen[np.ix_(ii, jj)] = True
        return img, seen, (gx0, gy0)

    def plan(self) -> list:
        """The planned scan areas: one per searched area that holds tissue (or one per group, split=True). An area
        planned early (plan_early) at a level within EARLY_SAME of the final one is not planned again."""
        out = []
        self.specks = {}
        self.not_tissue = {}
        self.lone = {}
        self.bands = {}
        self._kept = {}
        self._planned_extent = {}
        if self.threshold is None or not self.found:
            return out
        thr = self.threshold
        done = {}
        for a, res in list(getattr(self, "_early", {}).items()):
            if res is not None and abs(res["threshold"] / thr - 1.0) <= EARLY_SAME:
                done[a] = res
        todo = [a for a in range(len(self.search)) if a not in done]
        if todo:
            # each searched area on its own thread: the map work is numpy and scipy, which let go of the
            # interpreter (four slides: 1.9 s one after another)
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=min(4, len(todo))) as pool:
                for a, res in zip(todo, pool.map(lambda k: self.plan_area(k, thr), todo)):
                    done[a] = res
        self.reused = sorted(set(range(len(self.search))) - set(todo))
        for a in range(len(self.search)):
            res = done[a]
            self.bands[a], self.not_tissue[a], self.lone[a] = res["bands"], res["not_tissue"], res["lone"]
            self._kept[a], self.specks[a] = res["kept"], res["specks"]
            if res["extent"] is not None:
                self._planned_extent[a] = res["extent"]
            out.extend(res["boxes"])
        if self.names:
            for a in range(len(self.search)):
                mine = [b for b in out if b.area == a]
                for j, b in enumerate(mine, 1):
                    b.name = self.names[a] if len(mine) == 1 else f"{self.names[a]}_{j}"
        else:
            for i, b in enumerate(out, 1):
                b.name = f"area{i}"
        return out

    def plan_early(self, area: int) -> None:
        """Plan one searched area now, at the level the frames seen so far give - while the survey goes on over
        the others. plan() keeps it if the final level comes out within EARLY_SAME of this one."""
        hist = getattr(self, "_hist", None)
        if hist is None or not hist.sum():
            return
        thr, contrast = self._level_from_hist(hist)
        if contrast < MIN_CONTRAST:
            return
        res = self.plan_area(area, thr)
        if not hasattr(self, "_early"):
            self._early = {}
        self._early[area] = res

    def plan_area(self, a: int, threshold: float, _glow: bool = True) -> dict:
        """One searched area planned at `threshold`: its boxes and what was left out, as a dict (nothing on the
        survey is changed - so it can run on a thread, and early)."""
        sx0, sy0, sx1, sy1 = self.search[a]
        mine: list = []
        img, seen, (gx0, gy0) = self.tissue_map(a)
        border = (int(round((sy0 - gy0) / MAP_UM)), int(round((sx0 - gx0) / MAP_UM)),
                  int(round((sy1 - gy0) / MAP_UM)), int(round((sx1 - gx0) / MAP_UM)))
        common = threshold
        own = _own_level(img, seen, border)
        if own is not None and own > OWN_LEVEL_ABOVE * threshold:
            threshold = own
        rejected: list = []
        # the slide's label end and the coverslips' rims first: blanked, with BAND_PAD of their edge
        pad = int(round(BAND_PAD_UM / MAP_UM))
        img = img.copy()
        orig = img.copy()
        H, W = img.shape
        ends = end_bands(img, seen, threshold, border)
        rim_edges: dict = {}
        rims = side_rims(img, seen, threshold, border, rim_edges)
        glow = edge_glow(img, seen, threshold, border, skip={r_[0] for r_ in rims}) if _glow else \
            np.zeros(img.shape, bool)
        if glow.any():                                   # a rim's glow into the mountant, where no rim was found
            img[glow] = 0
        # the label: a bright end across the slide's long axis (the searched area's: a slot is a slide, its label
        # at a Y end). A bright band along a long side is a coverslip's rim, found by end_bands too (19 Oct 2026,
        # slot 1: 'right' by both), and a section may lie under it.
        label_sides = ("low Y", "high Y") if (sy1 - sy0) >= (sx1 - sx0) else ("left", "right")
        # ... and a rim is narrow (RIM_WIDE_UM): a band deeper than that along a long side is no rim but sections in
        # bright mountant - blanked, a column of four sections went unscanned in one run of seven (30 Nov 2026, slide 1:
        # the mountant along that side 1.2-1.3 x the level, end_bands' test passed there once, at 5.4 mm)
        wide = int(round(RIM_WIDE_UM / MAP_UM))
        ends = [e for e in ends if e[0] in label_sides or e[2] - e[1] + 1 <= wide]
        found = ends + rims
        labels = [e for e in ends if e[0] in label_sides]
        deepest: dict = {}                               # a side with a slide's end and a rim: the deeper
        for side, first, last in found:
            f0, l0 = deepest.get(side, (first, last))
            deepest[side] = (min(f0, first), max(l0, last))
        bands = [(side, f, l) for side, (f, l) in deepest.items()]
        inner = list(border)                             # the searched area less its bright ends
        for side, first, last in bands:
            if side == "low Y":
                img[:last + pad + 1] = 0
                rejected.append((0, 0, last + 1, W, 0.0))
                inner[0] = max(inner[0], last + pad + 1)
            elif side == "high Y":
                img[max(0, first - pad):] = 0
                rejected.append((first, 0, H, W, 0.0))
                inner[2] = min(inner[2], first - pad)
            elif side == "left":
                img[:, :last + pad + 1] = 0
                rejected.append((0, 0, H, last + 1, 0.0))
                inner[1] = max(inner[1], last + pad + 1)
            else:
                img[:, max(0, first - pad):] = 0
                rejected.append((0, first, H, W, 0.0))
                inner[3] = min(inner[3], first - pad)
        inner = tuple(inner)
        pieces = find_tissue(img, threshold, border=inner, rejected=rejected)
        # followed only into a coverslip's rim, never into the slide's label: no section lies under the label, and
        # the label is bright from end to end, so a section touching it was followed 1 mm in (20 Oct 2026, slot 4:
        # the scan took in the label's edge).
        rim_sides = [s_ for s_ in dict.fromkeys(b_[0] for b_ in bands) if s_ not in {e[0] for e in labels}]
        pieces = _into_rims(pieces, orig, threshold, inner, border, rim_sides, img <= 0)
        pieces, specks = drop_specks(pieces)
        pieces, lone = drop_lone_at_border(pieces, inner)
        res = {"threshold": common, "area_threshold": threshold, "bands": [b[0] for b in bands], "not_tissue": rejected, "lone": lone,
               "glow_mm2": round(float(glow.sum()) * (MAP_UM / 1000.0) ** 2, 1),
               "kept": pieces, "specks": specks + lone, "extent": None, "boxes": mine}
        if not pieces:
            return res
        groups = [pieces] if not self.split else _groups(pieces, self.fov)
        # no box crosses the slide's label end (the margin, or anything the plan let reach it, would scan the
        # label's edge: 20 Oct 2026, slot 4) - a coverslip's rim may have a section under it, the label not
        lim = [sx0, sy0, sx1, sy1]
        for side, first, last in labels:
            if side == "low Y":
                lim[1] = max(lim[1], gy0 + (last + pad + 1) * MAP_UM)
            elif side == "high Y":
                lim[3] = min(lim[3], gy0 + (first - pad) * MAP_UM)
            elif side == "left":
                lim[0] = max(lim[0], gx0 + (last + pad + 1) * MAP_UM)
            else:
                lim[2] = min(lim[2], gx0 + (first - pad) * MAP_UM)
        # where taking the glow off moved the tissue's outline in, those sides reach GLOW_MARGIN_UM further
        moved = {}
        if glow.any():
            full = Survey.plan_area(self, a, common, _glow=False)["extent"]
            if full is not None:
                gr0 = min(p[0] for p in pieces); gc0 = min(p[1] for p in pieces)
                gr1 = max(p[2] for p in pieces); gc1 = max(p[3] for p in pieces)
                now = (gx0 + gc0 * MAP_UM, gy0 + gr0 * MAP_UM, gx0 + gc1 * MAP_UM, gy0 + gr1 * MAP_UM)
                moved = {"x0": now[0] > full[0] + MAP_UM, "y0": now[1] > full[1] + MAP_UM,
                         "x1": now[2] < full[2] - MAP_UM, "y1": now[3] < full[3] - MAP_UM}
        rim_bright = None
        if rim_edges:                                    # tissue-bright (as _into_rims' cut), not the rim's glow
            sm_ = ndimage.gaussian_filter(np.asarray(orig, np.float32), max(1.0, 20.0 / MAP_UM))
            kept_ = (sm_ > threshold) & (img > 0)
            level_ = float(np.median(sm_[kept_])) if kept_.any() else threshold
            rim_bright = sm_ > max(threshold, RIM_CUT_LEVEL * level_)
        ext = None
        for g in groups:
            r0 = min(p[0] for p in g); c0 = min(p[1] for p in g)
            r1 = max(p[2] for p in g); c1 = max(p[3] for p in g)
            tx0, tx1 = gx0 + c0 * MAP_UM, gx0 + c1 * MAP_UM
            ty0, ty1 = gy0 + r0 * MAP_UM, gy0 + r1 * MAP_UM
            edge = tuple(side for side, hit in (("left", tx0 <= sx0 + MAP_UM), ("right", tx1 >= sx1 - MAP_UM),
                                               ("low Y", ty0 <= sy0 + MAP_UM), ("high Y", ty1 >= sy1 - MAP_UM))
                         if hit)
            ext = (tx0, ty0, tx1, ty1) if ext is None else (
                min(ext[0], tx0), min(ext[1], ty0), max(ext[2], tx1), max(ext[3], ty1))
            m = {k_: self.margin_um + (GLOW_MARGIN_UM if moved.get(k_) else 0.0) for k_ in ("x0", "y0", "x1", "y1")}
            bx0, by0 = max(lim[0], tx0 - m["x0"]), max(lim[1], ty0 - m["y0"])
            bx1, by1 = min(lim[2], tx1 + m["x1"]), min(lim[3], ty1 + m["y1"])
            # sections against a coverslip's rim (25 Nov 2026, slot 1: a column of small bulb sections touching the
            # rim lost 0.3-0.6 mm of their edges, the rim's blank reaching into them): the box reaches back to the
            # rim's inner edge as most rows see it, plus the margin - only on a rim's side (never the label's), only
            # where the group's tissue meets the blank
            touch = RIM_TOUCH_PX
            for side_, px in rim_edges.items():
                if side_ not in rim_sides or not _runs_under_rim(rim_bright, side_, px, inner, (r0, c0, r1, c1)):
                    continue
                if side_ == "left" and c0 <= inner[1] + touch:
                    bx0 = max(lim[0], min(bx0, gx0 + px * MAP_UM - self.margin_um))
                elif side_ == "right" and c1 >= inner[3] - touch:
                    bx1 = min(lim[2], max(bx1, gx0 + (px + 1) * MAP_UM + self.margin_um))
                elif side_ == "low Y" and r0 <= inner[0] + touch:
                    by0 = max(lim[1], min(by0, gy0 + px * MAP_UM - self.margin_um))
                elif side_ == "high Y" and r1 >= inner[2] - touch:
                    by1 = min(lim[3], max(by1, gy0 + (px + 1) * MAP_UM + self.margin_um))
            if bx1 <= bx0 or by1 <= by0:                    # nothing left off the label
                continue
            mine.append(TissueBox("", bx0, by0, bx1, by1, a, sum(p[4] for p in g), len(g), edge))
        res["extent"] = ext
        return res

    def label(self, area: int) -> str:
        """What a searched area is called, for people: slot 2, or search area 2."""
        if self.names:
            n = self.names[area]
            return n.replace("slot", "slot ", 1) if n.startswith("slot") else n
        return f"search area {area + 1}"


BAND_FRAC = 0.7              # a slide's end: this much of a column bright from the side to the band's edge
BAND_DARK = 0.2              # and beyond its edge, no more than this bright
BAND_GAP_UM = 300.0          # over this much: the glass between the coverslip's end and the first sections
BAND_REACH_UM = 8000.0       # a band's edge lies within this of the side
BAND_AGREE = 0.5             # at least this share of the columns finds an edge
BAND_SPREAD_UM = 1000.0      # and their edges lie within this of one row
BAND_PAD_UM = 120.0          # and this much more of the band's inner edge is blanked
# A section can lie partly under a coverslip's rim (19 Oct 2026, slide 1: the rim found 1.7 mm deep, a section running
# into it): blanking the rim cut the section's edge off the plan. A piece that touches a blanked rim is followed into
# it, as far as its bright pixels run on unbroken, up to this far - a section only (RIM_TOUCH_MM2): along a rim bright
# from end to end, "still bright" cannot tell tissue from rim, and a bulb fragment beside it pulled a box 1 mm out.
RIM_TOUCH_UM = 1000.0
RIM_TOUCH_MM2 = 0.5          # (5.0 until 2 Dec 2026: small olfactory-bulb sections against slide 1's rim were not
                             # followed, the parts of them under the rim's band left unscanned in 1 of 3 repeats)
RIM_CUT_SHARE = 0.5          # a piece shorter along the rim than RIM_CUT_UM: cut over this share of its own length
RIM_BODY_UM = 400.0          # its body this far in from the cut
RIM_TOUCH_PX = 3             # a group's tissue this close (map pixels) to a blanked rim meets it (plan_area)
RIM_CUT_UM = 1000.0          # over at least this much of the cut edge
# ... and tissue-bright there, edge and body: at least this share of the area's median tissue level. Rim glow beside
# a section passes the plain threshold (23 Oct 2026, E7 slide 2 with the survey's frames placed right: the glow at the
# sections' outer edges 1630 against tissue 4040, threshold 1110) and was followed 1 mm into both rims, a column of
# fields more to scan.
RIM_CUT_LEVEL = 0.6


RIM_REACH_UM = 6000.0        # a coverslip's rim lies within this of a side of the searched area
RIM_WIDE_UM = 3000.0         # and is a bright stripe narrower than this (sections: 4.9 mm across at least)
# A coverslip's rim glowing into the mountant beside it (12 Nov 2026, slot 4: the glass 0.6k beside the rim, 0.2k
# elsewhere, the level 0.73k): rim and glow 0.6-4.4 mm wide and ragged, so no straight rim was found (side_rims), and
# the glow joined the sections into one piece that ran the slide's whole length - 50 mm scanned for 31 mm of sections.
# Where side_rims finds no rim on a long side, each row is walked in from the rim's sharp peak while the glow keeps
# fading (edge_glow) and that is blanked - never within GLOW_PROTECT_UM of a section's body. Checked on the 18 saved
# surveys (61 areas): only the two 12 Nov ones change (slot 4 566 -> 345 mm2, slot 2 1167 -> 1087), every one of their
# 65 registered sections still inside its box.
GLOW_REACH_UM = 3000.0       # the rim's peak within this of the side
GLOW_FADE_UM = 6000.0        # its glow followed at most this far in
GLOW_NARROW_UM = 600.0       # a rim is a sharp line: within this inward it falls below GLOW_NARROW_DROP of its peak
GLOW_NARROW_DROP = 0.75
GLOW_AGREE = 0.4             # the rim's line found in at least this share of the side's rows (a speck is not a rim)
GLOW_RISE = 1.04             # a rise of more than this stops the walk: something begins
GLOW_EDGE = 3.0              # so does a step this steep, past the rim (thresholds per mm: haze 0.5, sections >= 9)
GLOW_FADED = 1.15            # the walk counts where it fades to within this of the level ...
GLOW_SMOOTH_UM = 500.0       # ... or falls smoothly at least this far before something rises (else only the rim goes)
GLOW_CORE_UM = 400.0         # a section's body: the bright tissue left, after an opening this wide (a rim is thinner)
GLOW_PROTECT_UM = 1000.0     # nothing within this of a body is glow
GLOW_MARGIN_UM = 300.0       # and a box's side that taking the glow off moved in reaches this much further
RIM_AGREE = 0.4              # in at least this share of the rows (columns) looked at, at one place


def _own_level(img: np.ndarray, seen: np.ndarray, border: tuple) -> Optional[float]:
    """A searched area's own level between glass and tissue: Survey's split (_level_from_hist) of its own map within
    `border`; None if it shows no tissue against glass (MIN_CONTRAST)."""
    b0, d0, b1, d1 = (max(0, int(v)) for v in border)
    v = np.log1p(np.asarray(img[b0:b1, d0:d1], np.float64)[seen[b0:b1, d0:d1]])
    if not v.size:
        return None
    hist, _ = np.histogram(v, bins=HIST_BINS, range=(0.0, HIST_TOP))
    level, contrast = Survey._level_from_hist(hist)
    return level if contrast >= MIN_CONTRAST else None


def _runs_under_rim(bright: np.ndarray, side: str, edge: int, inner: tuple, box: tuple) -> bool:
    """Whether a group's tissue (its box in map pixels, r0, c0, r1, c1) runs on across the strip a rim's blank took
    beyond the rim's own inner edge (`edge`, side_rims' inner_edges): bright at that edge and just inside the blank in
    at least RIM_CUT_UM of the group's rows (columns) - a section lying against the rim, not glass beside it."""
    r0, c0, r1, c1 = box
    need = max(1, int(round(RIM_CUT_UM / MAP_UM)))
    body = int(round(RIM_BODY_UM / MAP_UM))              # and its body this far further in (a rim's glow fades)
    H, W = bright.shape
    if side in ("left", "right"):
        a, b = (edge, inner[1]) if side == "left" else (edge, inner[3] - 1)
        c = b + body if side == "left" else b - body
        if not (0 <= a < W and 0 <= b < W and 0 <= c < W) or a == b:
            return False
        lo, hi = min(a, b), max(a, b)                    # bright across the whole strip, not only at its ends
        return int((bright[r0:r1, lo:hi + 1].all(axis=1) & bright[r0:r1, c]).sum()) >= need
    a, b = (edge, inner[0]) if side == "low Y" else (edge, inner[2] - 1)
    c = b + body if side == "low Y" else b - body
    if not (0 <= a < H and 0 <= b < H and 0 <= c < H) or a == b:
        return False
    lo, hi = min(a, b), max(a, b)
    return int((bright[lo:hi + 1, c0:c1].all(axis=0) & bright[c, c0:c1]).sum()) >= need


def _into_rims(pieces: list, img: np.ndarray, threshold: float, inner: tuple, border: tuple, sides: list,
               blanked: np.ndarray) -> list:
    """Sections cut by a blanked band (`inner`: the searched area less its bands, map pixels) followed into it on the
    unblanked map - a section lying partly under a coverslip's rim. Only where the band cut it: along the rows (columns)
    where the section is bright at the band's edge AND its body RIM_BODY_UM further in, at least RIM_CUT_UM of them
    together; followed there while those stay bright, up to RIM_TOUCH_UM. A section that merely ends near the rim, or
    rim left attached to it, is not cut there, and its box is left as it was. (r0, c0, r1, c1, mm2) as find_tissue."""
    if not sides:
        return pieces
    sm = ndimage.gaussian_filter(np.asarray(img, np.float32), max(1.0, 20.0 / MAP_UM))
    bright = sm > threshold
    kept = bright & ~blanked                               # what the pieces were found in
    level = float(np.median(sm[kept])) if kept.any() else threshold
    cut = kept & (sm > RIM_CUT_LEVEL * level)              # tissue-bright, not rim glow (RIM_CUT_LEVEL)
    reach = int(round(RIM_TOUCH_UM / MAP_UM))
    body = int(round(RIM_BODY_UM / MAP_UM))
    need = int(round(RIM_CUT_UM / MAP_UM))
    H, W = bright.shape
    out = []
    for p in pieces:
        r0, c0, r1, c1 = p[:4]
        if p[4] < RIM_TOUCH_MM2:
            out.append(p)
            continue
        along_r = max(1, int(round(RIM_CUT_SHARE * (r1 - r0))))     # a small piece: its own share of rows (columns)
        along_c = max(1, int(round(RIM_CUT_SHARE * (c1 - c0))))
        R0, C0, R1, C1 = r0, c0, r1, c1
        for side in sides:
            if side in ("right", "left"):
                if side == "right" and c1 >= inner[3] - 2:
                    e = min(c1, inner[3]) - 1
                    b_, step, stop = e - body, 1, min(W, inner[3] + reach, border[3])
                elif side == "left" and c0 <= inner[1] + 2:
                    e = max(c0, inner[1])
                    b_, step, stop = e + body, -1, max(-1, inner[1] - reach - 1, border[1] - 1)
                else:
                    continue
                if not (0 <= b_ < W):
                    continue
                rows = cut[r0:r1, e] & cut[r0:r1, b_]
                need_ = min(need, along_r)
                if rows.sum() < need_:
                    continue
                c = e + step
                while c != stop and (bright[r0:r1, c] & rows).sum() >= need_:
                    c += step
                if side == "right":
                    C1 = max(C1, c)
                else:
                    C0 = min(C0, c + 1)
            else:
                if side == "high Y" and r1 >= inner[2] - 2:
                    e = min(r1, inner[2]) - 1
                    b_, step, stop = e - body, 1, min(H, inner[2] + reach, border[2])
                elif side == "low Y" and r0 <= inner[0] + 2:
                    e = max(r0, inner[0])
                    b_, step, stop = e + body, -1, max(-1, inner[0] - reach - 1, border[0] - 1)
                else:
                    continue
                if not (0 <= b_ < H):
                    continue
                cols = cut[e, c0:c1] & cut[b_, c0:c1]
                need_ = min(need, along_c)
                if cols.sum() < need_:
                    continue
                r = e + step
                while r != stop and (bright[r, c0:c1] & cols).sum() >= need_:
                    r += step
                if side == "high Y":
                    R1 = max(R1, r)
                else:
                    R0 = min(R0, r + 1)
        out.append((R0, C0, R1, C1) + tuple(p[4:]))
    return out


def side_rims(img: np.ndarray, seen: np.ndarray, threshold: float, border: tuple, inner_edges: dict = None) -> list:
    """The coverslips' rims: a narrow bright stripe straight along a side of the searched area, as (side, first,
    last) - from the side to the rim's inner edge, map pixels, to blank like a slide's end.

    Walked in from the side, each row (column) meets the rim as its first bright stretch narrower than RIM_WIDE_UM
    with glass beyond it (BAND_GAP_UM mostly dark); where at least RIM_AGREE of them meet it within BAND_SPREAD_UM
    of one place, that is the rim. A rim is as thick as a section in places and touches the sections near it
    (E7 slide 3: one piece with the left column of sections, 9.5 mm across), so no rule on pieces can drop it
    without the sections; found as a line, it goes before there are pieces.

    The blank reaches the 90th percentile of the rows' ends near the commonest one, so a rim thicker in places goes
    whole. Rows where a small section lies against the rim count it in (rim and section narrower than RIM_WIDE_UM
    together), so that edge can lie in the sections: `inner_edges`, when given, gets for each side the map pixel just
    inside the rim as most rows see it (the median end), for plan_area to keep such sections whole."""
    sm = ndimage.gaussian_filter(np.asarray(img, np.float32), max(1.0, 20.0 / MAP_UM))
    bright = (sm > threshold) & seen
    b0, d0, b1, d1 = (max(0, v) for v in border)
    b1, d1 = min(b1, img.shape[0]), min(d1, img.shape[1])
    reach = int(round(RIM_REACH_UM / MAP_UM))
    wide = int(round(RIM_WIDE_UM / MAP_UM))
    gap = max(2, int(round(BAND_GAP_UM / MAP_UM)))
    tol = max(1, int(round(BAND_SPREAD_UM / 2 / MAP_UM)))
    out = []
    for side in ("left", "right", "low Y", "high Y"):
        if side == "left":
            B, S = bright[b0:b1, d0:min(d1, d0 + reach)], seen[b0:b1, d0:min(d1, d0 + reach)]
        elif side == "right":
            B, S = bright[b0:b1, max(d0, d1 - reach):d1][:, ::-1], seen[b0:b1, max(d0, d1 - reach):d1][:, ::-1]
        elif side == "low Y":
            B, S = bright[b0:min(b1, b0 + reach), d0:d1].T, seen[b0:min(b1, b0 + reach), d0:d1].T
        else:
            B, S = bright[max(b0, b1 - reach):b1, d0:d1][::-1].T, seen[max(b0, b1 - reach):b1, d0:d1][::-1].T
        n_lines, n_in = B.shape
        if n_in <= gap + 2:
            continue
        ends, asked = [], 0
        for i in range(n_lines):
            b, s = B[i], S[i]
            if s.sum() < 0.5 * n_in:
                continue
            asked += 1
            on = np.nonzero(b)[0]
            if not on.size:
                continue
            start = int(on[0])
            stop = start
            while stop + 1 < n_in and (b[stop + 1] or not s[stop + 1]):
                stop += 1
            if stop - start + 1 >= wide:
                continue
            beyond_b, beyond_s = b[stop + 1:stop + 1 + gap], s[stop + 1:stop + 1 + gap]
            if beyond_s.sum() >= gap // 2 and beyond_b.sum() <= BAND_DARK * beyond_s.sum():
                ends.append(stop)
        if not asked or len(ends) < RIM_AGREE * asked:
            continue
        ends = np.array(ends)
        counts = [(np.abs(ends - e) <= tol).sum() for e in ends]
        e0 = int(ends[int(np.argmax(counts))])
        if max(counts) < RIM_AGREE * asked:
            continue
        e = int(np.percentile(ends[np.abs(ends - e0) <= tol], 90))
        if inner_edges is not None:                      # the median end of the rows near the commonest
            em = int(round(float(np.median(ends[np.abs(ends - e0) <= tol]))))
            inner_edges[side] = {"left": d0 + em + 1, "right": d1 - 2 - em, "low Y": b0 + em + 1,
                                 "high Y": b1 - 2 - em}[side]
        if side == "left":
            out.append((side, d0, d0 + e))
        elif side == "right":
            out.append((side, d1 - 1 - e, d1 - 1))
        elif side == "low Y":
            out.append((side, b0, b0 + e))
        else:
            out.append((side, b1 - 1 - e, b1 - 1))
    return out


def edge_glow(img: np.ndarray, seen: np.ndarray, threshold: float, border: tuple, skip=()) -> np.ndarray:
    """The glow of a coverslip's rim into the mountant along the searched area's long sides (left, right; not those
    in `skip`, where side_rims found the rim): each row walked in from the rim's sharp peak (within GLOW_REACH_UM of
    the side, GLOW_NARROW_UM wide) while the smoothed brightness keeps falling, above the level and without a steep
    step (GLOW_RISE, GLOW_EDGE) - all of it where it fades out (GLOW_FADED) or falls smoothly far (GLOW_SMOOTH_UM),
    else the rim's peak alone (a section lies against the rim). Never within GLOW_PROTECT_UM of a section's body.
    A mask on the map."""
    sm = ndimage.gaussian_filter(np.asarray(img, np.float32), 1.5)
    b0, d0, b1, d1 = (max(0, int(v)) for v in border)
    b1, d1 = min(b1, img.shape[0]), min(d1, img.shape[1])
    reach, fade = int(GLOW_REACH_UM / MAP_UM), int(GLOW_FADE_UM / MAP_UM)
    w = max(1, int(GLOW_NARROW_UM / MAP_UM))
    out = np.zeros(img.shape, bool)
    for side in ("left", "right"):
        if side in skip:
            continue
        mine = np.zeros(img.shape, bool)
        asked = rims = 0
        for r in range(b0, b1):
            row = sm[r, d0:d1] if side == "left" else sm[r, d0:d1][::-1]
            s = seen[r, d0:d1] if side == "left" else seen[r, d0:d1][::-1]
            if s[:reach].sum() < reach // 2:
                continue
            asked += 1
            p = int(np.argmax(np.where(s[:reach], row[:reach], -1)))
            if row[p] <= threshold or p + w >= len(row) or row[p + 1:p + w + 1].min() > GLOW_NARROW_DROP * row[p]:
                continue                                    # no rim's sharp line here
            rims += 1
            steep = np.abs(np.diff(row)) / threshold / (MAP_UM / 1000.0)
            k, lo = p, row[p]
            while (k + 1 < min(len(row), p + fade) and row[k + 1] <= lo * GLOW_RISE and row[k + 1] > threshold
                   and (k <= p + w or steep[k] < GLOW_EDGE)):
                k += 1
                lo = min(lo, row[k])
            if k + 1 < len(row) and row[k + 1] <= threshold:
                lo = row[k + 1]                             # faded out to glass
            if lo > GLOW_FADED * threshold and (k - p) * MAP_UM < GLOW_SMOOTH_UM:
                k = p                                       # stopped bright and soon: the rim's peak alone
                while k + 1 < len(row) and row[k + 1] < row[k] and row[k + 1] > 0.5 * row[p]:
                    k += 1
            idx = np.arange(0, k + 1)
            mine[r, d0 + idx if side == "left" else d1 - 1 - idx] = True
        if asked and rims >= GLOW_AGREE * asked:            # a rim runs along this side (not a speck near it)
            out |= mine
    if not out.any():
        return out
    bright = (sm > threshold) & seen & ~out
    rad = max(1, int(round(GLOW_CORE_UM / MAP_UM)))
    core = ndimage.binary_opening(bright, structure=_disk(rad))
    return out & ~(ndimage.distance_transform_edt(~core) * MAP_UM <= GLOW_PROTECT_UM)


def end_bands(img: np.ndarray, seen: np.ndarray, threshold: float, border: tuple) -> list:
    """The bright ends of the searched area - the slide's frosted label end beyond the coverslip - as
    (side, first, last) rows or columns, map pixels, from the side to the band's inner edge.

    A slide's end is bright from the side of the searched area up to a straight edge (the coverslip's end), with
    glass beyond it. So each column, walked in from the side, has its first edge where the stretch walked so far
    is mostly bright (BAND_FRAC) and the next BAND_GAP_UM mostly dark (BAND_DARK). Writing on the label stops a
    column early, a section touching the end runs one late; the band's edge is the columns' upper quartile, if
    most of them find one (BAND_AGREE) and they agree (BAND_SPREAD_UM). Rows through sections never look like
    this: their bright stretches are sections, with glass between. (On the rig, 12 Oct 2026, a rule on the rows'
    bright share ran from the label into a row of sections.)"""
    sm = ndimage.gaussian_filter(np.asarray(img, np.float32), max(1.0, 20.0 / MAP_UM))
    bright = (sm > threshold) & seen
    b0, d0, b1, d1 = (max(0, v) for v in border)
    b1, d1 = min(b1, img.shape[0]), min(d1, img.shape[1])
    reach = int(round(BAND_REACH_UM / MAP_UM))
    gap = max(2, int(round(BAND_GAP_UM / MAP_UM)))
    out = []
    for side in ("low Y", "high Y", "left", "right"):
        if side == "low Y":
            B, S = bright[b0:min(b1, b0 + reach), d0:d1], seen[b0:min(b1, b0 + reach), d0:d1]
        elif side == "high Y":
            B, S = bright[max(b0, b1 - reach):b1, d0:d1][::-1], seen[max(b0, b1 - reach):b1, d0:d1][::-1]
        elif side == "left":
            B, S = bright[b0:b1, d0:min(d1, d0 + reach)].T, seen[b0:b1, d0:min(d1, d0 + reach)].T
        else:
            B, S = bright[b0:b1, max(d0, d1 - reach):d1].T[::-1], seen[b0:b1, max(d0, d1 - reach):d1].T[::-1]
        n_in, n_cols = B.shape
        if n_in <= gap + 1:
            continue
        cols = S.sum(axis=0) >= 0.5 * n_in               # columns looked at well enough to ask
        asked = int(cols.sum())
        if not asked:
            continue
        Bf, Sf = B.astype(np.float32), S.astype(np.float32)
        cum, cum_seen = np.cumsum(Bf, axis=0), np.cumsum(Sf, axis=0)
        # beyond each row: the next `gap` rows' bright and looked-at counts
        nb = np.zeros_like(Bf)
        ns = np.zeros_like(Sf)
        for k in range(1, gap + 1):
            nb[:-k] += Bf[k:]
            ns[:-k] += Sf[k:]
        cand = B & (cum >= BAND_FRAC * np.maximum(cum_seen, 1)) & (ns >= gap // 2) & (nb <= BAND_DARK * ns)
        cand[:, ~cols] = False
        # the coverslip's end is one straight edge: the row the most columns have an edge near
        tol = max(1, int(round(BAND_SPREAD_UM / 2 / MAP_UM)))
        near = ndimage.maximum_filter1d(cand.astype(np.uint8), 2 * tol + 1, axis=0) > 0
        score = near.sum(axis=1)
        e0 = int(np.argmax(score))
        if score[e0] < BAND_AGREE * asked:
            continue
        # the band reaches each agreeing column's edge near that row: their upper quartile
        rows = [int(np.nonzero(cand[max(0, e0 - tol):e0 + tol + 1, j])[0].max()) + max(0, e0 - tol)
                for j in np.nonzero(near[e0])[0]]
        e = int(round(np.percentile(rows, 75)))
        if side == "low Y":
            out.append((side, b0, b0 + e))
        elif side == "high Y":
            out.append((side, b1 - 1 - e, b1 - 1))
        elif side == "left":
            out.append((side, d0, d0 + e))
        else:
            out.append((side, d1 - 1 - e, d1 - 1))
    return out


def _closing(mask: np.ndarray, n: int) -> np.ndarray:
    """ndimage.binary_closing(mask, iterations=n) with nothing beyond the edge (the 4-neighbor cross), from
    taxicab distances - as atlas._closing does without its compiled kernel: two distance transforms instead of 2n
    passes over the map (1.1 s of a 2.4 s plan, 12 Oct 2026)."""
    if not mask.any():
        return np.zeros(mask.shape, bool)
    grown = ndimage.distance_transform_cdt(~mask, metric="taxicab") <= n
    h, w = mask.shape
    rows, cols = np.arange(h), np.arange(w)
    edge = np.minimum.outer(np.minimum(rows, h - 1 - rows), np.minimum(cols, w - 1 - cols)) + 1
    if grown.all():
        return edge > n
    return np.minimum(ndimage.distance_transform_cdt(grown, metric="taxicab"), edge) > n


def _dilate_disk(mask: np.ndarray, r: int) -> np.ndarray:
    """ndimage.binary_dilation(mask, structure=_disk(r)), from one distance transform: a pixel is set when the
    nearest set pixel lies within r (a 21 x 21 disk was most of a 2.4 s plan, 12 Oct 2026)."""
    if not mask.any():
        return np.zeros(mask.shape, bool)
    return ndimage.distance_transform_edt(~mask) <= r


def _open_disk(mask: np.ndarray, r: int) -> np.ndarray:
    """ndimage.binary_opening(mask, structure=_disk(r)): eroded where the nearest unset pixel (beyond the edge
    counts as unset) lies further than r, then dilated by r."""
    if not mask.any():
        return np.zeros(mask.shape, bool)
    eroded = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1] > r
    return _dilate_disk(eroded, r)


def _disk(r: int) -> np.ndarray:
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def find_tissue(img: np.ndarray, threshold: float, um_per_px: float = MAP_UM, border: Optional[tuple] = None,
                rejected: Optional[list] = None, features: Optional[list] = None) -> list:
    """Tissue pieces on a map: (r0, c0, r1, c1, mm2) boxes in map pixels, by atlas.find_sections' rules - and
    without lines thinner than THIN_UM, rims, fibers and hazes (MIN_THICK_MM, MIN_EDGE_PER_MM). Pieces dropped for
    their shape go to `rejected`. `border` (the searched area, map pixels) is not used here any more; it is kept
    for callers."""
    sm = ndimage.gaussian_filter(np.asarray(img, np.float32), max(1.0, 20.0 / um_per_px))
    raw = sm > threshold
    tissue = ndimage.binary_fill_holes(raw)
    r_thin = max(1, int(round(THIN_UM / um_per_px / 2)))
    core = _open_disk(tissue, r_thin)
    near = _dilate_disk(core, max(1, int(round(NEAR_UM / um_per_px))))
    tissue = tissue & near
    n_join = max(1, int(round(JOIN_UM / um_per_px / 2)))
    joined = _closing(np.pad(tissue, n_join), n_join)[n_join:-n_join, n_join:-n_join]   # nothing beyond the edge is lost
    lab, _ = ndimage.label(joined)
    grad = ndimage.gaussian_gradient_magnitude(np.asarray(img, np.float32), 1.0) / max(threshold, 1e-9) \
        / (um_per_px / 1000.0)
    blank = ndimage.binary_dilation(np.asarray(img) <= 0, iterations=3)    # not looked at, or blanked: no edge there
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None:
            continue
        mm2 = float(np.sum(tissue[sl] & (lab[sl] == i))) * (um_per_px / 1000.0) ** 2
        h_mm = (sl[0].stop - sl[0].start) * um_per_px / 1000.0
        w_mm = (sl[1].stop - sl[1].start) * um_per_px / 1000.0
        box = (sl[0].start, sl[1].start, sl[0].stop, sl[1].stop, mm2)
        if mm2 < MIN_AREA_MM2:
            continue
        # its thickest point, from the bright pixels themselves: filling the loops of a curled fiber would make
        # it look solid
        own = np.pad(raw[sl] & (lab[sl] == i), 1)
        thick_mm = 2.0 * float(ndimage.distance_transform_edt(own).max()) * um_per_px / 1000.0
        piece = raw[sl] & (lab[sl] == i)
        rim = piece & ~ndimage.binary_erosion(piece) & ~blank[sl]
        edge = float(np.percentile(grad[sl][rim], 75)) if rim.sum() >= 8 else float("inf")
        if features is not None:
            features.append((box, thick_mm, float(own.sum()) * (um_per_px / 1000.0) ** 2 / max(h_mm, w_mm), edge))
        # long and thin: a long piece only when it is also thin - a column of sections that touch is long
        # too, and on the rig (12 Oct 2026) one was thrown away whole for its shape alone
        long_thin = (max(h_mm, w_mm) > MAX_ASPECT * min(h_mm, w_mm) and thick_mm < LONG_THICK_MM) or \
            (max(h_mm, w_mm) >= RIM_LONG_MM and min(h_mm, w_mm) < RIM_NARROW_MM)
        if min(h_mm, w_mm) < MIN_SIDE_MM or long_thin or thick_mm < MIN_THICK_MM or edge < MIN_EDGE_PER_MM:
            if rejected is not None:
                rejected.append(box)
            continue
        out.append(box)
    return out



def drop_specks(pieces: list, um_per_px: float = MAP_UM) -> tuple:
    """(kept, specks): pieces under SPECK_MM2 further than SPECK_GAP_UM from every piece at least that big are
    specks (with no piece that big, nothing is)."""
    big = [p for p in pieces if p[4] >= SPECK_MM2]
    if not big:
        return pieces, []
    gap = SPECK_GAP_UM / um_per_px
    kept, specks = [], []
    for p in pieces:
        if p[4] >= SPECK_MM2:
            kept.append(p)
            continue
        near = min(math.hypot(max(0, max(p[0], b[0]) - min(p[2], b[2])), max(0, max(p[1], b[1]) - min(p[3], b[3])))
                   for b in big)
        (kept if near <= gap else specks).append(p)
    return kept, specks


def _gap(a: tuple, b: tuple) -> float:
    return math.hypot(max(0, max(a[0], b[0]) - min(a[2], b[2])), max(0, max(a[1], b[1]) - min(a[3], b[3])))


def drop_lone_at_border(pieces: list, border: tuple, um_per_px: float = MAP_UM) -> tuple:
    """(kept, dropped): pieces within EDGE_NEAR_UM of the border's sides are dropped when no other piece lies within
    LONE_GAP_UM, or when they are smaller than SPECK_MM2. That band along the coverslip's edge is where dust and
    mountant collect: on the E7 slides and those of 12 Oct every small piece in it was debris (0.3-0.8 mm2, 0.36-0.57
    mm thick at most), while every small torn fragment of a section lay further in. A single piece is kept: it may be
    all the slide holds."""
    if len(pieces) < 2:
        return pieces, []
    near, gap = EDGE_NEAR_UM / um_per_px, LONE_GAP_UM / um_per_px
    b0, d0, b1, d1 = border
    kept, dropped = [], []
    for p in pieces:
        at_edge = p[0] - b0 <= near or b1 - p[2] <= near or p[1] - d0 <= near or d1 - p[3] <= near
        alone = all(_gap(p, q) > gap for q in pieces if q is not p)
        (dropped if at_edge and (alone or p[4] < SPECK_MM2) else kept).append(p)
    return kept, dropped


def _groups(pieces: list, fov: tuple) -> list:
    """Pieces whose boxes come within a field of each other, together (single linkage)."""
    gap_r, gap_c = fov[1] / MAP_UM, fov[0] / MAP_UM
    n = len(pieces)
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            a, b = pieces[i], pieces[j]
            dr = max(0, max(a[0], b[0]) - min(a[2], b[2]))
            dc = max(0, max(a[1], b[1]) - min(a[3], b[3]))
            if dr <= gap_r and dc <= gap_c:
                parent[root(i)] = root(j)
    out: dict = {}
    for i in range(n):
        out.setdefault(root(i), []).append(pieces[i])
    return list(out.values())


def overview_rgb(survey: Survey, area: int, boxes: Sequence[TissueBox] = (), flip_x: Optional[bool] = None,
                 flip_y: Optional[bool] = None) -> np.ndarray:
    """An 8-bit RGB picture of one searched area for checking the plan: the frames (gray, log-stretched), fields
    not looked at dark blue, the tissue found outlined in green, the planned boxes in orange. Drawn the way the
    stitched images are (the window's flips), so it looks like the scan will."""
    img, seen, (gx0, gy0) = survey.tissue_map(area)
    lg = np.log1p(img)
    v = lg[seen]
    lo, hi = (np.percentile(v, 1), np.percentile(v, 99.7)) if v.size else (0.0, 1.0)
    g = np.clip((lg - lo) / max(hi - lo, 1e-6), 0, 1)
    rgb = np.stack([g, g, g], -1)
    rgb[~seen] = (0.05, 0.07, 0.18)
    if survey.threshold is not None and survey.found:
        sm = ndimage.gaussian_filter(img, max(1.0, 20.0 / MAP_UM))
        t = ndimage.binary_fill_holes(sm > survey.threshold)
        keep = np.zeros_like(t)
        for p in [b for b in getattr(survey, "_kept", {}).get(area, [])]:
            keep[p[0]:p[2], p[1]:p[3]] = True
        t &= keep
        rim = t & ~ndimage.binary_erosion(t)
        rgb[rim] = (0.2, 0.95, 0.3)
    H, W = img.shape
    for p in list(getattr(survey, "specks", {}).get(area, [])) + list(getattr(survey, "not_tissue", {}).get(area, [])):
        r0, c0, r1, c1 = p[0], p[1], min(H, p[2]) - 1, min(W, p[3]) - 1
        rgb[r0:r1 + 1, c0] = rgb[r0:r1 + 1, c1] = (1.0, 0.2, 0.9)
        rgb[r0, c0:c1 + 1] = rgb[r1, c0:c1 + 1] = (1.0, 0.2, 0.9)
    for b in boxes:
        if b.area != area:
            continue
        c0 = int(round((b.x0_um - gx0) / MAP_UM)); c1 = int(round((b.x1_um - gx0) / MAP_UM)) - 1
        r0 = int(round((b.y0_um - gy0) / MAP_UM)); r1 = int(round((b.y1_um - gy0) / MAP_UM)) - 1
        c0, c1 = max(0, c0), min(W - 1, c1)
        r0, r1 = max(0, r0), min(H - 1, r1)
        for k in range(3):
            rgb[r0:r1 + 1, max(0, c0 - k)] = rgb[r0:r1 + 1, min(W - 1, c1 + k)] = (1.0, 0.6, 0.1)
            rgb[max(0, r0 - k), c0:c1 + 1] = rgb[min(H - 1, r1 + k), c0:c1 + 1] = (1.0, 0.6, 0.1)
    fx = survey.flip_x if flip_x is None else flip_x
    fy = survey.flip_y if flip_y is None else flip_y
    if fx:
        rgb = rgb[:, ::-1]
    if fy:
        rgb = rgb[::-1]
    return (rgb * 255).astype(np.uint8)
