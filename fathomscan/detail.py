"""Real resolution for whatever part of the mosaic is on screen.

The mosaic itself is a thumbnail atlas - a whole slide reduced to about 1200
pixels - which is right for watching a scan and useless for looking at a cell.
Zooming it just magnifies the thumbnails.

This fetches the saved frames instead, but only the ones the viewport touches,
and only at the resolution the viewport can show. The work is driven by the
OUTPUT: for each screen pixel it computes which source pixel it came from and
reads that one. So the cost is the size of the window, not the size of the
tiles - panning around a 400-field slide costs the same as panning around four.

Everything a tile went through in the mosaic - rotation, flat-field, blending,
the display levels - is reapplied here, or the detail view would not match the
overview it was zoomed out of.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from .enhance import Enhancement
from .lampcal import grow

log = logging.getLogger(__name__)

# How wide the archive and the zoomed view mix two renderings of a seam, in
# micrometers. See the measured table in plan_from_mosaic.
ARCHIVE_RAMP_UM = 80.0


# Full frames are around 24 MB each, so this is the memory ceiling that matters.
# How much memory the loaded frames may occupy, and a floor on how many are
# kept whatever their size. The count used to be the only limit, at eight - and
# eight is fewer than one viewport needs once there are three channels, so
# every render evicted what the last one had just read and the hit rate was
# measured at exactly ZERO. A budget in bytes is the honest limit: what costs
# memory is megabytes, not entries, and it adapts to whatever the camera is.
DEFAULT_CACHE_BYTES = 512 * 1024 * 1024
MIN_CACHE_ENTRIES = 4
DEFAULT_CACHE = 64                      # a backstop; the byte budget governs


@dataclass
class TilePlacement:
    """One placed tile, as the detail renderer needs to see it."""

    channel: str
    source: str
    # Float, not int: one mosaic pixel is a cell's width at full resolution,
    # and rendering from whole-pixel placements doubled every cell in an
    # overlap. The canvas may round; this view must not.
    left: float
    top: float
    tile_w: int
    tile_h: int
    # The sharpness-weighted blend's per-tile scalar (mosaic._sharp_scale):
    # neighboring fields focus independently, and the sharper rendering of
    # an overlap should carry it - measured 2.2x median sharpness ratio
    # between X-neighbors on real tissue.
    sharp_scale: float = 1.0
    # Gain matching against the canvas (mosaic._place): neighbors disagree
    # about their shared overlap's brightness by 10-27%, and the narrow blend
    # band shows that step as a seam line unless it is corrected.
    gain: float = 1.0
    # (left, top) on the stage lattice, when the field was placed elsewhere
    # by its seams (Mosaic.solved_offsets). Whatever is a property of the
    # GRID - the canvas rectangle, the lattice steps - is measured on this,
    # so a stitched file's frame does not depend on where its edge fields'
    # seams happened to put them, and a channel rewritten after the scan
    # lands on the same pixels as the ones streamed during it.
    lattice: Optional[tuple] = None


@dataclass
class StitchedSource:
    """A stitched image already written for part of the canvas.

    Covers the mosaic rectangle (x0,y0)-(x1,y1) at kx/ky image pixels per
    mosaic pixel; `folder` is the run folder whose tiles it stands in for.
    """

    channel: str
    path: str
    folder: str
    x0: float
    y0: float
    x1: float
    y1: float
    kx: float
    ky: float
    # How it was painted. It stands in for the tiles only while the mosaic is
    # painted the same way, or a blend toggle would appear to do nothing.
    blend: bool = True
    flatten: bool = True


@dataclass
class DetailPlan:
    """Everything needed to draw a region at full resolution, off-thread.

    A snapshot taken on the GUI thread: the mosaic keeps changing during a
    scan, and the renderer must not read a list that is being appended to.
    """

    tiles: list[TilePlacement]
    tile_px: tuple[int, int]
    rotation_deg: float = 0.0
    # Blend transition widths in tile px, matched to the mosaic's own
    # overlap-aware ramps; None keeps the wide legacy 30%-of-tile ramp.
    ramp_px: Optional[tuple] = None
    # see mosaic.usable_fraction / usable_mask
    usable_fraction: float = 1.0
    blend: bool = True
    channels: dict[str, dict] = field(default_factory=dict)   # name -> color/levels
    profiles: dict[str, Optional[np.ndarray]] = field(default_factory=dict)
    stitched: list[StitchedSource] = field(default_factory=list)
    # Display processing, carried so the zoomed view matches the overview it
    # was zoomed out of. It is DISPLAY only: stitch.py clears it before
    # writing, exactly as it forces blending on - a view setting must never
    # reach a file.
    enhance: Enhancement = field(default_factory=Enhancement)
    # Seam-local warp fields per field id (seamwarp.FieldWarp), measured at
    # stitch time. None (the live view) renders rigidly.
    warps: Optional[dict] = None
    # What the camera reads with the lamp off, per channel, at that
    # channel's exposure. Subtracted before the profile divides
    # (darkframe.py): at the frame's own resolution pixel for pixel, hot
    # pixels included; at tile-slot size interpolated (_LampAtSource).
    darks: Optional[dict] = None
    # The tile's EXACT extent in mosaic px (Mosaic.tile_pxf). tile_px is its
    # rounding, which sizes the thumbnail-resolution arrays (profile, crop);
    # every position-to-pixel mapping uses this. None: fall back to tile_px.
    tile_pxf: Optional[tuple] = None
    # Fields placed by their seams (Mosaic.solved_offsets): the seam warp
    # then bends only, its rigid part already taken up (seamwarp.bend_only).
    registered: bool = False
    # Bleed-through taken off what is SHOWN (unmix.py), as the overview shows it: {target: [(source, fraction,
    # the source's tissue level)]}. Display only, like `enhance`: render_planes - what the stitched images are
    # written from - never applies it.
    unmix: dict = field(default_factory=dict)
    # NOT weighted by how well-lit each tile was where they overlap - "let
    # the neighbor carry the corners" was tried on 2026-08-24 and measured
    # WORSE at every strength (noise +2.8% weighting by collected light,
    # +19.7% strongly preferring the brighter, +29.0% winner-takes-all, over
    # 36 overlap bands in this rig's dim corner). Mixing two renderings, or
    # switching between them, costs more in doubling than a dark corner
    # costs in noise. The dark corners are an excitation-path problem and
    # belong to the bench, not the renderer.

    def visible(self) -> list[str]:
        return [n for n, v in self.channels.items() if v.get("visible")]


def plan_tile_size(plan) -> tuple[float, float]:
    """A plan's tile extent in mosaic px for geometry: exact when known."""
    exact = getattr(plan, "tile_pxf", None)
    if exact:
        return float(exact[0]), float(exact[1])
    return float(plan.tile_px[0]), float(plan.tile_px[1])


class DetailRenderer:
    """Draws mosaic rectangles at source resolution, caching what it loads."""

    def __init__(self, loader: Optional[Callable[[str], np.ndarray]] = None,
                 cache_size: int = DEFAULT_CACHE,
                 cache_bytes: int = DEFAULT_CACHE_BYTES) -> None:
        self._loader = loader or self._read_tiff
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_size = max(1, cache_size)
        self._cache_bytes = max(1, int(cache_bytes))
        self._stitched: dict[str, _ContiguousTiff] = {}
        self.loads = 0
        self.hits = 0
        # The stitch renders several bands at once through ONE renderer, so
        # the cache is shared between threads: its bookkeeping is locked, and
        # a frame two bands want at the same moment is read from disk once.
        self._lock = threading.Lock()
        self._reading: dict[str, threading.Event] = {}

    def cached_bytes(self) -> int:
        return sum(int(a.nbytes) for a in self._cache.values())

    @staticmethod
    def _read_tiff(path: str) -> np.ndarray:
        import tifffile                                  # noqa: PLC0415
        return tifffile.imread(path)

    def _cached(self, path: str) -> Optional[np.ndarray]:
        """A cache hit, counted - under the lock."""
        image = self._cache.get(path)
        if image is not None:
            self._cache.move_to_end(path)
            self.hits += 1
        return image

    def load(self, path: str) -> Optional[np.ndarray]:
        with self._lock:
            image = self._cached(path)
            if image is not None:
                return image
            reading = self._reading.get(path)
            mine = reading is None
            if mine:
                reading = self._reading[path] = threading.Event()
        if not mine:
            # Another thread is reading this very frame: take its copy.
            reading.wait()
            with self._lock:
                image = self._cached(path)
            if image is not None:
                return image
            # Its read failed, or the frame is already gone again: read it.
        try:
            image = self._loader(path)
        except Exception as exc:                          # noqa: BLE001
            log.debug("could not read %s: %s", path, exc)
            image = None
        if image is not None and image.ndim != 2:
            image = None
        with self._lock:
            if mine:
                self._reading.pop(path, None)
            if image is not None:
                self._cache[path] = image
                self.loads += 1
                self._evict()
        if mine:
            reading.set()
        return image

    def _evict(self) -> None:
        """Drop least-recently-used frames until the cache fits its budget.

        Never below MIN_CACHE_ENTRIES: one viewport needs several tiles at
        once, and a budget smaller than that would evict a frame this very
        render is about to want again.
        """
        used = self.cached_bytes()
        while len(self._cache) > self._cache_size or (
                used > self._cache_bytes and len(self._cache) > MIN_CACHE_ENTRIES):
            _, dropped = self._cache.popitem(last=False)
            used -= int(dropped.nbytes)

    def prefetch(self, plan: "DetailPlan", x0: float, y0: float,
                 x1: float, y1: float, limit: int = 8) -> int:
        """Load the frames just outside the view, before they are asked for.

        A pan asks for the tiles beyond the edge of what is drawn, and reading
        one is tens of milliseconds of disk. Done here, while the user is
        looking at what already arrived, it is free; done when the pan happens,
        it is the pause. Returns how many were read, so a caller can tell
        whether it is doing anything.

        Bounded, and it only ever ADDS to the cache - the eviction that follows
        cannot throw out what the current view is using, because that was
        touched more recently than anything this loads.
        """
        tw, th = plan_tile_size(plan)
        wanted = []
        for tile in plan.tiles:
            if not tile.source or tile.source in self._cache:
                continue
            if (tile.left + tw < x0 or tile.left > x1
                    or tile.top + th < y0 or tile.top > y1):
                continue
            wanted.append(tile.source)
            if len(wanted) >= limit:
                break
        got = 0
        for path in wanted:
            if self.load(path) is not None:
                got += 1
        return got

    def clear(self) -> None:
        self._cache.clear()
        self._stitched.clear()

    def _stitched_geometry(self, path: str) -> Optional["_ContiguousTiff"]:
        geom = self._stitched.get(path)
        if geom is None:
            try:
                geom = _ContiguousTiff(path)
            except Exception as exc:                      # noqa: BLE001
                log.debug("cannot read stitched image %s: %s", path, exc)
                return None
            self._stitched[path] = geom
        return geom

    # ------------------------------------------------------------------ render

    def render(self, plan: DetailPlan, x0: float, y0: float, x1: float, y1: float,
               out_w: int, out_h: int) -> Optional[np.ndarray]:
        """RGB for the mosaic rectangle (x0,y0)-(x1,y1) at out_w x out_h."""
        out_w, out_h = int(out_w), int(out_h)
        if out_w < 2 or out_h < 2 or x1 <= x0 or y1 <= y0:
            return None
        visible = plan.visible()
        if not visible:
            return np.zeros((out_h, out_w, 3), np.uint8)
        rules = {t: r for t, r in (plan.unmix or {}).items() if t in visible}
        need = list(visible) + sorted({s for r in rules.values() for s, _k, _b in r} - set(visible))
        planes = self.render_planes(plan, x0, y0, x1, y1, out_w, out_h, need)
        if planes is None:
            return None
        if rules:                                    # bleed-through taken off, as the overview shows it
            from . import unmix as U                 # noqa: PLC0415
            for t, r in rules.items():
                if t in planes and all(s in planes for s, _k, _b in r):
                    planes[t] = U.apply(planes[t], [(planes[s], k, b) for s, k, b in r])
        rgb = np.zeros((out_h, out_w, 3), np.uint16)
        for name in visible:
            view = plan.channels[name]
            grey = np.clip(planes[name], 0, 65535).astype(np.uint16)
            # The same processing the overview is showing, on the same scale:
            # zooming in must not silently switch denoise and deblur off.
            grey = plan.enhance.apply(grey)
            lut = _lut(view["black"], view["white"], view["colour"], plan.enhance)
            rgb += lut[grey]
        return np.clip(rgb, 0, 255).astype(np.uint8)

    def render_planes(self, plan: DetailPlan, x0: float, y0: float, x1: float,
                      y1: float, out_w: int, out_h: int,
                      channels: Optional[list[str]] = None
                      ) -> Optional[dict[str, np.ndarray]]:
        """One float32 gray plane per channel for the mosaic rectangle.

        Flat-fielded and blended exactly as the mosaic is, in source counts;
        the display levels are not applied. None if no tile touched the
        rectangle. This is what the RGB view composites, and what the stitched
        images are written from, so the two cannot disagree.
        """
        out_w, out_h = int(out_w), int(out_h)
        if out_w < 1 or out_h < 1 or x1 <= x0 or y1 <= y0:
            return None
        names = list(plan.channels) if channels is None else list(channels)
        if not names:
            return None

        # tw/th size the thumbnail-resolution arrays (profile, crop);
        # twf/thf are the tile's true extent, used for every coordinate. Drawing
        # a tile over the ROUNDED extent while placing it exactly scaled the
        # whole lattice against the content (Mosaic.tile_pxf).
        tw, th = plan.tile_px
        twf, thf = plan_tile_size(plan)
        # Output pixel centers, in mosaic pixels.
        mx = x0 + (np.arange(out_w) + 0.5) * (x1 - x0) / out_w
        my = y0 + (np.arange(out_h) + 0.5) * (y1 - y0) / out_h

        rad = np.radians(-plan.rotation_deg)
        cos_a, sin_a = float(np.cos(rad)), float(np.sin(rad))
        cx, cy = (twf - 1) / 2.0, (thf - 1) / 2.0

        acc = {name: np.zeros((out_h, out_w), np.float32) for name in names}
        wsum = {name: np.zeros((out_h, out_w), np.float32) for name in names}
        drawn = 0

        # Regions already written out as stitched images are read from those
        # - one read instead of a gather per tile, and the tiles themselves
        # may be gone.
        covered: set[tuple[str, str]] = set()
        for src in plan.stitched:
            if src.channel not in acc:
                continue
            covered.add((src.channel, src.folder))
            cols = np.nonzero((mx >= src.x0) & (mx < src.x1))[0]
            rows = np.nonzero((my >= src.y0) & (my < src.y1))[0]
            if cols.size == 0 or rows.size == 0:
                continue
            geom = self._stitched_geometry(src.path)
            if geom is None:
                continue
            sh, sw = geom.shape
            sx = np.clip(((mx[cols] - src.x0) * src.kx).astype(np.intp), 0, sw - 1)
            sy = np.clip(((my[rows] - src.y0) * src.ky).astype(np.intp), 0, sh - 1)
            try:
                patch = geom.gather(sy, sx).astype(np.float32)
            except OSError as exc:
                log.debug("could not read %s: %s", src.path, exc)
                continue
            block = np.ix_(rows, cols)
            lit = (patch > 0).astype(np.float32)
            acc[src.channel][block] += patch * lit
            wsum[src.channel][block] += lit
            drawn += 1

        # The crop mask is a property of the plan, not of a tile.
        crop = (usable_mask((th, tw), plan.usable_fraction)
                if plan.blend and plan.usable_fraction < 1.0 else None)
        rotated = abs(plan.rotation_deg) > 1e-6
        lamp = _LampAtSource(plan, tw, th)
        # A field's channels were exposed at one stage position through one
        # optical path, so everything but the pixel values - where each output
        # pixel samples, the blend weight, the seam warp - is computed ONCE
        # per field and shared by its channels. Per channel that geometry was
        # 80% of the stitch's time, paid three times over.
        for group in _field_groups(plan.tiles, acc, covered):
            first = group[0]
            # Which output pixels fall inside this field's slot? mx and my
            # increase, so the answer is one contiguous run each way.
            c0 = int(np.searchsorted(mx, first.left, "left"))
            c1 = int(np.searchsorted(mx, first.left + twf, "left"))
            r0 = int(np.searchsorted(my, first.top, "left"))
            r1 = int(np.searchsorted(my, first.top + thf, "left"))
            if c1 <= c0 or r1 <= r0:
                continue
            loaded = []
            for tile in group:
                image = self.load(tile.source)
                if image is not None:
                    loaded.append((tile, image))
            if not loaded:
                continue

            # Tile-local coordinates, in tile pixels.
            lx = mx[c0:c1] - first.left
            ly = my[r0:r1] - first.top
            gxv, gyv = lx - cx, ly - cy
            fw = plan.warps.get(_seam_field_of(first.source)) if plan.warps else None
            if fw is not None and not fw.edges:
                fw = None
            geometry = _Geometry(lx, ly, gxv, gyv, cos_a, sin_a, cx, cy, rotated,
                                 twf, thf, fw)
            kernel = _compiled() if COMPILED else None
            if kernel is not None:
                landed = _draw_compiled(kernel, plan, loaded, geometry, r0, c0,
                                        tw, th, crop, lamp, acc, wsum)
                if landed is not None:
                    drawn += landed
                    continue
            if rotated:
                # The same inverse map the mosaic used to turn the thumbnail,
                # applied per output pixel rather than per tile pixel: a sum
                # of a per-column and a per-row term, broadcast - the same
                # numbers a meshgrid gives.
                tx = (cos_a * gxv)[None, :] + (sin_a * gyv)[:, None] + cx
                ty = (-sin_a * gxv)[None, :] + (cos_a * gyv)[:, None] + cy
            else:
                tx = np.repeat((gxv + cx)[None, :], r1 - r0, axis=0)
                ty = np.repeat((gyv + cy)[:, None], c1 - c0, axis=1)
            # Where the seam warp reaches: its edge bands, and nowhere else.
            # Outside them it displaces by exactly 0 and scales by exactly 1,
            # so it is evaluated only there - over the band columns for every
            # row, then the band rows for the remaining columns.
            warp_cols, warp_rest, warp_rows = geometry.warp_slabs()
            if fw is not None:
                if warp_cols.size:
                    tx[:, warp_cols], ty[:, warp_cols] = geometry.warped(
                        warp_cols, slice(None))
                if warp_rows.size and warp_rest.size:
                    part = np.ix_(warp_rows, warp_rest)
                    tx[part], ty[part] = geometry.warped(warp_rest, warp_rows)

            # Each column's range of x' and each row's range of y': every
            # edge test below only has to look where it could come out
            # differently from the interior.
            extent = _extent(tx, ty)
            inside, rim_cols, rim_rows = _inside(tx, ty, twf, thf, extent)
            if (rim_cols.size or rim_rows.size) and not inside.any():
                continue
            if plan.blend:
                wbase = _blend_weight(tx, ty, twf, thf, plan.ramp_px, extent)
                if crop is not None:
                    # the crop, sampled at the same tile coordinates on the
                    # thumbnail-resolution grid
                    wbase *= crop.ravel()[_flat_index(
                        tx, ty, tw / twf, th / thf, tw, th * tw,
                        rim_cols, rim_rows)]
                if fw is not None:
                    # Per-seam, along-seam sharpness weighting: the sharper
                    # rendering of each overlap carries it
                    # (seamwarp.FieldWarp.weight).
                    if warp_cols.size:
                        sharp = fw.weight(lx[warp_cols], ly, twf, thf)
                        if sharp is not None:
                            wbase[:, warp_cols] *= sharp
                    if warp_rows.size and warp_rest.size:
                        sharp = fw.weight(lx[warp_rest], ly[warp_rows], twf, thf)
                        if sharp is not None:
                            wbase[np.ix_(warp_rows, warp_rest)] *= sharp
            else:
                wbase = np.ones(inside.shape, np.float32)
            # Nothing outside the tile; only the rim can be outside.
            if rim_cols.size:
                wbase[:, rim_cols] *= inside[:, rim_cols]
            if rim_rows.size:
                wbase[rim_rows, :] *= inside[rim_rows, :]
            # Per-seam level matching inside the overlap only
            # (seamwarp.FieldWarp.gain): the thin dark line down a seam is
            # the two renderings disagreeing about its brightness, and each
            # moves half way to the other.
            # Per channel where the warp carries a channel's own seam levels
            # (seamwarp.FieldWarp.channel_levels, with field gains).
            by_channel: dict = {}

            def levels_for(channel=None):
                if channel in by_channel:
                    return by_channel[channel]
                out_ = []
                if fw is not None:
                    if warp_cols.size:
                        lg = fw.gain(lx[warp_cols], ly, twf, thf, channel=channel)
                        if lg is not None:
                            out_.append(((slice(None), warp_cols), lg))
                    if warp_rows.size and warp_rest.size:
                        lg = fw.gain(lx[warp_rest], ly[warp_rows], twf, thf, channel=channel)
                        if lg is not None:
                            out_.append((np.ix_(warp_rows, warp_rest), lg))
                by_channel[channel] = out_
                return out_
            per_channel = fw is not None and bool(fw.channel_levels)

            # Tile pixels to source pixels, per frame size (one, in practice).
            source_at: dict = {}
            block = (slice(r0, r1), slice(c0, c1))
            patch = np.empty(wbase.shape, np.float32)
            w = np.empty(wbase.shape, np.float32)
            for tile, image in loaded:
                sh, sw = image.shape
                at = source_at.get((sh, sw))
                if at is None:
                    at = source_at[(sh, sw)] = _flat_index(
                        tx, ty, sw / twf, sh / thf, sw, sh * sw, rim_cols, rim_rows)
                raw = image.ravel()[at]

                profile, dark = lamp.at(tile.channel, (sh, sw))
                if profile is not None:
                    # The pedestal comes off BEFORE the division, or it gets
                    # divided too - and where the profile is 0.21, as it is
                    # in this rig's dark corner, that multiplies it five-fold
                    # (darkframe.py). Both are read at the source pixel the
                    # image is read at.
                    if dark is not None:
                        np.subtract(raw, dark.ravel()[at], out=patch)
                    else:
                        patch[...] = raw
                    patch /= profile.ravel()[at]
                else:
                    patch[...] = raw
                del raw
                if tile.gain != 1.0:
                    patch *= tile.gain
                for where, lg in levels_for(tile.channel if per_channel else None):
                    patch[where] *= lg

                if tile.sharp_scale != 1.0:
                    np.multiply(wbase, tile.sharp_scale, out=w)
                    weight = w
                else:
                    weight = wbase
                # Plain weighted accumulation - see the note in Mosaic._place
                # for why the per-pixel "selective" variant was reverted.
                # Into views: "a[s] += b" would write the block back onto
                # itself afterwards, a second full copy for nothing.
                patch *= weight
                into = acc[tile.channel][block]
                into += patch
                into = wsum[tile.channel][block]
                into += weight
                drawn += 1

        if not drawn:
            return None

        planes = {}
        for name in names:
            # In place: where no weight fell, nothing did - every contribution
            # there was weighted by exactly 0 - so the sum already reads 0.
            grey = acc.pop(name)
            weight = wsum.pop(name)
            np.divide(grey, weight, out=grey, where=weight > 0)
            del weight
            planes[name] = grey
        return planes


def _folder_of(source: str) -> str:
    return os.path.dirname(source)


class _Geometry:
    """One field's placement against the output grid, shared by its channels.

    lx/ly are the output pixel centers in tile coordinates, gxv/gyv the same
    about the tile center; `warped` gives x', y' over a slab of the seam
    warp's support exactly as the full-frame arithmetic would.
    """

    def __init__(self, lx, ly, gxv, gyv, cos_a, sin_a, cx, cy, rotated,
                 twf, thf, fw) -> None:
        self.lx, self.ly, self.gxv, self.gyv = lx, ly, gxv, gyv
        self.cos_a, self.sin_a, self.cx, self.cy = cos_a, sin_a, cx, cy
        self.rotated, self.twf, self.thf, self.fw = rotated, twf, thf, fw
        self._slabs = None

    def warp_slabs(self) -> tuple:
        """(columns in the warp's band, the other columns, rows in its band)."""
        if self._slabs is None:
            if self.fw is None:
                none = np.zeros(0, np.intp)
                self._slabs = (none, np.arange(self.lx.size), none)
            else:
                cmask, rmask = self.fw.support(self.lx, self.ly, self.twf, self.thf)
                self._slabs = (np.nonzero(cmask)[0], np.nonzero(~cmask)[0],
                               np.nonzero(rmask)[0])
        return self._slabs

    def warped(self, sel_x, sel_y) -> tuple:
        """x', y' where the seam warp applies. Sampling at (l - u) draws the
        content displaced by +u (seamwarp.py)."""
        dux, duy = self.fw.eval(self.lx[sel_x], self.ly[sel_y], self.twf, self.thf)
        gx = self.gxv[sel_x][None, :] - dux
        gy = self.gyv[sel_y][:, None] - duy
        if self.rotated:
            return (self.cos_a * gx + self.sin_a * gy + self.cx,
                    -self.sin_a * gx + self.cos_a * gy + self.cy)
        return gx + self.cx, gy + self.cy


# The compiled inner loop (_render_kernel.py, numba) draws every tile when it
# is available; False forces the numpy path, which is also what any machine
# without numba runs. Both are held to one per-pixel definition
# (tests/test_render_fast.py).
COMPILED = True
_kernel = None
_kernel_failed = False
_kernel_lock = threading.Lock()
_E1 = np.zeros(0, np.float32)


def _compiled():
    """The compiled per-tile loop, or None where numba is unavailable."""
    global _kernel, _kernel_failed
    if _kernel is not None or _kernel_failed:
        return _kernel
    with _kernel_lock:
        if _kernel is None and not _kernel_failed:
            try:
                from ._render_kernel import draw_tile        # noqa: PLC0415
                _kernel = draw_tile
            except Exception as exc:                        # noqa: BLE001
                _kernel_failed = True
                log.info("compiled renderer unavailable (%s) - drawing with "
                         "numpy", exc)
    return _kernel


def to_uint16(plane: np.ndarray) -> np.ndarray:
    """np.clip(plane, 0, 65535).astype(np.uint16), in one compiled pass
    where numba is available (a stitched band is ~20 MB per channel)."""
    if COMPILED and _compiled() is not None and plane.flags.c_contiguous:
        try:
            from ._render_kernel import to_uint16 as _convert  # noqa: PLC0415
            return _convert(plane, np.empty(plane.shape, np.uint16))
        except Exception as exc:                            # noqa: BLE001
            log.debug("compiled conversion failed (%s) - numpy instead", exc)
    return np.clip(plane, 0, 65535).astype(np.uint16)


def warm_compiled() -> bool:
    """Compile (or load the cached) inner loop now, off any hot path.

    The first call of a numba function compiles it - seconds, the first time
    on a machine, then read back from __pycache__. Paid here, at start-up on
    a background thread, it is never paid by the first zoom or the first
    band of a scan's stitch.
    """
    kernel = _compiled()
    if kernel is None:
        return False
    try:
        plan = DetailPlan(tiles=[TilePlacement("c", "warm", 0.0, 0.0, 8, 6)],
                          tile_px=(8, 6), tile_pxf=(8.0, 6.0), rotation_deg=-0.1,
                          ramp_px=(2.0, 2.0), usable_fraction=0.9,
                          channels={"c": {}},
                          profiles={"c": np.ones((6, 8), np.float32)},
                          darks={"c": np.zeros((6, 8), np.float32)})
        ren = DetailRenderer(loader=lambda _p: np.full((12, 16), 100, np.uint16))
        planes = ren.render_planes(plan, 0.0, 0.0, 8.0, 6.0, 16, 12, ["c"])
        if planes is not None:
            to_uint16(planes["c"])
        return _compiled() is not None
    except Exception as exc:                                # noqa: BLE001
        log.info("compiled renderer did not warm up: %s", exc)
        return False


class _LampAtSource:
    """A plan's lamp and dark references, interpolated to the source frame.

    The plan carries them at the tile slot's resolution - the display
    mosaic's, ~21 source pixels per slot pixel - and dividing every source
    pixel by its slot pixel's value put a step at every slot edge: up to
    6.4-6.8% between neighboring blocks in the frame corners, where this
    rig's lamp falls off by up to 0.7% per pixel (against the full-resolution
    uniform-slide references, 2026-10-02). Interpolated linearly between slot
    pixel centers (lampcal.grow) the steps are gone. What still separates the
    applied flat from the full-resolution reference, 0.4-0.6% rms, is that
    reference's own noise, not the lamp: rebuilt from the even and from the
    odd half of its 25 slide positions, the part finer than a slot agrees
    with r 0.00-0.01 - it is the slide's grain, which moved with the slide.
    So the lamp is NOT applied at the reference's full resolution; the slot
    is a filter that keeps the lamp and drops the grain.

    The dark is the other way round: what is finer than a slot is the
    sensor's own (hot pixels, fixed in the frame), so a dark at the frame's
    resolution is subtracted pixel for pixel (Mosaic.set_dark_frame).

    Resampled ONCE per reference and frame size, then read at the source
    pixel the image is read at - by the compiled loop and the numpy path
    alike, so the interpolation adds nothing to the per-pixel work.
    `at` gives (profile, dark): profile None where nothing is to be divided,
    dark None where no pedestal is to come off first.
    """

    def __init__(self, plan: "DetailPlan", tw: int, th: int) -> None:
        self._plan, self._slot = plan, (th, tw)
        self._got: dict = {}

    def at(self, channel: str, shape: tuple) -> tuple:
        key = (channel, shape)
        got = self._got.get(key)
        if got is None:
            profile = self._plan.profiles.get(channel)
            if profile is None or profile.shape != self._slot:
                got = (None, None)
            else:
                got = (_resampled(profile, shape), self._dark(channel, shape))
            self._got[key] = got
        return got

    def _dark(self, channel: str, shape: tuple) -> Optional[np.ndarray]:
        dark = self._plan.darks.get(channel) if self._plan.darks else None
        if dark is None:
            return None
        if dark.shape == shape:
            return np.ascontiguousarray(dark, np.float32)    # pixel for pixel
        if dark.shape != self._slot:
            # Some other resolution - a frame of another size: averaged to
            # the slot first, never picked a pixel at a time (the picks land
            # on hot pixels, Mosaic._slot_dark), then interpolated.
            dark = _slot_mean(dark, self._slot)
        return _resampled(dark, shape)


# Resampled references, by content and frame size: a plan is rebuilt for
# every stitch and every detail view, its arrays mostly are not, and one
# resample to a 2048 x 1500 frame is ~12 MB and tens of milliseconds.
_RESAMPLED: OrderedDict = OrderedDict()
_RESAMPLED_MAX = 8                    # three channels' lamp and dark, and spare
_resampled_lock = threading.Lock()


def _resampled(ref: np.ndarray, shape: tuple) -> np.ndarray:
    """`ref` interpolated to `shape` (lampcal.grow), C-contiguous float32."""
    ref = np.ascontiguousarray(ref)
    key = (hashlib.blake2b(ref.tobytes(), digest_size=16).digest(),
           ref.shape, ref.dtype.str, tuple(shape))
    with _resampled_lock:
        out = _RESAMPLED.get(key)
        if out is None:
            out = np.ascontiguousarray(grow(ref, shape), np.float32)
            _RESAMPLED[key] = out
            while len(_RESAMPLED) > _RESAMPLED_MAX:
                _RESAMPLED.popitem(last=False)
        else:
            _RESAMPLED.move_to_end(key)
    return out


# Block means of darks that are neither frame- nor slot-sized, by identity:
# hashing a whole frame for every band would cost more than the band.
_SLOT_MEANS: OrderedDict = OrderedDict()


def _slot_mean(a: np.ndarray, slot: tuple) -> np.ndarray:
    """`a` block-averaged onto a `slot`-shaped grid, every pixel counted once
    (boundaries from linspace, as Mosaic._downsample), float32."""
    key = (id(a), tuple(slot))
    with _resampled_lock:
        held = _SLOT_MEANS.get(key)
        if held is not None and held[0] is a:
            return held[1]
    h, w = a.shape
    ys = np.linspace(0, h, slot[0] + 1).astype(np.intp)
    xs = np.linspace(0, w, slot[1] + 1).astype(np.intp)
    if np.any(np.diff(ys) < 1) or np.any(np.diff(xs) < 1):
        out = grow(a, slot)                     # coarser than the slot already
    else:
        sums = np.add.reduceat(np.add.reduceat(
            np.asarray(a, np.float64), ys[:-1], axis=0), xs[:-1], axis=1)
        out = (sums / np.outer(np.diff(ys), np.diff(xs))).astype(np.float32)
    with _resampled_lock:
        _SLOT_MEANS[key] = (a, out)             # holding `a` keeps its id unique
        while len(_SLOT_MEANS) > 4:
            _SLOT_MEANS.popitem(last=False)
    return out


def _draw_compiled(kernel, plan, loaded, geo: _Geometry, r0: int, c0: int,
                   tw: int, th: int, crop, lamp: _LampAtSource, acc: dict,
                   wsum: dict) -> Optional[int]:
    """Draw one field's tiles through the compiled loop.

    Returns how many tiles landed, or None for inputs the loop does not
    reproduce exactly (a frame that is not one contiguous plane, a crop that
    is not float32), which then take the numpy path. The lamp and dark
    references always are: _LampAtSource hands out float32.
    """
    global _kernel, _kernel_failed
    for tile, image in loaded:
        if image.ndim != 2 or not image.flags.c_contiguous:
            return None
    if crop is not None and crop.dtype != np.float32:
        return None
    n_rows, n_cols = geo.gyv.size, geo.gxv.size
    if geo.rotated:
        ga, gb = geo.cos_a * geo.gxv, geo.sin_a * geo.gyv
        gc, gd = -geo.sin_a * geo.gxv, geo.cos_a * geo.gyv
    else:
        ga, gb, gc, gd = geo.gxv, geo.gyv, geo.gxv, geo.gyv
    # The seam warp, as its edges' 1-D profiles: the kernel sums them per
    # pixel wherever an edge reaches, instead of building 2-D slabs here.
    fw = geo.fw
    cmask = np.zeros(n_cols, np.bool_)
    rmask = np.zeros(n_rows, np.bool_)
    edges = fw.profiles(geo.lx, geo.ly, geo.twf, geo.thf) if fw is not None else []
    n_edges = len(edges)
    width = max(n_rows, n_cols, 1)
    e_kind = np.zeros(max(n_edges, 1), np.int64)
    e_across = np.zeros((max(n_edges, 1), width), np.float32)
    e_dx = np.zeros_like(e_across)
    e_dy = np.zeros_like(e_across)
    e_sharp = np.zeros_like(e_across)
    e_level = np.zeros_like(e_across)
    e_has_sharp = np.zeros(max(n_edges, 1), np.bool_)
    e_has_level = np.zeros(max(n_edges, 1), np.bool_)
    if n_edges:
        cmask, rmask = fw.support(geo.lx, geo.ly, geo.twf, geo.thf)
        cmask = np.ascontiguousarray(cmask, np.bool_)
        rmask = np.ascontiguousarray(rmask, np.bool_)
        for k, (kind, across, dx, dy, sharp, level) in enumerate(edges):
            e_kind[k] = kind
            e_across[k, :across.size] = across
            e_dx[k, :dx.size] = dx
            e_dy[k, :dy.size] = dy
            if sharp is not None:
                e_sharp[k, :sharp.size] = sharp
                e_has_sharp[k] = True
            if level is not None:
                e_level[k, :level.size] = level
                e_has_level[k] = True
    any_sharp = bool(plan.blend) and bool(e_has_sharp[:n_edges].any())
    any_level = bool(e_has_level[:n_edges].any())
    # A channel's own seam levels (seamwarp.FieldWarp.channel_levels): its
    # edges' level profiles in place of the shared ones, per tile channel.
    levels_of: dict = {}
    if n_edges and fw.channel_levels:
        for chan in {t.channel for t, _im in loaded}:
            if chan not in fw.channel_levels:
                continue
            lev = np.zeros_like(e_across)
            has = np.zeros(max(n_edges, 1), np.bool_)
            for k, prof in enumerate(fw.profiles(geo.lx, geo.ly, geo.twf, geo.thf, channel=chan)):
                if prof[5] is not None:
                    lev[k, :prof[5].size] = prof[5]
                    has[k] = True
            levels_of[chan] = (lev, has, bool(has[:n_edges].any()))
    if plan.ramp_px is not None:
        ramp_x = max(2.0, float(plan.ramp_px[0]))
        ramp_y = max(2.0, float(plan.ramp_px[1]))
    else:
        ramp_x, ramp_y = max(2.0, geo.twf * 0.3), max(2.0, geo.thf * 0.3)
    crop_flat = crop.reshape(-1) if crop is not None else _E1
    landed = 0
    for n, (tile, image) in enumerate(loaded):
        sh, sw = image.shape
        profile, dark = lamp.at(tile.channel, (sh, sw))
        has_prof = profile is not None
        has_dark = dark is not None
        t_level, t_has_level, t_any_level = levels_of.get(
            tile.channel, (e_level, e_has_level, any_level))
        try:
            got = kernel(
                acc[tile.channel], wsum[tile.channel], r0, c0,
                geo.gxv, geo.gyv, ga, gb, gc, gd, geo.cos_a, geo.sin_a,
                geo.cx, geo.cy, geo.rotated,
                cmask, rmask, n_edges, e_kind, e_across, e_dx, e_dy,
                e_sharp, e_has_sharp, any_sharp, t_level, t_has_level, t_any_level,
                geo.twf, geo.thf, tw, th, tw / geo.twf, th / geo.thf,
                ramp_x, ramp_y, bool(plan.blend), crop_flat, crop is not None,
                image.reshape(-1), sw, sh, sw / geo.twf, sh / geo.thf,
                dark.reshape(-1) if has_dark else _E1, has_dark,
                profile.reshape(-1) if has_prof else _E1, has_prof,
                np.float32(tile.gain), tile.gain != 1.0,
                np.float32(tile.sharp_scale), tile.sharp_scale != 1.0)
        except Exception as exc:                            # noqa: BLE001
            if n:
                raise                  # half a field is drawn: never guess
            _kernel, _kernel_failed = None, True
            log.warning("compiled renderer failed (%s) - drawing with numpy", exc)
            return None
        if got:
            landed += 1
    return landed


def _field_groups(tiles: list, wanted, covered) -> list[list]:
    """The tiles to draw, one group per field: its channels, in plan order.

    A field's channels share the folder, the field id in their names and the
    placement, so they can share one geometry. Anything that does not match -
    a name with no field id, a position that differs - is a group of its own,
    which is the per-tile path exactly. A channel met twice in one field
    starts a new group rather than being mixed into the first.
    """
    groups: list[list] = []
    open_: dict = {}
    for tile in tiles:
        if tile.channel not in wanted or not tile.source:
            continue
        folder = _folder_of(tile.source)
        if covered and (tile.channel, folder) in covered:
            continue
        key = (folder, _seam_field_of(tile.source), float(tile.left),
               float(tile.top))
        group = open_.get(key)
        if group is None or any(t.channel == tile.channel for t in group):
            group = []
            groups.append(group)
            open_[key] = group
        group.append(tile)
    return groups


def _seam_field_of(source: str) -> str:
    from .seamwarp import field_of                        # noqa: PLC0415
    return field_of(source)


class _ContiguousTiff:
    """Row-addressed reads from an uncompressed, single-strip TIFF.

    The stitched images (stitch.py) are written that way, and can be
    gigabytes: reading whole is out of the question and mapping them would
    hold the files - on Windows a mapped file can be neither renamed nor
    deleted, and these are exactly the files a user will move. So each read
    opens the file, takes the rows it needs, and closes it again.
    """

    def __init__(self, path: str) -> None:
        import tifffile                                  # noqa: PLC0415
        self.path = path
        with tifffile.TiffFile(path) as tf:
            page = tf.pages[0]
            if not (page.is_contiguous and len(page.dataoffsets) == 1
                    and page.compression == 1 and page.ndim == 2):
                raise ValueError("not a contiguous single-strip 2-D TIFF")
            self.shape = (int(page.shape[0]), int(page.shape[1]))
            self.dtype = np.dtype(page.dtype)
            self.offset = int(page.dataoffsets[0])
            self.byteorder = page.parent.byteorder
        self._dtype_on_disk = self.dtype.newbyteorder(self.byteorder)

    def rows(self, y0: int, y1: int) -> np.ndarray:
        """Rows y0:y1, read straight from the file."""
        with open(self.path, "rb") as f:
            return self._rows_from(f, y0, y1)

    def _rows_from(self, f, y0: int, y1: int) -> np.ndarray:
        """Rows y0:y1 through a handle the caller already has open.

        Separate from rows() so that a gather reading many scattered rows
        pays for one open rather than one per row - which was half of what a
        zoomed-out fetch cost (79 ms for 750 rows, 40 ms of it opening the
        file again and again). The handle still closes when the gather
        returns: this file must not be HELD, because on Windows an open file
        can be neither renamed nor deleted and these are exactly the files a
        user moves.
        """
        h, w = self.shape
        y0, y1 = max(0, y0), min(h, y1)
        if y1 <= y0:
            return np.zeros((0, w), self.dtype)
        count = (y1 - y0) * w
        f.seek(self.offset + y0 * w * self.dtype.itemsize)
        data = np.fromfile(f, self._dtype_on_disk, count=count)
        if data.size != count:
            raise OSError(f"{self.path}: short read")
        return data.reshape(y1 - y0, w).astype(self.dtype, copy=False)

    def gather(self, sy: np.ndarray, sx: np.ndarray) -> np.ndarray:
        """The (len(sy), len(sx)) block of samples at those rows and columns.

        Zoomed in, the rows wanted are consecutive and come as one band;
        zoomed out they are sparse and are read one by one, which touches a
        few kilobytes per row instead of the whole image.
        """
        if sy.size == 0 or sx.size == 0:
            return np.zeros((sy.size, sx.size), self.dtype)
        uniq = np.unique(sy)
        lo, hi = int(uniq[0]), int(uniq[-1]) + 1
        with open(self.path, "rb") as f:
            if uniq.size * 2 >= hi - lo:
                band = self._rows_from(f, lo, hi)
                return band[np.ix_(sy - lo, sx)]
            picked = {int(y): self._rows_from(f, int(y), int(y) + 1)[0, sx]
                      for y in uniq}
        return np.stack([picked[int(y)] for y in sy], axis=0)


def usable_mask(shape: tuple, fraction: float) -> np.ndarray:
    """1.0 over the central `fraction` of a frame, 0.0 outside, soft-edged.

    The illuminator fills about 12.4 mm of this 17.5 mm sensor, so a frame's
    outer rim is dim, noisy after flat-fielding, and exactly where the seams
    land. This removes it from the OUTPUT while leaving the whole frame for
    registration. The edge is feathered over a few pixels: a hard step would
    replace one seam artefact with another.
    """
    f = float(fraction)
    if not (0.0 < f < 1.0):
        return np.ones(shape, np.float32)
    th, tw = int(shape[0]), int(shape[1])
    keep_y, keep_x = f * th, f * tw
    soft = max(2.0, 0.01 * min(th, tw))

    def axis(n, keep):
        d = np.abs(np.arange(n) - (n - 1) / 2.0)          # distance from center
        return np.clip((keep / 2.0 - d) / soft + 0.5, 0.0, 1.0)

    return np.outer(axis(th, keep_y), axis(tw, keep_x)).astype(np.float32)


def _flat_index(tx: np.ndarray, ty: np.ndarray, kx: float, ky: float,
                width: int, size: int, rim_cols: np.ndarray,
                rim_rows: np.ndarray) -> np.ndarray:
    """Flat index of the element each output pixel samples, at kx, ky per px.

    Truncated like the per-axis indices it replaces. A pixel inside the tile
    always lands inside the array, so only the rim - the only place a pixel
    can be outside the tile - is clamped, to keep its sample a real element;
    that sample is then weighted to nothing.
    """
    at = (ty * ky).astype(np.intp)
    at *= width
    at += (tx * kx).astype(np.intp)
    if rim_cols.size:
        at[:, rim_cols] = np.clip(at[:, rim_cols], 0, size - 1)
    if rim_rows.size:
        at[rim_rows, :] = np.clip(at[rim_rows, :], 0, size - 1)
    return at


def _extent(tx: np.ndarray, ty: np.ndarray) -> tuple:
    """Each column's lowest and highest x', each row's lowest and highest y'."""
    return tx.min(axis=0), tx.max(axis=0), ty.min(axis=1), ty.max(axis=1)


def _inside(tx: np.ndarray, ty: np.ndarray, tw: float, th: float,
            extent: Optional[tuple] = None) -> tuple:
    """(inside, rim_cols, rim_rows): which pixels sample within the tile.

    The same test as (0 <= x' <= tw-1) & (0 <= y' <= th-1), evaluated only on
    the rim: a column whose whole range of x' lies inside cannot fail the x
    test anywhere, and likewise a row for y. Rotation leaves only a wedge a
    few pixels wide to decide, and the rest of the field is inside outright.
    """
    xlo, xhi, ylo, yhi = extent if extent is not None else _extent(tx, ty)
    inside = np.ones(np.broadcast(tx, ty).shape, bool)
    rim_cols = np.nonzero((xlo < 0) | (xhi > tw - 1))[0]
    if rim_cols.size:
        sub = tx[:, rim_cols]
        inside[:, rim_cols] = (sub >= 0) & (sub <= tw - 1)
    rim_rows = np.nonzero((ylo < 0) | (yhi > th - 1))[0]
    if rim_rows.size:
        sub = ty[rim_rows, :]
        inside[rim_rows, :] &= (sub >= 0) & (sub <= th - 1)
    return inside, rim_cols, rim_rows


def _blend_weight(tx: np.ndarray, ty: np.ndarray, tw: float, th: float,
                  ramp_px: Optional[tuple] = None,
                  extent: Optional[tuple] = None) -> np.ndarray:
    """The mosaic's blend ramp, evaluated at arbitrary tile coordinates.

    Raised cosine, matching Mosaic._blend_weight: a linear ramp's derivative
    kink reads as a faint line at the band edge.

    Evaluated only where it is not flat. Past the ramp the raised cosine is
    exactly 1 - cos(pi) is exactly -1 - so a column whose x' stays at least a
    ramp from both edges has wx == 1.0 in every row, and a row likewise for
    wy. The ramps are computed on those edge columns and rows alone, which is
    bit-for-bit the full product at a twentieth of the arithmetic.
    """
    if ramp_px is not None:
        ramp_x, ramp_y = max(2.0, float(ramp_px[0])), max(2.0, float(ramp_px[1]))
    else:
        ramp_x = max(2.0, tw * 0.3)
        ramp_y = max(2.0, th * 0.3)
    xlo, xhi, ylo, yhi = extent if extent is not None else _extent(tx, ty)

    def ramp(t, n, r):
        f = np.clip(np.minimum(t + 1.0, n - t) / r, 0.0, 1.0)
        return 0.5 - 0.5 * np.cos(np.pi * f)

    out = np.ones(np.broadcast(tx, ty).shape, np.float32)
    cols = np.nonzero((xlo + 1.0 < ramp_x) | (tw - xhi < ramp_x))[0]
    rows = np.nonzero((ylo + 1.0 < ramp_y) | (th - yhi < ramp_y))[0]
    wy = None
    if rows.size:
        wy = ramp(ty[rows, :], th, ramp_y)
        out[rows, :] = np.maximum(wy, 0.02)
    if cols.size:
        wx = ramp(tx[:, cols], tw, ramp_x)
        if wy is not None:
            # where both ramps are live: their product, as everywhere else
            wx[rows, :] *= wy[:, cols]
        out[:, cols] = np.maximum(wx, 0.02)
    return out


def _lut(black: float, white: float, colour: tuple[int, int, int],
         enhance: Optional[Enhancement] = None) -> np.ndarray:
    ramp = (enhance or Enhancement()).ramp(black, white)
    return (ramp[:, None] * (np.asarray(colour, np.float32) / 255.0)).astype(np.uint16)


def plan_from_mosaic(mosaic, only_visible: bool = True) -> DetailPlan:
    """Snapshot a mosaic so a worker thread can draw detail from it.

    Taken on the GUI thread: the mosaic grows during a scan, and a worker must
    not walk a list that is being appended to.
    """
    tw, th = mosaic.tile_px()
    exact = getattr(mosaic, "tile_pxf", None)
    twf, thf = exact() if callable(exact) else (float(tw), float(th))
    names = mosaic.visible_channels() if only_visible else list(mosaic.views)
    rules = dict(getattr(mosaic, "unmix", None) or {})
    if only_visible and rules:                   # a shown target's sources are read too (bleed-through)
        names = names + sorted({s for t, srcs in rules.items() if t in names for s in srcs} - set(names))
    solved = dict(getattr(mosaic, "solved_offsets", None) or {})

    def _pos(p) -> tuple[float, float]:
        """The stage lattice, plus the field's offset solved from its seams.

        The offset (mosaic.solved_offsets: seamwarp.measure_rigid, then
        solve_positions) comes from every seam's whole overlap, registered
        at full resolution and solved jointly for all fields with a weak pull
        to the lattice - so, unlike the preview's registration below, it
        cannot chain. On the microscope on 3 Oct 2026, against frames
        straddling the 285 measurable seams of a whole slide, taken right
        after the scan, the lattice placed seams within 0.71 um (median; Y
        1.06), the solved offsets within 0.21 um (Y 0.16). Without them
        (alignment off, too few seams) this is the lattice, as before.

        Preview registration never moves the archive. On this hardware the
        fractional lattice is close to where the content sits:
        phase-correlating overlap strips of real runs (scan_20260823_204414,
        full resolution) put every confidently-measurable seam within ~5 um
        of it, median 0. Registration, by contrast, aligns each field to the
        neighbors as previously PLACED - coarse at the preview's 16-37
        um/px, fine at ~5.4 um/px - so its errors chain tile to tile and
        drift: the same run's log shows "seam alignment moved 160 tile(s),
        median 10 x 16 um, worst 41 x 52 um" off a lattice that referees to
        ~5 um. Locally self-consistent, globally wrong - and every seam
        where a drifted chain meets the lattice, a slower chain, or its own
        loop closure renders doubled. Ghost layer 4, after the pixel-size
        header (1), coarse offsets in the render (2), and integer-pixel
        placement (3). The preview keeps registration - at 37.6 um/px the
        drift is sub-pixel and the seams it smooths are its own.
        """
        x = float(p.get("lat_left_f", p.get("left_f", p["left"])))
        y = float(p.get("lat_top_f", p.get("top_f", p["top"])))
        if solved and p.get("source"):
            from .seamwarp import field_of                      # noqa: PLC0415
            off = solved.get(field_of(p["source"]))
            if off is not None:
                x, y = x + float(off[0]), y + float(off[1])
        return (x, y)

    def _lattice(p) -> Optional[tuple]:
        if not solved:
            return None
        return (float(p.get("lat_left_f", p.get("left_f", p["left"]))),
                float(p.get("lat_top_f", p.get("top_f", p["top"]))))

    tiles = [
        TilePlacement(channel=p["channel"], source=p.get("source") or "",
                      left=_pos(p)[0],
                      top=_pos(p)[1],
                      tile_w=tw, tile_h=th,
                      sharp_scale=float(p.get("sharp_scale", 1.0)),
                      gain=float(p.get("gain", 1.0)),
                      lattice=_lattice(p))
        for p in mosaic._placed if p.get("source") and p["channel"] in names
    ]
    # The archive mixes the two renderings of a seam over ARCHIVE_RAMP_UM,
    # not over the preview's half-overlap (~230 um). Two neighbors focus
    # independently, so an overlap holds two renderings of one piece of
    # tissue at slightly different focus - equally sharp (the measured
    # sharpness ratio is a median 1.00) but differently blurred - and
    # averaging those over a wide band is softer than either alone.
    #
    # A thin band was tried on 2026-08-23 and reverted the same day, because
    # it concentrated the tiles' residual brightness disagreement into a
    # visible stripe. Two things changed on 2026-08-24: the lamp reference is
    # refined from the run itself (2.4x flatter, and the clipped corner
    # fixed), and each seam's two contributions are level-matched inside
    # their overlap (seamwarp.FieldWarp.gain). With both in place, measured
    # on 24 real seams of scan_20260824_011757 against each seam's own
    # surroundings:
    #
    #   band        X detail at seam   X tone dip   Y detail at seam
    #   half-overlap      0.928          1.68%           0.830
    #   160 um            0.941          1.40%           0.818
    #    80 um            0.945          1.12%           0.836
    #    40 um            0.945          1.11%           0.837
    #
    # 80 um takes nearly all of it, and the A/B renders show no stripe. The
    # preview keeps the wide band: at 37.6 um/px it cannot show any of this.
    ramp_x, ramp_y = mosaic.blend_ramps_px((th, tw))
    um_px = (mosaic.fov_um[0] / twf + mosaic.fov_um[1] / thf) / 2.0
    narrow = ARCHIVE_RAMP_UM / max(um_px, 1e-6)
    return DetailPlan(
        tiles=tiles,
        tile_px=(tw, th),
        tile_pxf=(twf, thf),
        rotation_deg=mosaic.rotation_deg,
        ramp_px=(min(float(ramp_x), narrow), min(float(ramp_y), narrow)),
        usable_fraction=float(getattr(mosaic, "usable_fraction", 1.0)),
        blend=mosaic.blend,
        channels={n: {"colour": v.colour, "black": v.black, "white": v.white,
                      "visible": v.visible}
                  for n, v in mosaic.views.items()},
        profiles={n: (mosaic._profile(n) if mosaic.flatten else None)
                  for n in mosaic.views},
        darks=(dict(mosaic.dark_frames)
               if getattr(mosaic, "dark_frames", None) else None),
        enhance=getattr(mosaic, "enhance", None) or Enhancement(),
        stitched=[src for src in getattr(mosaic, "stitched", [])
                  if src.channel in names and src.blend == mosaic.blend
                  and src.flatten == mosaic.flatten],
        registered=bool(solved),
        unmix=({t: [(s, float(k), float(levels[s])) for s, k in sorted(srcs.items())]
                for t, srcs in rules.items()} if rules and (levels := mosaic.unmix_levels()) is not None else {}),
    )
