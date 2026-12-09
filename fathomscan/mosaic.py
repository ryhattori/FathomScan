"""A live mosaic of the scan: tiles dropped into place as they are acquired.

The point is to see the slide being built rather than one field at a time, so a
run that has wandered off the specimen, lost focus, or been framed wrongly shows
itself in the first few tiles instead of at the end.

Each channel keeps its own plane at a reduced scale, and rendering merges the
visible ones through per-channel black/white levels into an RGB image, each
tinted with its own wavelength color. Levels are display-only: the saved TIFFs
are never touched by anything here.

No Qt in this module - the geometry and the compositing are plain numpy, so
both can be tested against known tile positions without a screen.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np

from .accel import Correlator, correlate_fft, parallel_map
from .detail import usable_mask
from .enhance import Enhancement
from .lampcal import grow

log = logging.getLogger(__name__)

# Anything larger is wasted: the preview label is around 1200 px wide, the
# planes are held per channel, and compositing cost scales with the pixel count
# on every slider movement.
DEFAULT_MAX_PX = 1200

# Registration runs twice. The thumbnail pass finds the placement to within a
# mosaic pixel, which is 9-30 um - a whole cell. That is exact enough for the
# overview and hopeless for the zoomed view, where the two tiles of an overlap
# are blended at full resolution and a 7 um disagreement (scan_20260819_113537:
# 6-12 um at most vertical seams) shows every nucleus twice. So each field also
# keeps a copy at a quarter of the camera's resolution - 2.7 um per pixel on
# this rig - and a second pass refines the placement against its neighbors'
# copies, to a fraction of one of those pixels.
FINE_DS = 4
# How far the second pass looks around the first pass's answer, in fine pixels.
# The thumbnail pass is within about a mosaic pixel (3 fine px) and a tile left
# at its stage position within two, so this has margin without being a search.
FINE_REACH = 8
# Fine copies are 1.5 MB each and only the last rows' worth are ever matched
# against, so this is how many fields keep theirs. Beyond it a replay (flip or
# angle change) registers the oldest fields at thumbnail precision only.
FINE_CACHE_FIELDS = 96

# Conventional composite colors, not the physical color of the excitation
# light: a DAPI-like channel is read as cyan, and the two longer wavelengths as
# green and red, whatever wavelength happens to excite them.
DISPLAY_COLOURS = {
    "385": (0, 255, 255),
    "473": (0, 255, 0),
    "568": (255, 0, 0),
}
# Used when a channel is not one of the three above, so an unfamiliar lamp still
# gets a distinguishable color rather than white.
_FALLBACK_COLOURS = [(0, 255, 255), (0, 255, 0), (255, 0, 0),
                     (255, 0, 255), (255, 255, 0), (120, 160, 255)]


def display_colour(name: str, index: int = 0) -> tuple[int, int, int]:
    """The composite color for a channel."""
    if name in DISPLAY_COLOURS:
        return DISPLAY_COLOURS[name]
    return _FALLBACK_COLOURS[index % len(_FALLBACK_COLOURS)]


@dataclass
class ChannelView:
    """Display state for one channel. Nothing here changes the saved data."""

    name: str
    colour: tuple[int, int, int] = (255, 255, 255)
    visible: bool = True
    black: float = 0.0          # fraction of full scale
    white: float = 1.0

    def clamp(self) -> None:
        self.black = min(max(self.black, 0.0), 1.0)
        self.white = min(max(self.white, 0.0), 1.0)
        if self.white <= self.black:
            self.white = min(1.0, self.black + 1e-3)


class Mosaic:
    """Tiles composited into one image, at a scale that fits the display.

    Positions come from the stage readback in micrometers, not from tile
    indices, so a field that landed slightly off still lands slightly off in the
    mosaic - which is the point of looking at it.
    """

    def __init__(
        self,
        positions: Iterable[tuple[float, float]],
        fov_um: tuple[float, float],
        channels: Iterable[str],
        colours: Optional[dict[str, tuple[int, int, int]]] = None,
        max_px: int = DEFAULT_MAX_PX,
        flip_x: bool = False,
        flip_y: bool = False,
        align: bool = True,
        rotation_deg: float = 0.0,
        reference_channel: Optional[str] = None,
        flatten: bool = True,
        blend: bool = True,
    ) -> None:
        pts = [(float(x), float(y)) for x, y in positions]
        if not pts:
            raise ValueError("a mosaic needs at least one tile position")
        if fov_um[0] <= 0 or fov_um[1] <= 0:
            raise ValueError(f"field of view must be positive, got {fov_um}")

        self.fov_um = (float(fov_um[0]), float(fov_um[1]))
        half_w, half_h = self.fov_um[0] / 2.0, self.fov_um[1] / 2.0
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        self.x0_um = min(xs) - half_w
        self.x1_um = max(xs) + half_w
        self.y0_um = min(ys) - half_h
        self.y1_um = max(ys) + half_h

        span_x = self.x1_um - self.x0_um
        span_y = self.y1_um - self.y0_um
        self.um_per_px = max(span_x, span_y) / float(max_px)
        self.width = max(1, int(round(span_x / self.um_per_px)))
        self.height = max(1, int(round(span_y / self.um_per_px)))

        # The actual tile-to-tile overlap, in mosaic pixels, from the lattice
        # the positions describe. What blend_ramps_px sizes the blend
        # transition by; 0 on an axis with a single row/column (no step to
        # measure), which falls back to the wide legacy ramp there.
        def axis_overlap(vals: list, fov: float) -> float:
            uniq = sorted(set(round(v, 1) for v in vals))
            steps = [b - a for a, b in zip(uniq, uniq[1:]) if b - a > fov * 0.1]
            if not steps:
                return 0.0
            return max(0.0, fov - float(np.median(steps)))

        self._overlap_px = (
            axis_overlap(xs, fov_um[0]) / self.um_per_px,
            axis_overlap(ys, fov_um[1]) / self.um_per_px,
        )

        self.views: dict[str, ChannelView] = {}
        for name in channels:
            colour = (colours or {}).get(name, (255, 255, 255))
            self.views[name] = ChannelView(name=name, colour=colour)
        self.planes: dict[str, np.ndarray] = {
            name: np.zeros((self.height, self.width), np.uint16) for name in self.views
        }
        self.covered = np.zeros((self.height, self.width), bool)
        self.n_tiles = 0
        self._lut_cache: dict[str, tuple] = {}
        # A channel's rendered contribution, and a counter that says when its
        # plane last changed. Together they let a redraw reuse the channels
        # nothing has happened to.
        self._rgb_cache: dict[str, tuple] = {}
        self._plane_version: dict[str, int] = {name: 0 for name in self.views}

        # Stage axes need not share a handedness with image axes. These must
        # match the flags used to write TileConfiguration.txt, or the preview
        # would show a mirror of the stitch Fiji goes on to produce.
        self.flip_x = bool(flip_x)
        self.flip_y = bool(flip_y)

        # Stage coordinates put each tile roughly right; matching it against
        # what is already on the canvas puts it exactly right. Without this the
        # seams show, because positioning error and any camera rotation are not
        # in the stage readback.
        self.align = bool(align)
        # The camera can sit a degree or two off square to the stage, and no
        # amount of shifting tiles fixes a rotation. It is a property of the
        # mount, not of the field, so one angle turns every tile - which makes
        # this a rigid (Euclidean) placement rather than translation only.
        self.rotation_deg = float(rotation_deg)
        self.corrections: list[tuple[float, float]] = []
        # Diagnostic tap. When set to a list, _register appends one dict per
        # call: the peak it found, every gate's numbers, and which gate (if
        # any) rejected it. Costs nothing when None. Added 2026-08-21 after
        # three rounds of external monkeypatch probes each measured the wrong
        # thing; the questions "what did registration propose" and "which
        # gate said no" should be answerable without reaching into internals.
        self.registration_log: Optional[list[dict]] = None
        # Net registration offset per SOURCE FILE, in mosaic pixels, as
        # placed. Kept so the exported TileConfiguration can carry the
        # corrected positions: measured 2026-08-21, every written config was
        # a pure stage lattice - even a run whose log said "19 refined at
        # fine resolution" - so external stitchers (Fiji, BigStitcher) always
        # restarted from uncorrected positions. Refreshed by polish(), which
        # re-places every field.
        self.placed_offsets: dict[str, tuple[float, float]] = {}
        # Stored lamp profiles per channel - see set_reference_profile.
        self.reference_profiles: dict[str, np.ndarray] = {}
        # Per channel, what the camera reads with the lamp off at that
        # channel's exposure, at the frame's resolution. Subtracted before the
        # profile divides, or the pedestal is divided too (darkframe.py).
        self.dark_frames: dict[str, np.ndarray] = {}
        # The same at thumbnail size, per channel: (dark it came from, shape,
        # reduced) - see _slot_dark.
        self._slot_darks: dict[str, tuple] = {}
        # Per-channel sharpness history, the reference the sharpness-weighted
        # blend judges each tile against (see _sharp_scale).
        self._sharp_seen: dict[str, list[float]] = {}
        self._blend_weight_cache: dict = {}
        # Fraction of each frame that reaches the OUTPUT. The epi-illuminator
        # fills ~12.4 mm of this 17.5 mm sensor, so the frame's outer rim is
        # both dim and noisy (the flat divides by ~0.12 there, amplifying
        # noise 2.9x) - and it is where every seam currently falls. Cropping
        # it out of the blend, while leaving the FULL frame available for
        # registration, moves the seams inboard to where the correction is
        # trustworthy. 1.0 disables it. Measured 2026-08-26: 0.90 doubles the
        # worst-corner brightness (0.119 -> 0.246 of peak) for 6% more tiles.
        self.usable_fraction: float = 1.0
        # The largest correction registration may ACCEPT, in micrometers. The
        # search still looks across its full reach - the peak's location is
        # evidence either way - but a winning shift beyond this cannot be
        # describing reality on this instrument: stage repeatability measures
        # <=3 um, geometry is measured and credibility-guarded, and every
        # legitimate correction ever measured here is under ~30 um. What DOES
        # produce sharp, prominent, far peaks is debris in empty glass
        # matching other debris - real correlations of the wrong objects, on
        # 2026-08-21 sliding a tile 192 um along a section edge and opening a
        # black gap where the shift exhausted the overlap. Score cannot tell
        # those from truth; physics can.
        self.max_correction_um = 60.0

        # Registration is measured ONCE per field and the answer applied to
        # every channel of it. Registering each channel separately would nudge
        # them by different amounts and pull apart wavelengths that are
        # pixel-registered optically - they share one multiband cube and one
        # exposure position. It is measured on all the channels together
        # (None), or on this one alone if it is named.
        self.reference_channel = reference_channel
        self._offsets: dict[tuple, tuple[int, int]] = {}
        # A field's channels wait here until they have all arrived, so the
        # registration can use them together.
        self._pending: list[dict] = []
        # The second, finer registration pass (see FINE_DS). One entry per
        # placed field with where it finally went, and the fine copies that
        # later fields are matched against - kept for the most recent
        # FINE_CACHE_FIELDS fields only.
        self._fields: list[dict] = []
        self._fines: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._coarse_only = False
        self.n_refined = 0
        # Display-time processing (denoise, deblur, background, gamma).
        # It changes the picture on screen and nothing that is written: the
        # tiles and the stitched images come from the measured planes.
        self.enhance = Enhancement()
        self._enhanced: dict[str, tuple] = {}
        # Bleed-through (unmix.py), display only like the processing: a target channel shown with a fraction of
        # its source taken off - {target: {source: fraction}} - each source's tissue level from its own plane.
        self.unmix: dict = {}
        self._unmixed: dict[str, tuple] = {}
        # With this set, a cache miss returns the UNPROCESSED plane instead of
        # processing it here and now. The window sets it and does the work on a
        # thread: denoise plus deconvolve is around a second for three planes,
        # and paying that on the GUI thread froze the picture every time a
        # field arrived. Off by default, so anything else that renders a mosaic
        # still gets the processing without having to drive a worker.
        self.defer_enhancement = False
        # With this set, a completed field is parked in `ready` instead of
        # being registered here and now; the window takes it, registers it on
        # a thread, and hands it back to place_field(). Off by default, so
        # everything else - tests, replays, the offline rebuild - keeps the
        # straightforward synchronous behavior.
        self.defer_registration = False
        self.ready: list = []
        self._turn_cache: dict[int, tuple] = {}
        self._overlap_cache: dict[tuple, np.ndarray] = {}
        # Stitched images written from these placements (stitch.py), which the
        # zoomed view reads instead of the tiles. Emptied whenever the
        # placements are redone, because then they no longer describe them;
        # layout_version counts those redos so a stitch written from an older
        # layout can be recognised and left out.
        self.stitched: list = []
        self.layout_version = 0

        # Vignetting is a property of the illumination, not of the specimen, so
        # it is the same in every field. Averaging many fields leaves the
        # profile behind - the specimen varies, the falloff does not - and
        # dividing it out removes the cause rather than hiding the seam.
        self.flatten = bool(flatten)
        self._flat_sum: dict[str, np.ndarray] = {}
        self._flat_n: dict[str, int] = {}
        self._profile_cache: dict[str, tuple[int, Optional[np.ndarray]]] = {}
        # One log line per channel when a flat-field estimate is refused, not
        # one per tile placed.
        self._flat_warned: dict[str, bool] = {}
        # Small per-field normalised copies, for the median flat-field.
        self._flat_stack: dict[str, list] = {}
        self._frozen_profile: dict[str, Optional[np.ndarray]] = {}
        self._freeze = False

        # Whatever falloff is left is faded out across the overlap rather than
        # cut off at a tile edge, so no step remains to be seen.
        self.blend = bool(blend)
        self.weights: dict[str, np.ndarray] = {
            name: np.zeros((self.height, self.width), np.float32) for name in self.views
        }
        # Every tile kept so the layout can be rebuilt when a flip is toggled,
        # and so later tiles have neighbors to register against. Tile-sized -
        # a few kilobytes each - not full frames.
        self._placed: list[dict] = []
        # (channel, source) -> gain from level_gains(); consulted by _place
        # so a repaint lays tiles back down at their solved brightness.
        self._solved_gains: dict = {}
        # field id -> (dx, dy) mosaic px from seamwarp.solve_positions: where
        # the seams measured at full resolution put each field, relative to
        # the calibrated lattice. Only the stitched files read it
        # (detail.plan_from_mosaic); the preview keeps its own registration.
        self.solved_offsets: dict = {}
        # what the last level_gains() found - the scan-done flow reads it
        # to decide whether a streamed stitch must be rewritten.
        self.last_level: dict = {}

    # ------------------------------------------------------------------ tiles

    def tile_px(self) -> tuple[int, int]:
        """Size one tile occupies in the mosaic, in pixels."""
        return (max(1, int(round(self.fov_um[0] / self.um_per_px))),
                max(1, int(round(self.fov_um[1] / self.um_per_px))))

    def tile_pxf(self) -> tuple[float, float]:
        """tile_px() before rounding: what one tile REALLY spans, in mosaic px.

        tile_px() is right for the thumbnail arrays and wrong for geometry.
        Placements are exact (_corner_pxf), so a tile drawn over the rounded
        size is stretched or squeezed against its own position: at whole-slide
        scale (35.0 um/px, 98.77 x 72.32 rounded to 99 x 72) that was -0.23% in
        X and +0.44% in Y - 4-6 px of seam doubling per tile step at full
        resolution (scan_20260929_160445), beyond what the seam warp may bend.
        """
        return (self.fov_um[0] / self.um_per_px, self.fov_um[1] / self.um_per_px)

    def thumbnail(self, frame: np.ndarray) -> np.ndarray:
        """Shrink a full frame to tile size, as uint16 whatever came in.

        A box average, not a strided pick. Picking one pixel in fifteen aliases
        badly - a nucleus is a few pixels wide, so the pick lands on it or
        misses it at random - and the rotation then bilinearly smears those
        aliased samples into diagonal streaks. Magnified, that reads as a
        doubled, smeared field. Averaging each block gives the honest local
        brightness, which is also what registration and the flat-field
        estimate ought to see. Pure function of the geometry, so it is safe to
        call from the scan worker while the GUI thread owns the planes.
        """
        if self._reduces_fourfold(frame):
            return self._shrink(self._fine_raw(frame))
        return self._shrink(self._as_counts(frame))

    def prepare(self, frame: np.ndarray) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """Everything the mosaic wants from a frame: (thumbnail, fine copy).

        The fine copy is the frame at a quarter of its resolution, high-passed
        and normalised, ready for the second registration pass - or None for a
        frame too small or too blank to be worth matching at that scale. The
        thumbnail is taken from the same reduction, so the two agree exactly on
        where everything is. Pure geometry, like thumbnail(): safe to call from
        the scan worker.
        """
        if not self._reduces_fourfold(frame):
            return self.thumbnail(frame), None
        fine = self._fine_raw(frame)
        thumb = self._shrink(fine)
        tw, th = self.tile_px()
        if min(fine.shape[0] / max(th, 1), fine.shape[1] / max(tw, 1)) < 1.5:
            return thumb, None           # not meaningfully finer than the thumbnail
        norm = self._normalise_fine(fine)
        return thumb, (None if norm is None else norm.astype(np.float16))

    def _reduces_fourfold(self, frame: np.ndarray) -> bool:
        """Whether a frame is big enough to reduce FINE_DS-fold on the way to
        tile size. A camera frame is (13x the tile); a small test frame is
        not, and pre-averaging it would smooth away what the tile should show."""
        if frame is None or frame.ndim != 2:
            raise ValueError(f"expected a 2-D frame, got {None if frame is None else frame.shape}")
        tw, th = self.tile_px()
        return frame.shape[0] // th >= FINE_DS and frame.shape[1] // tw >= FINE_DS

    @staticmethod
    def _as_counts(frame: np.ndarray) -> np.ndarray:
        out = frame.astype(np.float32)
        if frame.dtype == np.uint8:
            out *= 256.0                              # 8-bit data spans the same range
        return out

    @staticmethod
    def _fine_raw(frame: np.ndarray) -> np.ndarray:
        """The frame box-averaged FINE_DS x FINE_DS, as float32 counts."""
        if frame is None or frame.ndim != 2:
            raise ValueError(f"expected a 2-D frame, got {None if frame is None else frame.shape}")
        d = FINE_DS
        h, w = frame.shape
        hh, ww = (h // d) * d, (w // d) * d
        if hh < d or ww < d:
            out = frame.astype(np.float32)
        else:
            # Sixteen strided adds: three times faster than reshape-and-mean,
            # which has to make a float copy of all 12 MP first.
            out = np.zeros((hh // d, ww // d), np.float32)
            for i in range(d):
                for j in range(d):
                    out += frame[i:hh:d, j:ww:d]
            out /= float(d * d)
        if frame.dtype == np.uint8:
            out *= 256.0                              # 8-bit data spans the same range
        return out

    def _shrink(self, fine: np.ndarray) -> np.ndarray:
        """Box-average a fine copy down to tile size."""
        return np.clip(self._boxed(fine), 0, 65535).astype(np.uint16)

    def _boxed(self, fine: np.ndarray) -> np.ndarray:
        """_shrink's box average, before it is clipped to counts."""
        tw, th = self.tile_px()
        pby, pbx = max(fine.shape[0] // th, 1), max(fine.shape[1] // tw, 1)
        hh, ww = (fine.shape[0] // pby) * pby, (fine.shape[1] // pbx) * pbx
        boxed = fine[:hh, :ww].reshape(hh // pby, pby, ww // pbx, pbx).mean(axis=(1, 3))
        if boxed.shape != (th, tw):
            ys = np.linspace(0, boxed.shape[0] - 1, th).astype(np.intp)
            xs = np.linspace(0, boxed.shape[1] - 1, tw).astype(np.intp)
            boxed = boxed[np.ix_(ys, xs)]
        return boxed

    def _corner_px(self, x_um: float, y_um: float) -> tuple[int, int]:
        """Top-left pixel of the tile centered at this stage position.

        Unflipped, this matches write_tile_configuration exactly: stage X grows
        to the right and stage Y grows downwards, so the mosaic is a preview of
        the stitch rather than a mirror of it. The flips are the same two
        switches Fiji is given.
        """
        left, top = self._corner_pxf(x_um, y_um)
        return int(round(left)), int(round(top))

    def _corner_pxf(self, x_um: float, y_um: float) -> tuple[float, float]:
        """_corner_px before rounding: the corner in FRACTIONAL mosaic pixels.

        The fraction is a third of a millimeter of nothing on the preview
        canvas and 19 micrometers of tissue in the stitched file: one mosaic
        pixel is 37.6 um on a whole slide, so a placement rounded to whole
        pixels moves each tile up to half of that off its true position, and
        neighboring tiles round independently - seams double by up to a full
        pixel. That was the ghosting that survived both the pixel-size fix
        (TileConfiguration and the stitched header were corrected, but the
        renderer never read them) and the coarse-offset fix (which snapped
        tiles back to a lattice that was itself rounded).
        """
        half_w, half_h = self.fov_um[0] / 2.0, self.fov_um[1] / 2.0
        # Tile center on the canvas, in pixels, before any rotation.
        if self.flip_x:
            cx = (self.x1_um - x_um) / self.um_per_px
        else:
            cx = (x_um - self.x0_um) / self.um_per_px
        if self.flip_y:
            cy = (self.y1_um - y_um) / self.um_per_px
        else:
            cy = (y_um - self.y0_um) / self.um_per_px
        # The stage lattice itself is NOT rotated here. A camera turned by
        # theta relative to the stage means stage steps are square while the
        # sensor is turned - so turning each tile's CONTENT by -theta (see
        # _rotate) and leaving the centers on the square stage lattice is the
        # correct rigid transform. Rotating the lattice as well was tried
        # (scan_20260819_102926) and made registration absorb 126-154 um
        # instead of 6: it double-counts the angle.
        left = cx - half_w / self.um_per_px
        top = cy - half_h / self.um_per_px
        return float(left), float(top)

    def _pair_offset(self, a: dict, b: dict) -> Optional[tuple]:
        """Residual offset (ddx, ddy, weight) that would align b onto a.

        Measured on the fine copies where both are held - 2.7 um/px, the
        resolution seams are judged at - and on the thumbnails otherwise.
        Returned in MOSAIC pixels, relative to where the two currently sit.
        """
        fa = self._fines.get(a["key"])
        fb = self._fines.get(b["key"])
        tw, th = self.tile_px()
        dl = b["left_f"] - a["left_f"]
        dt = b["top_f"] - a["top_f"]
        ox = tw - abs(dl)
        oy = th - abs(dt)
        if ox <= 8 or oy <= 8:
            return None

        if fa is not None and fb is not None and fa.shape == fb.shape:
            k = fa.shape[1] / float(tw)                # fine px per mosaic px
            src_a, src_b, scale = fa, fb, k
        else:
            src_a, src_b, scale = a.get("norm"), b.get("norm"), 1.0
            if src_a is None or src_b is None:
                return None

        ah, aw = src_a.shape
        # The overlap window in each tile's own pixels.
        ax0 = int(round(max(dl, 0) * scale))
        ay0 = int(round(max(dt, 0) * scale))
        bx0 = int(round(max(-dl, 0) * scale))
        by0 = int(round(max(-dt, 0) * scale))
        w = int(round(ox * scale))
        h = int(round(oy * scale))
        w = min(w, aw - ax0, aw - bx0)
        h = min(h, ah - ay0, ah - by0)
        if w < 24 or h < 24:
            return None
        pa = np.asarray(src_a[ay0:ay0 + h, ax0:ax0 + w], dtype=np.float32)
        pb = np.asarray(src_b[by0:by0 + h, bx0:bx0 + w], dtype=np.float32)
        pa = pa - pa.mean()
        pb = pb - pb.mean()
        na, nb = float(pa.std()), float(pb.std())
        if na < 1e-6 or nb < 1e-6:
            return None
        pa, pb = pa / na, pb / nb

        shape = (2 * h, 2 * w)
        fa_f = np.fft.rfft2(pa, s=shape)
        fb_f = np.fft.rfft2(pb, s=shape)
        corr = np.fft.irfft2(fa_f * np.conj(fb_f), s=shape)
        ones = np.ones((h, w), np.float32)
        fo = np.fft.rfft2(ones, s=shape)
        cnt = np.fft.irfft2(fo * np.conj(fo), s=shape)
        reach = int(max(4, min(FINE_REACH * scale, min(h, w) // 3)))
        span = np.arange(-reach, reach + 1)
        idx = np.ix_(span % shape[0], span % shape[1])
        score = corr[idx] / np.maximum(cnt[idx], 1.0)
        iy, ix = np.unravel_index(np.argmax(score), score.shape)
        peak = float(score[iy, ix])
        if peak < 0.25:
            return None

        def refine(i, along_y):
            c = float(span[i])
            if 0 < i < span.size - 1:
                lo = score[i - 1, ix] if along_y else score[iy, i - 1]
                hi = score[i + 1, ix] if along_y else score[iy, i + 1]
                mid = score[i, ix] if along_y else score[iy, i]
                den = lo - 2 * mid + hi
                if abs(den) > 1e-12:
                    c += float(np.clip(0.5 * (lo - hi) / den, -1.0, 1.0))
            return c

        ddy = refine(iy, True) / scale
        ddx = refine(ix, False) / scale
        return (float(ddx), float(ddy), peak)

    def global_align(self) -> Optional[str]:
        """Solve every tile's position at once from all pairwise offsets.

        Sequential placement puts each field where it best suits the
        neighbors that happen to exist already, and never revisits it. With
        four neighbors and any inconsistency in the geometry, no single
        placement satisfies every seam - so the error lands wherever the
        order happened to leave it. Measured on scan_20260821_144612: a
        median seam of 1.4 um but a p90 of 33, i.e. most seams excellent and
        a third of them grossly doubled, which is exactly what the user
        reported seeing and what per-seam medians hid.

        A least-squares solve over ALL pairs distributes the disagreement
        evenly instead: minimise sum |(p_j - p_i) - d_ij|^2, anchored on the
        first field so the mosaic does not drift. Cheap - one sparse normal
        equation per axis - and it is the same thing Fiji's "global
        optimisation" does after its pairwise stage.
        """
        if not self.align or len(self._fields) < 3:
            return None
        self.flush(force=True)
        fields = list(self._fields)
        index = {f["key"]: i for i, f in enumerate(fields)}
        tw, th = self.tile_px()

        pairs = []
        for i, a in enumerate(fields):
            for b in fields[i + 1:]:
                dl = abs(b["left_f"] - a["left_f"])
                dt = abs(b["top_f"] - a["top_f"])
                if dl >= tw * 0.95 or dt >= th * 0.95:
                    continue
                got = self._pair_offset(a, b)
                if got is None:
                    continue
                ddx, ddy, peak = got
                pairs.append((index[a["key"]], index[b["key"]], ddx, ddy, peak))
        if len(pairs) < 2:
            return None

        n = len(fields)
        rows = len(pairs) + 1
        A = np.zeros((rows, n), np.float64)
        bx = np.zeros(rows, np.float64)
        by = np.zeros(rows, np.float64)
        for r, (i, j, ddx, ddy, peak) in enumerate(pairs):
            wgt = float(np.clip(peak, 0.0, 1.0))
            A[r, j] = wgt
            A[r, i] = -wgt
            # Where j should sit relative to i: its current offset plus the
            # residual the correlation just measured.
            bx[r] = wgt * ((fields[j]["left_f"] - fields[i]["left_f"]) + ddx)
            by[r] = wgt * ((fields[j]["top_f"] - fields[i]["top_f"]) + ddy)
        # Anchor: field 0 keeps its place, so the whole mosaic does not slide.
        A[-1, 0] = 1.0
        bx[-1] = fields[0]["left_f"]
        by[-1] = fields[0]["top_f"]

        sx, *_ = np.linalg.lstsq(A, bx, rcond=None)
        sy, *_ = np.linalg.lstsq(A, by, rcond=None)

        moved = []
        for f in fields:
            i = index[f["key"]]
            moved.append((abs(sx[i] - f["left_f"]) * self.um_per_px,
                          abs(sy[i] - f["top_f"]) * self.um_per_px))
            f["left_f"], f["top_f"] = float(sx[i]), float(sy[i])
            f["left"], f["top"] = int(round(sx[i])), int(round(sy[i]))
        solved = {f["key"]: (f["left_f"], f["top_f"]) for f in fields}
        for p in self._placed:
            key = p.get("key")
            if key is None:
                key = (round(p["x_um"], 1), round(p["y_um"], 1))
            if key in solved:
                p["left_f"], p["top_f"] = solved[key]
                p["left"] = int(round(p["left_f"]))
                p["top"] = int(round(p["top_f"]))
        self._repaint()
        dm = [np.hypot(a, b) for a, b in moved]
        return (f"global alignment: {len(pairs)} seam(s) solved over "
                f"{n} field(s), tiles moved median {np.median(dm):.1f} um, "
                f"worst {max(dm):.1f} um")

    def fine_sources(self) -> set:
        """Sources whose registration reached fine resolution.

        Only these have offsets worth exporting to TileConfiguration or
        rendering into the stitched file - a coarse offset is a preview-
        resolution measurement and the stage lattice beats it.
        """
        return {p["source"] for p in self._placed
                if p.get("fine_reg") and p.get("source")}

    def polish(self) -> Optional[str]:
        """Re-register every field once the whole scan is in hand.

        During a scan, fields register against whatever neighbors and fine
        copies happen to be cached at that moment - measured on real scans,
        only 8-15 of ~50 fields got the fine pass live where an offline
        rebuild with full caches refines 47. The stragglers sit at thumbnail
        precision (~4-5 um), and with the narrow blend band a handful of
        seams per scan visibly step - the per-seam lottery the user kept
        catching. One full re-registration at scan end, with every fine copy
        present, gives every seam the same 1 um treatment.

        Returns a summary line, or None when there is nothing to polish.
        """
        if not self.align or not self._placed:
            return None
        before = self.n_refined
        n = len(self._fields)
        self._replace_all()
        # NOT followed by global_align(): a least-squares solve over all
        # pairs was tried on 2026-08-21 and measured WORSE on real tiles -
        # median seam 1.4 -> 9.6 um. It rescued the worst seams (p90 33 ->
        # 12) by spreading their error into every good one, and it was fed
        # corner-touching diagonal pairs whose offsets are unreliable (106
        # "seams" from a grid with ~59 real ones). A global solve is still
        # the right shape of answer for the bad-seam tail, but it needs
        # edge-only pairs and weights that let a confident seam refuse to
        # absorb someone else's error.
        return (f"final polish: re-registered {n} field(s), "
                f"{self.n_refined} refined at fine resolution (was {before})")

    def _replace_all(self) -> None:
        """Lay every held tile down again from scratch.

        The flat-field estimate is frozen at whatever the tiles have already
        taught it, so re-placing does not fold every tile into the average a
        second time - and every tile gets the same, final profile.
        """
        # A field still arriving is set aside and goes back to waiting after;
        # forcing it out would register it with the channels it has so far.
        waiting, self._pending = self._pending, []
        placed, self._placed = self._placed, []
        self.corrections = []
        self.placed_offsets = {}
        self._offsets = {}
        self._fields = []
        self.n_refined = 0
        self.stitched = []
        self.layout_version += 1
        # A rebuild registers on this thread whatever the window normally
        # does: it is one operation with a beginning and an end, not a scan
        # arriving field by field, and half of it must never be left queued.
        deferred, self.defer_registration = self.defer_registration, False
        self.ready = []
        for name, plane in self.planes.items():
            plane[:] = 0
            self._plane_version[name] = self._plane_version.get(name, 0) + 1
        for weight in self.weights.values():
            weight[:] = 0.0
        self.covered[:] = False
        self.n_tiles = 0

        self._frozen_profile = {name: self._profile(name) for name in self.planes}
        self._freeze = True
        try:
            for tile in placed:
                self.add(tile["channel"], tile["x_um"], tile["y_um"], tile["thumb"],
                         tile.get("source"))
            self.flush(force=True)          # the last replayed field, whole
        finally:
            self._freeze = False
            self._pending = waiting
            self.defer_registration = deferred

    # Gains beyond this are not illumination drift - a wrong flat, clipping,
    # or an empty overlap - and scaling that hard would reshape content.
    LEVEL_GAIN_BOUNDS = (0.7, 1.45)

    def level_gains(self, channels=None) -> dict:
        """Solve one brightness gain per tile, GLOBALLY, from every overlap.

        The lattice in stitched output is mostly per-tile brightness drift:
        on scan_20260826_102543 the 385 LED brightened 30% over the 50 s run
        (per-tile gain vs capture order r=+0.95), stepping 3-6% at every
        seam. No flat-field can fix drift - the flat is one moment in time.

        This is NOT the sequential matcher parked behind GAIN_BOUNDS=(1,1).
        That one scaled each tile toward the growing canvas, which fed
        gain-scaled tiles back into later matches (14 of 39 tiles pinned its
        clamp on 2026-08-21) and read strip-local ratios as whole-tile gain.
        Here every pairwise overlap contributes one equation
        log g_a - log g_b = -log(median a/b), measured on the RAW thumbnails
        as rendered (turned + flattened), and the system is solved jointly
        with the mean gain anchored at 1 - no canvas in the loop, no order
        dependence. Measured on the drifted scan: seam steps X 3.2% -> 0.74%,
        Y 6.2% -> 0.97%.

        Solved gains are stored per (channel, source) and consulted by
        _place, so the following _repaint lays every tile back down at its
        solved brightness; plan_from_mosaic hands them to detail/stitch.
        """
        out = {"channels": {}, "applied": 0}
        if getattr(self, "seam_leveled", False):
            # The streamed files' gates leveled every field from its seams at
            # full resolution (stream.Registration.gains); their gains reach
            # this mosaic at the scan's end (MainWindow._seam_gains_to_mosaic).
            return out
        names = list(channels) if channels else list(self.planes)
        for name in names:
            entries = [e for e in self._placed
                       if e["channel"] == name and e.get("source")]
            if len(entries) < 3:
                continue
            tiles = []
            for e in entries:
                t, _valid = self._turned(e["thumb"])
                # learn=False: these tiles taught the flat estimate when
                # they were placed; counted again here, every leveling
                # pass added each of them a second time
                t = self._flatten_tile(name, t, learn=False).astype(np.float32)
                tiles.append((e, t,
                              float(e.get("left_f", e["left"])),
                              float(e.get("top_f", e["top"]))))
            th, tw = tiles[0][1].shape
            eqs = []
            for i in range(len(tiles)):
                for j in range(i + 1, len(tiles)):
                    _, ta, lx, ly = tiles[i]
                    _, tb, rx, ry = tiles[j]
                    dx, dy = int(round(rx - lx)), int(round(ry - ly))
                    ow, oh = tw - abs(dx), th - abs(dy)
                    if ow < 12 or oh < 12 or (ow == tw and oh == th):
                        continue
                    # Side by side or one above the other; a corner-only
                    # overlap is neither and is left out (see the solve).
                    if abs(dy) < 0.25 * th:
                        side = "x"
                    elif abs(dx) < 0.25 * tw:
                        side = "y"
                    else:
                        continue
                    pa = ta[max(0, dy):max(0, dy) + oh,
                            max(0, dx):max(0, dx) + ow][::2, ::2]
                    pb = tb[max(0, -dy):max(0, -dy) + oh,
                            max(0, -dx):max(0, -dx) + ow][::2, ::2]
                    # 600, not 200: bare glass reads 300-500 counts, and a
                    # gain solved between two GLASS tiles is background
                    # nonuniformity, not illumination - on the 2026-08-26
                    # validation scan 11 of 49 tiles (the off-section ones)
                    # hit the clamp that way. Tiles with no lit overlap now
                    # simply keep gain 1.0.
                    lit = (pa > 600) & (pb > 600)
                    if int(lit.sum()) < 200:
                        continue
                    r = float(np.median(pa[lit] / pb[lit]))
                    if r <= 0:
                        continue
                    # j is placed after i (entries are in capture order);
                    # which way it lies from i, along its side
                    toward = (dx if side == "x" else dy) > 0
                    eqs.append((i, j, np.log(r), side, 1.0 if toward else -1.0))
            if len(eqs) < len(tiles) // 2:
                log.info("level: %s - only %d usable overlap(s) for %d "
                         "tile(s), leaving gains alone", name, len(eqs),
                         len(tiles))
                continue
            # Drift is told from the constant seam steps by the neighbors
            # across rows, imaged 0.4-5 s apart. Without enough of them - a
            # whole slide's 6-7% Y overlap is under a dozen preview rows, too
            # thin to measure - the curve is free to invent drift (4x whole
            # slide, 8 Oct 2026: gains 0.95-1.09 from side-by-side seams
            # alone, and two channels rewritten for it).
            n_x = sum(1 for q in eqs if q[3] == "x")
            n_y = len(eqs) - n_x
            need = max(3, len(tiles) // 4)
            if n_x < need or n_y < need:
                log.info("level: %s - %d side-by-side and %d above/below "
                         "overlap(s) for %d tile(s): too few to tell drift "
                         "from seam steps, leaving gains alone", name, n_x,
                         n_y, len(tiles))
                continue
            g, bias = self._solve_drift(len(tiles), eqs)
            gains = np.exp(g)
            lo, hi = self.LEVEL_GAIN_BOUNDS
            clipped = int(((gains < lo) | (gains > hi)).sum())
            gains = np.clip(gains, lo, hi)
            for (e, _t, _l, _tp), gv in zip(tiles, gains):
                self._solved_gains[(name, e["source"])] = float(gv)
                e["gain"] = float(gv)
            self._plane_version[name] = self._plane_version.get(name, 0) + 1
            lg = np.log(gains)
            out["channels"][name] = {
                "n": len(tiles), "eqs": len(eqs),
                "spread": float(gains.max() / gains.min()),
                # what the gains change at a seam (largest between two
                # overlapping tiles), and anywhere at all
                "step": float(np.exp(max(abs(lg[i] - lg[j]) for i, j, *_r in eqs))),
                "max_dev": float(np.abs(gains - 1.0).max()),
                "clipped": clipped, "seam_bias": bias}
            out["applied"] += len(tiles)
            log.info("level: %s - %d tile(s) from %d overlap(s), gains "
                     "%.3f..%.3f%s; left at every seam (not drift): "
                     "side by side %+.1f%%, above/below %+.1f%%, later field "
                     "%+.1f%%", name, len(tiles), len(eqs),
                     float(gains.min()), float(gains.max()),
                     f" ({clipped} at the clamp)" if clipped else "",
                     100 * bias["x"], 100 * bias["y"], 100 * bias["later"])
        self.last_level = out
        return out

    # Knots of the drift curve: one per this many fields (two at least - a
    # straight line - and twelve at most). LED drift is thermal and smooth:
    # 30% over a 50 s scan, rising steadily (2026-08-26).
    DRIFT_FIELDS_PER_KNOT = 20

    def _solve_drift(self, n: int, eqs: list) -> tuple[np.ndarray, dict]:
        """Per-tile log-gains that undo brightness DRIFT, and the seam biases.

        Each equation is one overlap: tiles i < j (j captured later), the
        log of median(i / j) over their shared tissue, the side they share,
        and whether j lies right of / below i (+1) or left of / above (-1).

        The gains are a smooth curve over capture order, not one free value
        per tile. What an overlap also carries, and no gain can undo, is the
        same at every seam: the second exposure of an overlap sees tissue the
        first one has bleached (one field's dose: 0.3% at 385, 0.6% at 473,
        1.7% at 568, 10x, 8 Oct 2026), and a lamp reference a percent or two
        off from one frame edge to the other makes every seam along that
        side step alike. With a free gain per tile the solve turned those
        constant steps into a ramp across the whole section - 473 nm,
        section 11 at 10x: gains 0.88 -> 1.15, +2% every row - although the
        ratio across a seam did not depend on how long apart its two fields
        were imaged (0.4-4.9 s apart, r = -0.08): there was no drift at all.
        So each equation also carries three constants (side by side, above/
        below, later vs earlier), solved alongside and left in the picture:
        a step at a seam, not a gradient over the slide. A serpentine scan
        tells them from drift - neighbors in a row alternate which side is
        later, and neighbors across rows are imaged 0.4-5 s apart. Where
        they cannot be told apart (a one-way raster), a weak pull on the
        constants hands the difference to the drift, as before.

        One pass of outlier rejection: an overlap the curve and constants
        cannot explain (a clipped or glass-only tile) does not bend them.
        """
        k = int(min(12, max(2, n // self.DRIFT_FIELDS_PER_KNOT)))
        k = min(k, n)
        pos = np.arange(n, dtype=np.float64) * (k - 1) / max(n - 1, 1)
        W = np.zeros((n, k), np.float64)            # linear interpolation
        lo = np.minimum(np.floor(pos).astype(int), k - 2) if k > 1 else np.zeros(n, int)
        frac = pos - lo
        W[np.arange(n), lo] = 1.0 - frac
        if k > 1:
            W[np.arange(n), lo + 1] += frac
        m = len(eqs)
        cols = k + 3                                 # knots, x, y, later

        def solve(rows):
            A = np.zeros((len(rows) + 4, cols), np.float64)
            b = np.zeros(len(rows) + 4)
            for r, (i, j, lr, side, toward) in enumerate(rows):
                A[r, :k] = W[i] - W[j]
                A[r, k + (0 if side == "x" else 1)] = toward
                A[r, k + 2] = 1.0
                b[r] = -lr
            # anchor: mean log-gain 0, held hard
            A[-4, :k] = W.mean(axis=0) * max(len(rows), 1)
            # the weak pull on the constants (see above)
            A[-3, k], A[-2, k + 1], A[-1, k + 2] = 0.03, 0.03, 0.03
            x, *_ = np.linalg.lstsq(A, b, rcond=None)
            return x, A[:len(rows)] @ x - b[:len(rows)]

        x, res = solve(eqs)
        if m >= 8:
            mad = float(np.median(np.abs(res - np.median(res)))) * 1.4826
            keep = np.abs(res) <= max(0.03, 4.0 * mad)
            if keep.sum() >= max(len(eqs) // 2, 4) and not keep.all():
                x, _res = solve([e for e, ok in zip(eqs, keep) if ok])
        g = W @ x[:k]
        # in log(later / earlier), as a seam shows it
        bias = {"x": float(x[k]), "y": float(x[k + 1]), "later": float(x[k + 2])}
        return g, bias

    def finalise(self) -> None:
        """Paint everything again once the run is over.

        The early tiles were corrected with an illumination profile estimated
        from almost nothing. This gives them the benefit of the whole run. It
        paints rather than re-registers: the placements already in hand were
        refined against fine copies that, for the oldest fields, have since
        left the cache, and the profile changes how a tile looks, not where it
        belongs.
        """
        self.flush(force=True)
        levelled = 0
        if self._placed and self.blend:
            levelled = self.level_gains().get("applied", 0)
        if self._placed and (self.flatten or levelled):
            self._repaint()

    def set_reference_channel(self, channel: Optional[str]) -> bool:
        """Choose which channel the registration is measured on (None: all)."""
        if channel == self.reference_channel:
            return False
        self.reference_channel = channel
        self._replace_all()
        return True

    def set_flatten(self, on: bool) -> bool:
        """Neither of these moves a tile, so neither re-registers one."""
        if bool(on) == self.flatten:
            return False
        self.flush()
        self.flatten = bool(on)
        self._repaint()
        return True

    def set_blend(self, on: bool) -> bool:
        if bool(on) == self.blend:
            return False
        self.flush()
        self.blend = bool(on)
        self._repaint()
        return True

    def stage_from_px(self, px: float, py: float) -> tuple[float, float]:
        """Stage micrometers at a mosaic pixel - the inverse of the layout.

        This is what turns a rectangle drawn on the picture into somewhere the
        stage can be sent, so it has to invert the flips too.
        """
        if self.flip_x:
            x_um = self.x1_um - px * self.um_per_px
        else:
            x_um = self.x0_um + px * self.um_per_px
        if self.flip_y:
            y_um = self.y1_um - py * self.um_per_px
        else:
            y_um = self.y0_um + py * self.um_per_px
        return (x_um, y_um)

    def px_from_stage(self, x_um: float, y_um: float) -> tuple[float, float]:
        """Mosaic pixel for a stage position - for drawing regions back on."""
        if self.flip_x:
            px = (self.x1_um - x_um) / self.um_per_px
        else:
            px = (x_um - self.x0_um) / self.um_per_px
        if self.flip_y:
            py = (self.y1_um - y_um) / self.um_per_px
        else:
            py = (y_um - self.y0_um) / self.um_per_px
        return (px, py)

    def set_flips(self, flip_x: bool, flip_y: bool) -> bool:
        """Change the layout handedness and re-place every tile already held."""
        if (bool(flip_x), bool(flip_y)) == (self.flip_x, self.flip_y):
            return False
        self.flip_x, self.flip_y = bool(flip_x), bool(flip_y)
        self._replace_all()
        return True

    def set_align(self, align: bool) -> bool:
        """Turn seam alignment on or off, re-placing what is already held."""
        if bool(align) == self.align:
            return False
        self.align = bool(align)
        self._replace_all()
        return True

    def _pair_peak(self, a: np.ndarray, b: np.ndarray,
                   rel_x: int, rel_y: int, reach: Optional[int] = None) -> float:
        """Best agreement two overlapping tiles can reach, near where they sit.

        `reach` is deliberately small when judging a rotation. Given a generous
        translation search, a WRONG rotation can be largely compensated by
        sliding the tile, so both signs score alike and the choice becomes a
        coin toss - which is exactly how the angle came out backwards. Held to
        a few pixels, only the rotation can explain the rest.
        """
        th, tw = a.shape
        if reach is None:
            reach = max(3, int(round(0.12 * min(tw, th))))
        shape = (2 * th, 2 * tw)
        span = np.arange(-reach, reach + 1)
        corr = np.fft.irfft2(np.conj(np.fft.rfft2(a, s=shape))
                             * np.fft.rfft2(b, s=shape), s=shape)
        ones = np.ones((th, tw), np.float32)
        fo = np.fft.rfft2(ones, s=shape)
        count = np.fft.irfft2(np.conj(fo) * fo, s=shape)
        ry = (rel_y + span) % shape[0]
        rx = (rel_x + span) % shape[1]
        num = corr[np.ix_(ry, rx)]
        cnt = count[np.ix_(ry, rx)]
        floor = 0.05 * tw * th
        with np.errstate(invalid="ignore", divide="ignore"):
            score = np.where(cnt >= floor, num / np.maximum(cnt, 1.0), -np.inf)
        return float(score.max()) if np.isfinite(score).any() else -np.inf

    def seam_score(self, rotation_deg: Optional[float] = None,
                   max_pairs: int = 20) -> float:
        """How well overlapping tiles agree, 1.0 being perfect.

        `rotation_deg` tries a different camera angle without changing
        anything: only the sampled pairs are turned, so this costs a fraction
        of re-placing the whole mosaic and leaves it untouched either way.

        Each pair is scored at the BEST translation available to it, not at the
        placement it currently has. Those placements were chosen to suit the
        tiles as they were laid down, so scoring a different rotation against
        them would only measure the disagreement with the old choice. What
        matters is how well two tiles can be made to agree once turned - which
        is what registration would go on to achieve.
        """
        self.flush()
        saved, self.rotation_deg = self.rotation_deg, (
            self.rotation_deg if rotation_deg is None else float(rotation_deg))
        try:
            tw, th = self.tile_px()
            floor = 0.05 * tw * th
            # Enough slack to absorb the stage's own positioning error, but far
            # less than registration gets: given a generous search, a wrong
            # rotation is largely canceled by sliding the tile and both signs
            # score alike - which is how the angle came out backwards.
            nudge = max(4, int(round(0.05 * min(tw, th))))
            turned: dict[int, tuple] = {}

            def prepared(tile):
                if id(tile) not in turned:
                    turned[id(tile)] = self._rotate(tile["thumb"])
                return turned[id(tile)]

            scores = []
            for i, a in enumerate(self._placed):
                for b in self._placed[:i]:
                    if b["channel"] != a["channel"]:
                        continue
                    x0, x1 = max(a["left"], b["left"]), min(a["left"] + tw, b["left"] + tw)
                    y0, y1 = max(a["top"], b["top"]), min(a["top"] + th, b["top"] + th)
                    if x1 - x0 <= 0 or y1 - y0 <= 0 or (x1 - x0) * (y1 - y0) < floor:
                        continue
                    na = self._normalise(prepared(a)[0])
                    nb = self._normalise(prepared(b)[0])
                    if na is None or nb is None:
                        continue
                    # From the stage coordinates, not from where the tiles were
                    # placed: registration folds part of a rotation error into
                    # its translations, so judging a rotation against its own
                    # handiwork measures the old choice instead of the angle.
                    ax, ay = self._corner_px(a["x_um"], a["y_um"])
                    bx, by = self._corner_px(b["x_um"], b["y_um"])
                    s = self._pair_peak(na, nb, ax - bx, ay - by, reach=nudge)
                    if np.isfinite(s):
                        scores.append(s)
                    if len(scores) >= max_pairs:
                        break
                if len(scores) >= max_pairs:
                    break
            return float(np.median(scores)) if scores else 0.0
        finally:
            self.rotation_deg = saved

    def registration_residual(self, rotation_deg: Optional[float] = None) -> float:
        """How far registration has to move tiles under a candidate angle (um).

        The right rotation leaves the stage coordinates nearly right, so
        registration only nudges: single-digit micrometers. The wrong one -
        or none - leaves every seam needing a shift that grows along the row:
        a hundred micrometers and more. This is a far sharper judge of the
        angle than pairwise seam agreement, which on dense, textured tissue
        finds a passable match at ANY offset within its search and cannot tell
        -3.7 deg from 0 - which is how a whole run was laid out stepped.
        Non-destructive: works on a copy of the placements.
        """
        self.flush()
        placed = list(self._placed)
        if not placed or not self.align:
            return float("inf")
        saved_rot = self.rotation_deg
        saved_state = (self._placed, self.corrections, self._offsets, self.n_tiles,
                       {k: v.copy() for k, v in self.planes.items()},
                       {k: v.copy() for k, v in self.weights.items()},
                       self.covered.copy(), dict(self._plane_version),
                       self._fields, self.n_refined)
        # A field still arriving must not be drawn into the trial; it goes
        # back to waiting afterwards.
        waiting, self._pending = self._pending, []
        deferred, self.defer_registration = self.defer_registration, False
        saved_cap = self.max_correction_um
        try:
            self.rotation_deg = saved_rot if rotation_deg is None else float(rotation_deg)
            # The replay MEASURES how far registration would move tiles under
            # this candidate - a wrong angle legitimately demands 150-200 um,
            # and that demand IS the verdict. The physical cap protects live
            # placement from acting on such shifts; capping the diagnostic
            # would erase the very signal it exists to read.
            self.max_correction_um = float("inf")
            self._placed, self.corrections, self._offsets, self.n_tiles = [], [], {}, 0
            self._fields, self.n_refined = [], 0
            # The thumbnail pass is the judge here - the fine pass only ever
            # moves a tile by a fraction of a mosaic pixel, and would cost
            # seconds per candidate angle for nothing.
            self._coarse_only = True
            for plane in self.planes.values():
                plane[:] = 0
            for w in self.weights.values():
                w[:] = 0.0
            self.covered[:] = False
            self._frozen_profile = {name: self._profile(name) for name in self.planes}
            self._freeze = True
            try:
                for e in placed:
                    self.add(e["channel"], e["x_um"], e["y_um"], e["thumb"], e.get("source"))
                self.flush(force=True)
            finally:
                self._freeze = False
            mags = [max(abs(c[0]), abs(c[1])) for c in self.corrections]
            return float(np.median(mags)) if mags else 0.0
        finally:
            self._coarse_only = False
            self._pending = waiting
            self.defer_registration = deferred
            (self._placed, self.corrections, self._offsets, self.n_tiles,
             planes, weights, covered, versions,
             self._fields, self.n_refined) = saved_state
            for k in self.planes:
                self.planes[k][:] = planes[k]
            for k in self.weights:
                self.weights[k][:] = weights[k]
            self.covered[:] = covered
            self._plane_version = versions
            self.rotation_deg = saved_rot
            self.max_correction_um = saved_cap
            self._rgb_cache.clear()

    def best_rotation(self, magnitude_deg: float,
                      max_pairs: int = 20) -> tuple[float, float]:
        """Pick the camera angle: (degrees, score).

        A measurement of the angle cannot recover its SIGN - it flips between
        axes and again on a mirrored one - so both are tried, along with none
        at all. Judged by the registration residual each leaves (smaller is
        better); the returned score is a seam agreement for the log. Falls back
        to seam agreement alone when alignment is off.
        """
        magnitude = abs(float(magnitude_deg))
        candidates = [0.0] if magnitude < 1e-6 else [0.0, magnitude, -magnitude]
        if self.align and self._placed:
            residuals = [(self.registration_residual(c), c) for c in candidates]
            residual, degrees = min(residuals)
            # Only leave the tiles unturned if it is genuinely no worse: the
            # candidates the measurement supports have to beat "do nothing"
            # by a clear margin, or noise would pick the sign at random.
            zero = next(r for r, c in residuals if c == 0.0)
            if degrees != 0.0 and residual > 0.5 * zero:
                degrees = 0.0
            return (degrees, self.seam_score(degrees, max_pairs))
        scored = [(self.seam_score(c, max_pairs), c) for c in candidates]
        score, degrees = max(scored)
        return (degrees, score)

    def set_rotation(self, degrees: float) -> bool:
        """Set the camera's angle to the stage, re-placing what is held."""
        if abs(float(degrees) - self.rotation_deg) < 1e-9:
            return False
        self.rotation_deg = float(degrees)
        self._replace_all()
        return True

    def alignment_summary(self) -> str:
        self.flush()
        turn = (f"tiles turned {self.rotation_deg:+.2f} deg; "
                if abs(self.rotation_deg) > 1e-6 else "")
        if self.flatten:
            n = max(self._flat_n.values()) if self._flat_n else 0
            turn += (f"flat-field from {n} field(s); " if n >= self.MIN_FLAT_TILES
                     else f"flat-field pending ({n}/{self.MIN_FLAT_TILES}); ")
        if self.blend:
            turn += "seams blended; "
        if self.align:
            turn += (f"aligned on {self.reference_channel}; " if self.reference_channel
                     else "aligned on all channels; ")
        if not self.align:
            return turn + "seam alignment off - tiles sit at their stage positions"
        if not self.corrections:
            return turn + "seam alignment on - no tile has needed moving yet"
        dx = [abs(c[0]) for c in self.corrections]
        dy = [abs(c[1]) for c in self.corrections]
        fine = (f", {self.n_refined} refined at {self.fine_um_per_px():.1f} um/px"
                if self.n_refined else "")
        return (f"{turn}seam alignment moved {len(self.corrections)} tile(s), "
                f"median {np.median(dx):.0f} x {np.median(dy):.0f} um, "
                f"worst {max(dx):.0f} x {max(dy):.0f} um{fine}")

    def fine_um_per_px(self) -> float:
        """Pixel size of the fine copies, from the last one seen."""
        tw, _ = self.tile_px()
        for fine in reversed(self._fines.values()):
            return self.um_per_px * tw / float(fine.shape[1])
        return self.um_per_px

    # A patch flatter than this carries no usable structure. Real 16-bit frames
    # have tens of counts of noise, so it only excludes genuinely blank fields.
    MIN_CONTRAST = 1.0

    @classmethod
    def _overlap_score(cls, a: np.ndarray, b: np.ndarray) -> float:
        """Normalised correlation of two equally sized patches.

        Rejects flat patches outright rather than relying on the denominator
        going to zero. In float32 the mean of a constant patch is not quite the
        constant, and the rounding residue left behind correlates with ITSELF
        at exactly 1.0 - so a blank slide scored as a perfect match and every
        tile was nudged to wherever the noise agreed best.
        """
        if a.size < 16:
            return -np.inf
        af = a.astype(np.float64).ravel()
        bf = b.astype(np.float64).ravel()
        af -= af.mean()
        bf -= bf.mean()
        na = float(np.sqrt((af * af).mean()))
        nb = float(np.sqrt((bf * bf).mean()))
        if na < cls.MIN_CONTRAST or nb < cls.MIN_CONTRAST:
            return -np.inf
        return float((af * bf).mean() / (na * nb))

    def _neighbours(self, left: int, top: int, limit: int = 4,
                    fields: Optional[list] = None) -> list[dict]:
        """Already-placed fields this slot overlaps, with a thumbnail to match.

        `fields` may be a SNAPSHOT of the placed fields rather than the live
        list. Registration then depends on nothing that another thread might
        be changing, which is what lets it run off the owner's thread.
        """
        tw, th = self.tile_px()
        floor = 0.05 * tw * th
        found = []
        for entry in reversed(self._fields if fields is None else fields):
            if entry.get("norm") is None:
                continue
            ox = min(left + tw, entry["left"] + tw) - max(left, entry["left"])
            oy = min(top + th, entry["top"] + th) - max(top, entry["top"])
            if ox > 0 and oy > 0 and ox * oy >= floor:
                found.append((ox * oy, entry))
                if len(found) >= limit:
                    break
        found.sort(key=lambda t: -t[0])
        return [e for _, e in found]

    # Below this many fields the average is still mostly specimen, and dividing
    # by it would print one field's structure into every other.
    MIN_FLAT_TILES = 6

    @staticmethod
    def _box_blur(a: np.ndarray, k: int) -> np.ndarray:
        """Heavy smoothing by summed-area table - no scipy needed."""
        pad = np.pad(a, k, mode="edge")
        c = np.cumsum(np.cumsum(pad, axis=0, dtype=np.float64), axis=1)
        c = np.pad(c, ((1, 0), (1, 0)))
        n = 2 * k + 1
        out = (c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]) / float(n * n)
        return out[:a.shape[0], :a.shape[1]]

    # This runs on the FULL-RESOLUTION tile, not the mosaic thumbnail - an
    # earlier "the thumbnail is only 116 px tall" note here had the wrong
    # object in mind. At 96 a cell is ~31 px of a 3000-px frame.
    #
    # 96 vs 48 was measured both ways and the honest answer is that it
    # barely matters, so this stays where the REAL tiles put it. Paired
    # overlap disagreement on scan_20260821_153747 (46 fields, specimen
    # divides out): 15.83% with no flat-field, 11.95% at 96, 12.07% at 48
    # - 96 ahead on 57 of 77 overlaps, by a tenth of a point.
    #
    # The synthetic fixture in test_mosaic prefers 48, and that is not a
    # contradiction: it has only 9 tiles. The profile is a median ACROSS
    # fields, so it only suppresses the specimen when the specimen lands
    # somewhere different in enough of them. At 9 fields a 96-cell median
    # still carries tissue and neighboring tiles get different
    # corrections; at 46 it does not. Fine grids need many fields.
    FLAT_GRID = 96
    FLAT_STACK_MAX = 240

    # How far a self-measured residual may move a stored reference, and how
    # dark a profile may get. The residual is a CORRECTION to a trusted
    # measurement, so its bounds are tight; the floor is below the old 0.25
    # clip because that clip is what left this rig's darkest corner
    # uncorrected (see _profile and reference_residual).
    RESIDUAL_BOUNDS = (0.55, 1.8)
    REF_FLOOR = 0.15
    # Fields needed before the residual is believed at all (see the measured
    # table in reference_residual - fewer than this and it fits its own
    # noise), samples needed per cell, and the smallest span worth acting on.
    RESIDUAL_MIN_FIELDS = 150
    RESIDUAL_MIN_CELL = 8
    RESIDUAL_MIN_SPAN = 0.02

    @staticmethod
    def _downsample(a: np.ndarray, grid: int) -> np.ndarray:
        """Block-mean `a` down to `grid` cells per axis, covering ALL of it.

        The obvious `reshape(gy, h // gy, ...)` silently CROPS whatever does
        not divide - on a 116-row thumbnail at 48 cells that is the last 20
        rows and 15 columns, which is exactly where this rig's dark corners
        are. The flat-field profile then never saw the falloff it exists to
        measure (estimated TR 0.95 where the frames read 0.62). Boundaries
        from linspace and a reduceat sum cover the frame edge to edge.
        """
        h, w = a.shape
        gy = int(max(4, min(grid, h)))
        gx = int(max(4, min(grid, w)))
        ys = np.linspace(0, h, gy + 1).astype(np.intp)
        xs = np.linspace(0, w, gx + 1).astype(np.intp)
        # Degenerate boundaries (a tiny frame) would make empty cells.
        if np.any(np.diff(ys) < 1) or np.any(np.diff(xs) < 1):
            return a.astype(np.float32)
        sums = np.add.reduceat(np.add.reduceat(
            a.astype(np.float64), ys[:-1], axis=0), xs[:-1], axis=1)
        counts = np.outer(np.diff(ys), np.diff(xs))
        return (sums / counts).astype(np.float32)

    @staticmethod
    def _upsample(a: np.ndarray, shape: tuple) -> np.ndarray:
        """Nearest-neighbor back up to `shape`; the caller blurs after."""
        h, w = shape
        yi = np.clip((np.arange(h) * a.shape[0]) // h, 0, a.shape[0] - 1)
        xi = np.clip((np.arange(w) * a.shape[1]) // w, 0, a.shape[1] - 1)
        return a[np.ix_(yi, xi)].astype(np.float32)

    def set_reference_profile(self, channel: str,
                              profile: Optional[np.ndarray]) -> None:
        """Install (or clear, with None) a measured lamp profile.

        A stored reference beats per-scan self-calibration wherever the
        specimen cannot teach: on tissue the top corners are bare glass in
        most fields, and even the lit-gated estimator read TL 0.40 / TR
        0.245 against 0.58 / 0.32 measured on a uniform slide. The user
        confirmed 2026-08-21 that the LED sits on a tightened set screw and
        is reproducible - bumping does not move it - so a uniform-slide
        calibration stays valid until deliberately redone from the GUI.
        Self-calibration remains the fallback when no reference is stored.
        """
        if profile is None:
            self.reference_profiles.pop(channel, None)
        else:
            p = np.asarray(profile, np.float32)
            level = float(p.mean())
            if level > 1e-6:
                self.reference_profiles[channel] = p / level
        self._profile_cache.pop(channel, None)

    def _profile(self, channel: str,
                 ignore_reference: bool = False) -> Optional[np.ndarray]:
        """The illumination falloff for one channel, normalised to mean 1.

        A stored reference (see set_reference_profile) wins outright;
        otherwise estimated from the tiles themselves: the specimen changes
        from field to field and averages away, the lamp's profile does not.
        `ignore_reference` bypasses the stored one - that is how the GUI
        reads the fresh self-calibrated estimate it is about to SAVE as the
        reference, instead of copying the old reference onto itself.
        """
        ref = None if ignore_reference else self.reference_profiles.get(channel)
        if ref is not None:
            target = self._flat_sum.get(channel)
            # Falling back to the reference's OWN shape was a trap: the
            # renderer applies a profile only when it matches the tile
            # slot, so before the first field arrived this returned a
            # frame-sized array that every render then silently ignored -
            # which is exactly the state a writer that starts with the scan
            # builds its plan in (stream.py), and it cost a whole streamed
            # file its flat-field. The tile slot is known from the start.
            shape = (target.shape if target is not None
                     else tuple(reversed(self.tile_px())))
            if ref.shape != shape:
                # Interpolated, not blocked: nearest-neighbor growth plus a
                # 3 px blur left a step at every cell edge - up to 6% between
                # 51-px blocks of a 29 x 40 reference where this lamp falls
                # off fastest (lampcal.grow).
                ref = grow(ref, shape)
                level = float(ref.mean())
                if level > 1e-6:
                    ref = (ref / level).astype(np.float32)
                self.reference_profiles[channel] = ref
            # REF_FLOOR, not 0.25: this rig's lamp reaches below a quarter of
            # its center brightness in one corner, and clipping at 0.25 left
            # that corner 32% uncorrected - the dark tile edge visible in
            # every stitch (measured on scan_20260824_011757). A refined
            # reference has to be ALLOWED to say how dark the corner is.
            return np.clip(ref, self.REF_FLOOR, 4.0).astype(np.float32)
        if self._freeze:
            return self._frozen_profile.get(channel)
        n = self._flat_n.get(channel, 0)
        # Asked for by the saved stitch as well as by the display, so it does
        # not depend on self.flatten.
        if n < self.MIN_FLAT_TILES:
            return None
        # Asked for twice per tile (once to register, once to paint) and the
        # estimate only changes when a field is folded in, so it is kept.
        cached = self._profile_cache.get(channel)
        if cached is not None and cached[0] == n:
            return cached[1]
        # The median over the whole stack is not cheap, and keying the cache
        # on n alone recomputed it for EVERY tile placed. After a few dozen
        # fields the estimate barely moves, so refresh it on a schedule: every
        # field early, then progressively less often. Between refreshes the
        # last profile is reused.
        if cached is not None and n > 12 and (n % 8) and cached[1] is not None:
            return cached[1]
        stack = self._flat_stack.get(channel)
        if stack and len(stack) >= self.MIN_FLAT_TILES:
            # Median across fields, then a light blur - the grid is already
            # coarse, so the specimen is gone without erasing the real shape.
            # The old path (mean, box-blurred by a sixth of the tile) washed
            # out a measured 40% corner falloff into 2% and left the seams
            # to show it.
            arr = np.stack(stack)
            with np.errstate(invalid="ignore"):
                grid = np.nanmedian(arr, axis=0)
            # Cells that fewer than three fields could vouch for carry no
            # measurement - leave them uncorrected (1.0) rather than let a
            # couple of stray samples set a whole corner's gain.
            cnt = np.sum(np.isfinite(arr), axis=0)
            grid = np.where(np.isfinite(grid) & (cnt >= 3), grid, 1.0)
            grid = self._box_blur(grid.astype(np.float32), 1)
            # Interpolated between cells, as a stored reference is - this is
            # what Store from this scan saves after a uniform-slide scan.
            smooth = grow(grid, self._flat_sum[channel].shape)
        else:
            mean = self._flat_sum[channel] / n
            k = max(3, min(mean.shape) // 6)
            smooth = self._box_blur(mean, k)
        level = float(smooth.mean())
        if level <= 1e-6:
            return None
        profile = smooth / level
        # Never amplify by more than a few times, or the dark corners of a
        # nearly-empty field explode into noise.
        profile = np.clip(profile, self.REF_FLOOR, 4.0).astype(np.float32)

        # Is this a LAMP profile, or just where the specimen happened to lie?
        # Measured on scan_20260821_144612: the raw fields carry ~0%
        # radial falloff (rim 1.138 vs center 1.133) while this estimate
        # claimed 12.1% - it had averaged the section's own shape, not the
        # illumination - and dividing by it brightened every tile's rim by
        # 12%, putting a bright rim against a normal center at every seam.
        # That was the horizontal banding. Vignetting is RADIAL and
        # monotonic: brightest near the center, dimmest at the corners. An
        # estimate that fails that shape is specimen, and correcting by it
        # does more harm than leaving the (evidently flat) illumination
        # alone.
        # Shape-agnostic: is there ANY real falloff to correct? Measured on
        # this rig the illumination is LOPSIDED (right side 10% below left,
        # opposite corners 0.61 vs 0.91) - an off-axis illumination path,
        # not lens vignetting - so a radial test is the wrong question and
        # would reject a profile worth applying. Ask instead how far the
        # dimmest region sits below the brightest.
        span = 1.0 - (float(np.percentile(profile, 5))
                      / max(float(np.percentile(profile, 95)), 1e-6))
        if True:
            falloff = span
            if falloff < 0.03:
                # Includes NEGATIVE falloff - an estimate that says the rim is
                # brighter than the center is certainly not a lamp.
                if not self._flat_warned.get(channel):
                    self._flat_warned[channel] = True
                    log.info("flat-field for %s not applied: the fields imply "
                             "only %.1f%% variation across the frame, which is "
                             "flat illumination - dividing by near-unity noise "
                             "would only add noise", channel, 100.0 * falloff)
                self._profile_cache[channel] = (n, None)
                return None
        self._profile_cache[channel] = (n, profile)
        return profile

    def reference_residual(self, channel: str) -> Optional[np.ndarray]:
        """What this run's fields say the stored reference still leaves, or None.

        A residual of 1.0 everywhere means the reference is doing its job.
        The per-field normalised shapes in _flat_stack are the same evidence
        the self-calibrated profile uses and carry the same hazards - the
        specimen's own shape, corners that are bare glass in most fields - so
        this is deliberately conservative: median across fields (the specimen
        lands somewhere different in every field, the lamp does not), only
        cells that enough LIT fields vouched for, a light blur, tight bounds,
        and re-normalised to median 1 so it can only redistribute
        illumination, never rescale the image.

        Needs a LOT of fields. Measured on scan_20260824_011757 (225 fields,
        against a reference whose worst cell was 37% uncorrected): from 40
        fields the residual is WORSE than no residual at all (span 9.2% vs
        6.6% - it is fitting its own sampling noise), 60-120 fields recover
        to 4-5%, and only past ~160 does it settle at 2.2% with the corner
        fixed. Hence RESIDUAL_MIN_FIELDS, and hence this is applied to the
        stored REFERENCE at the end of a run rather than to the profile
        mid-run: the illumination path belongs to the instrument, so
        measuring it once and keeping it beats re-deriving it from every
        scan's first few dozen fields.
        """
        ref = self.reference_profiles.get(channel)
        stack = self._flat_stack.get(channel)
        if ref is None or not stack or len(stack) < self.RESIDUAL_MIN_FIELDS:
            return None
        arr = np.stack(stack)
        with np.errstate(invalid="ignore"):
            grid = np.nanmedian(arr, axis=0)
        cnt = np.sum(np.isfinite(arr), axis=0)
        # Compared at the STACK's own resolution, whatever _flatten_tile could
        # honestly measure - not at FLAT_GRID, which may be finer.
        ref_grid = self._upsample(self._downsample(ref, max(grid.shape)),
                                  grid.shape)
        lvl = float(np.median(ref_grid[np.isfinite(ref_grid)]))
        if not np.isfinite(lvl) or lvl <= 1e-6:
            return None
        with np.errstate(invalid="ignore", divide="ignore"):
            resid = grid / np.maximum(ref_grid / lvl, 1e-3)
        ok = np.isfinite(resid) & (cnt >= self.RESIDUAL_MIN_CELL)
        if not ok.any():
            return None
        resid = np.where(ok, resid, 1.0)
        mid = float(np.median(resid[ok]))
        if not np.isfinite(mid) or mid <= 1e-6:
            return None
        resid = np.clip(resid / mid, *self.RESIDUAL_BOUNDS)
        resid = self._box_blur(resid.astype(np.float32), 1)
        # Keep only the LOCAL part. The stored reference was measured on a
        # uniform slide, where nothing competes with the lamp, so its smooth
        # large-scale tilt is the trustworthy part of it; what a tissue scan
        # can add is local structure the slide measurement missed - above all
        # the corner the old save clipped away. Dividing out this residual's
        # own best-fit plane keeps that and leaves the global tilt alone.
        # Measured on scan_20260824_011757 by comparing the SAME tissue in
        # neighboring frames (the only tissue-controlled test there is):
        # with the plane left in, the refinement pulled the left/right rim
        # disagreement from 0.5% to 1.8% while fixing the corner; with it
        # removed, both improve.
        h, w = resid.shape
        yy, xx = np.mgrid[0:h, 0:w]
        basis = np.stack([np.ones(resid.size), yy.ravel() / max(h - 1, 1),
                          xx.ravel() / max(w - 1, 1)], 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            logs = np.log(np.maximum(resid, 1e-3)).ravel()
        coef, *_ = np.linalg.lstsq(basis, logs, rcond=None)
        plane = np.exp((basis @ coef).reshape(h, w))
        local = resid / np.maximum(plane, 1e-6)
        return np.clip(local / max(float(np.median(local)), 1e-6),
                       *self.RESIDUAL_BOUNDS).astype(np.float32)

    def refined_reference(self, channel: str) -> Optional[tuple]:
        """(refined reference, span, worst) - or None if there is nothing to fix.

        The refinement a completed run has earned: the stored reference times
        the residual it still leaves. Applied run after run this converges,
        because a reference that needs no correction measures a residual of 1.
        """
        resid = self.reference_residual(channel)
        ref = self.reference_profiles.get(channel)
        if resid is None or ref is None:
            return None
        span = 1.0 - float(np.percentile(resid, 2)) / max(
            float(np.percentile(resid, 98)), 1e-6)
        worst = float(resid.min())
        # Noise is not news: a residual this flat says the reference is
        # already right, and multiplying by it would only bake in sampling
        # scatter.
        if span < self.RESIDUAL_MIN_SPAN and worst > 0.9:
            return None
        refined = ref * self._upsample(resid, ref.shape)
        level = float(refined.mean())
        if level <= 1e-6:
            return None
        return ((refined / level).astype(np.float32), span, worst)

    def _flatten_tile(self, channel: str, tile: np.ndarray,
                      learn: bool = True) -> np.ndarray:
        # The running average is kept up to date even when the correction is
        # switched off for the display: the profile is what the saved stitch
        # divides by, and a scan watched with the switch off would otherwise
        # have nothing to correct with at the end.
        if learn and not self._freeze:
            if channel not in self._flat_sum:
                self._flat_sum[channel] = np.zeros(tile.shape, np.float64)
                self._flat_n[channel] = 0
            if self._flat_sum[channel].shape == tile.shape:
                # Each field contributes its SHAPE, not its brightness. Summed
                # raw (as this did until 2026-08-21), a field of dense tissue
                # outweighs a sparse one many times over and the "lamp
                # profile" becomes the shape of whatever the brightest fields
                # happened to contain. On scan_20260821_144612 that invented a
                # 12% center-to-rim falloff where the raw fields carry ~0%,
                # and dividing by it brightened every tile's rim - putting a
                # bright rim against a normal center at every seam. Measured:
                # row-seam tone steps 6.5% with that profile, 2.3% without.
                # Strided: this runs for every tile placed, and a level only
                # has to be a level - a sixteenth of the pixels give the same
                # median to well within a percent.
                level = float(np.median(tile[::4, ::4]))
                if level > 1.0:
                    self._flat_sum[channel] += tile / level
                    self._flat_n[channel] += 1
                    # A tiny normalised copy per field, for a MEDIAN profile.
                    # The mean - even per-tile normalised - is still dragged
                    # by whichever fields hold the most tissue; the median
                    # across fields is the lamp, because the specimen lands
                    # somewhere different in every field. 48x36 floats per
                    # field is nothing, and the profile is smooth anyway.
                    # Never finer than the tile itself: the thumbnails a scan
                    # feeds the mosaic are tile-SLOT sized (74 x 54 on a whole
                    # slide), and asking for a 96-cell grid then UPsamples
                    # them - inventing cells that only carry resampling noise.
                    # The residual built on those (2026-08-24) claimed 13%
                    # across the frame and, applied to the stored reference,
                    # made it three times worse than leaving it alone.
                    grid = min(self.FLAT_GRID, tile.shape[1], tile.shape[0])
                    small = self._downsample(tile / level, grid)
                    # Only tissue-lit cells may teach the profile. A corner
                    # cell over bare glass contributes background/level
                    # (~0.05), and on tissue scans corners are glass in many
                    # fields - the median then lands well BELOW the true
                    # falloff. Measured 2026-08-21 on a 39-field brain scan:
                    # estimated TR 0.245 against 0.32 ground truth from the
                    # uniform slide, a ~25% over-boost at the very corner
                    # the seams made obvious. Cells that are mostly unlit in
                    # a field abstain (NaN); _profile medians what remains.
                    # Gate on the CELL MEAN rather than a second full-res
                    # downsample of a lit mask: the first version cost an
                    # extra reduceat pass per tile and tripled add()'s time
                    # (1.0 -> 3.1 ms, caught by the "genuinely free" timing
                    # check). small*level IS the cell's mean in counts; a
                    # cell of bare glass sits at background (~150), tissue
                    # thousands - 600 separates them, and a mixed edge cell
                    # lands above it, which is the right side to err on.
                    small = np.where(small * level > 600.0, small, np.nan)
                    stack = self._flat_stack.setdefault(channel, [])
                    stack.append(small)
                    if len(stack) > self.FLAT_STACK_MAX:
                        del stack[0]
        if not self.flatten:
            return tile
        profile = self._profile(channel)
        if profile is None or profile.shape != tile.shape:
            return tile
        return self._corrected(tile, channel, profile)

    # Sharpness-weighted blending. Neighboring fields are focused
    # independently and the tissue is genuinely tilted, so the two tiles of
    # an overlap render the SAME structures at different focus - measured on
    # scan_20260821_124227: sharpness ratio median 2.2x, worst 23x, 42 of 44
    # X-pairs above 1.3x. A 50/50 blend of a sharp and a soft rendering is
    # blur no registration can remove; weighting each tile by its own
    # sharpness lets the sharper rendering carry its overlap. The weight is
    # a per-tile SCALAR (a field is focused at one height, so tile-level is
    # the dominant term) and BOUNDED, so content differences - dense tissue
    # against sparse - can only shift a blend, never black out a rim.
    # Per-tile brightness matching against the canvas - DISABLED by default
    # (bounds collapsed to 1), measured 2026-08-21 on a real 39-tile brain
    # scan, flat-field on, blend on:
    #
    #                      junction/center   Y tone step median / p90
    #   (0.90, 1.11)            0.957             3.06% / 25.4%
    #   (1.00, 1.00)            0.986             3.89% / 22.2%
    #
    # Two things are wrong with the matching on this rig. The ratio it
    # measures is STRIP-LOCAL - on a serpentine scan the canvas side of an
    # overlap has been exposed once already (photobleached) while the new
    # tile's strip is fresh - but the correction scales the WHOLE tile. And
    # each tile is matched against a canvas already containing gain-scaled
    # tiles, a feedback loop: 14 of 39 tiles pinned the 0.90 clamp with runs
    # at 1.11, and the blend then averaged x0.90 against x1.11 neighbors,
    # dimming every 4-way junction ~5%. Flat-field (validated 1.4% rms
    # against a uniform slide) already handles the shared illumination, so
    # the matching had nothing legitimate left to fix. The mechanism stays
    # behind this knob for rigs with genuine per-tile brightness steps.
    GAIN_BOUNDS = (1.0, 1.0)

    SHARP_WEIGHT_BOUNDS = (0.25, 4.0)

    @staticmethod
    def _sharpness(tile: np.ndarray) -> float:
        """Mean squared gradient - the same currency the focus sweep scores.

        Strided: the blend only needs tiles RANKED against each other, and a
        quarter of the pixels rank them identically at a quarter of the cost
        - this runs for every tile placed, inside the GUI-thread budget.
        """
        a = tile[::2, ::2].astype(np.float32)
        gx = np.diff(a, axis=1)
        return float(np.mean(gx * gx)) + 1e-6

    def _sharp_scale(self, channel: str, sharp: float) -> float:
        """This tile's blend weight relative to its channel's running median."""
        seen = self._sharp_seen.setdefault(channel, [])
        seen.append(sharp)
        if len(seen) > 256:
            del seen[0]
        med = float(np.median(seen))
        if med <= 0:
            return 1.0
        lo, hi = self.SHARP_WEIGHT_BOUNDS
        return float(np.clip(sharp / med, lo, hi))

    def blend_ramps_px(self, shape: tuple[int, int]) -> tuple[int, int]:
        """How wide the blend transition is, per axis, in tile pixels.

        Once 30% of the TILE (~850 um) - wider than the overlap itself, so
        every pixel of every overlap was a mix of two renderings and the
        whole strip went soft. Two renderings of the same seam align to
        1-2 um once placed (measured segment-wise on real seams, no
        distortion bow), so wide mixing buys nothing; it only doubles. The
        transition now spans 35% of the ACTUAL overlap, derived from the
        step the fields were laid at: most of each overlap shows a single
        tile, and the mixing that remains is confined to a thin band that
        the sharpness weighting already tilts toward the better rendering.
        """
        th, tw = shape
        ov_x, ov_y = self._overlap_px
        ramp_x = int(np.clip(0.5 * ov_x if ov_x else tw * 0.3, 2, tw * 0.3))
        ramp_y = int(np.clip(0.5 * ov_y if ov_y else th * 0.3, 2, th * 0.3))
        return (ramp_x, ramp_y)

    def _blend_weight(self, shape: tuple[int, int]) -> np.ndarray:
        """Full weight in the middle, fading to nothing at the tile edge.

        A tile contributes least where it is worst - at its own rim, which is
        both the dimmest part and the part the neighbor covers well.

        The profile is a raised cosine, not a linear ramp: a linear ramp's
        derivative jumps where the plateau ends, and with the narrow band
        that kink reads as a faint line even between well-matched tiles.
        """
        key = (shape, round(float(self.usable_fraction), 4))
        cached = self._blend_weight_cache.get(key)
        if cached is not None:
            return cached
        th, tw = shape
        ramp_x, ramp_y = self.blend_ramps_px(shape)
        tx = np.clip(np.minimum(np.arange(tw) + 1, np.arange(tw)[::-1] + 1)
                     / float(ramp_x), 0, 1)
        ty = np.clip(np.minimum(np.arange(th) + 1, np.arange(th)[::-1] + 1)
                     / float(ramp_y), 0, 1)
        wx = 0.5 - 0.5 * np.cos(np.pi * tx)
        wy = 0.5 - 0.5 * np.cos(np.pi * ty)
        w = np.outer(wy, wx).astype(np.float32)
        # A floor keeps the outermost rim of the whole mosaic visible, where
        # there is no neighbor to take over.
        w = np.maximum(w, 0.02)
        # ... but the crop is a hard zero, applied AFTER the floor: outside it
        # the frame is not "worth less", it is not used at all. Registration
        # is unaffected - it works on the whole thumbnail, upstream of this.
        w = w * usable_mask(shape, self.usable_fraction)
        # The map depends only on the tile shape and the (fixed) overlap, and
        # was being rebuilt for every tile placed - a scan places hundreds.
        self._blend_weight_cache = {key: w}
        return w

    def _rotate(self, tile: np.ndarray) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """Turn a tile by -rotation_deg about its center.

        Returns (rotated, valid) where `valid` marks the pixels that came from
        inside the original. Turning a square leaves its corners empty, and
        those corners fall inside the overlap with the neighbor - pasting them
        would punch holes in a tile that was already correct. They are filled
        with the tile's own mean so they stay neutral for registration, and
        masked out of the paste.
        """
        if abs(self.rotation_deg) < 1e-6:
            return tile, None
        th, tw = tile.shape
        i00, i01, i10, i11, fx, gx, fy, gy, valid, outside = self._rotation_map(th, tw)
        src = tile.astype(np.float32)
        flat = src.ravel()
        top_edge = flat[i00] * gx + flat[i01] * fx
        bot_edge = flat[i10] * gx + flat[i11] * fx
        out = top_edge * gy + bot_edge * fy
        out[outside] = float(src.mean())
        return np.clip(out, 0, 65535).astype(np.uint16), valid

    def _rotation_map(self, th: int, tw: int) -> tuple:
        """Where each pixel of a turned th x tw tile reads from, and how.

        The same for every tile of a run - it depends on the shape and the
        angle only - so it is worked out once: rebuilt per tile, it was 70%
        of turning one, and turning was 60% of the leveling at the end of a
        10x section (1.2 of 2.0 s, 8 Oct 2026). The arithmetic per tile is
        unchanged (the cached factors are the arrays it used to compute), so
        a turned tile is bit-for-bit what it was.
        """
        key = (int(th), int(tw), float(self.rotation_deg))
        cache = self.__dict__.setdefault("_rot_maps", {})
        hit = cache.get(key)
        if hit is not None:
            return hit
        rad = np.radians(-self.rotation_deg)
        cos_a, sin_a = float(np.cos(rad)), float(np.sin(rad))
        cy, cx = (th - 1) / 2.0, (tw - 1) / 2.0
        yy, xx = np.mgrid[0:th, 0:tw]
        x = xx - cx
        y = yy - cy
        # Inverse map: where each destination pixel reads from.
        sx = cos_a * x + sin_a * y + cx
        sy = -sin_a * x + cos_a * y + cy

        valid = (sx >= 0) & (sx <= tw - 1) & (sy >= 0) & (sy <= th - 1)
        x0 = np.clip(np.floor(sx), 0, tw - 2).astype(np.intp)
        y0 = np.clip(np.floor(sy), 0, th - 2).astype(np.intp)
        fx = (sx - x0).astype(np.float32)
        fy = (sy - y0).astype(np.float32)
        i00 = y0 * tw + x0
        hit = (i00, i00 + 1, i00 + tw, i00 + tw + 1, fx, 1 - fx, fy, 1 - fy,
               valid, ~valid)
        for a in hit:
            a.setflags(write=False)
        if len(cache) > 8:
            cache.clear()
        cache[key] = hit
        return hit

    @classmethod
    def _normalise(cls, a: np.ndarray) -> Optional[np.ndarray]:
        """High-passed, zero-mean, unit-variance copy for correlating.

        Subtracting a heavily blurred version first is what matters here.
        Scaling a whole tile to unit variance - the usual gain-and-bias
        normalisation - cannot help across an overlap, because vignetting is a
        GRADIENT: one tile meets its neighbor with a dark rim against a bright
        center, and no single factor fixes both ends. Removing the low
        frequencies removes the falloff wherever it sits, and leaves the
        specimen detail that actually identifies the shift.

        This also means registration works before the flat-field estimate has
        enough fields to exist.
        """
        f = a.astype(np.float32)
        k = max(2, min(f.shape) // 8)
        f = f - cls._box_blur(f, k).astype(np.float32)
        f = f - f.mean()
        sd = float(f.std())
        return f / sd if sd >= cls.MIN_CONTRAST else None

    @classmethod
    def _normalise_fine(cls, f: np.ndarray) -> Optional[np.ndarray]:
        """_normalise() for a fine copy, with the smoothing done small.

        The high-pass only has to take out illumination falloff, which varies
        over hundreds of micrometers, so the blurred version is computed on a
        copy reduced four times and stretched back: the same answer to well
        under a pixel of the fine copy, at a fraction of the cost - and this
        runs on every frame as it is captured.
        """
        f = np.asarray(f, np.float32)
        k = max(2, min(f.shape) // 8)
        r = 4 if min(f.shape) >= 64 else 1
        if r > 1:
            hh, ww = (f.shape[0] // r) * r, (f.shape[1] // r) * r
            small = f[:hh, :ww].reshape(hh // r, r, ww // r, r).mean(axis=(1, 3))
            lo = cls._box_blur(small, max(1, k // r)).astype(np.float32)
            lo = np.repeat(np.repeat(lo, r, axis=0), r, axis=1)
            if lo.shape != f.shape:
                full = np.empty(f.shape, np.float32)
                full[:hh, :ww] = lo
                if hh < f.shape[0]:
                    full[hh:, :ww] = lo[hh - 1:hh, :]
                if ww < f.shape[1]:
                    full[:, ww:] = full[:, ww - 1:ww]
                lo = full
        else:
            lo = cls._box_blur(f, k).astype(np.float32)
        g = f - lo
        g -= g.mean()
        sd = float(g.std())
        return g / sd if sd >= cls.MIN_CONTRAST else None

    def _field_fine(self, held: list[dict], key: tuple) -> Optional[np.ndarray]:
        """One fine copy for a field: its channels' copies averaged.

        The channels see different structures, and the average is a picture
        of everything any of them saw - which is what there is to match on.
        A replayed field (flip or angle change) arrives without copies and
        takes the one it left in the cache, if it is recent enough to still
        be there.
        """
        copies = [p["fine"] for p in held if p.get("fine") is not None]
        if not copies:
            return self._fines.get(key)
        shape = copies[0].shape
        copies = [c for c in copies if c.shape == shape]
        acc = np.zeros(shape, np.float32)
        for c in copies:
            acc += c
        sd = float(acc.std())
        if sd < 1e-6:
            return None
        acc /= sd
        return acc.astype(np.float16)

    def _fine_neighbours(self, left_f: float, top_f: float, limit: int = 4,
                         fields: Optional[list] = None,
                         fines: Optional[dict] = None) -> list[dict]:
        """Placed fields this slot overlaps that still have a fine copy.

        Takes the same optional snapshot as _neighbours, for the same reason.
        """
        tw, th = self.tile_px()
        floor = 0.05 * tw * th
        found = []
        for entry in reversed(self._fields if fields is None else fields):
            fine = (self._fines if fines is None else fines).get(entry["key"])
            if fine is None:
                continue
            ox = min(left_f + tw, entry["left_f"] + tw) - max(left_f, entry["left_f"])
            oy = min(top_f + th, entry["top_f"] + th) - max(top_f, entry["top_f"])
            if ox > 0 and oy > 0 and ox * oy >= floor:
                found.append((ox * oy, entry, fine))
                if len(found) >= limit:
                    break
        found.sort(key=lambda t: -t[0])
        return [{"left_f": e["left_f"], "top_f": e["top_f"], "fine": f}
                for _, e, f in found]

    @staticmethod
    def _fast_len(n: int) -> int:
        """Smallest 2-3-5-smooth length >= n, so the FFTs do not crawl."""
        while True:
            m = n
            for p in (2, 3, 5):
                while m % p == 0:
                    m //= p
            if m == 1:
                return n
            n += 1

    def _refine(self, fine: np.ndarray, left_f: float, top_f: float,
                fields: Optional[list] = None,
                fines: Optional[dict] = None) -> tuple[float, float, float]:
        """Second registration pass: (ddx, ddy, peak) in mosaic pixels.

        The thumbnail pass has put the field within about a pixel; this
        compares its fine copy with its neighbors' over the overlap only, and
        only for shifts within FINE_REACH of that answer, so it is a small FFT
        per neighbor rather than a search.

        The copies are NOT turned by the camera angle - turning 0.8 MP per
        field per neighbor would cost more than the matching. Instead the
        predicted offset between two fields is turned into the camera's frame,
        the residual found there, and turned back. Both tiles are rotated by
        the same angle about their own centers, so their relative offset is
        all the rotation changes.
        """
        neighbours = self._fine_neighbours(left_f, top_f, fields=fields, fines=fines)
        if not neighbours:
            return (0.0, 0.0, 0.0)
        tw, th = self.tile_px()
        fh, fw = fine.shape
        kx, ky = fw / float(tw), fh / float(th)     # fine px per mosaic px
        rad = np.radians(-self.rotation_deg)
        cos_a, sin_a = float(np.cos(rad)), float(np.sin(rad))
        reach = FINE_REACH
        size = 2 * reach + 1
        num = np.zeros((size, size), np.float64)
        weight = 0.0
        a_full = fine.astype(np.float32)
        surfaces: list[tuple[np.ndarray, float, float, float]] = []

        def match(other) -> Optional[tuple]:
            """One neighbor's correlation surface, or None if it cannot help.

            Pure: it reads `other` and the enclosing field, and writes nothing.
            That is what lets the neighbors run on separate cores - a field in
            the middle of a mosaic touches four of them, and each is an
            independent FFT of about 15 ms.
            """
            # Canvas offset of this field's origin from the neighbor's, in
            # fine pixels, then into the camera frame: a[q] should match
            # b[q + d].
            rx = (left_f - other["left_f"]) * kx
            ry = (top_f - other["top_f"]) * ky
            dx = cos_a * rx + sin_a * ry
            dy = -sin_a * rx + cos_a * ry
            dxi, dyi = int(round(dx)), int(round(dy))
            # The part of this field the neighbor covers, shrunk by the reach
            # so every candidate shift still reads inside the neighbor.
            x0, x1 = max(0, reach - dxi), min(fw, fw - dxi - reach)
            y0, y1 = max(0, reach - dyi), min(fh, fh - dyi - reach)
            if x1 - x0 < 24 or y1 - y0 < 24:
                return None
            b_full = other["fine"]
            if b_full.shape != fine.shape:
                return None
            a = a_full[y0:y1, x0:x1]
            b = b_full[y0 + dyi - reach:y1 + dyi + reach,
                       x0 + dxi - reach:x1 + dxi + reach].astype(np.float32)
            a = a - a.mean()
            b = b - b.mean()
            sa, sb = float(a.std()), float(b.std())
            if sa < 1e-6 or sb < 1e-6:
                return None
            h, w = a.shape
            shape = (self._fast_len(h + 2 * reach), self._fast_len(w + 2 * reach))
            # C[t] = sum_q a[q] b[q + t]; b starts `reach` before a, so the
            # shift s of interest sits at t = s + reach - no wrap, because
            # a is zero beyond its own extent and t never exceeds 2*reach.
            corr = correlate_fft(a, b, shape)[:size, :size]
            n = float(h * w)
            return (corr / (sa * sb * n), n, dx - dxi, dy - dyi)

        # In order, whichever core finished first: the sum below is floating
        # point, and adding the same surfaces in a different order would let a
        # tile land a hair differently from one run to the next.
        for got in parallel_map(match, neighbours):
            if got is None:
                continue
            ncc, n, rem_x, rem_y = got
            num += ncc * n                     # neighbors weighted by overlap
            weight += n
            # Each surface is read against its own rounded prediction; the
            # remainder it dropped is put back when its peak is refined.
            surfaces.append((ncc, n, rem_x, rem_y))

        if weight <= 0:
            return (0.0, 0.0, 0.0)
        score = num / weight
        iy, ix = np.unravel_index(np.argmax(score), score.shape)
        best = float(score[iy, ix])
        if best < 0.25:
            return (0.0, 0.0, max(best, 0.0))
        far = np.ones(score.shape, bool)
        far[max(0, iy - 3):iy + 4, max(0, ix - 3):ix + 4] = False
        if far.any() and best - float(score[far].max()) < 0.05:
            return (0.0, 0.0, best)

        def vertex(surface, i, along_y):
            """Sub-pixel peak of one surface through (iy, ix), or None when
            that point is not a maximum of it."""
            if not 0 < i < size - 1:
                return None
            mid = surface[iy, ix]
            lo = surface[i - 1, ix] if along_y else surface[iy, i - 1]
            hi = surface[i + 1, ix] if along_y else surface[iy, i + 1]
            denom = lo - 2.0 * mid + hi
            if not denom < -1e-12:
                return None
            return float(i - reach) + max(-0.5, min(0.5, 0.5 * (lo - hi) / denom))

        # The combined surface decides WHERE the peak is; each neighbor then
        # says, to a fraction of a pixel and with its own remainder restored,
        # where exactly - and those are averaged by overlap. Falling back to the
        # combined surface only when no single neighbor peaks there.
        sx_acc = sy_acc = wx = wy = 0.0
        for surface, n, rem_x, rem_y in surfaces:
            vx, vy = vertex(surface, ix, False), vertex(surface, iy, True)
            if vx is not None:
                sx_acc += (vx - rem_x) * n
                wx += n
            if vy is not None:
                sy_acc += (vy - rem_y) * n
                wy += n
        mean_rem_x = sum(r[2] * r[1] for r in surfaces) / weight
        mean_rem_y = sum(r[3] * r[1] for r in surfaces) / weight
        if wx > 0:
            ddx_img = sx_acc / wx
        else:
            v = vertex(score, ix, False)
            ddx_img = (float(ix - reach) if v is None else v) - mean_rem_x
        if wy > 0:
            ddy_img = sy_acc / wy
        else:
            v = vertex(score, iy, True)
            ddy_img = (float(iy - reach) if v is None else v) - mean_rem_y
        # Shift found in the camera frame -> back to the canvas: the inverse
        # rotation is the transpose.
        ddx = cos_a * ddx_img - sin_a * ddy_img
        ddy = sin_a * ddx_img + cos_a * ddy_img
        if max(abs(ddx), abs(ddy)) > reach + 1:
            return (0.0, 0.0, best)
        return (ddx / kx, ddy / ky, best)

    @staticmethod
    def _combine(arrays: list[Optional[np.ndarray]]) -> Optional[np.ndarray]:
        """One normalised picture from several: their sum, re-normalised.

        A field's channels see different structures through one cube, so the
        sum is a picture of everything any of them saw, and matching it is
        matching them all at once - one correlation instead of one per
        channel. Where channels are independent its agreement score is their
        average; where they see the same thing it is higher. None if nothing
        usable was given.
        """
        usable = [a for a in arrays if a is not None]
        if not usable:
            return None
        shape = usable[0].shape
        usable = [a for a in usable if a.shape == shape]
        acc = np.zeros(shape, np.float32)
        for a in usable:
            acc += a
        sd = float(acc.std())
        if sd < 1e-6:
            return None
        acc /= sd
        return acc

    def _register(self, a: Optional[np.ndarray], left: int, top: int,
                  fields: Optional[list] = None) -> tuple[float, float, float, bool]:
        """Offset that best lines a field up with the ones already placed.

        Returns (dx, dy, peak, matched): `matched` says a confident match was
        found; otherwise the offset is zero and the field stays where the
        stage put it. `a` is the field's combined, normalised thumbnail (see
        _combine).

        The whole shift map is computed at once by FFT rather than searched.
        A coarse-then-fine search was tried and does not work here: real tiles
        carry high-frequency detail, so the correlation peak is one pixel wide
        and a coarse grid steps straight over it, leaving the fine pass
        refining a patch of noise.

        Scored against every overlapping neighbor together, not just the
        nearest - a tile in the second row touches both the one beside it and
        the one above, and using a single neighbor lets error walk along the
        scan path. The neighbors' own corrections are already in their stored
        positions, so this composes the way a stitcher's do.
        """
        if a is None:
            return (0.0, 0.0, 0.0, False)
        tw, th = a.shape[1], a.shape[0]
        neighbours = self._neighbours(left, top, fields=fields)
        if not neighbours:
            return (0.0, 0.0, 0.0, False)

        reach = max(3, int(round(0.12 * min(tw, th))))
        shape = (2 * th, 2 * tw)
        span = np.arange(-reach, reach + 1)
        num = np.zeros((span.size, span.size), np.float64)
        cnt = np.zeros((span.size, span.size), np.float64)

        overlap_map = self._overlap_cache.get((th, tw))
        if overlap_map is None:
            ones = np.ones((th, tw), np.float32)
            fo = np.fft.rfft2(ones, s=shape)
            overlap_map = np.fft.irfft2(np.conj(fo) * fo, s=shape)
            self._overlap_cache = {(th, tw): overlap_map}
        contributed = 0

        correlator = Correlator(a, shape)

        def match(other) -> Optional[tuple]:
            b = other.get("norm")
            if b is None or b.shape != a.shape:
                return None
            # C[s] = sum_q a[q] * b[q + s]
            corr = correlator.against(b)
            # Placing at (left+dx) compares a[q] with b[q + r + dx].
            ry = (top - other["top"] + span) % shape[0]
            rx = (left - other["left"] + span) % shape[1]
            return (corr[np.ix_(ry, rx)], overlap_map[np.ix_(ry, rx)])

        # Accumulated in the neighbors' own order - see the note in _refine.
        for got in parallel_map(match, neighbours):
            if got is None:
                continue
            num += got[0]
            cnt += got[1]
            contributed += 1
        if not contributed:
            return (0.0, 0.0, 0.0, False)

        floor = 0.05 * tw * th * contributed
        with np.errstate(invalid="ignore", divide="ignore"):
            score = np.where(cnt >= floor, num / np.maximum(cnt, 1.0), -np.inf)
        if not np.isfinite(score).any():
            return (0.0, 0.0, 0.0, False)
        iy, ix = np.unravel_index(np.argmax(score), score.shape)
        best = float(score[iy, ix])

        def note(gate: Optional[str], runner: Optional[float] = None,
                 margin: Optional[float] = None,
                 needed: Optional[float] = None) -> None:
            if self.registration_log is None:
                return
            self.registration_log.append({
                "dx_px": float(span[ix]), "dy_px": float(span[iy]),
                "dx_um": float(span[ix]) * self.um_per_px,
                "dy_um": float(span[iy]) * self.um_per_px,
                "best": best, "needed": needed,
                "runner_up": runner, "margin": margin,
                "neighbours": contributed,
                "rejected_by": gate,       # None = accepted
            })

        # A featureless or mismatched overlap correlates with anything; leaving
        # the tile at its stage position beats moving it somewhere arbitrary.
        if best < 0.25:
            note("floor")
            return (0.0, 0.0, max(best, 0.0), False)

        # The farther a match wants to move a tile, the more evidence it owes.
        # On 2026-08-21 a correct-geometry scan (true pair residuals 3-8 um,
        # measured) still had tiles "corrected" by 200-259 um - weak matches
        # on the empty glass between sections, each one opening a black gap
        # where the shift exhausted the overlap. A genuinely misplaced tile
        # produces a STRONG peak at the true offset (the 3.7-deg era's 126 um
        # rescues all did); only wrong matches are both far and faint. Scale
        # the bar linearly: full-reach shifts need 0.45, nudges keep 0.25.
        needed = 0.25 + 0.20 * (max(abs(float(span[iy])),
                                    abs(float(span[ix]))) / max(reach, 1))
        if best < needed:
            note("needed", needed=needed)
            return (0.0, 0.0, best, False)

        # And a peak that barely beats the rest of the surface is a coincidence,
        # not a match. Compare it with the best value well away from itself.
        # The required margin also grows with the shift: content with a strong
        # linear feature (a tissue edge crossing the overlap) forms a RIDGE in
        # the correlation surface, and a small bump on that ridge far from
        # zero is how one tile still slid 192 um along the section boundary -
        # a sharp genuine peak clears this easily, a ridge bump does not.
        far = np.isfinite(score).copy()
        lo_y, hi_y = max(0, iy - 2), min(span.size, iy + 3)
        lo_x, hi_x = max(0, ix - 2), min(span.size, ix + 3)
        far[lo_y:hi_y, lo_x:hi_x] = False
        runner_up = margin = None
        if far.any():
            runner_up = float(score[far].max())
            margin = 0.05 + 0.05 * (max(abs(float(span[iy])),
                                        abs(float(span[ix]))) / max(reach, 1))
            if best - runner_up < margin:
                note("prominence", runner=runner_up, margin=margin)
                return (0.0, 0.0, best, False)

        # Physical cap - see max_correction_um. Leaving the tile at its stage
        # position (error measured <= 8 um on this rig) beats trusting a
        # match no physical mechanism could make true.
        cap_px = self.max_correction_um / max(self.um_per_px, 1e-9)
        if max(abs(float(span[iy])), abs(float(span[ix]))) > cap_px:
            note("cap", runner=runner_up, margin=margin)
            return (0.0, 0.0, best, False)
        note(None, runner=runner_up, margin=margin, needed=needed)

        # Refine the peak to a fraction of a pixel with the same three-point
        # parabola the focus sweep uses. One mosaic pixel is 10-30 um - a whole
        # cell - and an integer placement can be half of that off, which the
        # zoomed detail view shows as every cell in the overlap doubled. The
        # mosaic itself pastes at whole pixels regardless; the fraction is for
        # the full-resolution view, which can honour it.
        def refine(i, along_y):
            centre = float(span[i])
            if not 0 < i < span.size - 1:
                return centre
            lo = score[i - 1, ix] if along_y else score[iy, i - 1]
            hi = score[i + 1, ix] if along_y else score[iy, i + 1]
            if not (np.isfinite(lo) and np.isfinite(hi)):
                return centre
            denom = lo - 2.0 * best + hi
            if abs(denom) < 1e-12:
                return centre
            off = 0.5 * (lo - hi) / denom
            if not np.isfinite(off):
                return centre
            return centre + max(-0.5, min(0.5, off))

        return (refine(ix, False), refine(iy, True), best, True)

    def add(self, channel: str, x_um: float, y_um: float, thumb: np.ndarray,
            source: Optional[str] = None, fine: Optional[np.ndarray] = None) -> bool:
        """Take one tile. Returns False if the channel is unknown.

        `source` is where the full-resolution frame was saved. The mosaic never
        reads it - it works entirely on thumbnails - but remembering it lets the
        viewer fetch real detail for whatever is on screen when zoomed in,
        instead of magnifying a thumbnail.

        `fine` is the frame's quarter-resolution copy from prepare(), for the
        second registration pass; without it the field is placed at thumbnail
        precision, which is what the overview needs and less than the zoomed
        view does.

        With alignment on, a field's channels are held until they have all
        arrived so they can be registered together; see flush(). Anything that
        reads the picture flushes first, so this is invisible from outside.
        """
        if channel not in self.planes:
            return False
        if self.align:
            key = (round(x_um, 1), round(y_um, 1))
            if self._pending and self._pending[0]["key"] != key:
                self._complete_field(force=True)     # the scan moved on
            self._pending.append({"key": key, "channel": channel, "x_um": x_um,
                                  "y_um": y_um, "thumb": thumb, "source": source,
                                  "fine": fine})
            if len({p["channel"] for p in self._pending}) >= len(self.views):
                return self._complete_field()
            return True
        return self._place(channel, x_um, y_um, thumb, source)

    def _complete_field(self, force: bool = False) -> bool:
        """The held field is finished: register it, or park it for the window."""
        if not self.defer_registration:
            return self.flush(force=force)
        job = self.take_field(force=force)
        if job is not None:
            self.ready.append(job)
        return True

    def flush(self, force: bool = False) -> bool:
        """Register and lay down the field being held, once it is complete.

        Returns whether any tile of it landed on the canvas.

        A field is complete when every channel has arrived. Until then this
        does nothing unless `force`d - which only the callers that KNOW the
        field will not be completed may do: add() when the scan has moved on
        to the next position, and the end of a run. Everything that merely
        reads the picture (describe, render, the levels, the summary) waits,
        because the GUI reads after every tile, and flushing a field with one
        channel in hand registered each wavelength on its own: on
        scan_20260819_125408 that put a field's channels 2.5 um apart (10 um
        worst) and undid the fine pass - the ghosts that survived every other
        fix.

        Registration uses the field's channels together; the answer is one
        offset, applied to all of them, so the wavelengths stay together. The
        thumbnail pass places the field to within a pixel; the fine pass then
        refines that against the neighbors' fine copies, and it is the
        refined placement that later fields are matched against and that the
        zoomed view draws from.
        """
        job = self.take_field(force=force)
        if job is None:
            return False
        dx, dy, refined, used_all = self.register_field(job)
        return self.place_field(job, dx, dy, refined, used_all)

    def take_field(self, force: bool = False) -> Optional[dict]:
        """Lift the held field out, with everything registering it will need.

        Everything here reads state only this thread owns, and what it returns
        carries its own snapshot of the neighbors - so register_field() can
        run anywhere while the owner carries on.
        """
        if not self._pending:
            return None
        if not force and len({p["channel"] for p in self._pending}) < len(self.views):
            return None
        held, self._pending = self._pending, []
        first = held[0]
        key = first["key"]
        left, top = self._corner_px(first["x_um"], first["y_um"])
        # The channels the registration looks at: the reference channel if one
        # is set, arrived, and has something in it; otherwise all of them
        # together.
        norms = [(p, self._normalise(self._flatten_preview(p["channel"], p["thumb"])))
                 for p in held]
        chosen = [p for p, n in norms if p["channel"] == self.reference_channel
                  and n is not None]
        if not chosen:
            chosen = held
        return {
            "held": held, "key": key, "left": left, "top": top,
            "norm": self._combine([n for p, n in norms if p in chosen]),
            "norm_all": self._combine([n for _, n in norms]),
            "one_channel": len(chosen) < len(held),
            # Both, because which one is used is only known once the
            # registration has tried the reference channel and possibly
            # fallen back to all of them.
            "fine": self._field_fine(chosen, key),
            "fine_all": self._field_fine(held, key),
            "coarse_only": self._coarse_only,
            # Snapshots, so nothing this reads can be changed under it.
            "fields": list(self._fields),
            "fines": dict(self._fines),
            "layout": self.layout_version,
        }

    def register_field(self, job: dict) -> tuple[float, float, bool, bool]:
        """Where this field belongs.

        Returns (dx, dy, refined, used_all_channels) - the last saying whether
        the reference channel had nothing to match on and every channel was
        used instead, since that decides which picture is kept for the fields
        that come after.

        Pure with respect to the mosaic - it reads the job's own snapshots and
        the fixed geometry, and writes nothing. Safe to call from a worker
        thread while the owner keeps taking tiles.
        """
        left, top = job["left"], job["top"]
        used_all = not job["one_channel"]
        dx, dy, _, matched = self._register(job["norm"], left, top, fields=job["fields"])
        if not matched and job["one_channel"]:
            # The reference channel had nothing to match on here - blank, or
            # featureless noise. A field can be empty at one wavelength and
            # full of structure at another; the others carry it.
            used_all = True
            dx, dy, _, matched = self._register(job["norm_all"], left, top,
                                                fields=job["fields"])
        refined = False
        fine = job["fine_all"] if used_all else job["fine"]
        if fine is not None and not job["coarse_only"]:
            ddx, ddy, _ = self._refine(fine, left + dx, top + dy,
                                       fields=job["fields"], fines=job["fines"])
            if ddx or ddy:
                dx, dy = dx + ddx, dy + ddy
                refined = True
        return (dx, dy, refined, used_all)

    def place_field(self, job: dict, dx: float, dy: float,
                    refined: bool = False, used_all: bool = False) -> bool:
        """Lay a registered field down. Must run on the thread that owns this."""
        held, key = job["held"], job["key"]
        left, top = job["left"], job["top"]
        fine = job["fine_all"] if used_all else job["fine"]
        norm = job["norm_all"] if used_all else job["norm"]
        if refined:
            self.n_refined += 1
        if dx or dy:
            self.corrections.append((dx * self.um_per_px, dy * self.um_per_px))
        for p in held:
            if p.get("source"):
                self.placed_offsets[p["source"]] = (float(dx), float(dy))
        drawn = False
        for p in held:
            if self._place(p["channel"], p["x_um"], p["y_um"], p["thumb"], p["source"],
                           offset=(dx, dy), fine_reg=refined):
                drawn = True
        if not drawn:
            return False                    # off the canvas: nothing to match later
        left_f, top_f = left + dx, top + dy
        self._fields.append({"key": key, "left_f": left_f, "top_f": top_f,
                             "left": int(round(left_f)), "top": int(round(top_f)),
                             "norm": norm if self.align else None})
        if fine is not None:
            self._fines[key] = fine
            self._fines.move_to_end(key)
            while len(self._fines) > FINE_CACHE_FIELDS:
                self._fines.popitem(last=False)
        return True

    def _flatten_preview(self, channel: str, thumb: np.ndarray) -> np.ndarray:
        """The tile as it will be placed, without folding it into the average.

        Registration needs the corrected picture; counting it here as well as
        in _place() would give every field twice the weight in the flat-field
        estimate.
        """
        rotated, _ = self._turned(thumb)
        if not self.flatten:
            return rotated
        profile = self._profile(channel)
        if profile is None or profile.shape != rotated.shape:
            return rotated
        return self._corrected(rotated, channel, profile)

    def _corrected(self, tile: np.ndarray, channel: str,
                   profile: np.ndarray) -> np.ndarray:
        """Pedestal off, then lamp profile out - in that order.

        Dividing a frame that still carries its dark offset divides the
        offset as well, and this rig's profile reaches 0.21 in one corner,
        so the pedestal lands there five times over. See darkframe.py.
        """
        out = tile.astype(np.float32)
        dark = self._slot_dark(channel, out.shape)
        if dark is not None:
            out = out - dark
        return np.clip(out / profile, 0, 65535).astype(np.uint16)

    def set_dark_frame(self, channel: str, dark: Optional[np.ndarray]) -> None:
        """What the camera reads with the lamp off, at this channel's
        exposure - at the camera frame's resolution, so that the stitch takes
        each pixel's own pedestal off, hot pixels included (detail.py). The
        thumbnails get it reduced the way frames are (_slot_dark)."""
        self._slot_darks.pop(channel, None)
        if dark is None:
            self.dark_frames.pop(channel, None)
        else:
            self.dark_frames[channel] = np.ascontiguousarray(dark, np.float32)
        self._repaint()

    def _slot_dark(self, channel: str, shape: tuple) -> Optional[np.ndarray]:
        """The channel's dark at thumbnail size: the frame-size dark reduced
        exactly as thumbnail() reduces a frame, so a hot pixel counts for its
        share of its box, as it does in the thumbnail.

        Until 2026-10-02 the dark arrived already shrunk, ONE pixel picked
        per slot (DarkReference.at), and the picks landed on hot pixels: 15-28
        of the 7,128 slots per channel read 9-64 counts above the sensor's 16,
        and up to 33 counts too much came off around each of them in every
        tile (up to 2.1% of 568 nm tissue in scan_20261002_015104). A dark
        given at thumbnail size is used as it is.
        """
        dark = self.dark_frames.get(channel) if self.dark_frames else None
        if dark is None:
            return None
        shape = tuple(shape)
        if dark.shape == shape:
            return dark
        held = self._slot_darks.get(channel)
        if held is not None and held[0] is dark and held[1] == shape:
            return held[2]
        fine = self._fine_raw(dark) if self._reduces_fourfold(dark) else dark
        boxed = np.asarray(self._boxed(fine), np.float32)
        out = boxed if boxed.shape == shape else None
        self._slot_darks[channel] = (dark, shape, out)
        return out

    def _turned(self, thumb: np.ndarray) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """_rotate(thumb), remembered for the tile being placed.

        A field's thumbnails are turned once to register and once to paint;
        the second is the same work on the same array, so the first answer is
        kept until the tile has been laid down.
        """
        hit = self._turn_cache.get(id(thumb))
        if hit is not None and hit[0] is thumb and hit[1] == self.rotation_deg:
            return hit[2]
        out = self._rotate(thumb)
        self._turn_cache[id(thumb)] = (thumb, self.rotation_deg, out)
        return out

    def _repaint(self) -> None:
        """Draw every tile again exactly where it already is.

        Flat-field and blending change how a tile is painted, not where it
        belongs - so re-running the registration for them means minutes of FFTs
        to arrive at the offsets already in hand. This reuses them.
        """
        entries, self._placed = self._placed, []
        for name, plane in self.planes.items():
            plane[:] = 0
            self._plane_version[name] = self._plane_version.get(name, 0) + 1
        for weight in self.weights.values():
            weight[:] = 0.0
        self.covered[:] = False
        self.n_tiles = 0
        self._frozen_profile = {name: self._profile(name) for name in self.planes}
        self._freeze = True
        try:
            for e in entries:
                self._place(e["channel"], e["x_um"], e["y_um"], e["thumb"],
                            e.get("source"),
                            absolute=(e.get("left_f", e["left"]),
                                      e.get("top_f", e["top"])),
                            fine_reg=e.get("fine_reg", False))
        finally:
            self._freeze = False

    def _place(self, channel: str, x_um: float, y_um: float, thumb: np.ndarray,
               source: Optional[str] = None,
               offset: Optional[tuple[int, int]] = None,
               absolute: Optional[tuple[int, int]] = None,
               fine_reg: bool = False) -> bool:
        """Put one tile on the canvas.

        `offset` shifts it from its stage position; `absolute` puts it at a
        placement already decided. Registration itself happens in flush(),
        once per field; this only paints.
        """
        plane = self.planes.get(channel)
        if plane is None:
            return False
        # Turn first: registration then measures the tiles as they will be laid
        # down, so what it finds is the leftover translation and nothing else.
        placed_tile, valid = self._turned(thumb)
        self._turn_cache.pop(id(thumb), None)      # painted: nothing more to reuse
        placed_tile = self._flatten_tile(channel, placed_tile)
        # The tile's own size, not the nominal one: a thumbnail made for a
        # different mosaic would otherwise be pasted into a mismatched slot and
        # fail deep inside numpy with nothing to say about why.
        th, tw = placed_tile.shape
        # The pure stage-lattice position, in FRACTIONAL mosaic pixels, kept
        # alongside whatever registration decides. The canvas pastes at whole
        # pixels, where the fraction changes nothing, but one mosaic pixel is
        # a cell's width at full resolution: the stitched render needs the
        # fraction or neighboring tiles round independently and every seam
        # doubles by up to a pixel (+/-19 um on a whole slide). Coarse
        # (thumbnail-resolution) registration offsets are no better - same
        # quantum - while the fractional lattice was referee-verified against
        # tile content to +/-1.4 um (2026-08-23). The preview may show coarse
        # offsets (they were measured at its own resolution); the STITCHED
        # file takes this lattice for any tile never refined at fine
        # resolution.
        lat_left_f, lat_top_f = self._corner_pxf(x_um, y_um)
        left, top = int(round(lat_left_f)), int(round(lat_top_f))
        left_f, top_f = lat_left_f, lat_top_f

        if absolute is not None:
            left_f, top_f = float(absolute[0]), float(absolute[1])
            left, top = int(round(left_f)), int(round(top_f))
        elif offset is not None:
            # Offsets were measured with the field based at the ROUNDED
            # corner (take_field hands _register that base), so they stay
            # anchored to it; a fine offset lands the tile content-true
            # regardless of which base carried it there.
            left_f, top_f = left + float(offset[0]), top + float(offset[1])
            left, top = int(round(left_f)), int(round(top_f))

        x_from, y_from = max(0, -left), max(0, -top)
        x_to = min(tw, self.width - left)
        y_to = min(th, self.height - top)
        if x_to <= x_from or y_to <= y_from:
            return False
        patch = placed_tile[y_from:y_to, x_from:x_to]
        if patch.dtype != np.uint16:
            patch = patch.astype(np.uint16)
        ys = slice(top + y_from, top + y_to)
        xs = slice(left + x_from, left + x_to)
        mask = None if valid is None else valid[y_from:y_to, x_from:x_to]

        sharp = self._sharpness(placed_tile)
        sharp_scale = self._sharp_scale(channel, sharp)
        # Gain matching: neighboring tiles disagree about their SHARED
        # overlap's brightness by 10% median / 27% worst (measured raw on
        # scan_20260821_124227) - vignetting extremes meeting, plus the
        # overlap being exposed twice - and once the blend band narrowed,
        # that step became a glaring seam line the wide smear used to hide.
        # Scale each tile toward what the canvas already holds where they
        # overlap, bounded so content can never be reshaped, only matched.
        gain = 1.0
        solved = self._solved_gains.get((channel, source)) if source else None
        if solved is not None:
            # A gain from level_gains(): solved jointly from every overlap
            # after the run, not matched against the growing canvas - see
            # level_gains for why the sequential matcher below stays off.
            gain = float(solved)
            if abs(gain - 1.0) > 1e-3:
                patch = np.clip(patch.astype(np.float32) * gain,
                                0, 65535).astype(np.uint16)
        elif self.blend:
            # Strided: a mean ratio needs a sample, not every pixel - the
            # full-resolution version pushed tile placement past the "does
            # not stall the GUI" budget for nothing.
            held0 = self.weights[channel][ys, xs][::4, ::4]
            if held0.size and float(held0.max()) > 0.2:
                region0 = plane[ys, xs][::4, ::4]
                patch0 = patch[::4, ::4]
                lit = (held0 > 0.2) & (patch0 > 200) & (region0 > 200)
                if int(lit.sum()) > 60:
                    ratio = (region0[lit].astype(np.float32).mean()
                             / max(float(patch0[lit].astype(np.float32).mean()),
                                   1e-6))
                    gain = float(np.clip(ratio, *self.GAIN_BOUNDS))
                    if abs(gain - 1.0) > 1e-3:
                        patch = np.clip(patch.astype(np.float32) * gain,
                                        0, 65535).astype(np.uint16)
        if self.blend:
            w = (self._blend_weight((th, tw))[y_from:y_to, x_from:x_to]
                 * sharp_scale)
            if mask is not None:
                w = np.where(mask, w, 0.0).astype(np.float32)
            held = self.weights[channel][ys, xs]
            total = held + w
            region = plane[ys, xs]          # a view, so this writes through
            # Weighted average, always. A "selective" blend that switched to
            # the heavier rendering wherever the two disagreed by >25% was
            # tried on 2026-08-21 and REVERTED the same afternoon: the test
            # is per-PIXEL, and two renderings of textured tissue misaligned
            # by even a micrometer differ by far more than 25% at individual
            # pixels (a punctum shifted one pixel is a 100% difference
            # there), so it fired as salt-and-pepper across whole overlaps -
            # and where one tile held tissue and the other dark glass, the
            # dark one won on weight and blanked a tile-shaped block. The
            # doubled out-of-plane object it was meant to fix is a real but
            # much smaller evil than speckled, punched-through seams. Do not
            # re-attempt this per pixel; it would need connected-region
            # reasoning about WHICH rendering owns a whole object.
            with np.errstate(invalid="ignore", divide="ignore"):
                merged = np.where(total > 0,
                                  (region.astype(np.float32) * held
                                   + patch.astype(np.float32) * w)
                                  / np.maximum(total, 1e-6),
                                  region.astype(np.float32))
            region[:] = np.clip(merged, 0, 65535).astype(np.uint16)
            self.weights[channel][ys, xs] = total
            cover = self.covered[ys, xs]
            cover[w > 0] = True
        elif mask is None:
            plane[ys, xs] = patch
            self.covered[ys, xs] = True
        else:
            region = plane[ys, xs]
            region[mask] = patch[mask]
            cover = self.covered[ys, xs]
            cover[mask] = True
        self.n_tiles += 1
        self._plane_version[channel] = self._plane_version.get(channel, 0) + 1
        self._placed.append({"channel": channel, "x_um": x_um, "y_um": y_um,
                             "thumb": thumb, "left": left, "top": top,
                             "left_f": left_f, "top_f": top_f,
                             "lat_left_f": lat_left_f, "lat_top_f": lat_top_f,
                             "fine_reg": bool(fine_reg),
                             "source": source, "sharp_scale": sharp_scale,
                             "gain": gain})
        return True

    # ----------------------------------------------------------------- levels

    def auto_levels(self, channel: str, low_pct: float = 0.5,
                    high_pct: float = 99.6) -> bool:
        self.flush()
        return self._auto_levels(channel, low_pct, high_pct)

    def _auto_levels(self, channel: str, low_pct: float = 0.5,
                     high_pct: float = 99.6) -> bool:
        """Set one channel's levels from the tiles acquired so far.

        Only imaged pixels count: the untouched parts of the canvas are zero,
        and including them would drag the black point onto empty canvas and make
        everything look washed out.
        """
        plane = self.planes.get(channel)
        if plane is None or not self.covered.any():
            return False
        plane = self.display_plane(channel)          # as shown: with its bleed-through taken off
        # Percentiles are a statistic, so a sample answers them. Taking every
        # pixel meant copying and sorting a million of them per channel, which
        # is most of the cost of pressing Auto.
        step = max(1, int(np.sqrt(self.covered.size / 120_000.0)))
        values = plane[::step, ::step][self.covered[::step, ::step]]
        if values.size < 64:
            values = plane[self.covered]
        if values.size == 0:
            return False
        lo, hi = float(np.percentile(values, low_pct)), float(np.percentile(values, high_pct))

        # An evenly lit field - or a channel with no signal at all - collapses
        # the window to nothing, and everything then maps to black, which reads
        # as "not imaged yet" rather than "uniform". Keep a floor under the
        # width so a flat field shows up as flat gray.
        floor = 65535.0 * 0.01
        if hi - lo < floor:
            mid = (lo + hi) / 2.0
            lo, hi = mid - floor / 2.0, mid + floor / 2.0
        lo = max(0.0, lo)
        hi = min(65535.0, max(hi, lo + 1.0))

        view = self.views[channel]
        view.black = float(lo) / 65535.0
        view.white = float(hi) / 65535.0
        view.clamp()
        return True

    def auto_levels_all(self) -> None:
        self.flush()
        for name in self.views:
            self._auto_levels(name)

    # ---------------------------------------------------------------- render

    def _lut(self, view: ChannelView) -> np.ndarray:
        """A (65536, 3) table mapping a raw value straight to its RGB contribution.

        Folding the color into the table means compositing is one gather per
        channel instead of a gather plus a multiply over several million pixels.
        Cached, because levels change far less often than this is called.
        """
        key = (view.black, view.white, view.colour, round(self.enhance.gamma, 4))
        cached = self._lut_cache.get(view.name)
        if cached is not None and cached[0] == key:
            return cached[1]

        ramp = self.enhance.ramp(view.black, view.white)
        colour = np.asarray(view.colour, np.float32) / 255.0
        table = (ramp[:, None] * colour[None, :]).astype(np.uint8)
        self._lut_cache[view.name] = (key, table)
        return table

    def render(self) -> np.ndarray:
        """Merge the visible channels into one RGB image.

        Lookup tables rather than per-pixel arithmetic: the planes run to a
        million pixels each and this reruns on every slider movement.
        """
        self.flush()
        visible = [v for v in self.views.values() if v.visible]
        if not visible:
            factor = self.enhance.factor()
            return np.zeros((self.height * factor, self.width * factor, 3), np.uint8)

        parts = [self._channel_rgb(v) for v in visible]
        if len(parts) == 1:
            # Nothing to add, so nothing can overflow - skip the wider
            # accumulator and the clip entirely.
            return parts[0]
        acc = parts[0].astype(np.uint16)
        for part in parts[1:]:
            acc += part
        np.minimum(acc, 255, out=acc)
        return acc.astype(np.uint8)

    def _channel_rgb(self, view: ChannelView) -> np.ndarray:
        """One channel's contribution, cached.

        Dragging a slider changes one channel's levels; without this the other
        channels are recomputed on every step for no reason, and a three-channel
        composite is most of the cost of a redraw.
        """
        key = (view.black, view.white, view.colour, self._display_version(view.name),
               self.enhance.key())
        cached = self._rgb_cache.get(view.name)
        if cached is not None and cached[0] == key:
            return cached[1]
        part = self._lut(view)[self._enhanced_plane(view.name)]
        self._rgb_cache[view.name] = (key, part)
        return part

    def _enhanced_plane(self, channel: str) -> np.ndarray:
        """The channel's plane with the display processing applied, cached.

        Processing a million-pixel plane costs tenths of a second, and a slider
        drag redraws many times a second - so the answer is kept until either
        the plane or the settings change.
        """
        plane = self.display_plane(channel)
        if not self.enhance.is_spatial():
            return plane
        key = self._enhance_key(channel)
        cached = self._enhanced.get(channel)
        if cached is not None and cached[0] == key:
            return cached[1]
        if self.defer_enhancement:
            return plane                    # a worker will bring the real one
        out = self.enhance.apply(plane)
        self._enhanced[channel] = (key, out)
        return out

    def _enhance_key(self, channel: str) -> tuple:
        return (self._display_version(channel), self.enhance.key())

    # ---------------------------------------------------------- bleed-through

    def set_unmix(self, rules: Optional[dict]) -> dict:
        """Show each target channel with its bleed-through taken off ({} for none); returns the rule kept (unmix.clean:
        this mosaic's channels, one step). Display only: tiles and stitched files are untouched."""
        from . import unmix as U                                 # noqa: PLC0415
        self.unmix = U.clean(rules, self.views)
        self._unmixed.clear()
        self._enhanced.clear()
        self._rgb_cache.clear()
        return self.unmix

    def unmix_levels(self) -> dict:
        """{source: its tissue level} the rule takes off from, from the source's plane as it is now."""
        from . import unmix as U                                 # noqa: PLC0415
        return {s: U.tissue_level(self.planes[s]) for srcs in self.unmix.values() for s in srcs}

    def _display_version(self, channel: str):
        """What a channel's shown plane depends on: its plane, and with a bleed-through rule its sources' too."""
        v = self._plane_version.get(channel)
        srcs = self.unmix.get(channel)
        if not srcs:
            return v
        return (v, tuple((s, k, self._plane_version.get(s)) for s, k in sorted(srcs.items())))

    def display_plane(self, channel: str) -> np.ndarray:
        """The channel's plane as shown: with its bleed-through taken off where a rule names it (unmix.apply, kept
        until a plane it depends on changes), else the plane itself."""
        plane = self.planes[channel]
        srcs = self.unmix.get(channel)
        if not srcs:
            return plane
        key = self._display_version(channel)
        got = self._unmixed.get(channel)
        if got is not None and got[0] == key:
            return got[1]
        from . import unmix as U                                 # noqa: PLC0415
        levels = self.unmix_levels()
        out = U.apply(plane, [(self.planes[s], k, levels[s]) for s, k in srcs.items()]).astype(np.uint16)
        self._unmixed[channel] = (key, out)
        return out

    def pending_enhancement(self) -> Optional[tuple]:
        """Planes still to be processed, as ({channel: copy}, key), or None.

        Copies, because the caller hands them to another thread while this one
        keeps writing tiles into the originals.
        """
        if not self.enhance.is_spatial():
            return None
        todo = {}
        for name, view in self.views.items():
            if not view.visible:
                continue
            key = self._enhance_key(name)
            cached = self._enhanced.get(name)
            if cached is None or cached[0] != key:
                todo[name] = self.display_plane(name).copy()
        if not todo:
            return None
        return (todo, {n: self._enhance_key(n) for n in todo}, self.enhance)

    def install_enhanced(self, results: dict, keys: dict) -> bool:
        """Take processed planes from a worker. Stale ones are dropped."""
        changed = False
        for name, plane in results.items():
            if self._enhance_key(name) != keys.get(name):
                continue                    # the plane or the settings moved on
            self._enhanced[name] = (keys[name], plane)
            self._rgb_cache.pop(name, None)
            changed = True
        return changed

    def set_enhancement(self, enhancement: Enhancement) -> bool:
        """Change the display processing. Returns whether anything changed."""
        if enhancement.key() == self.enhance.key():
            return False
        self.enhance = enhancement
        self._rgb_cache.clear()
        self._lut_cache.clear()
        return True

    def display_um_per_px(self) -> float:
        """Micrometers per pixel of what render() returns, upscaling included."""
        return self.um_per_px / float(self.enhance.factor())

    def visible_channels(self) -> list[str]:
        return [n for n, v in self.views.items() if v.visible]

    def describe(self) -> str:
        self.flush()
        return (f"{self.width} x {self.height} px at {self.um_per_px:.1f} um/px, "
                f"{self.n_tiles} tile image(s)")
