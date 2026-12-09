"""Open saved images, merge the channels, set the levels, save the result.

A scan leaves one 16-bit image per channel - whole stitched slides, or single
tiles. Looking at them together, adjusting how they are displayed and keeping
the result is otherwise a trip through Fiji, which is a lot of ceremony for
"put the three colors on top of each other and make the blue brighter".

The compositing here is deliberately the same arithmetic the live mosaic uses:
per channel a black and a white point, a color, and an additive merge through
a lookup table. What the viewer shows and what this saves therefore agree, and
so does the scan's own preview.

No Qt in this module, so the merging and the file handling can be tested
without a screen.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

from .enhance import Enhancement

log = logging.getLogger(__name__)

# What a scan writes: r000_c001_ch385.tif, stitched_ch473.tif, overview_ch568.tif
_CHANNEL_RE = re.compile(r"_?ch[_-]?(\d{3,4})\b", re.IGNORECASE)
# Failing that, a bare wavelength anywhere in the name: 385nm.tif, DAPI_405.tif
_WAVELENGTH_RE = re.compile(r"(?<!\d)(\d{3,4})\s*nm|(?<!\d)(3[0-9]{2}|4[0-9]{2}|5[0-9]{2}|6[0-9]{2}|7[0-9]{2})(?!\d)",
                            re.IGNORECASE)

MAX_PIXELS = 400_000_000        # ~800 MB of uint16 per channel; beyond this, refuse


@dataclass
class Layer:
    """One image and how it is displayed."""

    name: str
    data: np.ndarray                       # 2-D, uint16
    colour: tuple[int, int, int] = (255, 255, 255)
    black: float = 0.0                     # fraction of full scale
    white: float = 1.0
    visible: bool = True
    path: Optional[str] = None
    # What the file said about itself when it was opened: whether the stitch
    # that produced it was blended and flat-field corrected. Recorded so the
    # readout can say so; nothing here re-applies either, since both belong to
    # the moment the tiles were laid down.
    flat_applied: bool = False
    blend_applied: bool = False
    # Processed pixels, kept against the settings that produced them.
    _cache_key: Optional[tuple] = None
    _cache: Optional[np.ndarray] = None

    def clamp(self) -> None:
        self.black = min(max(self.black, 0.0), 1.0)
        self.white = min(max(self.white, 0.0), 1.0)
        if self.white <= self.black:
            self.white = min(1.0, self.black + 1e-3)

    def auto_levels(self, low_pct: float = 0.5, high_pct: float = 99.6) -> None:
        """Set the window from the image's own distribution.

        Sampled, not exhaustive: a stitched slide is hundreds of megapixels and
        the percentiles of a millionth of it are the same percentiles.
        """
        a = self.data
        step = max(1, int(np.sqrt(a.size / 250_000.0)))
        sample = a[::step, ::step]
        lit = sample[sample > 0]                # ignore the un-imaged margins
        if lit.size < 64:
            lit = sample.reshape(-1)
        if lit.size == 0:
            return
        lo, hi = float(np.percentile(lit, low_pct)), float(np.percentile(lit, high_pct))
        floor = 65535.0 * 0.01
        if hi - lo < floor:                     # a flat image is gray, not black
            mid = 0.5 * (lo + hi)
            lo, hi = mid - floor / 2, mid + floor / 2
        self.black = max(0.0, lo) / 65535.0
        self.white = min(65535.0, max(hi, lo + 1.0)) / 65535.0
        self.clamp()


@dataclass
class Composite:
    """Several layers of the same size, merged into one RGB picture."""

    layers: list[Layer] = field(default_factory=list)
    um_per_px: Optional[float] = None
    # Display processing, shared with the live scan view (see enhance.py). It
    # applies to what is shown AND to what is saved from here, since saving is
    # explicitly "write what is on screen".
    enhance: Enhancement = field(default_factory=Enhancement)
    # As on the live mosaic: with this set, a cache miss returns the
    # unprocessed pixels and a worker fills the real ones in, so a window
    # showing a several-megapixel image does not freeze for a second every
    # time a setting is touched.
    defer_enhancement: bool = False

    @property
    def shape(self) -> tuple[int, int]:
        return self.layers[0].data.shape if self.layers else (0, 0)

    def visible_layers(self) -> list[Layer]:
        return [lay for lay in self.layers if lay.visible]

    def auto_levels(self) -> None:
        for lay in self.layers:
            lay.auto_levels()

    def _lut(self, layer: Layer) -> np.ndarray:
        ramp = self.enhance.ramp(layer.black, layer.white)
        return (ramp[:, None] * (np.asarray(layer.colour, np.float32) / 255.0)).astype(np.uint16)

    def processed(self, layer: Layer, step: int = 1) -> np.ndarray:
        """One layer's pixels as they are shown: decimated, then processed."""
        grey = layer.data[::step, ::step]
        if not self.enhance.is_spatial():
            return grey
        key = (step, self.enhance.key())
        if getattr(layer, "_cache_key", None) == key:
            return layer._cache                                # noqa: SLF001
        if self.defer_enhancement:
            return grey                     # a worker will bring the real one
        out = self.enhance.apply(grey)
        layer._cache_key, layer._cache = key, out              # noqa: SLF001
        return out

    def pending_enhancement(self, step: int = 1) -> Optional[tuple]:
        """Layers still to process, as ({name: pixels}, {name: key}, settings)."""
        if not self.enhance.is_spatial():
            return None
        key = (step, self.enhance.key())
        todo = {lay.name: lay.data[::step, ::step]
                for lay in self.visible_layers()
                if getattr(lay, "_cache_key", None) != key}
        if not todo:
            return None
        return (todo, {name: key for name in todo}, self.enhance)

    def install_enhanced(self, results: dict, keys: dict, step: int = 1) -> bool:
        """Take processed pixels from a worker. Stale ones are dropped."""
        changed = False
        want = (step, self.enhance.key())
        for lay in self.layers:
            out = results.get(lay.name)
            if out is None or keys.get(lay.name) != want:
                continue
            lay._cache_key, lay._cache = want, out             # noqa: SLF001
            changed = True
        return changed

    def display_um_per_px(self, step: int = 1) -> Optional[float]:
        if not self.um_per_px:
            return None
        return self.um_per_px * step / float(self.enhance.factor())

    def render(self, downsample: int = 1) -> np.ndarray:
        """The merged picture as RGB uint8.

        `downsample` takes every nth pixel, for a preview of something far
        larger than any screen.
        """
        h, w = self.shape
        if not h or not w:
            return np.zeros((1, 1, 3), np.uint8)
        step = max(1, int(downsample))
        parts = [self._lut(layer)[self.processed(layer, step)]
                 for layer in self.visible_layers()]
        if not parts:
            return np.zeros((1, 1, 3), np.uint8)
        rgb = parts[0].astype(np.uint16)
        for part in parts[1:]:
            rgb += part
        return np.clip(rgb, 0, 255).astype(np.uint8)

    def render_grey(self) -> Optional[np.ndarray]:
        """The single visible layer at full depth, or None if not exactly one.

        Saving one channel as 16-bit keeps the measurement; saving a merge
        cannot, since the merge is a picture rather than a measurement. The
        display processing is applied here too - it is what is on screen, and
        saving is defined as writing what is on screen.
        """
        vis = self.visible_layers()
        return self.processed(vis[0]) if len(vis) == 1 else None

    # ----------------------------------------------------------------- saving

    def save(self, path, keep_16bit: bool = False) -> Path:
        """Write the composite. Returns the path written.

        `.tif` keeps the pixel size in the TIFF resolution tags, so measuring
        in Fiji or ImageJ works without being told the scale.
        """
        import tifffile                                   # noqa: PLC0415
        path = Path(path)
        grey = self.render_grey() if keep_16bit else None
        image = grey if grey is not None else self.render()
        if path.suffix.lower() in (".tif", ".tiff"):
            kwargs = {}
            if self.um_per_px:
                kwargs = dict(resolution=(1e4 / self.um_per_px, 1e4 / self.um_per_px),
                              resolutionunit="CENTIMETER")
            meta = {"fathomscan": {
                "um_per_px": self.display_um_per_px(),
                "processing": self.enhance.describe(),
                "layers": [{"name": lay.name, "colour": list(lay.colour),
                            "black": lay.black, "white": lay.white,
                            "visible": lay.visible, "source": lay.path}
                           for lay in self.layers],
                "sixteen_bit": grey is not None,
            }}
            tifffile.imwrite(str(path), image, description=json.dumps(meta),
                             photometric="minisblack" if image.ndim == 2 else "rgb",
                             **kwargs)
        else:
            from PySide6.QtGui import QImage                # noqa: PLC0415
            if image.ndim == 2:                             # 16-bit to a PNG: scale down
                image = (image >> 8).astype(np.uint8)
                image = np.repeat(image[:, :, None], 3, axis=2)
            image = np.ascontiguousarray(image)
            qi = QImage(image.data, image.shape[1], image.shape[0],
                        3 * image.shape[1], QImage.Format_RGB888)
            if not qi.save(str(path)):
                raise OSError(f"could not write {path}")
        log.info("saved composite %s (%d x %d%s)", path, image.shape[1], image.shape[0],
                 ", 16-bit single channel" if grey is not None else "")
        return path


# --------------------------------------------------------------------- loading

def channel_of(path) -> Optional[str]:
    """The channel a filename names, or None."""
    stem = Path(path).stem
    m = _CHANNEL_RE.search(stem)
    if m:
        return m.group(1)
    m = _WAVELENGTH_RE.search(stem)
    if m:
        return m.group(1) or m.group(2)
    return None


def read_metadata(path) -> dict:
    """Whatever this application recorded in the file, or an empty dict."""
    import tifffile                                        # noqa: PLC0415
    try:
        with tifffile.TiffFile(str(path)) as tf:
            desc = tf.pages[0].description or ""
        if "fathomscan" in desc:
            return dict(json.loads(desc)["fathomscan"])
    except Exception as exc:                               # noqa: BLE001
        log.debug("no metadata in %s: %s", path, exc)
    return {}


def pixel_size_of(path) -> Optional[float]:
    """Micrometers per pixel from the file, if it says.

    Our own stitched images carry it twice - in a JSON description and in the
    TIFF resolution tags - and anything from ImageJ carries the tags.
    """
    import tifffile                                        # noqa: PLC0415
    try:
        with tifffile.TiffFile(str(path)) as tf:
            page = tf.pages[0]
            desc = page.description or ""
            if "fathomscan" in desc:
                try:
                    value = json.loads(desc)["fathomscan"].get("um_per_px")
                    if value:
                        return float(value)
                except (ValueError, KeyError, TypeError):
                    pass
            tags = page.tags
            if "XResolution" in tags and "ResolutionUnit" in tags:
                num, den = tags["XResolution"].value
                if num:
                    per_unit = den / num                   # unit lengths per pixel
                    unit = int(tags["ResolutionUnit"].value)
                    if unit == 3:                          # centimetre
                        return per_unit * 1e4
                    if unit == 2:                          # inch
                        return per_unit * 25_400.0
    except Exception as exc:                               # noqa: BLE001
        log.debug("no pixel size in %s: %s", path, exc)
    return None


def load_layers(paths: Sequence, colours=None) -> Composite:
    """Read images into one composite, guessing each one's channel and color.

    Images must be the same size - they are meant to be the same field through
    different filters. Anything else is refused with the sizes named, rather
    than merged into nonsense.
    """
    from .mosaic import display_colour                     # noqa: PLC0415
    import tifffile                                        # noqa: PLC0415

    layers: list[Layer] = []
    um_per_px: Optional[float] = None
    shape: Optional[tuple[int, int]] = None
    for i, path in enumerate(paths):
        path = Path(path)
        image = tifffile.imread(str(path))
        if image.ndim == 3 and image.shape[-1] in (3, 4):
            # An RGB file: keep it as a single gray layer of its luminance,
            # which is the only honest thing to merge with a channel.
            image = image[..., :3].mean(axis=-1)
        if image.ndim != 2:
            raise ValueError(f"{path.name}: expected a 2-D image, got shape {image.shape}")
        if image.size > MAX_PIXELS:
            raise ValueError(f"{path.name}: {image.size / 1e6:.0f} megapixels is more "
                             f"than this viewer will hold")
        if image.dtype != np.uint16:
            if image.dtype == np.uint8:
                image = image.astype(np.uint16) << 8
            else:
                image = np.clip(image, 0, 65535).astype(np.uint16)
        if shape is None:
            shape = image.shape
        elif image.shape != shape:
            raise ValueError(
                f"{path.name} is {image.shape[1]} x {image.shape[0]} px but the first "
                f"image is {shape[1]} x {shape[0]} - these are not the same field")
        name = channel_of(path) or path.stem
        colour = (colours or {}).get(name) or display_colour(name, i)
        layer = Layer(name=name, data=image, colour=colour, path=str(path))
        meta = read_metadata(path)
        layer.flat_applied = bool(meta.get("flat_field"))
        layer.blend_applied = bool(meta.get("blend"))
        layer.auto_levels()
        layers.append(layer)
        if um_per_px is None:
            um_per_px = pixel_size_of(path)
    if not layers:
        raise ValueError("no images were given")
    return Composite(layers=layers, um_per_px=um_per_px)


def group_by_field(paths: Iterable) -> dict:
    """Group a folder's files by field, so tiles of one field merge together.

    r000_c001_ch385.tif and r000_c001_ch473.tif are one field; stitched_ch*.tif
    is another. The key is the filename with the channel taken out.
    """
    groups: dict = {}
    for path in paths:
        path = Path(path)
        stem = _CHANNEL_RE.sub("", path.stem) or path.stem
        groups.setdefault(stem, []).append(path)
    return {k: sorted(v) for k, v in sorted(groups.items())}
