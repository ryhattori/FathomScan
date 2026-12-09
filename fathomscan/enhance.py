"""Display-time image processing: denoise, deblur, background, gamma.

Everything here changes how a picture is SHOWN, not what was measured. The
saved tiles and the stitched images are never touched by it; a composite saved
from the viewer carries whatever is set, and says so in its metadata.

Kept as plain numpy in one module so the live scan view and the image viewer
apply exactly the same arithmetic - a picture that is adjusted while a scan
runs and then re-opened afterwards must not change appearance in between.

The operations are the ones that earn their place on a fluorescence image:

  denoise     shot noise is what a short exposure has, and a 3x3 median takes
              out hot pixels and speckle without moving an edge. The stronger
              setting follows it with a small blur, for when the picture is
              being judged at low magnification rather than measured.
  deblur      an unsharp mask, or Richardson-Lucy deconvolution against a
              Gaussian PSF. Deconvolution is the honest one - it inverts the
              blur rather than exaggerating edges - but it amplifies noise, so
              it is deliberately few iterations and pairs with denoise.
  background  subtract a heavily blurred copy: uneven background, out-of-focus
              haze from a thick section and lamp gradients all live at that
              scale, and the specimen does not.
  gamma       fluorescence is high dynamic range; gamma lifts the dim
              structures without clipping the bright ones. Folded into the
              display lookup table, so it costs nothing.
There was an "upscale" option here - band-limited resampling onto a finer
grid, offered as cheap super-resolution. It was removed on 2026-08-19 after
being measured against a resolution target: it resolves exactly what the
original does (by construction - it adds no information), and "upscale then
deconvolve" comes out identical to "deconvolve" alone, because these images
are already oversampled about twice over relative to the optics. There was no
finer grid for the deconvolution to want. It is kept here only as a note, so
the idea is not re-invented and re-measured.

Sizes are in pixels OF THE IMAGE BEING SHOWN, so the same setting means the
same thing on a binned mosaic and on a full-resolution tile.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .accel import array_module, parallel_map, to_device, to_host

log = logging.getLogger(__name__)

DENOISE_CHOICES = ("off", "median", "median + smooth")
DEBLUR_CHOICES = ("off", "sharpen", "deconvolve")
BACKGROUND_RADIUS_PX = 24        # what counts as "background": broader than a cell
DECONVOLVE_ITERATIONS = 6


def _gaussian_kernel(sigma: float, xp=np):
    radius = max(1, int(round(3.0 * sigma)))
    x = xp.arange(-radius, radius + 1, dtype=xp.float32)
    k = xp.exp(-(x ** 2) / (2.0 * sigma * sigma))
    return k / k.sum()


def _blur_axis(x, k, axis: int, xp):
    """Correlate along one axis with the kernel, edges padded with themselves.

    Two implementations of the same arithmetic. On the host the padded array
    is viewed as overlapping windows and multiplied by the kernel as a
    matrix-vector product, which hands the work to BLAS: 15.6 ms -> 10.4 ms on
    a 1200 x 750 plane against the row-at-a-time convolution this replaces,
    and - the reason it matters more than the 1.5x - it releases the GIL,
    where a Python loop over 750 rows did not. Deconvolving three channels
    used to get SLOWER on three threads than on one.

    On a device, a few whole-array multiply-adds instead: more memory traffic,
    but a GPU has that to spare, and it avoids depending on stride tricks
    being present and well-behaved in whichever CuPy is installed.
    """
    r = len(k) // 2
    pad = ((0, 0), (r, r)) if axis == 1 else ((r, r), (0, 0))
    wide = xp.pad(x, pad, mode="edge")
    if xp is np:
        return (sliding_window_view(wide, len(k), axis=axis) @ k).astype(np.float32)
    out = xp.zeros(x.shape, dtype=xp.float32)
    for i in range(len(k)):
        out += k[i] * (wide[:, i:i + x.shape[1]] if axis == 1
                       else wide[i:i + x.shape[0], :])
    return out


def gaussian(a: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur, float32 in and out.

    The edges are padded with their own values first, not with zeros. A
    "same" convolution pads with zeros, which darkens every border by half the
    kernel - invisible in one blur, and dug into a black rim by the six
    iterations of a deconvolution, which then reports the whole picture as
    further from the truth than it started.
    """
    if sigma <= 0.05:
        return a
    xp = array_module(a)
    x = a if a.dtype == xp.float32 else a.astype(xp.float32)
    k = _gaussian_kernel(sigma, xp)
    return _blur_axis(_blur_axis(x, k, 1, xp), k, 0, xp)


def box_blur(a: np.ndarray, k: int) -> np.ndarray:
    """Heavy smoothing by summed-area table - no scipy needed."""
    xp = array_module(a)
    k = max(1, int(k))
    pad = xp.pad(a, k, mode="edge")
    c = xp.cumsum(xp.cumsum(pad, axis=0, dtype=xp.float64), axis=1)
    c = xp.pad(c, ((1, 0), (1, 0)))
    n = 2 * k + 1
    out = (c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]) / float(n * n)
    return out[:a.shape[0], :a.shape[1]].astype(xp.float32)


# The 24 compare-exchange pairs of the standard nine-element sorting network.
# Only element 4 - the median - is needed, but running the whole network costs
# no more in vectorised form and is easier to check against a reference.
_MEDIAN9_NETWORK = ((0, 1), (3, 4), (6, 7), (1, 2), (4, 5), (7, 8), (0, 1), (3, 4),
                    (6, 7), (0, 3), (3, 6), (0, 3), (1, 4), (4, 7), (1, 4), (2, 5),
                    (5, 8), (2, 5), (1, 3), (5, 7), (2, 6), (4, 6), (2, 4), (2, 3))


def median3(a: np.ndarray) -> np.ndarray:
    """3x3 median: hot pixels and speckle out, edges where they were.

    A sorting network over the nine shifted copies, not np.median across a
    stacked axis: the same answer for less than half the time (124 ms -> 59 ms
    on a 1200 x 750 plane), because it is minimum/maximum pairs rather than a
    partial sort of nine million elements. scipy would do it faster still and
    is not available here.
    """
    xp = array_module(a)
    padded = xp.pad(a, 1, mode="edge")
    v = [padded[dy:dy + a.shape[0], dx:dx + a.shape[1]].astype(xp.float32, copy=True)
         for dy in range(3) for dx in range(3)]
    for i, j in _MEDIAN9_NETWORK:
        lo = xp.minimum(v[i], v[j])
        xp.maximum(v[i], v[j], out=v[j])
        v[i] = lo
    return v[4]


def unsharp(a: np.ndarray, sigma: float = 1.0, amount: float = 1.0) -> np.ndarray:
    """Classic unsharp mask: add back what a blur removed."""
    return a + amount * (a - gaussian(a, sigma))


def richardson_lucy(a: np.ndarray, sigma: float = 1.0,
                    iterations: int = DECONVOLVE_ITERATIONS) -> np.ndarray:
    """Deconvolve against a Gaussian PSF.

    The standard multiplicative update, which cannot produce negative light -
    the reason it suits fluorescence. Few iterations on purpose: each one
    sharpens and amplifies noise, and past a handful the noise wins.
    """
    if sigma <= 0.05 or iterations < 1:
        return a
    xp = array_module(a)
    eps = 1e-6
    observed = xp.maximum(a, 0.0)
    estimate = observed.copy()
    for _ in range(int(iterations)):
        blurred = gaussian(estimate, sigma)
        ratio = observed / np.maximum(blurred, eps)
        estimate = estimate * gaussian(ratio, sigma)
    return estimate


@dataclass
class Enhancement:
    """What to do to a picture before it is displayed."""

    denoise: str = "off"
    deblur: str = "off"
    deblur_sigma: float = 1.0
    background: bool = False
    gamma: float = 1.0

    def is_identity(self) -> bool:
        return (self.denoise == "off" and self.deblur == "off"
                and not self.background and abs(self.gamma - 1.0) < 1e-6)

    def is_spatial(self) -> bool:
        """Whether anything here touches the pixels (gamma does not)."""
        return self.denoise != "off" or self.deblur != "off" or self.background

    def factor(self) -> int:
        """Kept so callers can ask what the processing does to the pixel size.
        Nothing changes it now that the upscaling is gone."""
        return 1

    def key(self) -> tuple:
        """Hashable state, for caching a result against its settings."""
        return (self.denoise, self.deblur, round(self.deblur_sigma, 3),
                self.background, round(self.gamma, 4))

    def describe(self) -> str:
        parts = []
        if self.denoise != "off":
            parts.append(f"denoise {self.denoise}")
        if self.deblur != "off":
            parts.append(f"{self.deblur} {self.deblur_sigma:.1f} px")
        if self.background:
            parts.append("background subtracted")
        if abs(self.gamma - 1.0) > 1e-6:
            parts.append(f"gamma {self.gamma:.2f}")
        return ", ".join(parts) or "no processing"

    # ------------------------------------------------------------------ apply

    def apply(self, plane: np.ndarray) -> np.ndarray:
        """Process one 16-bit plane. Returns uint16, the same shape.

        Order matters and is fixed: denoise first, so the deblur is not handed
        noise to amplify; background next, so it is removed from real signal
        rather than from ringing; the deblur last, on the cleanest data.
        """
        if plane is None or not self.is_spatial():
            return plane
        # One transfer in and one out, with everything between it done where
        # the array now lives. Moving per operation would charge a deconvolution
        # twelve round trips over the bus for six iterations of work.
        a = to_device(plane)
        xp = array_module(a)
        a = a.astype(xp.float32)

        if self.denoise in ("median", "median + smooth"):
            a = median3(a)
        if self.denoise == "median + smooth":
            a = gaussian(a, 0.8)

        if self.background:
            # A floor, not a subtraction to zero: taking the background all the
            # way out makes an image that looks black where it is merely dim.
            base = box_blur(a, BACKGROUND_RADIUS_PX)
            a = a - base + float(xp.percentile(base, 5))

        if self.deblur == "sharpen":
            a = unsharp(a, self.deblur_sigma, amount=1.0)
        elif self.deblur == "deconvolve":
            a = richardson_lucy(a, self.deblur_sigma)

        return to_host(xp.clip(a, 0, 65535)).astype(np.uint16)

    def apply_many(self, planes: dict) -> dict:
        """Process several channels at once, one per core.

        The channels are independent, and a three-channel view is the normal
        case rather than the exceptional one. Worth having only because the
        blur no longer holds the GIL: 804 ms -> 324 ms for denoise plus
        deconvolve over three 1200 x 750 planes.
        """
        if not planes:
            return {}
        names = list(planes)
        done = parallel_map(lambda name: self.apply(planes[name]), names)
        return dict(zip(names, done))

    # ------------------------------------------------------------------ gamma

    def ramp(self, black: float, white: float) -> np.ndarray:
        """The 0-255 display ramp for a 16-bit plane, gamma included.

        Separate from apply() because it belongs in the color lookup table
        the compositing already builds - applying it there costs nothing,
        applying it per pixel would cost a pass over the image.
        """
        lo, hi = black * 65535.0, white * 65535.0
        if hi <= lo:
            hi = lo + 1.0
        t = np.clip((np.arange(65536, dtype=np.float32) - lo) / (hi - lo), 0.0, 1.0)
        if abs(self.gamma - 1.0) > 1e-6:
            t = np.power(t, 1.0 / max(self.gamma, 1e-3))
        return t * 255.0
