"""Synthetic fields whose true best focus height is known.

Shared by the fine-focus tests so the search can be checked against an answer
rather than eyeballed. Pure numpy, so the test environment needs nothing extra.
"""

import numpy as np


def gaussian_blur(a, sigma):
    """Separable Gaussian blur."""
    if sigma <= 0.05:
        return a
    radius = max(int(3 * sigma), 1)
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-(x ** 2) / (2 * sigma ** 2))
    k /= k.sum()
    out = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), 0, a)
    return np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), 1, out)


def blurred_field(z, best_z, sigma_per_um=0.06, size=192, seed=0, contrast=1.0):
    """A speckled field blurred in proportion to how far z is from focus."""
    r = np.random.default_rng(seed)
    base = gaussian_blur(r.random((size, size)).astype(np.float32), 1.2)
    base = 100.0 + contrast * 400.0 * (base - base.mean()) / (base.std() + 1e-9)
    out = gaussian_blur(base, abs(z - best_z) * sigma_per_um)
    return np.clip(out + r.normal(0, 2.0, out.shape), 0, 65535).astype(np.uint16)
