"""The compiled gradient energy of finefocus._gradient_energy (numba).

Imported only through finefocus._compiled_energy(), and only where numba is
installed; without it the focus score is computed with numpy, and the two are
held to the same bits by tests/test_finefocus.py.

gx*gx + gy*gy exactly as np.gradient gives them on a float32 frame: central
differences divided by 2 inside, one-sided differences at the first and last
row and column, every operation in float32 and in numpy's order - so the
focus metric does not move by a bit. One pass, no temporaries: np.gradient
materialises two full-size arrays and the squaring a third, which on a 20x
focus frame (750 x 1024 after the sweep's reduction) took 7 ms of the 8.5 a
frame's score cost (2026-10-08). Serial and GIL-free: it runs on the sweep's
scoring worker, which already overlaps the next frame's exposure.
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(nogil=True, cache=True)
def gradient_energy(a, out):
    """out[i, j] = gx*gx + gy*gy of float32 `a` (at least 2 x 2), as np.gradient."""
    h, w = a.shape
    two = np.float32(2.0)
    for i in range(h):
        for j in range(w):
            if i == 0:
                gy = a[1, j] - a[0, j]
            elif i == h - 1:
                gy = a[h - 1, j] - a[h - 2, j]
            else:
                gy = (a[i + 1, j] - a[i - 1, j]) / two
            if j == 0:
                gx = a[i, 1] - a[i, 0]
            elif j == w - 1:
                gx = a[i, w - 1] - a[i, w - 2]
            else:
                gx = (a[i, j + 1] - a[i, j - 1]) / two
            out[i, j] = gx * gx + gy * gy
    return out
