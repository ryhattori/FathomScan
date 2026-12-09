"""The compiled inner loop of detail.render_planes (numba).

Imported only through detail._compiled(), and only where numba is installed;
without it render_planes draws with numpy, and the two are held to the same
per-pixel definition by tests/test_render_fast.py.

One call draws ONE tile into the running sums, exactly as the numpy path
does it, operation for operation and in the same order: where each output
pixel samples the tile (the separable turn, displaced by the seam warp's
edges where they reach), the inside test, the raised-cosine blend weight,
the crop, the per-seam sharpness and level factors, the dark pedestal, the
lamp profile (both already interpolated to the source frame, so read at the
image's own pixel), the tile's gain and sharpness scale - so the sums come out
the same to the last bit. Serial and GIL-free: the stitch already draws
bands on several threads, and a parallel kernel inside a parallel caller
would only fight itself.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit


@njit(nogil=True, cache=True)
def draw_tile(acc, wsum, r0, c0,
              gxv, gyv, ga, gb, gc, gd, cos_a, sin_a, cx, cy, rotated,
              cmask, rmask, n_edges, e_kind, e_across, e_dx, e_dy,
              e_sharp, e_has_sharp, any_sharp, e_level, e_has_level, any_level,
              twf, thf, tw, th, ktx, kty, ramp_x, ramp_y, blend,
              crop, has_crop,
              img, sw, sh, ksx, ksy,
              dark, has_dark, prof, has_prof,
              gain, apply_gain, scale, apply_scale):
    """Add one tile's weighted samples and weights into acc/wsum.

    Output pixel (r0 + i, c0 + j) samples the tile at x' = ga[j] + gb[i] + cx,
    y' = gc[j] + gd[i] + cy when `rotated` (x' = ga[j] + cx, y' = gd[i] + cy
    otherwise). Where a seam warp edge reaches (cmask/rmask), the pixel is
    displaced first, by the sum over edges of dx * taper - seamwarp.FieldWarp
    .profiles - and its weight and value take the edges' sharpness and level
    factors. Returns how many output pixels fell inside the tile.
    """
    n_rows = gyv.shape[0]
    n_cols = gxv.shape[0]
    size_t = th * tw
    size_s = sh * sw
    twm = twf - 1.0
    thm = thf - 1.0
    one = np.float32(1.0)
    floor = np.float32(0.05)
    nsin = -sin_a
    landed = 0
    for i in range(n_rows):
        row_warp = n_edges > 0 and rmask[i]
        for j in range(n_cols):
            warp_here = row_warp or (n_edges > 0 and cmask[j])
            if warp_here:
                dux = np.float32(0.0)
                duy = np.float32(0.0)
                for e in range(n_edges):
                    if e_kind[e] == 0:
                        a = e_across[e, j]
                        dux = dux + e_dx[e, i] * a
                        duy = duy + e_dy[e, i] * a
                    else:
                        a = e_across[e, i]
                        dux = dux + e_dx[e, j] * a
                        duy = duy + e_dy[e, j] * a
                gx = gxv[j] - dux
                gy = gyv[i] - duy
                if rotated:
                    tx = cos_a * gx + sin_a * gy + cx
                    ty = nsin * gx + cos_a * gy + cy
                else:
                    tx = gx + cx
                    ty = gy + cy
            elif rotated:
                tx = (ga[j] + gb[i]) + cx
                ty = (gc[j] + gd[i]) + cy
            else:
                tx = ga[j] + cx
                ty = gd[i] + cy
            if not (tx >= 0.0 and tx <= twm and ty >= 0.0 and ty <= thm):
                continue
            landed += 1
            if blend:
                # Past the ramp the raised cosine is exactly 1: a distance of
                # at least the ramp divides to at least 1 (division rounds
                # monotonically), so no division is needed to know it.
                dist = min(tx + 1.0, twf - tx)
                if dist >= ramp_x:
                    wx = 1.0
                else:
                    f = dist / ramp_x
                    if f < 0.0:
                        f = 0.0
                    wx = 1.0 if f >= 1.0 else 0.5 - 0.5 * math.cos(math.pi * f)
                dist = min(ty + 1.0, thf - ty)
                if dist >= ramp_y:
                    wy = 1.0
                else:
                    f = dist / ramp_y
                    if f < 0.0:
                        f = 0.0
                    wy = 1.0 if f >= 1.0 else 0.5 - 0.5 * math.cos(math.pi * f)
                w = np.float32(max(wx * wy, 0.02))
                if has_crop:
                    # The thumbnail-resolution index. A pixel inside the
                    # tile is always in range.
                    ti = int(ty * kty) * tw + int(tx * ktx)
                    if ti >= size_t:
                        ti = size_t - 1
                    w = w * crop[ti]
                if warp_here and any_sharp:
                    # seamwarp.FieldWarp.weight: the sharper rendering of each
                    # overlap carries it, floored at 0.05
                    sf = one
                    for e in range(n_edges):
                        if e_has_sharp[e]:
                            if e_kind[e] == 0:
                                a = e_across[e, j]
                                along = e_sharp[e, i]
                            else:
                                a = e_across[e, i]
                                along = e_sharp[e, j]
                            sf = sf * (one + (along - one) * a)
                    if sf < floor:
                        sf = floor
                    w = w * sf
            else:
                w = one
            if apply_scale:
                w = w * scale
            si = int(ty * ksy) * sw + int(tx * ksx)
            if si >= size_s:
                si = size_s - 1
            v = np.float32(img[si])
            if has_prof:
                # The pedestal comes off before the division (darkframe.py).
                # Both references are at source resolution, so they are read
                # at the pixel the image is (detail._LampAtSource).
                if has_dark:
                    v = v - dark[si]
                v = v / prof[si]
            if apply_gain:
                v = v * gain
            if warp_here and any_level:
                # seamwarp.FieldWarp.gain: each rendering moves half way to
                # its neighbor's level inside their shared overlap
                lf = one
                for e in range(n_edges):
                    if e_has_level[e]:
                        if e_kind[e] == 0:
                            a = e_across[e, j]
                            along = e_level[e, i]
                        else:
                            a = e_across[e, i]
                            along = e_level[e, j]
                        lf = lf * (one + (along - one) * a)
                v = v * lf
            v = v * w
            acc[r0 + i, c0 + j] += v
            wsum[r0 + i, c0 + j] += w
    return landed


@njit(nogil=True, cache=True)
def to_uint16(plane, out):
    """out[...] = plane clipped to 0-65535 and truncated, as
    np.clip(plane, 0, 65535).astype(np.uint16) gives - in one pass."""
    flat_in = plane.reshape(-1)
    flat_out = out.reshape(-1)
    for k in range(flat_in.shape[0]):
        v = flat_in[k]
        if v < 0.0:
            v = 0.0
        elif v > 65535.0:
            v = 65535.0
        flat_out[k] = np.uint16(v)
    return out
