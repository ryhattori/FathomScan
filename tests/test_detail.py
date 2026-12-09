"""Zooming in must show real pixels, not a magnified thumbnail.

The mosaic is a thumbnail atlas - a whole slide in about 1200 pixels - so
zooming it magnifies thumbnails. This fetches the saved frames for whatever the
viewport covers, at the resolution the viewport can show, and must reapply
everything the mosaic did to those tiles or the detail view would not match the
overview it was zoomed out of.

    python tests/test_detail.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import tifffile  # noqa: E402

from synthetic import gaussian_blur  # noqa: E402
from fathomscan.detail import (  # noqa: E402
    DEFAULT_CACHE_BYTES, MIN_CACHE_ENTRIES, DetailRenderer, plan_from_mosaic,
)
from fathomscan.mosaic import Mosaic  # noqa: E402

FAILURES = []


from _timing import timed_check  # noqa: E402  - wall-clock checks: not failed on a CI runner


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


FOV = (2826.24, 2070.0)
COLS, ROWS = 4, 3
STEP_UM = (FOV[0] * 0.78, FOV[1] * 0.78)
POS = [(c * STEP_UM[0], r * STEP_UM[1]) for r in range(ROWS) for c in range(COLS)]

# Full-resolution frames carry fine detail the thumbnail cannot hold.
SRC_W, SRC_H = 512, 384
rng = np.random.default_rng(11)


def frame(seed):
    fine = rng.random((SRC_H, SRC_W)).astype(np.float32)          # single-pixel detail
    coarse = gaussian_blur(np.random.default_rng(seed).random(
        (SRC_H, SRC_W)).astype(np.float32), 12.0)
    img = 4000 + 20000 * coarse + 6000 * fine
    return np.clip(img, 0, 65535).astype(np.uint16)


with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    paths = []
    for i in range(len(POS)):
        p = folder / f"tile{i:03d}_ch385.tif"
        tifffile.imwrite(str(p), frame(100 + i))
        paths.append(str(p))

    m = Mosaic(POS, FOV, ["385"], align=False, flatten=False, blend=False,
               colours={"385": (255, 255, 255)})
    for (x, y), path in zip(POS, paths):
        m.add("385", x, y, m.thumbnail(tifffile.imread(path)), source=path)
    m.auto_levels("385")

    print("== the plan is a snapshot, safe to hand to a worker ==")
    plan = plan_from_mosaic(m)
    check("one entry per placed tile", len(plan.tiles) == len(POS), str(len(plan.tiles)))
    check("each knows where its frame is",
          all(Path(t.source).exists() for t in plan.tiles))
    check("the tile size came along", plan.tile_px == m.tile_px(), str(plan.tile_px))
    check("levels came along",
          abs(plan.channels["385"]["white"] - m.views["385"].white) < 1e-9)
    n_before = len(plan.tiles)
    m.add("385", POS[0][0], POS[0][1], m.thumbnail(tifffile.imread(paths[0])),
          source=paths[0])
    check("and it does not change under the worker's feet",
          len(plan.tiles) == n_before, "the snapshot tracked a later change")

    print("\n== zoomed in, real pixels come back ==")
    r = DetailRenderer()
    plan = plan_from_mosaic(m)
    tw, th = m.tile_px()
    # One quarter of the first tile, rendered far larger than the thumbnail.
    out = r.render(plan, 0, 0, tw / 4, th / 4, 400, 300)
    check("something was drawn", out is not None and out.shape == (300, 400, 3),
          str(None if out is None else out.shape))
    check("frames were read from disk", r.loads >= 1, str(r.loads))

    # The same patch out of the thumbnail, blown up to the same size.
    small = m.planes["385"][:max(1, th // 4), :max(1, tw // 4)]
    ys = np.clip((np.arange(300) * small.shape[0] / 300).astype(int), 0, small.shape[0] - 1)
    xs = np.clip((np.arange(400) * small.shape[1] / 400).astype(int), 0, small.shape[1] - 1)
    upscaled = small[np.ix_(ys, xs)].astype(np.float32)

    def detail_energy(a):
        """How much single-pixel structure there is - what magnifying destroys."""
        a = a.astype(np.float32)
        return float(np.abs(np.diff(a, axis=1)).mean() + np.abs(np.diff(a, axis=0)).mean())

    real = detail_energy(out[:, :, 0])
    fake = detail_energy(upscaled / 257.0)
    print(f"  fine structure: {real:.2f} from the frames, {fake:.2f} from the thumbnail")
    check("the detail view holds far more structure than the magnified thumbnail",
          real > fake * 2.0, f"{real:.2f} vs {fake:.2f}")

    print("\n== it costs the window, not the slide ==")
    import time  # noqa: E402

    r.clear()
    t0 = time.perf_counter()
    r.render(plan, 0, 0, tw / 4, th / 4, 800, 600)
    first = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    r.render(plan, 0, 0, tw / 4, th / 4, 800, 600)
    cached = (time.perf_counter() - t0) * 1000
    print(f"  {first:.0f} ms cold, {cached:.0f} ms from cache")
    timed_check(check, "a cached redraw is quick", cached < 250, f"{cached:.0f} ms")
    check("the cache is used", r.hits > 0, str(r.hits))

    wide = r.render(plan, 0, 0, m.width, m.height, 800, 600)
    check("a whole-slide request still returns", wide is not None)
    check("without letting the frame cache run away",
          r.cached_bytes() <= DEFAULT_CACHE_BYTES,
          f"{r.cached_bytes() / 1e6:.0f} MB held")

    print("\n== only the tiles on screen are read ==")
    r2 = DetailRenderer()
    plan2 = plan_from_mosaic(m)
    r2.render(plan2, 0, 0, tw / 4, th / 4, 300, 200)
    check("a corner reads one or two frames, not all twelve", r2.loads <= 2,
          f"{r2.loads} of {len(POS)}")

    print("\n== the detail matches the overview it was zoomed out of ==")
    m.views["385"].visible = False
    blank = r.render(plan_from_mosaic(m), 0, 0, tw / 4, th / 4, 100, 80)
    check("a hidden channel draws nothing", blank is None or not blank.any(),
          "a hidden channel still appeared")
    m.views["385"].visible = True

    m.views["385"].black, m.views["385"].white = 0.0, 1.0
    flat_levels = r.render(plan_from_mosaic(m), 0, 0, tw / 4, th / 4, 200, 150)
    m.views["385"].black, m.views["385"].white = 0.0, 0.3
    bright = r.render(plan_from_mosaic(m), 0, 0, tw / 4, th / 4, 200, 150)
    check("the display levels are honoured",
          bright.mean() > flat_levels.mean() + 5,
          f"{bright.mean():.1f} vs {flat_levels.mean():.1f}")
    m.auto_levels("385")

    m.set_rotation(4.0)
    turned = r.render(plan_from_mosaic(m), 0, 0, tw / 4, th / 4, 200, 150)
    check("rotation is applied here too", turned is not None
          and not np.array_equal(turned, flat_levels))
    m.set_rotation(0.0)

    print("\n== fractional placements are honoured, not truncated ==")
    # The whole point of carrying left_f: a placement error under one mosaic
    # pixel is a whole cell at full resolution, and rendering from rounded
    # placements doubled cells across every blended overlap.
    frac_plan = plan_from_mosaic(m)
    check("the plan carries float placements",
          all(isinstance(t.left, float) for t in frac_plan.tiles),
          str({type(t.left).__name__ for t in frac_plan.tiles}))
    base = r.render(frac_plan, 0, 0, tw / 2, th / 2, 300, 220)
    frac_plan.tiles[0].left += 0.4
    nudged = r.render(frac_plan, 0, 0, tw / 2, th / 2, 300, 220)
    check("a 0.4 px nudge changes the rendered pixels",
          base is not None and nudged is not None
          and not np.array_equal(base, nudged),
          "a sub-pixel shift was silently rounded away")

    print("\n== unreadable or missing frames degrade quietly ==")
    broken = plan_from_mosaic(m)
    for t in broken.tiles:
        t.source = str(folder / "not-a-file.tif")
    check("a missing frame yields nothing rather than raising",
          r.render(broken, 0, 0, tw / 4, th / 4, 100, 80) is None)

    empty = plan_from_mosaic(m)
    empty.tiles = []
    check("no tiles yields nothing",
          r.render(empty, 0, 0, tw / 4, th / 4, 100, 80) is None)
    check("a degenerate rectangle yields nothing",
          r.render(plan, 10, 10, 10, 10, 100, 80) is None)
    check("a one-pixel output yields nothing",
          r.render(plan, 0, 0, tw, th, 1, 1) is None)

print()
print("== the frame cache, and reading ahead ==")

# The cache used to be capped at eight FRAMES. Eight is fewer than one
# viewport needs once there are three channels, so each render evicted what
# the last one had just read: measured hit rate exactly zero, 126 disk reads
# for a nine-step pan. The cap is now a byte budget.
with tempfile.TemporaryDirectory() as tmp2:
    folder2 = Path(tmp2)
    chans = ["385", "473", "568"]
    m2 = Mosaic(POS, FOV, chans, align=False, flatten=False, blend=False)
    for i, (x, y) in enumerate(POS):
        for c in chans:
            img = frame(300 + i * 7 + len(c))
            fp = folder2 / f"t{i:03d}_ch{c}.tif"
            tifffile.imwrite(str(fp), img)
            m2.add(c, x, y, m2.thumbnail(img), source=str(fp))
    for c in chans:
        m2.auto_levels(c)
    plan2 = plan_from_mosaic(m2)
    tw2, th2 = plan2.tile_px

    check("the default budget is bytes, not a handful of frames",
          DEFAULT_CACHE_BYTES >= 128 * 1024 * 1024, str(DEFAULT_CACHE_BYTES))

    # A pan must reuse what the previous step read.
    r2 = DetailRenderer()
    for x0 in np.linspace(0, tw2 * 2.0, 9):
        r2.render(plan2, x0, 0, x0 + tw2 * 0.9, th2 * 0.9, 700, 520)
    rate = r2.hits / max(1, r2.loads + r2.hits)
    check("a pan reuses frames instead of re-reading them",
          rate > 0.5, f"hit rate {rate:.0%} ({r2.loads} loads, {r2.hits} hits)")

    # The budget must actually bound memory.
    small = DetailRenderer(cache_bytes=1)
    for x0 in np.linspace(0, tw2 * 2.0, 5):
        small.render(plan2, x0, 0, x0 + tw2 * 0.9, th2 * 0.9, 400, 300)
    check("a tiny budget keeps the cache small",
          len(small._cache) <= MIN_CACHE_ENTRIES, str(len(small._cache)))
    check("but never empties it, or a render would evict its own frames",
          len(small._cache) >= 1, str(len(small._cache)))

    # Prefetch: it must load frames the view does NOT yet cover, and must not
    # throw out the ones it does.
    r3 = DetailRenderer()
    r3.render(plan2, 0, 0, tw2 * 0.9, th2 * 0.9, 700, 520)
    in_view = set(r3._cache)
    before = r3.loads
    got = r3.prefetch(plan2, -tw2, -th2, tw2 * 2.5, th2 * 2.5)
    check("prefetch reads frames ahead of the view", got > 0, str(got))
    check("and they are ones the view did not already have",
          len(set(r3._cache) - in_view) == got, f"{len(set(r3._cache) - in_view)} vs {got}")
    check("without discarding what is on screen",
          in_view <= set(r3._cache), "a visible frame was evicted")
    check("it is bounded", r3.prefetch(plan2, -tw2 * 9, -th2 * 9,
                                       tw2 * 9, th2 * 9, limit=3) <= 3)

    # Once the whole area has been read ahead, there is nothing left to do -
    # it must not keep re-reading what it already holds.
    for _ in range(20):
        if r3.prefetch(plan2, -tw2, -th2, tw2 * 2.5, th2 * 2.5) == 0:
            break
    again = r3.prefetch(plan2, -tw2, -th2, tw2 * 2.5, th2 * 2.5)
    check("and once read ahead, it stops re-reading", again == 0, str(again))
    check("prefetch on an empty plan does nothing",
          DetailRenderer().prefetch(plan_from_mosaic(Mosaic(POS, FOV, ["385"])),
                                    0, 0, 10, 10) == 0)

print()
print("== windowed reads out of a big stitched image ==")

# gather() reads scattered rows out of a multi-gigabyte file. It used to open
# the file once PER ROW, which was half the cost of a zoomed-out fetch (79 ms
# for 750 rows, 40 ms of it re-opening). One open per gather is 3.2x faster -
# but only correct if it still reads the same pixels and still lets go of the
# file, which on Windows is what allows the user to move or delete it.
from fathomscan.detail import _ContiguousTiff  # noqa: E402

with tempfile.TemporaryDirectory() as td:
    big_path = Path(td) / "stitched.tif"
    H, W = 700, 900
    source = np.random.default_rng(3).integers(0, 65000, (H, W), dtype=np.uint16)
    tifffile.imwrite(str(big_path), source, photometric="minisblack", compression=None)
    ct = _ContiguousTiff(str(big_path))

    cases = {
        "consecutive rows": (np.arange(100, 400), np.arange(0, 600)),
        "every 7th row": (np.arange(0, H, 7), np.arange(5, 800, 3)),
        "every 40th row": (np.arange(2, H, 40), np.arange(0, W)),
        "rows repeated": (np.repeat(np.arange(10, 60, 9), 3), np.arange(0, 50)),
        "rows out of order": (np.array([600, 12, 350, 12, H - 1]), np.arange(0, 40)),
        "one row": (np.array([H // 2]), np.arange(0, W)),
        "no rows": (np.array([], dtype=int), np.arange(0, 10)),
        "no columns": (np.arange(0, 20), np.array([], dtype=int)),
    }
    for name, (sy, sx) in cases.items():
        got = ct.gather(sy, sx)
        want = source[np.ix_(sy, sx)]
        check(f"gather reads the right pixels - {name}",
              got.shape == want.shape and np.array_equal(got, want),
              f"{got.shape} vs {want.shape}")

    # The invariant the one-open-per-gather change could have broken. On
    # Windows a file with a live handle cannot be renamed; if gather leaked
    # one, this raises instead of passing.
    moved = big_path.with_name("moved.tif")
    try:
        big_path.rename(moved)
        released = True
        moved.rename(big_path)
    except OSError as exc:
        released = False
        print(f"        {exc}")
    check("and the file is not left open afterwards", released)

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All detail rendering checks passed.")
