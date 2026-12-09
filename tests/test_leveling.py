"""Global per-tile brightness leveling (Mosaic.level_gains).

The lattice in stitched output is mostly per-tile brightness drift - the
385 LED brightened 30% over one 50 s scan - stepping 3-6% at every seam.
level_gains solves the drift jointly from every overlap, with the mean
anchored, so it flattens without a canvas feedback loop (the flaw that got
the sequential matcher parked at GAIN_BOUNDS=(1,1)). Since 8 Oct 2026 the
gains are a smooth curve over capture order, and what is the same at every
seam - the bleach of a second exposure, a lamp reference a little off from
one frame edge to the other - is solved alongside and left as a seam step
instead of becoming a ramp over the slide.

    python tests/test_leveling.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

import numpy as np  # noqa: E402

from fathomscan.detail import plan_from_mosaic  # noqa: E402
from fathomscan.mosaic import Mosaic  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


rng = np.random.default_rng(20260826)
FOV = (1000.0, 750.0)


def textured(h, w):
    """Smooth structured tissue, bright enough to clear the lit-pixel gate."""
    base = rng.random((h // 4, w // 4)).astype(np.float32)
    big = np.kron(base, np.ones((4, 4), np.float32))[:h, :w]
    return 6000 + 20000 * big


def build(gains_by_tile, cols=4, rows=3, overlap=0.25, serpentine=False,
          bleach=1.0, edge_y=0.0):
    """A mosaic whose tiles all view ONE scene, each scaled by its gain.

    gains_by_tile is in capture order. serpentine: every other row right to
    left. bleach: what a tile reads where an earlier tile already exposed
    the tissue. edge_y: a lamp reference that leaves the frame's bottom edge
    this much brighter than its top (linear over the frame)."""
    m = Mosaic(positions=[(c * FOV[0] * (1 - overlap), r * FOV[1] * (1 - overlap))
                          for r in range(rows) for c in range(cols)],
               fov_um=FOV, channels=["385"], align=False, flatten=False,
               blend=True, flip_x=False, flip_y=False)
    tp = m.tile_px()
    step_x = int(round(tp[0] * (1 - overlap)))
    step_y = int(round(tp[1] * (1 - overlap)))
    scene = textured(tp[1] + step_y * (rows - 1), tp[0] + step_x * (cols - 1))
    exposed = np.zeros(scene.shape, bool)
    k = 0
    for r in range(rows):
        for c in (range(cols - 1, -1, -1) if serpentine and r % 2 else range(cols)):
            sl = (slice(r * step_y, r * step_y + tp[1]),
                  slice(c * step_x, c * step_x + tp[0]))
            h = scene[sl].shape[0]
            ramp = (1.0 + edge_y * (np.arange(h, dtype=np.float32) / (h - 1) - 0.5))[:, None]
            view = scene[sl] * np.where(exposed[sl], bleach, 1.0) * ramp
            exposed[sl] = True
            g = gains_by_tile[k]
            tile = np.clip(view * g, 0, 65535).astype(np.uint16)
            m.add("385", c * FOV[0] * (1 - overlap), r * FOV[1] * (1 - overlap),
                  tile, source=f"tile_{k}")
            k += 1
    m.flush()
    return m


print("== a 30% brightness ramp is recovered and taken back out ==")
true = np.linspace(0.85, 1.15, 12)
m = build(true)
stats = m.level_gains()
check("all twelve tiles solved", stats["applied"] == 12, str(stats))
check("the result is remembered for the scan-done flow (last_level)",
      m.last_level is stats or m.last_level == stats, str(m.last_level)[:80])
solved = np.array([m._solved_gains[("385", f"tile_{k}")] for k in range(12)])
# the solve should CANCEL the injected gain: solved ~ 1/true up to one scale
resid = solved * true / float(np.mean(solved * true))
check("gains cancel the injected ramp to under 1%",
      float(np.abs(resid - 1).max()) < 0.01,
      f"worst {float(np.abs(resid - 1).max()):.4f}")
check("the solve is anchored, not drifting the whole image",
      abs(float(np.mean(np.log(solved)))) < 0.01, str(float(np.mean(solved))))

print("\n== a drift-free mosaic is left alone ==")
m2 = build(np.ones(12))
m2.level_gains()
flat = np.array([m2._solved_gains[("385", f"tile_{k}")] for k in range(12)])
check("gains stay within 1% of unity", float(np.abs(flat - 1).max()) < 0.01,
      f"worst {float(np.abs(flat - 1).max()):.4f}")

print("\n== the solved gains reach the renderer and survive a repaint ==")
plan = plan_from_mosaic(m, only_visible=False)
by_src = {t.source: t.gain for t in plan.tiles}
check("plan tiles carry the solved gains",
      all(abs(by_src[f"tile_{k}"] - solved[k]) < 1e-6 for k in range(12)))
m._repaint()
again = np.array([e["gain"] for e in m._placed])
check("a repaint lays tiles down at the solved gains, not fresh ones",
      float(np.abs(np.sort(again) - np.sort(solved)).max()) < 1e-6)

print("\n== an absurd tile is not drift: left alone, and bends nothing ==")
wild = np.ones(12)
wild[5] = 3.0                       # a 3x tile is not drift - clipping or a bad flat
m3 = build(wild)
st3 = m3.level_gains()
g3 = np.array([m3._solved_gains[("385", f"tile_{k}")] for k in range(12)])
check("no tile is scaled by more than 1% for it", float(np.abs(g3 - 1).max()) < 0.01,
      str(g3.round(3)))
check("nothing is at the clamp", st3["channels"]["385"]["clipped"] == 0, str(st3))

print("\n== constant seam steps stay steps, they do not become a ramp ==")
# 10x, section 11, 8 Oct 2026: the second exposure of an overlap reads
# 0.6-1.7% dimmer (bleach) and the 473 reference left ~2% across the frame
# in Y; leveling per tile turned that into gains 0.88 -> 1.15 over 11 rows.
m5 = build(np.ones(20), cols=5, rows=4, serpentine=True, bleach=0.985, edge_y=0.02)
st5 = m5.level_gains()
g5 = np.array([m5._solved_gains[("385", f"tile_{k}")] for k in range(20)])
check("gains stay within 1% of unity", float(np.abs(g5 - 1).max()) < 0.01,
      str(g5.round(3)))
check("so the streamed stitch is not stale (spread under 2%)",
      st5["channels"]["385"]["spread"] < 1.02, str(st5["channels"]["385"]["spread"]))
bias = st5["channels"]["385"]["seam_bias"]
check("the bleach is found as a later-field step",
      abs(bias["later"] - np.log(0.985)) < 0.004, str(bias))
# a 25% overlap pairs each row of the later frame's top with the earlier
# frame's row 3/4 of a frame lower: 1 - 0.75 * 2% between them
check("the lamp reference's edge as an above/below step",
      abs(bias["y"] - np.log(1 - 0.75 * 0.02)) < 0.004, str(bias))

print("\n== drift under those steps is still taken out ==")
drift = np.linspace(0.85, 1.15, 20)  # in capture order
m6 = build(drift, cols=5, rows=4, serpentine=True, bleach=0.985, edge_y=0.02)
m6.level_gains()
g6 = np.array([m6._solved_gains[("385", f"tile_{k}")] for k in range(20)])
r6 = g6 * drift / float(np.mean(g6 * drift))
check("gains cancel the drift to under 1%", float(np.abs(r6 - 1).max()) < 0.01,
      f"worst {float(np.abs(r6 - 1).max()):.4f}")

print("\n== seams one way only: drift cannot be told apart, gains left alone ==")
# a whole slide's thin Y overlap gives the preview no above/below seams
m7 = build(np.linspace(0.9, 1.1, 6), cols=6, rows=1, bleach=0.985)
st7 = m7.level_gains()
check("no gains are solved from side-by-side seams alone",
      "385" not in st7["channels"] and not m7._solved_gains, str(st7))

print("\n== finalise runs the solve on a blended mosaic ==")
m4 = build(np.linspace(0.9, 1.1, 12))
m4.finalise()
g4 = np.array([m4._solved_gains.get(("385", f"tile_{k}"), 1.0) for k in range(12)])
check("finalise leveled the tiles", float(g4.max() - g4.min()) > 0.05,
      str(g4.round(3)))

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All leveling checks passed.")
