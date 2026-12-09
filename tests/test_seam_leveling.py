"""Each field's brightness leveled per channel from its seams, while the scan runs (22 Oct 2026).

Neighboring fields read the same tissue 3-4% apart (sd) on every channel of a four-slide run - the lamps'
pulse-to-pulse output - and whole-slide leveling never saw it (Mosaic.level_gains works on the preview, whose
overlaps across a slide holder are 3 px). Pinned here:

1. solve_gains recovers known field gains from noisy seams with a constant step per seam direction (and does not
   turn the step into a ramp), holds frozen fields, drops a bad seam, and pulls a field with no seams to 1;
2. held row by row, as a gate freezes them, an error in the step across rows does not pile up into a slide-long
   ramp (each row's mean gain held at 1);
3. measure_levels reads a known brightness ratio off two raw frames through the lamp profile and the dark;
4. a gate with Registration(gains=...) freezes gains with the offsets and hands its tiles to the writer scaled by
   them, and puts each seam's leftover on the field warps for that channel only;
5. a lamp that changes between rows in one channel (4 Nov 2026) is found from the rows' seams against the other
   channels', and those rows' gains undo it - not the row steps every channel shares - in a gate row by row too.

    python tests/test_seam_leveling.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

import numpy as np  # noqa: E402
import tifffile  # noqa: E402

from fathomscan.detail import DetailRenderer, TilePlacement  # noqa: E402
from fathomscan.seamwarp import GAIN_LIMIT, SeamWarpStore, lamp_steps, measure_levels, solve_gains  # noqa: E402
from fathomscan.stream import BandGate, Registration  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


rng = np.random.default_rng(22)
ROWS, COLS = 12, 6
fid = {(r, c): f"r{r:03d}_c{c:03d}" for r in range(ROWS) for c in range(COLS)}
true = {f: float(rng.normal(0, 0.035)) for f in fid.values()}
STEP = {"x": 0.035, "y": -0.02}


def seams(noise=0.006, bad=None):
    out = {}
    for (r, c), a in fid.items():
        for (r2, c2), kind in (((r, c + 1), "x"), ((r + 1, c), "y")):
            if (r2, c2) in fid:
                b = fid[(r2, c2)]
                # log(level_a / level_b): b's rendering is a's times exp(true_b - true_a) - the gain undoes it
                out[(a, b, kind)] = (true[a] - true[b]) + STEP[kind] + float(rng.normal(0, noise))
    if bad:
        out[bad] += 0.3
    return out


print("== the whole slide at once ==")
lv = seams(bad=("r005_c002", "r005_c003", "x"))
g, st = solve_gains(lv)
err = np.array([g[f] - (-true[f] + np.mean(list(true.values()))) for f in true])
err -= err.mean()
check("gains recovered: under 0.7% sd, 2% at worst (the bad seam dropped)",
      err.std() < 0.007 and np.abs(err).max() < 0.02, f"sd {err.std():.4f} max {np.abs(err).max():.4f}")
check("the constant steps found, not made a ramp", abs(st["x"] - STEP["x"]) < 0.005 and abs(st["y"] - STEP["y"]) < 0.005, str(st))
g2, _ = solve_gains(lv, frozen={"r000_c000": 0.1})
check("a frozen field is held", "r000_c000" not in g2)
g3, _ = solve_gains({**lv}, fields=set(true) | {"lonely"})
check("a field with no seams is not solved for (keeps 1)", "lonely" not in g3)

print("\n== row by row, as a gate freezes them ==")
rows = {f: r for (r, _c), f in fid.items()}


def row_by_row(levels, use_rows):
    frozen = {}
    for r in range(ROWS):
        known = {f for f, rr in rows.items() if rr <= r + 1}        # one row ahead has arrived
        lv_ = {k: v for k, v in levels.items() if k[0] in known and k[1] in known}
        g_, _ = solve_gains(lv_, frozen=frozen, fields=known, rows=rows if use_rows else None)
        for f, rr in rows.items():
            if rr <= r and f not in frozen:
                frozen[f] = g_.get(f, 0.0)
    return frozen


lv = seams(noise=0.012)
for use_rows, label in ((False, "free"), (True, "rows held")):
    fz = row_by_row(lv, use_rows)
    by_row = [np.mean([fz[f] for f, rr in rows.items() if rr == r]) for r in range(ROWS)]
    print(f"     {label}: row means {' '.join(f'{100 * v:+.1f}' for v in by_row)}")
    if use_rows:
        check("each row's mean gain held near 1: no ramp (free, the same seams drift ~9%)",
              max(abs(v) for v in by_row) < 0.025, str(by_row))
        within = np.array([fz[f] + true[f] - np.mean([true[h] for h, q in rows.items() if q == rows[f]])
                           for f in fz])
        check("the fields of a row still leveled against each other (under 1.5% sd)",
              within.std() < 0.015, f"{within.std():.4f}")

print("\n== a brightness ratio off two raw frames ==")
tmp = Path(tempfile.mkdtemp())
fh, fw = 120, 160
prof = np.clip(1.0 - 0.4 * ((np.mgrid[0:fh, 0:fw][1] / fw - 0.5) ** 2 * 4), 0.3, 1.0).astype(np.float32)
dark = np.full((fh, fw), 100.0, np.float32)
scene = 2000 + 3000 * rng.random((fh, fw * 2)).astype(np.float32)
scene[:40] = 150.0                              # glass along the top: the frames' glass level
step_px = 80                                    # b's frame starts 80 px right of a's: an 80-px overlap
for name, x0, gain in (("a", 0, 1.0), ("b", step_px, 1.08)):
    frame = scene[:, x0:x0 + fw] * prof * gain + dark
    tifffile.imwrite(str(tmp / f"r000_c00{0 if name == 'a' else 1}_ch473.tif"), frame.astype(np.uint16))
tw, th = 40.0, 30.0                             # tile in mosaic px: 4 frame px each
a = TilePlacement(channel="473", source=str(tmp / "r000_c000_ch473.tif"), left=0.0, top=0.0, tile_w=40, tile_h=30)
b = TilePlacement(channel="473", source=str(tmp / "r000_c001_ch473.tif"), left=step_px / 4.0, top=0.0, tile_w=40, tile_h=30)
got = measure_levels(DetailRenderer(), {"473": (a, b)}, 0.0, (tw, th), profiles={"473": prof},
                     darks={"473": dark})
check("b read 8% brighter than a", "473" in got and abs(got["473"] - np.log(1 / 1.08)) < 0.005, str(got))

print("\n== the gate freezes gains and hands them to the writer ==")
store = SeamWarpStore()
planned = [(c * 30.0, r * 20.0) for r in range(3) for c in range(3)]
gate = BandGate(planned, (40.0, 30.0), n_channels=1, store=store,
                register=Registration(floor_px=0.1, max_px=5.0, measured=None, gains=("473",)))
names = {i: f"r{i // 3:03d}_c{i % 3:03d}" for i in range(9)}
for i, (l, t) in enumerate(planned):
    gate.arrived(i, TilePlacement(channel="473", source=str(tmp / f"{names[i]}_ch473.tif"), left=l, top=t,
                                  tile_w=40, tile_h=30))
for i in range(9):
    r, c = divmod(i, 3)
    if c < 2:
        store.put_levels((names[i], names[i + 1], "x"), {"473": 0.05 if i == 4 else 0.0})
    if r < 2:
        store.put_levels((names[i], names[i + 3], "y"), {"473": 0.0})
gate.close()
gate.final_offsets()
tl = {Path(t.source).stem[:9]: t.gain for t in gate.tiles()}
check("gains frozen for every field", len(gate.gains().get("473", {})) == 9, str(gate.gains()))
check("the field right of the bright seam rendered brighter",
      tl["r001_c002"] > tl["r001_c001"], str(tl))
wp = gate.warps()
check("the seam's leftover sits on 473's field warps only",
      any("473" in fw.channel_levels for fw in wp.values())
      and all(set(fw.channel_levels) <= {"473"} for fw in wp.values()))

print("\n== a lamp that changes between rows ==")
LR, LC = 14, 6
lf = {(r, c): f"r{r:03d}_c{c:03d}" for r in range(LR) for c in range(LC)}
lrows = {f: r for (r, _c), f in lf.items()}
common = {r: float(rng.normal(0, 0.05)) for r in range(LR)}     # what every channel's rows share: not a lamp
lamp = {r: (0.15 if r >= 6 else 0.0) - (0.10 if r == 9 else 0.0) for r in range(LR)}   # 568 down from row 6


def lamp_seams(ch):
    out = {}
    for (r, c), a in lf.items():
        if (r, c + 1) in lf:
            out[(a, lf[(r, c + 1)], "x")] = float(rng.normal(0, 0.01))
        if (r + 1, c) in lf:
            step = common[r + 1] - common[r] + (lamp[r + 1] - lamp[r] if ch == "568" else 0.0)
            out[(a, lf[(r + 1, c)], "y")] = step + 0.01 + float(rng.normal(0, 0.012))
    return out


lv3 = {c: lamp_seams(c) for c in ("385", "473", "568")}
tg, ev = lamp_steps(lv3, lrows)
check("the lamp's steps found in 568 only: down at row 6, up for row 9, down again at 10",
      [(c, r) for c, r, _s in ev] == [("568", 6), ("568", 9), ("568", 10)], str(ev))
check("568's rows carry it (within 2.5%), the other channels' none",
      all(abs(tg["568"][r] - lamp[r]) < 0.025 for r in range(LR))
      and all(abs(v) < 1e-9 for c in ("385", "473") for v in tg[c].values()),
      str({r: round(v, 3) for r, v in tg["568"].items()}))
lv_same = {c: {k: (v if k[2] == "x" else v - (lamp[lrows[k[1]]] - lamp[lrows[k[0]]] if c == "568" else 0.0))
               for k, v in lv3[c].items()} for c in lv3}
_tg, ev0 = lamp_steps(lv_same, lrows)
check("row steps every channel shares are not a lamp", ev0 == [], str(ev0))
check("fewer than three channels: no lamp read", lamp_steps({c: lv3[c] for c in ("473", "568")}, lrows)[1] == [])
tg_early, _ = lamp_steps({c: {k: v for k, v in lv3[c].items() if lrows[k[0]] < 7 and lrows[k[1]] < 7}
                          for c in lv3}, lrows)
check("a row's target does not change as later rows come in",
      all(abs(tg_early["568"][r] - tg["568"][r]) < 1e-12 for r in range(7)))
g_l, _ = solve_gains(lv3["568"], rows=lrows, row_targets=tg["568"])
g_0, _ = solve_gains(lv3["568"], rows=lrows)
g_g, _ = solve_gains(lv3["473"], rows=lrows, row_targets=tg["473"])
row_mean = lambda g, r: float(np.mean([g[lf[(r, c)]] for c in range(LC)]))   # noqa: E731
# against 473 solved the same way, which cancels what the rows share in every channel
lamp_left = lambda g, r: row_mean(g, r) - row_mean(g_g, r) - lamp[r]          # noqa: E731
check("with the targets each row's gains undo its lamp (rows within 2.5% of 473's)",
      all(abs(lamp_left(g_l, r)) < 0.025 for r in range(LR)), str([round(lamp_left(g_l, r), 3) for r in range(LR)]))
check("without them a row is held near 1, most of the lamp left in",
      abs(lamp_left(g_0, 8)) > 0.08, f"{lamp_left(g_0, 8):.3f}")
g_hi, _ = solve_gains(lv3["568"], rows=lrows, row_targets={r: 0.35 for r in range(LR)})
check("a row's gains are bounded around its target, not around 1",
      max(g_hi.values()) > GAIN_LIMIT and all(abs(v - 0.35) <= GAIN_LIMIT + 1e-9 for v in g_hi.values()))

store2 = SeamWarpStore()
order = sorted(lf.values(), key=lambda f: (lrows[f], int(f[6:9]) if lrows[f] % 2 == 0 else -int(f[6:9])))
gate2 = BandGate([(int(f[6:9]) * 30.0, lrows[f] * 20.0) for f in order], (40.0, 30.0), n_channels=3, store=store2,
                 register=Registration(floor_px=0.1, max_px=5.0, measured=None, gains=("385", "473", "568")))
for i, f in enumerate(order):
    for c in ("385", "473", "568"):
        gate2.arrived(i, TilePlacement(channel=c, source=str(tmp / f"{f}_ch{c}.tif"), left=int(f[6:9]) * 30.0,
                                       top=lrows[f] * 20.0, tile_w=40, tile_h=30))
for k in lv3["568"]:
    store2.put_levels(k, {c: lv3[c][k] for c in lv3})
gate2.close()
gate2.final_offsets()
check("the gate reports the lamp's steps", [(c, r) for c, r, _s in gate2.lamp_events] == [(c, r) for c, r, _s in ev],
      str(gate2.lamp_events))
gl = {f: np.log(x) for f, x in gate2.gains()["568"].items()}
gg = {f: np.log(x) for f, x in gate2.gains()["473"].items()}
left = [row_mean(gl, r) - row_mean(gg, r) - lamp[r] for r in range(LR)]
check("and levels 568's rows by them, row by row as a scan goes (within 3% of 473's)",
      all(abs(x) < 0.03 for x in left), str([round(x, 3) for x in left]))

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)}")
    for f in FAILURES:
        print("  -", f)
    sys.exit(1)
print("All seam-leveling checks passed.")
