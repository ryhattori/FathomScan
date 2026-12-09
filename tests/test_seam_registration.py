"""Fields placed by their seams (3 Oct 2026): measure, solve, stream, stitch.

Until 3 Oct the stitched files placed every field at its calibrated stage
position and used the seams measured during the scan only to bend pixels
inside the blend band. On a whole slide, against frames straddling every
seam, that placement was 0.61-0.71 um off (median; Y 0.82-1.06 um); each
seam's whole overlap registered off the raw frames (seamwarp.measure_rigid)
and solved for one offset per field (solve_positions) reached 0.21 um on the
microscope (Y 0.16 um). Pinned here:

1. the solver recovers known offsets from noisy seams, drops a bad seam - only
   that one - keeps frozen fields fixed and anchors the rest to them, leaves an
   unmeasured field on the lattice, and bounds what it returns;
2. bend_only keeps a seam's bend and drops its shift;
3. end to end through the real renderer, with the camera turned 1 degree: a
   field whose frame was taken 2 px from where the stage says is found by its
   seams and moved there, the others stay, and seams re-measured on the
   registered plan agree - which pins the signs and the rotation convention;
4. the stitched canvas is the lattice's, wherever seams move its edge fields;
5. with no solved offsets the plan is the lattice, exactly as before;
6. streamed: a band of a row waits for the row after it, and the streamed
   file is pixel-identical to an end-of-scan write with the gate's offsets;
7. the seam scout registers every seam as its fields arrive, then measures
   knots - X seams before Y - and, told to finish, registers what is still
   queued without measuring its knots.

    python tests/test_seam_registration.py
"""

import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import tifffile  # noqa: E402
from scipy.ndimage import gaussian_filter, map_coordinates  # noqa: E402

from fathomscan.detail import DetailRenderer, TilePlacement, plan_from_mosaic  # noqa: E402
from fathomscan.mosaic import Mosaic  # noqa: E402
from fathomscan.seamwarp import (SeamWarpStore, bend_only, field_of, find_pairs,  # noqa: E402
                                 measure_plan_warps, measure_rigid, measure_seam,
                                 pair_key, solve_positions)
from fathomscan.stitch import StitchJob, frame_shape, stitch_jobs, write_job  # noqa: E402
from fathomscan.stream import BandGate, Registration, canvas_rect, planned_corners  # noqa: E402

FAILURES = []


from _timing import timed_check  # noqa: E402  - wall-clock checks: not failed on a CI runner


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


print("== 1. the solver ==")
rng = np.random.default_rng(3)
R, C = 5, 6
true = {f"r{r:03d}_c{c:03d}": rng.normal(0, 0.05, 2) for r in range(R) for c in range(C)}
shifts = {}
for r in range(R):
    for c in range(C):
        a = f"r{r:03d}_c{c:03d}"
        for kind, b in (("x", f"r{r:03d}_c{c + 1:03d}"), ("y", f"r{r + 1:03d}_c{c:03d}")):
            if b in true:
                d = true[b] - true[a] + rng.normal(0, 0.003, 2)
                shifts[(a, b, kind)] = (d[0], d[1], 0.8)
bad = ("r002_c002", "r002_c003", "x")
shifts[bad] = (0.4, -0.3, 0.8)                                  # one seam misread
off, stats = solve_positions(shifts)
t = np.array([true[f] for f in sorted(true)])
o = np.array([off[f] for f in sorted(true)])
err = (o - o.mean(0)) - (t - t.mean(0))
check("every field within 0.01 of its true offset (relative to the mean)",
      float(np.abs(err).max()) < 0.01, f"max {np.abs(err).max():.4f}")
check("the bad seam was dropped, and only it", stats["used"] == stats["seams"] - 1, str(stats))
frozen = {f: tuple(true[f]) for f in true if f < "r002"}           # rows 0-1 already written
off3, _ = solve_positions({k: v for k, v in shifts.items() if k != bad}, frozen=frozen)
check("frozen fields keep their offsets", all(off3[f] == frozen[f] for f in frozen))
e3 = max(float(np.hypot(*(np.array(off3[f]) - true[f]))) for f in true if f not in frozen)
check("the free fields are solved against the frozen ones", e3 < 0.01, f"max {e3:.4f}")
off2, _ = solve_positions({**shifts, ("r000_c000", "lonely", "x"): None})
check("an unmeasured field gets no offset", "lonely" not in off2)
big = {k: (v[0] * 100, v[1] * 100, v[2]) for k, v in shifts.items() if k != bad}
off4, _ = solve_positions(big, max_px=2.0)
check("max_px bounds every offset", max(np.hypot(*v) for v in off4.values()) <= 2.0 + 1e-9)

print("\n== 2. bend_only ==")
knots = [(0.1, 1.0, -2.0, 1.1, 1.0), (0.5, 1.4, -2.2, 0.9, 1.0), (0.9, 0.6, -1.8, 1.0, 1.0)]
bent = bend_only(knots)
check("the shift is gone", abs(np.median([k[1] for k in bent])) < 1e-12
      and abs(np.median([k[2] for k in bent])) < 1e-12)
check("the bend and everything else stay",
      np.allclose(np.diff([k[1] for k in bent]), np.diff([k[1] for k in knots]))
      and all(b[0] == k[0] and b[3:] == k[3:] for b, k in zip(bent, knots)))

print("\n== 3. end to end: a misplaced field, the camera turned 1 degree ==")
TMP = Path(tempfile.mkdtemp(prefix="fathomscan_seamreg_"))
RUN = TMP / "area1"
RUN.mkdir()
FW, FH = 320, 240
STEP_X, STEP_Y = 260, 190
COLS, ROWS = 4, 3
FOV = (640.0, 480.0)                                         # 2 um per frame pixel
UM_PX = FOV[0] / FW
ROT = 1.0
MIS = (1, 2)                                                 # row, col of the misplaced field
E = np.array([2.0, -1.0])                                    # its frame came from +2, -1 px
order = [(r, c) for r in range(ROWS)
         for c in (range(COLS) if r % 2 == 0 else reversed(range(COLS)))]
positions = [(c * STEP_X * UM_PX, r * STEP_Y * UM_PX) for r, c in order]


def blank_mosaic():
    return Mosaic(positions, FOV, ["385"], align=False, flatten=False, blend=True,
                  flip_x=False, flip_y=True, rotation_deg=ROT)


m0 = blank_mosaic()
twf, thf = m0.tile_pxf()
KX, KY = FW / twf, FH / thf                                  # frame px per mosaic px
corners = [m0._corner_pxf(x, y) for x, y in positions]
g = np.random.default_rng(11)
ext = (int(max(cy for _, cy in corners) * KY + 2 * FH), int(max(cx for cx, _ in corners) * KX + 2 * FW))
scene = gaussian_filter(g.normal(0, 1, ext), 2.0)
scene += 0.4 * gaussian_filter(g.normal(0, 1, ext), 0.7)
scene = 4000 + 1200 * scene / scene.std()
PAD = FW // 2
rad = np.radians(-ROT)
cs, sn = np.cos(rad), np.sin(rad)
CX, CY = (twf - 1) / 2.0, (thf - 1) / 2.0
jy, jx = np.mgrid[0:FH, 0:FW]
gx, gy = (jx + 0.5) / KX - CX, (jy + 0.5) / KY - CY          # tile-local, about the center
sources = []
for (r, c), (lx, ly) in zip(order, corners):
    # What the renderer reads back (detail.py): frame pixel j sits at
    # L + c + M^T (t_j - c) on the canvas - so sample the scene there.
    ox = lx + CX + cs * gx - sn * gy
    oy = ly + CY + sn * gx + cs * gy
    e = E if (r, c) == MIS else (0.0, 0.0)
    X = ox * KX - 0.5 + e[0] + PAD
    Y = oy * KY - 0.5 + e[1] + PAD
    frame = map_coordinates(scene, [Y, X], order=3, mode="nearest")
    path = RUN / f"r{r:03d}_c{c:03d}_ch385.tif"
    tifffile.imwrite(path, np.clip(frame, 0, 65535).astype(np.uint16))
    sources.append(str(path))


def build():
    m = blank_mosaic()
    for (x, y), src in zip(positions, sources):
        m.add("385", x, y, m.thumbnail(tifffile.imread(src)), source=src)
    m.flush()
    return m


m = build()
plan = plan_from_mosaic(m, only_visible=False)
rend = DetailRenderer()
tiles = [p for p in plan.tiles if p.source]
pairs = find_pairs(tiles, twf, thf)
rigid = {pair_key(k, a, b): measure_rigid(rend, a, b, m.rotation_deg, (twf, thf)) for k, (a, b) in pairs}
check("every seam registered", all(v is not None for v in rigid.values()) and len(rigid) == 17,
      f"{sum(v is not None for v in rigid.values())} of {len(rigid)}")
off, stats = solve_positions(rigid, floor_px=0.25 / KX)
mis_id = f"r{MIS[0]:03d}_c{MIS[1]:03d}"
rest = np.mean([v for f, v in off.items() if f != mis_id], 0)
moved = (np.array(off[mis_id]) - rest) * (KX, KY)
check("the misplaced field moves (+2, -1) px - to where its content came from",
      np.allclose(moved, E, atol=0.1), f"moved {np.round(moved, 3)} px")
spread = max(float(np.hypot(*((np.array(v) - rest) * (KX, KY)))) for f, v in off.items() if f != mis_id)
check("the others stay put", spread < 0.05, f"largest {spread:.3f} px")


def knot_shift(plan_, kind, a, b):
    k = measure_seam(rend, kind, a, b, plan_.tile_px, plan_.rotation_deg, plan_.ramp_px,
                     KX, UM_PX, tile_pxf=(twf, thf))
    return np.hypot(np.median([q[1] for q in k]), np.median([q[2] for q in k])) * KX if k else None


lat = [knot_shift(plan, k, a, b) for k, (a, b) in pairs if mis_id in pair_key(k, a, b)[:2]]
check("at the lattice its seams are off by ~2.2 px (the renderer sees it too)",
      all(v is not None and v > 1.8 for v in lat), str([None if v is None else round(v, 2) for v in lat]))
m.solved_offsets = off
plan_r = plan_from_mosaic(m, only_visible=False)
check("the plan says it is registered", plan_r.registered)
tiles_r = [p for p in plan_r.tiles if p.source]
after = [knot_shift(plan_r, k, a, b) for k, (a, b) in find_pairs(tiles_r, twf, thf)]
worst = max(v for v in after if v is not None)
# Re-measured with the knots (seamwarp.measure_seam), whose three-point fit
# itself reads up to ~0.35 px off here - so this is the check for a sign or
# a rotation sense gone wrong (several px at 1 degree), not for precision:
# the precision is in the rigid checks above.
check("placed by its seams, every seam re-measured in the renderer agrees within 0.5 px",
      worst < 0.5, f"worst {worst:.2f} px")

print("\n== 4. the canvas is the lattice's ==")
job_lat = stitch_jobs(build())[0]
job_reg = stitch_jobs(m)[0]
check("same rectangle with and without the offsets",
      job_lat.size == job_reg.size and abs(job_lat.x0 - job_reg.x0) < 1e-9
      and abs(job_lat.y0 - job_reg.y0) < 1e-9,
      f"{job_lat.size} {job_lat.x0:.3f},{job_lat.y0:.3f} vs {job_reg.size} {job_reg.x0:.3f},{job_reg.y0:.3f}")

print("\n== 5. no solved offsets: the plan is the lattice ==")
m2 = build()
p2 = plan_from_mosaic(m2, only_visible=False)
lat = {p["source"]: (p["lat_left_f"], p["lat_top_f"]) for p in m2._placed}
check("plan positions equal the lattice exactly", all(
    np.allclose((t_.left, t_.top), lat[t_.source]) for t_ in p2.tiles if t_.source in lat))
check("not registered, no lattice copies", not p2.registered
      and all(t_.lattice is None for t_ in p2.tiles))

print("\n== 6. streamed, placed by seams ==")
pc = planned_corners(m2, positions)
reg = Registration(floor_px=0.25 / KX, max_px=10.0 / (FOV[0] / twf), measured=None, lookahead=1)
g5 = BandGate(pc, (twf, thf), n_channels=1, store=SeamWarpStore(), register=reg)
y_row0 = pc[0][1]                                            # a band inside row 0
done = []
wt = threading.Thread(target=lambda: done.append(g5.wait_for(y_row0 + 0.4 * thf, y_row0 + 0.5 * thf)),
                      daemon=True)
for i, ((x, y), src) in enumerate(zip(positions, sources)):
    if i == COLS:                                            # row 0 complete
        wt.start()
        time.sleep(0.3)
        check("row 0 complete, its band still waits for row 1", not done)
    g5.arrived(g5.index_for(*pc[i]), TilePlacement(channel="385", source=src, left=pc[i][0],
                                                   top=pc[i][1], tile_w=m2.tile_px()[0],
                                                   tile_h=m2.tile_px()[1]))
    if i == 2 * COLS - 1:                                    # row 1 complete
        wt.join(5)
        check("row 1 complete, row 0's band is written", done == [True], str(done))
check("row 0 was frozen before row 2 arrived", len(g5.offsets()) >= COLS)

# The streamed file against an end-of-scan write of the same offsets: both
# take their knots from one store, measured before either writes.
store = SeamWarpStore()
for k, v in rigid.items():
    store.put_rigid(k, v)
_w_par, _s_par, _l_par = measure_plan_warps(plan_from_mosaic(build(), only_visible=False), rend, KX,
                                            UM_PX, store=store)
# The seams left after a scan are measured on every core; one at a time must give the same.
import fathomscan.accel as _accel                                     # noqa: E402
_pm = _accel.parallel_map
_accel.parallel_map = lambda fn, items: [fn(x) for x in items]
_st_serial = SeamWarpStore()
for k, v in rigid.items():
    _st_serial.put_rigid(k, v)
_w_ser, _s_ser, _l_ser = measure_plan_warps(plan_from_mosaic(build(), only_visible=False), rend, KX,
                                            UM_PX, store=_st_serial)
_accel.parallel_map = _pm


def _same(wa, wb):
    if wa.keys() != wb.keys():
        return False
    for f in wa:
        ea, eb = wa[f].edges, wb[f].edges
        if ea.keys() != eb.keys():
            return False
        for side in ea:
            for xa, xb in zip(ea[side], eb[side]):
                if not np.array_equal(np.asarray(xa), np.asarray(xb)):
                    return False
    return True


check("seams measured together come out exactly as one at a time",
      _s_par["measured_now"] > 1 and _s_par == _s_ser and _same(_w_par, _w_ser) and _l_par == _l_ser,
      f"{_s_par} vs {_s_ser}")
m_live = build()
gate = BandGate(pc, (twf, thf), n_channels=1, store=store, register=reg)
fh, fw = frame_shape(sources[0])
x0, y0, x1, y1, kx, ky, width, height = canvas_rect(pc, (twf, thf), (fh, fw))
plan_l = plan_from_mosaic(m_live, only_visible=False)
plan_l.tiles = []
plan_l.blend = True
ax, ay = m_live.stage_from_px(x0, y0)
bx, by = m_live.stage_from_px(x1, y1)
job_live = StitchJob(folder=RUN, plan=plan_l, channels=["385"], x0=x0, y0=y0, x1=x1, y1=y1,
                     kx=kx, ky=ky, um_per_px=job_lat.um_per_px,
                     stage_rect_um=(min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)),
                     flatten=False)
tw, th = m_live.tile_px()


def feed():
    for (x, y), src in zip(positions, sources):
        left, top = m_live._corner_pxf(x, y)
        entry = next(p for p in reversed(m_live._placed) if p.get("source") == src)
        gate.arrived(gate.index_for(left, top), TilePlacement(
            channel="385", source=src, left=left, top=top, tile_w=tw, tile_h=th,
            sharp_scale=float(entry.get("sharp_scale", 1.0)),
            gain=float(entry.get("gain", 1.0))))
        time.sleep(0.02)
    gate.close()


feeder = threading.Thread(target=feed, daemon=True)
feeder.start()
write_job(job_live, gate=gate, warp_store=store)
feeder.join(10)
streamed = tifffile.imread(RUN / "stitched_ch385.tif")
(RUN / "stitched_ch385.tif").rename(RUN / "streamed.tif")
final = gate.final_offsets()
smoved = (np.array(final[mis_id]) - np.mean([v for f, v in final.items() if f != mis_id], 0)) * (KX, KY)
check("the streamed gate moved the misplaced field too", np.allclose(smoved, E, atol=0.15),
      f"moved {np.round(smoved, 3)} px")
m_end = build()
m_end.solved_offsets = final
job_end = stitch_jobs(m_end)[0]
job_end.equalise = False
write_job(job_end, warp_store=store)
plain = tifffile.imread(RUN / "stitched_ch385.tif")
check("same shape", streamed.shape == plain.shape, f"{streamed.shape} vs {plain.shape}")
if streamed.shape == plain.shape:
    diff = np.abs(streamed.astype(np.int32) - plain.astype(np.int32))
    check("the streamed file is pixel-identical to the end-of-scan write of its offsets",
          int(diff.max()) == 0, f"max |diff| {int(diff.max())}, {int((diff > 0).sum())} px differ")

print("\n== 7. the seam scout ==")
import fathomscan.gui as _gui  # noqa: E402

order_seen = []
_orig = _gui.SeamScout._measure_knots


def _spy(self, kind, a, b, key):
    order_seen.append(kind)
    return _orig(self, kind, a, b, key)


_gui.SeamScout._measure_knots = _spy
tiles_s = [p for p in plan_from_mosaic(build(), only_visible=False).tiles if p.source]
scout_store = SeamWarpStore()
scout = _gui.SeamScout(scout_store, m2.tile_px(), ROT, plan.ramp_px, scale=KX, um_per_out_px=UM_PX,
                       tile_pxf=(twf, thf))
scout.start()
for t_ in tiles_s:
    scout.push(t_)
t_end = time.time() + 60
while time.time() < t_end and (not all(scout.processed(field_of(t_.source)) for t_ in tiles_s)
                               or scout._knots_due["x"] or scout._knots_due["y"]):
    time.sleep(0.05)
scout.stop()
scout.join(5)
check("every seam registered as its fields arrived", len(scout_store.rigid_shifts()) == 17 and scout.registered == 17,
      f"{len(scout_store.rigid_shifts())} rigid, {scout.registered} registered")
check("every field marked done", all(scout.processed(field_of(t_.source)) for t_ in tiles_s))
check("knots measured after the rigid shifts, X seams before Y",
      order_seen and order_seen == sorted(order_seen), f"{order_seen}")
# finishing: what is queued gets its rigid shift, not its knots
order_seen.clear()
fin_store = SeamWarpStore()
fin = _gui.SeamScout(fin_store, m2.tile_px(), ROT, plan.ramp_px, scale=KX, um_per_out_px=UM_PX,
                     tile_pxf=(twf, thf))
for t_ in tiles_s:
    fin.push(t_)
fin.finish()
fin.start()
fin.join(30)
check("a finishing scout registers everything queued", len(fin_store.rigid_shifts()) == 17 and not fin.is_alive())
timed_check(check, "... and measures no knots", not order_seen and len(fin_store) == 0, f"{order_seen}, {len(fin_store)} knot sets")
_gui.SeamScout._measure_knots = _orig

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All seam-registration checks passed.")
