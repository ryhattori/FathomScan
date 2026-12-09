"""The atlas's fit, face-down step and Snap all in worker processes (FIT_PROCESSES) give what they give on threads.

  - a series with a section in pieces (one half turned) placed with DEPTH (stood in for, answering with the true
    placements, one section read unsure) and its pieces fitted to the atlas: on threads (each turn worked out
    afresh), then in the fit's processes (a piece's turns kept, _best_moves' memo) - every section's pieces, frame,
    note and placement the same, to the last bit, the unsure section's starts fitted in the workers, and the fit's
    log lines come back to this process
  - detect_face_down on the series, one section turned over: the same faces and evidence either way, each section
    seen once - in the workers, but the one whose images are not kept (the pieces the fit moved), read here - and
    its count of 2 x sections reached
  - snap_all: the same either way, its `then` told of every section; the 3-D rebuild the same with its sections'
    warps worked out ahead (rebuild_warp), and none worked out again
  - a pool that broke: the fit is done on threads instead

Workers are spawned, so this script runs its work under `if __name__ == "__main__":` (each worker imports it).

    python tests/test_atlas_processes.py
"""

import logging
import os
import sys
os.environ["FATHOMSCAN_GROUP_BY_MODEL"] = "0"     # the rules: drawn slides are no tissue the slide model knows
import tempfile
import types
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


def main():
    import _isolate  # noqa: F401  - scratch settings, never the user's
    import numpy as np
    import tifffile

    import atlas_synthetic as S
    tmp = Path(tempfile.mkdtemp(prefix="fathomscan_processes_"))
    os.environ["BRAINGLOBE_DIR"] = str(tmp / "brainglobe")      # the workers see it too
    S.make_atlas(tmp / "brainglobe")
    from fathomscan import atlas as A
    atlas = A.Atlas.load(S.NAME)
    box = (720, 720)
    aps = [2400.0, 2800.0, 3200.0, 3600.0, 4000.0, 4400.0, 4800.0, 5200.0]
    truth = [A.Placement(ap, S.CENTRE[1], S.CENTRE[2], source="truth") for ap in aps]

    # a slide of whole sections, and one with a section cut down its midline, its right half turned 30 degrees
    blob = (np.array([3800.0, 2200.0, 7500.0]), 3800.0, 1500.0)     # an injection on one side only, in every section
    S.make_slide(tmp / "whole", truth[:4] + truth[5:], box, per_row=4, blob=blob)
    by_nr = truth[:4] + truth[5:] + [truth[4]]                  # numbered slide by slide
    img, _d, _x = S.draw_section(truth[4], box)
    h, w = img.shape
    left, right = img[:, :w // 2], A.rotate_image(img[:, w // 2:], 30.0, order=1, cval=S.GLASS)
    view = np.full((max(left.shape[0], right.shape[0]) + 200, left.shape[1] + 70 + right.shape[1] + 200), S.GLASS,
                   np.float32)
    view[100:100 + left.shape[0], 100:100 + left.shape[1]] = left
    r0 = 100 + (left.shape[0] - right.shape[0]) // 2               # the halves' tissue 70 px apart (test_atlas_pieces)
    lt = np.nonzero((left > S.GLASS + 300.0).any(0))[0]
    rt = np.nonzero((right > S.GLASS + 300.0).any(0))[0]
    c0 = 100 + lt.max() + 1 + 70 - rt.min()
    sub = view[max(0, r0):max(0, r0) + right.shape[0], c0:c0 + right.shape[1]]
    view[max(0, r0):max(0, r0) + right.shape[0], c0:c0 + right.shape[1]] = np.maximum(sub, right)
    (tmp / "halves").mkdir()
    rng = np.random.default_rng(3)
    view = view + rng.normal(0, 15, view.shape).astype(np.float32)
    for ch, gain in (("385", 1.0), ("473", 0.5)):
        tifffile.imwrite(str(tmp / "halves" / f"stitched_ch{ch}.tif"),
                         np.clip(view * gain, 0, 65535).astype(np.uint16),
                         resolution=(1e4 / S.UM_PX, 1e4 / S.UM_PX), resolutionunit="CENTIMETER")

    class FakeDepth(types.ModuleType):
        """depth_registration answering with the true placements (place_images), each section's AP 150 um off
        and turned 3 degrees, so its pieces have something to be fitted to."""

        def __init__(self):
            super().__init__("depth_registration")

        def model_installed(self):
            return True

        def place_images(self, images, um_per_px, series="rules", direction=0, spacing_um=0.0, threads=4,
                         progress=None, **_):
            slices = []
            for nr, im in images.items():
                hh, ww = im.shape
                t = A.Placement.from_dict(by_nr[nr - 1].to_dict())
                t.ap_um += 150.0
                t.rotation_deg += 3.0
                slices.append({"nr": nr, "width": ww, "height": hh, "series_outlier": False,
                               "anchoring": A.placement_to_quicknii(t, ww, hh, um_per_px[nr]),
                               "unsure": nr == 3})          # set from its neighbors too (_unsure_from_neighbours)
            return {"slices": slices}
    sys.modules["depth_registration"] = FakeDepth()

    def series():
        out, off = [], 0
        for k, name in enumerate(("whole", "halves"), 1):
            slide = A.Slide.from_folder(tmp / name)
            ov, step = slide.overview("385", 2400)
            secs = A.group_pieces(slide, A.find_sections(ov, step, slide.um_per_px), "385")
            out += A.slide_items(slide, secs, k, off)
            off += max(s.number for s in secs)
        return out

    def state(items):
        return {it.number: A.real_section(it.section).to_dict() for it in items}

    class Lines(logging.Handler):
        def __init__(self):
            super().__init__()
            self.lines = []

        def emit(self, record):
            self.lines.append(record.getMessage())
    lines = Lines()
    A.log.addHandler(lines)
    A.log.setLevel(logging.INFO)

    sent = []                                                   # the tasks sent to the fit's processes, by name
    real_pool = A.fit_pool

    class Counted:
        def __init__(self, pool_):
            self.pool_ = pool_

        def submit(self, fn, *a, **k):
            sent.append(fn.__name__)
            return self.pool_.submit(fn, *a, **k)

        def __getattr__(self, name):
            return getattr(self.pool_, name)

    def counted_pool(start=True):
        got = real_pool(start)
        return Counted(got) if got is not None else None
    A.fit_pool = counted_pool
    starts_here = []
    real_start = A._unsure_start_fit

    def counted_start(*a, **k):
        starts_here.append(1)
        return real_start(*a, **k)
    A._unsure_start_fit = counted_start

    print("== the fit: threads, then processes ==")
    A.FIT_PROCESSES = 1
    on_threads = series()
    pieced = [it for it in on_threads if isinstance(it.slide, A.PiecedSlide)]
    check("the series has a section in pieces", len(on_threads) == 8 and len(pieced) == 1,
          f"{len(on_threads)} sections, {len(pieced)} in pieces")
    memo_was, A.FIT_MEMO_BYTES = A.FIT_MEMO_BYTES, 0            # on threads every turn worked out afresh; in the
    n1, _f = A.place_items_depth(on_threads, "385", "order", atlas=atlas)   # processes, kept (_best_moves' memo)
    A.FIT_MEMO_BYTES = memo_was
    lines_threads = [ln for ln in lines.lines if "placed" in ln]
    lines.lines.clear()
    check("on threads: the unsure section fitted from its neighbors' poses here", len(starts_here) >= 2,
          f"{len(starts_here)} starts")
    starts_threads, starts_here[:] = len(starts_here), []
    A.FIT_PROCESSES = 2
    A.warm_fit_pool()
    pool = A.fit_pool(start=False)
    check("the fit's processes started ahead", pool is not None)
    in_procs = series()
    sent.clear()
    n2, _f = A.place_items_depth(in_procs, "385", "order", atlas=atlas)
    a, b = state(on_threads), state(in_procs)
    check("every section placed either way", n1 == n2 == 8, f"{n1}, {n2}")
    check("the same pieces, frames, notes and placements, to the last bit", a == b,
          str([n for n in a if a[n] != b.get(n)]))
    check("in processes: the section in pieces made in arrangements, each tried in a task of its own",
          sent.count("_setup_task") == 1 and sent.count("_cand_task") >= 1,
          str({k: sent.count(k) for k in sorted(set(sent))}))
    check("... and the unsure section's starts, the same ones, all sent to the workers",
          sent.count("_unsure_task") == starts_threads and not starts_here,
          f"{sent.count('_unsure_task')} sent, {starts_threads} on threads, {len(starts_here)} here")
    sec = A.real_section(next(it for it in in_procs if isinstance(it.slide, A.PiecedSlide)).section)
    check("the section in pieces was fitted", "pieces fitted to the atlas" in sec.note
          or "set as DEPTH read" in sec.note, sec.note)
    lines_procs = [ln for ln in lines.lines if "placed" in ln]
    check("the fit's log lines come back from the workers (on threads: in the order the sections finish)",
          sorted(lines_procs) == sorted(lines_threads), f"{lines_procs} vs {lines_threads}")

    print("\n== the face-down step ==")
    for items in (on_threads, in_procs):
        it = items[3]                                           # mid-series: two neighbors either way judge it
        it.section.placement = it.section.placement.swapped_sides(atlas.midline_ml_um)
    A.FIT_PROCESSES = 1
    f1 = A.detect_face_down(on_threads, atlas, ["385", "473"], mask_channel="385")
    A.FIT_PROCESSES = 2
    for it in in_procs:                                         # as fathomscan.atlasprep takes them, but the pieced
        what = {"kind": "faces", "channels": A._face_chans(it, ["385", "473"], "385"), "um": float(A.FACE_UM)}
        if not isinstance(it.slide, A.PiecedSlide):             # one's (its pieces moved since, in a real scan)
            A.face_images(it.slide, it.section, what["channels"], A.FACE_UM)
        else:                                                   # (kept by the step on threads above)
            key, folder = A._kept_key(it.slide, it.section, what)
            (folder / f"{key}.npz").unlink(missing_ok=True)
    A._KEPT.clear()                                             # the workers read them from the files
    here, ticks = [], []
    real_here = A._face_view_here

    def counted_here(it, *a, **k):
        here.append(it.number)
        return real_here(it, *a, **k)
    A._face_view_here = counted_here
    sent.clear()
    f2 = A.detect_face_down(in_procs, atlas, ["385", "473"], mask_channel="385",
                            progress=lambda a, b: ticks.append((a, b)))
    A._face_view_here = real_here
    check("the same faces and evidence either way",
          [(f.item.number, f.flip, f.evidence, f.status) for f in f1]
          == [(f.item.number, f.flip, f.evidence, f.status) for f in f2],
          f"{[(f.item.number, f.flip, round(f.evidence, 3)) for f in f1]} vs "
          f"{[(f.item.number, f.flip, round(f.evidence, 3)) for f in f2]}")
    check("the turned section found", any(f.flip and f.item.number == in_procs[3].number for f in f2),
          str([(f.item.number, f.flip, f.status, round(f.evidence, 1)) for f in f2]))
    pieced_nr = [it.number for it in in_procs if isinstance(it.slide, A.PiecedSlide)]
    check("each section seen once: those kept in the workers, the pieced one here",
          here == pieced_nr and sent.count("_faces_view_task") == len(in_procs) - len(pieced_nr)
          and sent.count("_faces_pairs_task") >= len(in_procs) - 2, f"here {here}, sent {sorted(set(sent))}")
    n_ = len(in_procs)
    check("its count rising to 2 x sections", ticks and ticks[-1] == (2 * n_, 2 * n_)
          and all(b == 2 * n_ for _a, b in ticks) and [a for a, _b in ticks] == sorted(a for a, _b in ticks),
          str(ticks[-3:]))

    print("\n== snapping every section (snap_all) ==")
    A.FIT_PROCESSES = 1
    told1, told2 = [], []
    r1 = A.snap_all(on_threads, atlas, "385", then=lambda it: told1.append(it.number))
    A.FIT_PROCESSES = 2
    r2 = A.snap_all(in_procs, atlas, "385", then=lambda it: told2.append(it.number))
    check("some sections snapped", sum(bool(r.get("snapped")) for r in r1) >= 4, str([r.get("why") for r in r1]))
    check("snapped in the workers as here: the same reports, placements to the last bit",
          [(r.get("snapped"), r.get("points")) for r in r1] == [(r.get("snapped"), r.get("points")) for r in r2]
          and state(on_threads) == state(in_procs))
    placed_nr = sorted(it.number for it in in_procs if it.section.placement is not None)
    check("`then` told of every section once, either way", sorted(told1) == sorted(told2) == placed_nr,
          f"{sorted(told1)} / {sorted(told2)}")

    print("\n== the 3-D rebuild, its sections' warps worked out ahead ==")
    bent = [it for it in in_procs if it.section.placement is not None and it.section.placement.landmarks]
    A._REBUILD_WARPS.clear()
    v1 = A.reconstruct(in_procs, atlas, ["385"], 40.0)
    A._REBUILD_WARPS.clear()
    for it in bent:                                             # as atlaswindow does while the snap comes back
        A.rebuild_warp(it)
    worked = []
    real_grid = A.Placement.unwarp_grid

    def counted_grid(self, *a, **k):
        worked.append(1)
        return real_grid(self, *a, **k)
    A.Placement.unwarp_grid = counted_grid
    v2 = A.reconstruct(in_procs, atlas, ["385"], 40.0)
    A.Placement.unwarp_grid = real_grid
    check("snapped sections there to be bent", len(bent) >= 4, str(len(bent)))
    check("the same brain, to the last bit, and no warp worked out again",
          np.array_equal(v1.channels["385"], v2.channels["385"]) and np.array_equal(v1.source, v2.source)
          and not worked, f"{len(worked)} worked out again")
    pl = bent[0].section.placement
    kept = A.rebuild_warp(bent[0])
    pl.landmarks = [list(m) for m in pl.landmarks[:-1]]         # a landmark less: another warp
    check("a placement changed: its warp worked out anew", A.rebuild_warp(bent[0]) is not kept)

    print("\n== a pool that broke ==")
    pool = A.fit_pool(start=False)
    pool.shutdown(wait=True)                                    # broken under the fit's feet
    again = series()
    n3, _f = A.place_items_depth(again, "385", "order", atlas=atlas)
    check("placed on threads instead, the same", n3 == 8 and state(again) == a)
    A._drop_fit_pool()

    if FAILURES:
        print(f"\nFAILED: {len(FAILURES)}")
        for f in FAILURES:
            print("  -", f)
        sys.exit(1)
    print("\nall passed")


if __name__ == "__main__":
    main()
