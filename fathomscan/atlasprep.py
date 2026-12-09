"""Prepare scanned slides for atlas registration while the rest of the scan runs.

Run as its own process by the main window (``python -m fathomscan.atlasprep --channel 385``), one per scan: it
reads the folders of scanned areas from stdin, one per line, as each area's stitched images are finished, and
for each one does what the atlas window will do first - stands the slide up (atlas.upright_turn), finds its
sections and puts pieces back together, exactly as AtlasWindow._find_on does - then has DEPTH read every section
and keeps the readings in the slide's folder (atlas.depth_readings, atlas_cache/). When the slides are placed
afterwards, a section whose reading is kept (same file, turn, box, pieces, channel and DEPTH) is not read again,
so placing a whole series costs little more than DEPTH's series step.

Its own process, so none of this competes with the scan's threads for the interpreter; while the scan runs it
works in the background (Windows' background mode: low CPU, disk and memory priority, and few threads) - prepared
at full speed alongside the scan, the slides cost the scan more than they saved after it (4:01 -> 4:17 for
four slides, 2026-10-12) - and at full speed once the scan is over (stdin closed): the last slide is the one
waited for. A slide the window later turns otherwise (a series takes its slides' majority turn) is simply read
again then. Nothing it writes changes what a placement gives - only how soon.

On stdout, a JSON line for each slide: {"found": ...} once its sections are kept (the window can open on it then,
while DEPTH reads them), and {"prepared": ...} or {"failed": ...} when it is done.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional

log = logging.getLogger("fathomscan.atlasprep")

# Sections whose images are taken at once, and DEPTH's sessions x threads: while the scan runs, and after it.
# Behind the scan two of each (16 Oct 2026, whole brain on the stage): each slide prepared in 15-42 s of its files
# against 24-61 s with one - one, the third slide was still being prepared when the scan ended, and the 3-D brain
# came 10 s later - while the scan kept its pace (0.451 s a field against 0.466-0.503 in three runs with one) and
# its focus lamp its pulses (on 0.03 s a field either way).
BACKGROUND = {"image_workers": 2, "depth_sessions": 1, "depth_threads": 2}
# For measuring (as FATHOMSCAN_ATLASPREP_TRACE): FATHOMSCAN_ATLASPREP_BACKGROUND="depth_threads=2,image_workers=2"
for _kv in filter(None, os.environ.get("FATHOMSCAN_ATLASPREP_BACKGROUND", "").split(",")):
    _k, _, _v = _kv.partition("=")
    if _k.strip() in BACKGROUND and _v.strip().isdigit():
        BACKGROUND[_k.strip()] = int(_v)
# After the scan (the last slide, waited for): four sessions of the cores shared out - 3.2 s against 3.8 for its 8
# sections with two (16 Oct 2026, run B3; the readings bit-identical)
FOREGROUND = {"image_workers": 4, "depth_sessions": 4, "depth_threads": 0}
_MODE = dict(FOREGROUND)


def _set_mode(background: bool) -> None:
    """Behind the scan (Windows' PROCESS_MODE_BACKGROUND_BEGIN: CPU, disk and memory priority all lowered; nice
    elsewhere) with few threads, or at full speed (the scan is over)."""
    from . import atlas as A                                       # noqa: PLC0415
    _MODE.update(BACKGROUND if background else FOREGROUND)
    A.DEPTH_SESSIONS, A.DEPTH_THREADS = _MODE["depth_sessions"], _MODE["depth_threads"]
    try:
        if sys.platform == "win32":
            import ctypes                                          # noqa: PLC0415
            k32 = ctypes.windll.kernel32
            if background:
                k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00100000)       # PROCESS_MODE_BACKGROUND_BEGIN
            else:
                k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00200000)       # PROCESS_MODE_BACKGROUND_END
                k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00000020)       # NORMAL_PRIORITY_CLASS
        elif background:
            os.nice(10)
    except Exception:                                              # noqa: BLE001
        pass
    log.info("working %s", "behind the scan" if background else "at full speed")


# The compiled libraries the finding, DEPTH's reading and its placement import on first use. Loaded behind the scan
# (PROCESS_MODE_BACKGROUND_BEGIN), a library's loading waits until the process is back at normal priority: on
# 13 Nov 2026 a slide's halves read whole (_read_whole -> DEPTH's place_unsure -> `from scipy.signal import
# fftconvolve`) sat in scipy.integrate's library load from the slide's arrival to the end of the scan (240 s), and
# every slide queued behind it - the 3-D brain 47 s later than its files. So they are all loaded first, here.
WARM_IMPORTS = ("scipy.ndimage", "scipy.signal", "scipy.stats", "scipy.integrate", "scipy.optimize",
                "scipy.spatial", "scipy.interpolate", "scipy.sparse.csgraph", "scipy.fft", "skimage.feature",
                "skimage.segmentation", "skimage.measure", "skimage.morphology", "PIL.Image",
                "depth_registration.refine")


def _warm_imports() -> None:
    import importlib                                               # noqa: PLC0415
    for name in WARM_IMPORTS:
        try:
            importlib.import_module(name)
        except Exception as exc:                                   # noqa: BLE001
            log.info("not loaded ahead: %s (%s)", name, exc)


def _warm() -> None:
    """DEPTH loaded now - onnxruntime, its network, scikit-image - and one small reading made, at normal priority
    and before the scan writes anything: loaded behind the scan, the first slide's `import onnxruntime` waited from
    the moment the slide arrived to the end of the scan (3+ min, 2026-10-14: its libraries' loading starved while the
    scan wrote its images), and every slide queued behind it."""
    from . import atlas as A                                       # noqa: PLC0415
    t0 = time.perf_counter()
    _warm_imports()
    try:
        if A.depth_status() != "ready":
            return
        import numpy as np                                         # noqa: PLC0415
        import depth_registration as D                             # noqa: PLC0415, N812
        steps = A._depth_steps(D)
        if steps is None:
            return
        rng = np.random.default_rng(0)
        img = np.zeros((320, 480), np.float32)                     # two pieces of grained tissue on dark glass
        yy, xx = np.mgrid[0:320, 0:480]
        for cx in (150, 330):
            m = ((yy - 160) / 120.0) ** 2 + ((xx - cx) / 80.0) ** 2 <= 1.0
            img[m] = 1000.0 * (1.0 + 0.3 * rng.standard_normal(int(m.sum())))
        threads = BACKGROUND["depth_threads"]                      # the session the slides behind the scan use
        steps["read"](img, A.DEPTH_UM, True, threads)
        log.info("DEPTH loaded in %.1f s", time.perf_counter() - t0)
    except Exception as exc:                                       # noqa: BLE001
        log.warning("DEPTH could not be loaded ahead: %s", exc)


def _io_read_bytes() -> int:
    """The bytes this process has read so far (Windows; 0 elsewhere)."""
    if sys.platform != "win32":
        return 0
    try:
        import ctypes                                              # noqa: PLC0415

        class IoCounters(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ulonglong) for n in ("reads", "writes", "others", "read_bytes",
                                                          "write_bytes", "other_bytes")]
        c = IoCounters()
        k32 = ctypes.windll.kernel32
        k32.GetProcessIoCounters(k32.GetCurrentProcess(), ctypes.byref(c))
        return int(c.read_bytes)
    except Exception:                                              # noqa: BLE001
        return 0


def own_turn(folder) -> int:
    """The quarter turn a scanned area's slide takes on its own (atlas.upright_turn, as AtlasWindow._upright_turn
    judges it), kept in its folder (keep_turn) - what the window counts in its series' vote."""
    from . import atlas as A                                       # noqa: PLC0415
    from .atlaswindow import OVERVIEW_PX, stitched_folder          # noqa: PLC0415
    found = stitched_folder(Path(folder))
    if found is None:
        raise FileNotFoundError(f"no stitched images in {folder}")
    slide = A.Slide.from_folder(found)
    turn = A.kept_turn(slide, OVERVIEW_PX)
    if turn is None:
        slide.turn = 0
        ov, step = slide.overview(slide.channels[0], OVERVIEW_PX)
        turn = A.upright_turn(A.find_sections(ov, step, slide.um_per_px), slide.um_per_px)
        A.keep_turn(slide, OVERVIEW_PX, turn)
    return int(turn)


def own_turn_at(folder, turn: int, channel: str = "") -> tuple:
    """own_turn() judged on the slide stood at `turn` instead of as it was scanned - (the turn, its sections found
    there, the channel they were found in) - so that a slide prepared at that turn does not find its sections twice
    (the last slide's are found after the scan: 0.6 s; 18 Oct 2026). A coronal section is wider than tall whichever
    way the slide is read, so the slide's own turn is the series' turn's quarter turns undone: upright_turn on the
    turned view says 0 (it stands) or 1 (a quarter more). The same as own_turn's on all nine slides tried (their
    sections' median height to width 0.55-0.83 or 1.23-1.81, never near 1). Kept as own_turn keeps it."""
    from . import atlas as A                                       # noqa: PLC0415
    from .atlaswindow import OVERVIEW_PX, stitched_folder          # noqa: PLC0415
    found = stitched_folder(Path(folder))
    if found is None:
        raise FileNotFoundError(f"no stitched images in {folder}")
    slide = A.Slide.from_folder(found)
    kept = A.kept_turn(slide, OVERVIEW_PX)
    if kept is not None:
        return int(kept), None, None
    ch = channel if channel in slide.channels else slide.channels[0]
    slide.turn = int(turn)
    ov, step = slide.overview(ch, OVERVIEW_PX)                      # as prepare() reads it
    sections = A.find_sections(ov, step, slide.um_per_px)
    up = A.upright_turn(sections, slide.um_per_px)
    own = (int(turn) + up) % 2                                      # 0 or 1, as upright_turn on the unturned view
    A.keep_turn(slide, OVERVIEW_PX, own)
    return own, sections, ch


def series_turn(votes: list) -> int:
    """The turn a series of slides opened afresh takes (AtlasWindow._series_turn): most of its slides', the larger
    on a tie."""
    return max(set(votes), key=lambda t: (votes.count(t), t))


def prepare(folder, channel: str = "", pieces: bool = True, turn: Optional[int] = None,
            found_at: Optional[tuple] = None) -> dict:
    """One scanned area: stand it up (`turn`: as the series takes it; else its own), find its sections, read them
    with DEPTH and keep the readings. Returns what was done (also written to atlas_cache/prepared.json).
    `found_at`: (turn, sections, channel) found already (own_turn_at), used if they are at this turn and channel."""
    from . import atlas as A                                       # noqa: PLC0415
    from .atlaswindow import OVERVIEW_PX, stitched_folder          # noqa: PLC0415
    t0 = time.perf_counter()
    found = stitched_folder(Path(folder))
    if found is None:
        raise FileNotFoundError(f"no stitched images in {folder}")
    slide = A.Slide.from_folder(found)
    ch = channel if channel in slide.channels else slide.channels[0]
    own = own_turn(found)
    slide.turn = own if turn is None else int(turn)
    if found_at is not None and found_at[1] is not None and found_at[0] == slide.turn and found_at[2] == ch:
        sections = found_at[1]                                      # found there already (own_turn_at)
    else:
        ov, step = slide.overview(ch, OVERVIEW_PX)                  # as AtlasWindow._find_on
        sections = A.find_sections(ov, step, slide.um_per_px)
    sections = A.group_pieces(slide, sections, ch) if pieces else A.use_rims(sections)
    A.keep_sections(slide, ch, pieces, OVERVIEW_PX, sections)
    # the slide's sections kept, and how it stands: the atlas window may open on it now, while DEPTH reads them
    print(json.dumps({"found": {"folder": str(found), "turn": slide.turn, "sections": len(sections)}}), flush=True)
    t1 = time.perf_counter()
    items = [it for it in A.slide_items(slide, sections) if it.section.enabled]
    # What the face-down step, the snap and the 3-D rebuild will read of each section - its images at FACE_UM, at
    # SNAP_UM and shrunk to the voxels - taken now, as the atlas window and its explorer will ask for them (their
    # saved choices).
    try:
        from .atlaswindow import _settings                         # noqa: PLC0415
        st = _settings()
        face = str(st.value("atlas/face_channel", "") or "")
        voxel = float(st.value("atlas/voxel", 20.0))
    except Exception:                                              # noqa: BLE001
        face, voxel = "", 20.0
    face_chans = [face] if face in slide.channels else list(slide.channels)
    stack_chans = list(dict.fromkeys([ch, *face_chans]))           # as atlas_view: the mask channel first
    mean_chans = list(dict.fromkeys([*slide.channels, ch]))       # as reconstruct: every channel, and its tissue
    def images(it):
        A.face_images(it.slide, it.section, stack_chans, A.FACE_UM)
        A.snap_image(it.slide, it.section, ch)                     # and what the snap after placing reads
        f = max(1, int(round(voxel / it.slide.um_per_px)))
        for c in mean_chans:
            A._section_mean(it.slide, it.section, c, f)
    # several sections at once: one at a time, a slide took ~55 s during a scan (its reads waiting on the disk the
    # scan writes to, 0.8 of a core used), against ~10 s on its own; the reading kernels let go of the interpreter.
    # Alongside DEPTH's readings, not after them: the last slide is the one waited for once the scan is over.
    from concurrent.futures import ThreadPoolExecutor              # noqa: PLC0415
    cpu1, io1 = time.process_time(), _io_read_bytes()
    with ThreadPoolExecutor(_MODE["image_workers"], thread_name_prefix="prep-images") as pool:
        pending = [pool.submit(images, it) for it in items]
        # and the atlas window's overview of every other channel, kept (Slide.overview), last
        pending += [pool.submit(slide.overview, other, OVERVIEW_PX) for other in slide.channels if other != ch]
        if A.depth_status() == "ready" and items:
            A.depth_readings(items, ch)
        t2 = time.perf_counter()
        for fut in pending:
            fut.result()
    A.release_mapped([slide])                                     # during the scan: memory is the scan's
    done = {"folder": str(found), "channel": ch, "turn": slide.turn, "own_turn": own, "sections": len(sections),
            "find_s": round(t1 - t0, 2), "depth_s": round(t2 - t1, 2),           # images alongside
            "images_s": round(time.perf_counter() - t2, 2),
            # how much of that the process worked (all its threads) and read from files: little work in a long
            # time is waiting
            "depth_cpu_s": round(time.process_time() - cpu1, 2),
            "depth_read_mb": round((_io_read_bytes() - io1) / 1e6, 1)}
    try:
        out = found / A.DEPTH_CACHE
        out.mkdir(exist_ok=True)
        (out / "prepared.json").write_text(json.dumps(done, indent=1))
    except OSError:
        pass
    return done


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--channel", default="", help="the channel sections are found and placed in")
    ap.add_argument("--no-pieces", action="store_true", help="do not put sections in pieces back together")
    ap.add_argument("folders", nargs="*", help="areas to prepare now (otherwise read from stdin)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s atlasprep: %(message)s")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if os.environ.get("FATHOMSCAN_ATLASPREP_TRACE"):              # where it waits: every thread's stack, now and then
        import faulthandler                                        # noqa: PLC0415
        faulthandler.dump_traceback_later(float(os.environ["FATHOMSCAN_ATLASPREP_TRACE"]), repeat=True,
                                          file=sys.stdout)
    if a.folders:
        _set_mode(background=False)
        folders = iter(a.folders)
    else:
        # stdin read on its own thread, so the end of the scan (stdin closed) is seen at once, mid-slide too
        import queue                                               # noqa: PLC0415
        import threading                                           # noqa: PLC0415
        q: queue.Queue = queue.Queue()

        def read():
            for line in sys.stdin:
                q.put(line.strip())
            _set_mode(background=False)
            q.put(None)
        _warm()
        _set_mode(background=True)
        threading.Thread(target=read, name="atlasprep-stdin", daemon=True).start()
        folders = iter(q.get, None)
    # Each slide prepared standing as the series will (the window stands a series opened afresh by its slides'
    # majority, _series_turn): by the majority of the slides so far, and a slide prepared another way re-prepared
    # as soon as the majority turns - a series beginning with frontal slides, whose sections in halves look
    # sideways on their own, had its first slide read again after the scan (lab series, 17 Oct 2026: 3 votes to 1).
    # A turn the user fixed (the window's setting) stands for all, as there.
    fixed = None
    try:
        from .atlaswindow import _settings                         # noqa: PLC0415
        v = _settings().value("atlas/turn", None)
        fixed = int(v) if v is not None else None
    except Exception:                                              # noqa: BLE001
        fixed = None
    votes, used = {}, {}

    def one(folder, turn, found_at=None):
        try:
            done = prepare(folder, a.channel, not a.no_pieces, turn, found_at)
            used[folder] = done["turn"]
            print(json.dumps({"prepared": done}), flush=True)
        except Exception as exc:                                   # noqa: BLE001
            log.warning("could not prepare %s: %s", folder, exc)
            print(json.dumps({"failed": str(folder), "error": str(exc)}), flush=True)
    for folder in folders:
        if not folder:
            continue
        # the series' turn so far: this slide's sections found once, stood that way, and its own vote read from
        # them (own_turn_at) - not found again unturned first; the first slide, with no series yet, as before
        ahead = fixed if fixed is not None else (series_turn(list(votes.values())) if votes else None)
        found_at = None
        try:
            if ahead is None:
                votes[folder] = own_turn(folder)
            else:
                own, secs, ch_ = own_turn_at(folder, ahead, a.channel)
                votes[folder] = own
                found_at = (ahead, secs, ch_)
        except Exception as exc:                                   # noqa: BLE001
            log.warning("could not stand %s up: %s", folder, exc)
            print(json.dumps({"failed": str(folder), "error": str(exc)}), flush=True)
            continue
        turn = fixed if fixed is not None else series_turn(list(votes.values()))
        one(folder, turn, found_at)
        for earlier in [f for f in votes if f != folder and used.get(f) is not None and used[f] != turn]:
            log.info("%s re-prepared: the series now stands at turn %d", Path(earlier).name, turn)
            one(earlier, turn)
    return 0


if __name__ == "__main__":
    sys.exit(main())
