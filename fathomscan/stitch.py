"""Stitched images at full resolution, written from the mosaic's placements.

Tiles are laid on the fractional stage lattice - which matches their content
to ~5 um on this hardware, better than registration, whose neighbor-chained
offsets drift tens of micrometers over a slide - turned by the camera angle,
flat-fielded, blended. The zoomed view draws from the same plan, so the file
needs no Fiji and cannot disagree with what zooming showed.

Each channel becomes a BigTIFF written in horizontal bands through a
memory-mapped file, so a slide-sized image never has to fit in memory. A file
is written under a temporary name and renamed when complete, so a half-written
stitch never passes for a finished one; tiles are only ever removed after the
stitched files for their folder exist.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .detail import (DetailPlan, DetailRenderer, StitchedSource, TilePlacement,
                     plan_from_mosaic, plan_tile_size, to_uint16)

log = logging.getLogger(__name__)

# Output rows rendered per pass. Every channel of a band is drawn together,
# so a band's sums and weights come to ~45 MB per channel on an 11k-wide
# image; 512 rows keeps several bands in flight within this laptop's memory,
# and was measured no slower than 1024 (21.3 against 21.7 s for a 108-field,
# three-channel slide on four threads, pixel-identical output).
BAND_ROWS = 512
STITCHED_PREFIX = "stitched_ch"
TILE_CONFIG_GLOB = "TileConfiguration_ch*.txt"


@dataclass
class StitchJob:
    """One run folder's worth of tiles, and the canvas rectangle they cover."""

    folder: Path
    plan: DetailPlan
    channels: list[str]
    x0: float                 # canvas rectangle, mosaic px
    y0: float
    x1: float
    y1: float
    kx: float                 # output px per mosaic px
    ky: float
    um_per_px: float          # output pixel size
    stage_rect_um: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    flatten: bool = True
    # What this run's seams said the frame tilt is, filled in by write_job so
    # the app can keep the stored constant honest. Reading only.
    measured_tilt: Optional[dict] = None

    @property
    def size(self) -> tuple[int, int]:
        """(width, height) of the output, in pixels."""
        return (max(1, int(round((self.x1 - self.x0) * self.kx))),
                max(1, int(round((self.y1 - self.y0) * self.ky))))

    def path_for(self, channel: str) -> Path:
        return self.folder / f"{STITCHED_PREFIX}{channel}.tif"

    @property
    def tile_files(self) -> list[Path]:
        return sorted({Path(t.source) for t in self.plan.tiles if t.source})

    def describe(self) -> str:
        w, h = self.size
        return (f"{self.folder.name}: {w} x {h} px at {self.um_per_px:.3f} um/px, "
                f"{len(self.channels)} channel(s), {len(self.tile_files)} tile(s)")


def frame_shape(path: str) -> tuple[int, int]:
    """(height, width) of a saved frame, without reading its pixels."""
    import tifffile                                      # noqa: PLC0415
    with tifffile.TiffFile(path) as tf:
        shape = tf.pages[0].shape
    return int(shape[0]), int(shape[1])


def stitch_jobs(mosaic, channels: Optional[list[str]] = None,
                blend: bool = True, flatten: bool = True,
                tilt: Optional[dict] = None) -> list[StitchJob]:
    """One job per run folder among the mosaic's tiles (a region each).

    `blend` and `flatten` default to on and are deliberately NOT taken from
    the mosaic's display switches. Those two switches exist to inspect the
    live picture - turning blending off is how a seam is examined - and on
    2026-08-19 a pair of them left off after a diagnosis session silently
    wrote a whole day of scans out unblended and uncorrected. The file that
    goes on disk is the archive; it gets the good pipeline whatever the screen
    is currently showing.
    """
    plan = plan_from_mosaic(mosaic, only_visible=False)
    plan.blend = bool(blend)
    # Denoise, deblur, gamma and the rest are how the screen shows the scan;
    # the archive gets the measurement. Same rule as the blend switch above.
    from .enhance import Enhancement                        # noqa: PLC0415
    plan.enhance = Enhancement()
    plan.unmix = {}                 # bleed-through too: the archive is as scanned (unmix.py)
    if not flatten:
        plan.profiles = {name: None for name in plan.profiles}
    names = list(channels) if channels else list(mosaic.views)
    # The EXACT tile extent: output px per mosaic px must be what a camera
    # pixel really is, or every tile step is off by the slot rounding
    # (Mosaic.tile_pxf) - 4-6 px of doubled seam on a whole slide.
    tw, th = plan_tile_size(plan)
    groups: dict[str, list[TilePlacement]] = {}
    for tile in plan.tiles:
        if tile.channel in names and tile.source:
            groups.setdefault(os.path.dirname(tile.source), []).append(tile)
    jobs = []
    for folder, tiles in groups.items():
        try:
            sh, sw = frame_shape(tiles[0].source)
        except Exception as exc:                          # noqa: BLE001
            log.warning("cannot stitch %s: %s", folder, exc)
            continue
        kx, ky = sw / tw, sh / th
        # The canvas and the steps are the GRID's: from the stage lattice,
        # not from where seams moved the fields (TilePlacement.lattice) - the
        # same rectangle a write streamed during the scan was given.
        grid = [t.lattice if t.lattice is not None else (t.left, t.top) for t in tiles]
        x0 = min(g[0] for g in grid)
        y0 = min(g[1] for g in grid)
        # The rectangle is a whole number of output pixels, so every output
        # pixel center sits at x0 + (i + 0.5) / kx exactly - the same grid the
        # zoomed view uses to read the file back, band after band.
        width = max(1, int(round((max(g[0] + tw for g in grid) - x0) * kx)))
        height = max(1, int(round((max(g[1] + th for g in grid) - y0) * ky)))
        x1 = x0 + width / kx
        y1 = y0 + height / ky
        profiles = plan.profiles
        if tilt:
            lefts = sorted({g[0] for g in grid})
            tops = sorted({g[1] for g in grid})
            steps = (float(np.median(np.diff(lefts))) if len(lefts) > 1 else 0.0,
                     float(np.median(np.diff(tops))) if len(tops) > 1 else 0.0)
            profiles = tilted_profiles(profiles, plan.tile_px, steps, tilt)
        sub = DetailPlan(tiles=tiles, tile_px=plan.tile_px, tile_pxf=plan.tile_pxf,
                         rotation_deg=plan.rotation_deg,
                         ramp_px=plan.ramp_px,
                         usable_fraction=plan.usable_fraction,
                         blend=plan.blend, channels=plan.channels, profiles=profiles,
                         enhance=plan.enhance, darks=plan.darks,
                         registered=plan.registered)
        if flatten and all(v is None for v in plan.profiles.values()):
            log.warning("no illumination profile was estimated for %s - the stitched "
                        "images will not be flat-field corrected", folder)
        present = [n for n in names if any(t.channel == n for t in tiles)]
        ax, ay = mosaic.stage_from_px(x0, y0)
        bx, by = mosaic.stage_from_px(x1, y1)
        jobs.append(StitchJob(
            folder=Path(folder), plan=sub, channels=present,
            x0=x0, y0=y0, x1=x1, y1=y1, kx=kx, ky=ky,
            # Each output pixel is one camera pixel - the view samples frames
            # 1:1 and registration put the tiles where their content is - so
            # the pixel size is the camera's, not the slot-rounded mosaic scale.
            um_per_px=(mosaic.fov_um[0] / sw + mosaic.fov_um[1] / sh) / 2.0,
            stage_rect_um=(min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)),
            flatten=bool(flatten and any(v is not None for v in profiles.values())),
        ))
    return jobs


def _band_order(job: StitchJob, height: int, gate, should_abort) -> list[int]:
    """Which band to write next, as a list of output row offsets.

    Top to bottom normally. Streaming instead follows the SCAN: the fields
    arrive in a serpentine order and, with the mosaic's Y flip, they fill the
    canvas from the bottom upwards - so writing top-down would block on the
    last field of the run before writing anything. The gate knows each band's
    fields, so it sorts the bands by the order the scan will finish them.
    """
    starts = list(range(0, height, BAND_ROWS))
    if gate is None:
        return starts

    def when(y):
        rows = min(BAND_ROWS, height - y)
        return gate.rank(job.y0 + y / job.ky, job.y0 + (y + rows) / job.ky)

    return sorted(starts, key=when)


def seam_tilt(ratios: dict, kinds: dict) -> Optional[dict]:
    """The systematic part of what the seams disagree by, per orientation.

    Every seam of an orientation reads the same way - one edge of a frame
    brighter than the opposite edge of its neighbor, for the SAME tissue -
    because the stored lamp reference is slightly tilted. Measured on three
    runs of one slide it came out 1.0122 / 1.0114 / 1.0122 across X and
    1.0249 / 1.0241 / 1.0242 across Y: the same to better than a tenth of a
    percent, which is what makes it a property of the optics rather than of
    a run, and therefore worth storing once and reusing.

    Deliberately NOT a per-field gain. That was tried and rejected on
    2026-08-24: solving one brightness per field from the same seams fits
    the in-sample numbers beautifully (3.4% -> 1.3%) and does not
    generalise at all - fit on the X seams alone it reaches 0.00% training
    error, because 225 unknowns against 200 constraints can absorb every
    measurement, and the unseen Y seams then get three times WORSE. What
    looked like per-field lamp variation was the solve eating noise.
    """
    out = {}
    for kind in ("x", "y"):
        vals = [r for key, r in ratios.items() if kinds.get(key) == kind
                and r and np.isfinite(r) and r > 0]
        if len(vals) >= 20:
            out[kind] = float(np.median(vals))
    return out or None


def tilted_profiles(profiles: dict, tile_px: tuple, steps: tuple,
                    tilt: dict) -> dict:
    """`profiles` with the seams' systematic bias folded in as a gentle slope.

    A ratio of 1.012 per step across X means the part of a frame that meets
    its neighbor reads 1.2% brighter than the part of the neighbor it
    meets. Dividing by a profile carrying the same slope removes that from
    every frame at once. First-order only, so it cannot invent structure,
    and it needs nothing but the stored constant - which is why it works
    while the stitch is still being written, unlike anything solved over a
    whole run.
    """
    tw, th = tile_px
    step_x, step_y = steps
    out = dict(profiles)
    for name, profile in profiles.items():
        if profile is None:
            continue
        base = np.asarray(profile, np.float32)
        if base.shape != (th, tw):
            continue
        yy, xx = np.mgrid[0:th, 0:tw].astype(np.float32)
        plane = np.ones((th, tw), np.float32)
        if tilt.get("x") and abs(step_x) > 1:
            plane *= np.power(tilt["x"], (xx - tw / 2.0) / step_x)
        if tilt.get("y") and abs(step_y) > 1:
            plane *= np.power(tilt["y"], (yy - th / 2.0) / step_y)
        plane /= float(plane.mean())
        out[name] = (base * plane).astype(np.float32)
    return out


def _in_order(fn: Callable, items: list, workers: int,
              should_abort: Optional[Callable[[], bool]] = None):
    """fn over items, yielding results in order, `workers` at a time.

    Bounded: at most a couple of results wait beyond the one being consumed,
    because each is a whole band of every channel. Serial when workers < 2.
    """
    if workers < 2 or len(items) < 2:
        for item in items:
            yield fn(item)
        return
    from collections import deque                         # noqa: PLC0415
    from concurrent.futures import ThreadPoolExecutor     # noqa: PLC0415
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="zs-stitch")
    pending: deque = deque()
    feed = iter(items)
    try:
        for item in feed:
            pending.append(pool.submit(fn, item))
            if len(pending) >= workers + 1:
                break
        while pending:
            result = pending.popleft().result()
            if should_abort is None or not should_abort():
                item = next(feed, None)
                if item is not None:
                    pending.append(pool.submit(fn, item))
            yield result
    finally:
        for fut in pending:
            fut.cancel()
        pool.shutdown(wait=True)


def stitch_workers() -> int:
    """Threads for a stitch written after the scan: the physical cores.

    Each band in flight holds ~0.2 GB at most (every channel's sum and
    weight at full width, 512 rows), so six stay well inside this laptop's
    memory. Scaling is memory-bound - a one-channel slide took 25.2 s on one
    thread, 13.8 on four, 12.8 on six (2026-09-29) - hence the cap.
    """
    try:
        from . import accel                                 # noqa: PLC0415
        cores = accel.device().workers
    except Exception:                                       # noqa: BLE001
        cores = max(1, (os.cpu_count() or 2) // 2)
    return max(1, min(6, cores))


def flush_rows(image, y: int, rows: int) -> None:
    """Write rows y..y+rows of a memory-mapped image out to its file.

    Only those rows, and without holding the interpreter lock: numpy's
    memmap.flush goes through mmap.flush, which keeps the lock for the whole
    of FlushViewOfFile - per band during a scan that stalled the acquisition
    thread, and the scan's capture time rose from 0.19 to 0.23-0.32 s per
    field (2026-10-02). A ctypes call releases the lock while Windows writes.
    """
    if sys.platform == "win32":
        import ctypes                                    # noqa: PLC0415
        stride = int(image.strides[0])
        ctypes.windll.kernel32.FlushViewOfFile(
            ctypes.c_void_p(int(image.ctypes.data) + int(y) * stride),
            ctypes.c_size_t(int(rows) * stride))
    else:
        image.flush()


def make_sparse(path) -> bool:
    """Mark a just-created output file sparse (NTFS), so writing far into it
    does not first fill everything before with zeros.

    A streamed stitch writes its first band at the BOTTOM of the image (the
    scan fills the canvas bottom-up), i.e. near the end of a file that is
    several GB long, and Windows zero-fills a normal file up to the point
    written: on 2026-10-08 that first band took 28 s per channel on a USB
    drive (1.5 s on the internal SSD) against 0.5 s sparse, and during a wide
    20x scan, with the drive also taking the tiles, it was most of the 10 s
    each band then spent writing. Unwritten rows still read as zeros, and
    once every band is in, the file is simply full. Best effort: False where
    it cannot be done (other systems' files are sparse already).
    """
    if sys.platform != "win32":
        return False
    try:
        import ctypes                                    # noqa: PLC0415
        from ctypes import wintypes                      # noqa: PLC0415
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateFileW.restype = wintypes.HANDLE
        k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                    wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD,
                                    wintypes.HANDLE]
        k32.DeviceIoControl.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID,
                                        wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                                        ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
        # read/write, shared with the mapping that already holds it, existing file
        handle = k32.CreateFileW(str(path), 0xC0000000, 0x7, None, 3, 0x80, None)
        if handle in (None, wintypes.HANDLE(-1).value):
            return False
        try:
            done = wintypes.DWORD(0)
            return bool(k32.DeviceIoControl(handle, 0x000900C4,        # FSCTL_SET_SPARSE
                                            None, 0, None, 0, ctypes.byref(done), None))
        finally:
            k32.CloseHandle(handle)
    except Exception as exc:                             # noqa: BLE001
        log.debug("could not mark %s sparse: %s", path, exc)
        return False


class BandFile:
    """One stitched channel on disk, written band by band without being mapped.

    The file is created exactly as before - tifffile.memmap writes the
    BigTIFF header and lays the image out as one contiguous strip - and then
    the mapping is let go: each band is a positioned write of its rows, which
    the operating system writes out behind the scan. Mapped, every band ever
    written stayed in the process's memory until the file closed: three
    12 GB channels of a 20x nine-section scan on a 12 GB laptop, and drawing
    a band slowed from 1.3 s (the same tiles, offline) to 8.5 s late in the
    scan, which left 36 of 191 bands for after it (2026-10-08). Writes are
    made from one thread only (write_job's band loop).
    """

    def __init__(self, path, shape: tuple[int, int], **tiff) -> None:
        import tifffile                                      # noqa: PLC0415
        image = tifffile.memmap(str(path), shape=shape, dtype=np.uint16,
                                bigtiff=True, **tiff)
        if not image.flags.c_contiguous:
            raise ValueError("stitched image is not one contiguous strip")
        self.offset = int(image.offset)
        self.stride = int(shape[1]) * 2
        self.shape = tuple(int(v) for v in shape)
        del image                                            # unmapped from here on
        make_sparse(path)
        self._fd = os.open(str(path), os.O_RDWR | getattr(os, "O_BINARY", 0))

    def write(self, y: int, band: np.ndarray) -> None:
        """Rows y.. of the image, from a (rows, width) uint16 band."""
        data = np.ascontiguousarray(band, dtype="<u2")
        if data.ndim != 2 or data.shape[1] * 2 != self.stride:
            raise ValueError(f"band of shape {data.shape} for an image {self.shape}")
        view = memoryview(data).cast("B")
        os.lseek(self._fd, self.offset + int(y) * self.stride, os.SEEK_SET)
        while view:
            n = os.write(self._fd, view)                     # releases the GIL
            view = view[n:]

    def close(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None


# Bands drawn but not yet written (each is every channel of BAND_ROWS rows at
# full width: ~0.2 GB for a 20x row of three sections).
WRITE_AHEAD = 2


def band_cache(job: StitchJob, workers: int = 1) -> tuple[int, int]:
    """(frames, bytes) for the renderer that writes `job`: every frame the
    bands in flight need, so that each is read from disk once.

    `workers` bands of 512 rows drawn together span workers x 512 rows, so
    they touch that many rows' worth of fields plus one - two rows for one
    band at 20x, where a field is ~1,500 rows - and every field across the
    image in each, for every channel. A fixed 72 frames
    held a band of a narrow scan, but on a 20x row of 33 fields x 3 channels
    (99 frames, 198 where a band straddles two rows) the least-recently-used
    frame was always the one wanted next: 990 reads and no hits for 8 bands,
    3.2 s a band against 1.25 s with the frames kept - and during the scan
    the streamed write fell behind it, 34 of 62 bands still to draw at the
    last field (2026-10-08, tiles on a USB drive). Capped at 40% of the
    memory free now; never below the fixed defaults.
    """
    from .accel import available_memory                  # noqa: PLC0415
    from .detail import plan_tile_size                    # noqa: PLC0415
    workers = max(1, int(workers))
    tw, th = plan_tile_size(job.plan)                     # mosaic px
    across = int(np.ceil(1.25 * max(job.x1 - job.x0, 0.0) / max(tw, 1.0))) + 1
    field_rows_out = max(th * job.ky, 1.0)                # a field's height in output rows
    rows = int(np.ceil(workers * BAND_ROWS / field_rows_out)) + 1
    frames = across * rows * max(1, len(job.channels)) + 24
    frame_bytes = max(1, int(tw * job.kx) * int(th * job.ky) * 2)   # uint16 at about output size
    base_frames, base_bytes = 48 + 24 * workers, (384 + 192 * workers) * 1024 * 1024
    free = available_memory()
    cap = max(base_bytes, int(0.4 * free) if free else 2 * 1024 ** 3)
    want = min(max(base_bytes, frames * frame_bytes), cap)
    return max(base_frames, min(frames, want // frame_bytes + 1)), int(want)


def write_job(job: StitchJob,
              progress: Optional[Callable[[float, str], None]] = None,
              should_abort: Optional[Callable[[], bool]] = None,
              renderer: Optional[DetailRenderer] = None,
              warp_store=None, warp: bool = True,
              gate=None, workers: int = 1,
              tail_workers: Optional[int] = None) -> list[StitchedSource]:
    """Write one stitched image per channel of the job. Returns what it wrote.

    Every band is drawn for ALL channels at once: a field's channels share
    their geometry (detail.render_planes), and it is what lets a write that
    follows the scan finish with the scan - channel after channel, the
    second and third waited for the whole run and were written after it.

    With `gate`, this runs DURING the scan: each band waits only for the
    fields that touch it, so the write is finished within moments of the
    last field instead of taking minutes after it (see stream.BandGate).
    The bands left when the gate closes - the scan's last row of fields -
    are drawn `tail_workers` at a time (default stitch_workers()): the scan
    no longer needs the cores, and the window is waiting for these files.
    Without a gate, `workers` bands are drawn at a time.
    """
    import tifffile                                      # noqa: PLC0415
    if gate is not None:
        workers = 1                  # the plan grows under a streaming write
    workers = max(1, int(workers))
    tail_workers = max(1, int(tail_workers or stitch_workers()))
    if renderer is None:
        # one band at a time during a scan (the bands left at its end touch
        # the last two rows of fields, which that holds); `workers` after one
        size, nbytes = band_cache(job, workers)
        renderer = DetailRenderer(cache_size=size, cache_bytes=nbytes)
        log.info("stitch cache: %d frames, %.0f MB", size, nbytes / 1e6)
    width, height = job.size
    written: list[StitchedSource] = []
    # Seam-local warping (seamwarp.py): the last 2-4 um some seams disagree
    # by is content, not placement, and varies along the seam - only bending
    # inside the blend band can close it. Seams the during-scan worker
    # already measured come from `warp_store`; the rest are measured here at
    # half resolution before the bands render.
    warp_stats: dict = {}
    if warp and job.plan.blend and gate is None:
        try:
            from .seamwarp import measure_plan_warps     # noqa: PLC0415
            # Full resolution, not half: see the note atop seamwarp.py -
            # decimated rendering gave the two strips different sampling
            # phases and biased every Y seam by a systematic +1.7 px.
            warps, warp_stats, seam_levels = measure_plan_warps(
                job.plan, renderer, scale=job.kx,
                um_per_out_px=job.um_per_px, store=warp_store,
                should_abort=should_abort,
                progress=(None if progress is None else
                          lambda f, msg: progress(0.15 * f, msg)))
            if warps:
                job.plan.warps = warps
            log.info("seam warp: %s", warp_stats)
            job.measured_tilt = seam_tilt(*seam_levels) if seam_levels else None
        except Exception as exc:                          # noqa: BLE001
            if should_abort is not None and should_abort():
                raise
            log.warning("seam warp skipped: %s", exc)
            warp_stats = {}
    description = json.dumps({
        "fathomscan": {
            "um_per_px": job.um_per_px,
            "stage_rect_um": list(job.stage_rect_um),
            "rotation_deg": job.plan.rotation_deg,
            "blend": job.plan.blend,
            "flat_field": job.flatten,
            "tiles": len(job.tile_files),
            "seam_warp": warp_stats,
        }
    })
    channels = list(job.channels)
    starts = _band_order(job, height, gate, should_abort)
    total = max(1, len(starts))
    names = ", ".join(job.path_for(c).name for c in channels)
    files: dict = {}
    partials: dict = {}
    from collections import deque                         # noqa: PLC0415
    from concurrent.futures import ThreadPoolExecutor     # noqa: PLC0415
    writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="zs-bandwrite")
    pending: deque = deque()
    # Where a streamed write's time goes while the scan runs (seconds): the
    # gate (fields and their frozen places), the seams' warps, drawing, and
    # writing to disk - logged with the end-of-scan summary below.
    spent = {"wait": 0.0, "warps": 0.0, "draw": 0.0, "write": 0.0}

    def band_of(y: int, live: bool = True):
        """(y, rows, {channel: uint16 band}) for the band starting at row y.

        `live`: the scan may still be adding fields, so wait for this band's
        and take the plan fresh. Not live, the plan is final and shared.
        """
        rows = min(BAND_ROWS, height - y)
        my0 = job.y0 + y / job.ky
        my1 = job.y0 + (y + rows) / job.ky
        if gate is not None and live:
            # Streaming: the band waits for the fields that touch it (and
            # their seams), then renders while the stage is still working on
            # the rest of the slide. The plan grows as the run does, so both
            # the fields and their seams are taken fresh for every band.
            t0 = time.monotonic()
            if not gate.wait_for(my0, my1):
                raise RuntimeError("stitching canceled")
            t1 = time.monotonic()
            job.plan.tiles = gate.tiles()
            job.plan.warps = gate.warps()
            t2 = time.monotonic()
            spent["wait"] += t1 - t0
            spent["warps"] += t2 - t1
        t3 = time.monotonic()
        planes = renderer.render_planes(job.plan, job.x0, my0, job.x1, my1,
                                        width, rows, channels)
        if gate is not None and live:
            spent["draw"] += time.monotonic() - t3
        out = {}
        for channel in channels:
            plane = None if planes is None else planes.pop(channel, None)
            if plane is None:
                out[channel] = np.zeros((rows, width), np.uint16)
            else:
                out[channel] = to_uint16(plane)
        return y, rows, out

    def streamed():
        """The bands in scan order: one at a time while the scan runs, then
        the rest together once the gate has closed."""
        for i, y in enumerate(starts):
            if gate.closed_at is not None and len(starts) - i > 1:
                break
            yield band_of(y)
        else:
            return
        # The run is over: nothing more arrives and every field's place can
        # be frozen, so the plan is taken once - the gate's warps are not
        # safe to rebuild from several threads - and the bands are drawn in
        # parallel. One at a time, the last row's 3-4 bands were 2-5 s of
        # the wait at the end of a whole slide (more with the disk busy).
        if not gate.wait_for(job.y0, job.y1):
            raise RuntimeError("stitching canceled")
        job.plan.tiles = gate.tiles()
        job.plan.warps = gate.warps()
        yield from _in_order(lambda y: band_of(y, live=False), starts[i:],
                             tail_workers, should_abort)

    try:
        for channel in channels:
            final = job.path_for(channel)
            partial = final.with_name(final.stem + ".part.tif")
            partials[channel] = (partial, final)
            files[channel] = BandFile(
                partial, (height, width),
                photometric="minisblack",
                resolution=(1e4 / job.um_per_px, 1e4 / job.um_per_px),
                resolutionunit="CENTIMETER",
                description=description,
            )
        done = 0
        late = 0                     # bands finished after the scan ended
        bands_in_order = (_in_order(band_of, starts, workers, should_abort)
                          if gate is None else streamed())

        def put(y, bands):
            for channel, band in bands.items():
                files[channel].write(y, band)

        for y, rows, bands in bands_in_order:
            if should_abort is not None and should_abort():
                raise RuntimeError("stitching canceled")
            ended = gate is not None and gate.closed_at is not None
            late += 1 if ended else 0
            t4 = time.monotonic()
            # Written on their own thread, WRITE_AHEAD bands deep, while the
            # next band draws. Plain writes (BandFile): no flush per band,
            # no big flush at the end, nor (mapped, until 2026-10-08) the
            # whole image held in this process's memory - but a write waits
            # for the disk once the system's cache is full, and on the USB
            # drive (~55 MB/s) a 20x row of three sections, 12 GB of images,
            # spent 222 s of the band loop writing, after drawing, and was
            # 1.5 min behind at the last field (9 Oct 2026). What "writing"
            # counts now is the wait for the writer to have room.
            pending.append(writer.submit(put, y, bands))
            bands = None
            while len(pending) > WRITE_AHEAD:
                pending.popleft().result()
            if gate is not None and not ended:
                spent["write"] += time.monotonic() - t4
            done += 1
            if progress is not None:
                progress(0.15 + 0.85 * done / total,
                         f"{names}  {100.0 * done / total:.0f}%")
        while pending:
            pending.popleft().result()
        t_drawn = time.monotonic()
        for channel in channels:
            files[channel].close()
        t_flushed = time.monotonic()
    except BaseException:
        for fut in pending:
            fut.cancel()
        writer.shutdown(wait=True)
        for f in files.values():
            f.close()
        files.clear()
        for partial, _final in partials.values():
            try:
                partial.unlink()
            except OSError:
                pass
        raise
    writer.shutdown(wait=True)
    files.clear()
    for channel in channels:
        partial, final = partials[channel]
        os.replace(partial, final)
        written.append(StitchedSource(channel=channel, path=str(final), folder=str(job.folder),
                                      x0=job.x0, y0=job.y0, x1=job.x1, y1=job.y1,
                                      kx=job.kx, ky=job.ky,
                                      blend=bool(job.plan.blend), flatten=bool(job.flatten)))
        log.info("stitched %s: %s (%d x %d px, %.3f um/px)", channel, final, width,
                 height, job.um_per_px)
    closed = getattr(gate, "closed_at", None)
    if closed is not None:
        # What the end of the scan waited for, by part: the seconds between
        # the last field and the files have been 2-19 s from run to run.
        t_done = time.monotonic()
        log.info("streamed stitch: %.1f s after the scan ended - %d of %d "
                 "band(s) left to draw (until %.1f s), files closed in %.2f s, "
                 "renamed %.2f s; during the scan %d band(s): "
                 "waiting %.0f s, warps %.0f s, drawing %.0f s, writing %.0f s",
                 t_done - closed, late, total, max(0.0, t_drawn - closed),
                 t_flushed - t_drawn, t_done - t_flushed, total - late,
                 spent["wait"], spent["warps"], spent["draw"], spent["write"])
    return written


def stitched_complete(job: StitchJob) -> bool:
    """Whether every channel of the job has its finished file on disk."""
    return all(job.path_for(c).exists() for c in job.channels)


def remove_tiles(job: StitchJob) -> int:
    """Delete the job's tile frames - only once its stitched images exist.

    The sidecars (records.jsonl, acquisition.json) stay: they document the
    run. The Fiji tile configurations go, since they name files that no
    longer exist.
    """
    if not stitched_complete(job):
        raise RuntimeError(f"{job.folder}: stitched images are not all written - "
                           "keeping the tiles")
    removed = 0
    for path in job.tile_files:
        try:
            path.unlink()
            removed += 1
        except FileNotFoundError:
            pass
    for cfg in job.folder.glob(TILE_CONFIG_GLOB):
        try:
            cfg.unlink()
        except OSError:
            pass
    log.info("removed %d tile image(s) from %s (stitched images kept)", removed, job.folder)
    return removed
