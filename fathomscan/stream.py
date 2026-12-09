"""Writing the stitched image WHILE the scan is still running.

A stitched slide took ~3 minutes to write after a ~4 minute scan - most of
an hour a day, spent watching a progress bar with the stage already idle.
Almost none of that work actually needs the whole slide: an output band only
needs the fields that touch it, and those are finished long before the run
is. This gates the ordinary band loop in stitch.write_job on per-band
readiness, so the write follows the stage instead of waiting for it.

What makes it safe to write a band early is that nothing about a band's
pixels changes later:

* the canvas rectangle is computed from the PLANNED grid, not from the
  fields that happen to have arrived, so it cannot move;
* every field sits at its stage-lattice position (detail.plan_from_mosaic),
  known before the scan starts - plus, when fields are placed by their seams,
  an offset solved from the seams measured so far and FROZEN before the
  field's first band is written (Registration, below): a band never sees a
  field move;
* the illumination profile is the stored lamp reference, fixed for the whole
  run - what a run measures about the lamp is applied to the REFERENCE at
  the end, for later runs (mosaic.refined_reference), precisely so that the
  early and late bands of one file cannot disagree;
* a band's seams are measured by the seam scout, which finishes a seam as
  soon as its two fields are on disk, and both its passes run there, so a
  seam measured during the scan and one measured afterwards give the same
  knots (seamwarp.measure_seam);
* a field's brightness gain in each channel (seamwarp.solve_gains, from the
  seams' own brightness ratios) is solved and FROZEN with its offset, the
  fields already written entering as constants, so the gains never change
  under a written band either.

If a run is aborted, `finish` releases the bands whose fields will never
come; they render from whatever did arrive, exactly as the old end-of-scan
path would have.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, replace
from typing import Callable, Optional

import numpy as np

from .seamwarp import field_of

log = logging.getLogger(__name__)

# How long a band may wait for its fields before the gate gives up on them.
# Generous: a field can take seconds when the focus has to hunt, and the
# alternative to waiting is a hole in the archive.
FIELD_TIMEOUT_S = 240.0
# Rows of fields held back before their offsets are frozen and their bands
# written, when fields are placed by their seams. Replayed through this gate
# on fs_4's 285 refereed seams (3 Oct 2026), median / 90th percentile:
# freezing each row the moment it is complete (its seams to the next row not
# yet measured) 0.23 / 0.67 um; one row behind 0.21 / 0.65; two 0.20 / 0.63;
# solving after the scan 0.19 / 0.57. With the first, biased sub-pixel fit
# freezing at once had left an X tail of 1.8 um - sections that meet only
# across glass drifted apart along their own chains of Y seams - and holding
# a row back is still what was measured on the microscope (0.21 um). It
# costs the end of a whole slide one more row of bands, ~2 s.
LOOKAHEAD_ROWS = 1
# How long a band may wait for the seam scout to catch up with fields that
# have arrived, before it is written with the offsets known so far.
SEAM_WAIT_S = 20.0


@dataclass
class Registration:
    """How a gate places fields by their seams (seamwarp.solve_positions)."""

    floor_px: float                  # the solver's outlier floor, mosaic px
    max_px: float                    # the most any field may move, mosaic px
    # The seam scout has measured every seam this field has with the fields
    # before it (SeamScout.processed); None: do not wait for it.
    measured: Optional[Callable[[str], bool]] = None
    lookahead: int = LOOKAHEAD_ROWS
    # Channels whose fields are leveled by their seams' brightness ratios
    # (seamwarp.solve_gains); empty: no gains, as before 22 Oct 2026.
    gains: tuple = ()


class BandGate:
    """Per-band readiness for a stitch that runs during the scan.

    Fed from the GUI thread as fields are placed; read by the stitch worker.
    Everything shared is under one lock, and the worker only ever WAITS - it
    never touches the mosaic, so the two threads share nothing but this.
    """

    def __init__(self, planned: list, tile_px: tuple[int, int],
                 n_channels: int = 1, store=None,
                 register: Optional[Registration] = None) -> None:
        """`planned` is every field's (left, top) in mosaic pixels, in the
        order the scan will visit them. With `register`, fields are placed by
        their seams' rigid shifts (store.rigid_shifts), each row frozen once
        `register.lookahead` rows after it are in."""
        self._lock = threading.Condition()
        self._planned = list(planned)
        self._tops = [top for _, top in planned]
        self._have: dict[int, set] = {}
        self._tile_px = tile_px
        self._n_channels = max(1, int(n_channels))
        self._store = store
        self._closed = False
        # When close() was called (time.monotonic): what the writer still had
        # to do after it is the wait the end of the scan sees (write_job logs it).
        self.closed_at: Optional[float] = None
        self._aborted = False
        # hold(): no band is released until release() (or HOLD_MAX_S)
        self._held_at: Optional[float] = None
        self._warps: dict = {}
        self._warp_applied: dict = {}       # seamwarp.update_warps' memory
        self._warp_version = None
        self._tiles: list = []
        self._reg = register
        # The planned rows, in the order the scan reaches them, and the last
        # planned index of each: a row's offsets are frozen once the rows
        # after it have arrived.
        self._row_of: list[int] = []
        tops: list[float] = []
        for _, top in self._planned:
            for r, t in enumerate(tops):
                if abs(t - top) < 0.25 * tile_px[1]:
                    break
            else:
                r = len(tops)
                tops.append(top)
            self._row_of.append(r)
        self._row_last = [0] * len(tops)
        for i, r in enumerate(self._row_of):
            self._row_last[r] = max(self._row_last[r], i)
        self._field: dict[int, str] = {}         # planned index -> field id
        self._frozen: dict[str, tuple] = {}      # field id -> (dx, dy) mosaic px
        # channel -> {field id: log gain}, frozen with the offsets; and each
        # channel's constant step per seam direction from the last solve
        self._gains: dict[str, dict] = {}
        self.gain_steps: dict[str, dict] = {}
        # channel -> {row: log lamp level} held once the row is frozen (seamwarp.lamp_steps), and the lamp steps
        # found: [(channel, first row, log step)]
        self._lamp: dict[str, dict] = {}
        self._lamp_seen: set = set()
        self.lamp_events: list = []
        self._released = 0                      # rows below this are frozen
        self._final = False
        self._seam_wait = None
        self._scout_late = False
        self.reg_stats: dict = {}

    # ---------------------------------------------------------- scan side

    def arrived(self, index: int, tile) -> None:
        """One field's channel is on disk and placed at its lattice corner."""
        with self._lock:
            self._have.setdefault(index, set()).add(tile.channel)
            self._tiles.append(tile)
            if tile.source:
                self._field[index] = field_of(tile.source)
            self._lock.notify_all()

    def index_for(self, left: float, top: float) -> Optional[int]:
        """Which planned field this placement is, by position."""
        best, dist = None, 1.0
        for i, (l, t) in enumerate(self._planned):
            d = abs(l - left) + abs(t - top)
            if d < dist:
                best, dist = i, d
        return best

    def tiles(self) -> list:
        """Every arrived tile, a frozen field's moved by its offset and
        scaled by its gain in that tile's channel."""
        with self._lock:
            tiles = list(self._tiles)
            frozen = dict(self._frozen)
            gains = {c: dict(g) for c, g in self._gains.items()}
        if not frozen and not gains:
            return tiles
        out = []
        for t in tiles:
            f = field_of(t.source) if t.source else None
            off = frozen.get(f) if f is not None else None
            lg = gains.get(t.channel, {}).get(f) if f is not None else None
            if off is not None:
                t = replace(t, left=t.left + off[0], top=t.top + off[1],
                            lattice=(t.left, t.top))
            if lg:
                t = replace(t, gain=float(t.gain * np.exp(lg)))
            out.append(t)
        return out

    def gains(self) -> dict:
        """The gains frozen so far: {channel: {field: gain}} (multipliers)."""
        with self._lock:
            return {c: {f: float(np.exp(v)) for f, v in g.items()}
                    for c, g in self._gains.items()}

    @property
    def registering(self) -> bool:
        return self._reg is not None

    def offsets(self) -> dict:
        """The offsets frozen so far: {field: (dx, dy)} in mosaic px."""
        with self._lock:
            return dict(self._frozen)

    def final_offsets(self) -> dict:
        """Every field's offset, the rows not yet frozen solved and frozen now.

        For after close(): the writer and the window thread may both ask, and
        whichever is first does the solve - both get the same answer, which
        is the one the file is written with.
        """
        with self._lock:
            if self._reg is not None and not self._final and self._row_last:
                self._freeze(len(self._row_last) - 1)
            return dict(self._frozen)

    def close(self) -> None:
        """No more fields are coming - release anything still waiting."""
        with self._lock:
            self._closed = True
            if self.closed_at is None:
                self.closed_at = time.monotonic()
            self._lock.notify_all()

    def abort(self) -> None:
        with self._lock:
            self._aborted = True
            self._closed = True
            self._lock.notify_all()

    # A hold that nobody released is a bug; the file is not left unwritten.
    HOLD_MAX_S = 30.0

    def hold(self) -> None:
        """Release no more bands until release(): the end of a scan holds the
        writer while the leveling decides whether its file is still wanted -
        drawing bands then only slowed that decision (all six cores busy:
        10x, 8 Oct 2026). A band already being drawn finishes."""
        with self._lock:
            self._held_at = time.monotonic()

    def release(self) -> None:
        with self._lock:
            self._held_at = None
            self._lock.notify_all()

    # -------------------------------------------------------- writer side

    def _touching(self, y0: float, y1: float) -> list[int]:
        th = self._tile_px[1]
        # A field may sit up to max_px off its lattice row once placed by its
        # seams, so a band waits for the fields that could reach it.
        m = self._reg.max_px if self._reg is not None else 0.0
        return [i for i, top in enumerate(self._tops)
                if top - m < y1 and top + th + m > y0]

    def _ready(self, index: int) -> bool:
        return len(self._have.get(index, ())) >= self._n_channels

    def rank(self, y0: float, y1: float) -> int:
        """How late in the scan this band's last field arrives.

        The planned list is in scan order, so the largest index in the band
        is the field it must wait for - which is what makes the writer follow
        the stage instead of the canvas. Placing by seams, a band waits for
        its last row to be frozen, i.e. for the rows after it.
        """
        want = self._touching(y0, y1)
        if not want:
            return -1
        if self._reg is None or not self._row_last:
            return max(want)
        row = max(self._row_of[i] for i in want)
        return self._row_last[min(row + self._reg.lookahead, len(self._row_last) - 1)]

    def _freeze(self, row: int) -> None:
        """Solve from every rigid shift measured so far and freeze rows <= row.

        Under the lock. Fields already frozen enter the solve as constants -
        they have been written - so only the newer rows move.
        """
        from .seamwarp import solve_positions               # noqa: PLC0415
        known = set(self._field.values())
        shifts = {}
        if self._store is not None:
            shifts = {k: v for k, v in self._store.rigid_shifts().items()
                      if k[0] in known and k[1] in known}
        try:
            off, stats = solve_positions(shifts, floor_px=self._reg.floor_px,
                                         frozen=self._frozen, min_seams=1,
                                         max_px=self._reg.max_px)
        except Exception as exc:                          # noqa: BLE001
            log.warning("seam registration: solve failed (%s) - rows up to %d "
                        "keep the lattice", exc, row)
            off, stats = dict(self._frozen), {}
        for i, f in self._field.items():
            if self._row_of[i] <= row and f not in self._frozen:
                self._frozen[f] = tuple(off.get(f, (0.0, 0.0)))
        if self._reg.gains and self._store is not None:
            self._freeze_gains(row, known)
        self._released = max(self._released, row + 1)
        self._final = self._released >= len(self._row_last)
        if stats:
            self.reg_stats = stats

    def _freeze_gains(self, row: int, known: set) -> None:
        """Each leveled channel's gains for the rows up to `row`, solved from
        every seam measured so far among the fields that have arrived, the
        fields already frozen held. Under the lock."""
        from .seamwarp import solve_gains                   # noqa: PLC0415
        due = [f for i, f in self._field.items() if self._row_of[i] <= row]
        rows = {f: self._row_of[i] for i, f in self._field.items()}
        levels_by = {c: {k: v for k, v in self._store.levels(c).items()
                         if k[0] in known and k[1] in known}
                     for c in self._reg.gains}
        targets = self._lamp_targets(levels_by, rows, row)
        for channel in self._reg.gains:
            have = self._gains.setdefault(channel, {})
            levels = levels_by[channel]
            try:
                g, steps = solve_gains(levels, frozen=have, fields=known, rows=rows,
                                       row_targets=targets.get(channel))
            except Exception as exc:                      # noqa: BLE001
                log.warning("seam leveling (%s): solve failed (%s) - rows up "
                            "to %d keep gain 1", channel, exc, row)
                g, steps = {}, {}
            for f in due:
                if f not in have:
                    have[f] = float(g.get(f, 0.0))
            if steps:
                self.gain_steps[channel] = steps

    def _lamp_targets(self, levels_by: dict, rows: dict, row: int) -> dict:
        """Each leveled channel's lamp level per row (seamwarp.lamp_steps), a row's held once it is frozen - its
        band is written - and the rows after it following on from there. New lamp steps are logged and kept in
        lamp_events. Under the lock."""
        from .seamwarp import lamp_steps                    # noqa: PLC0415
        try:
            fresh, events = lamp_steps(levels_by, rows)
        except Exception as exc:                          # noqa: BLE001
            log.warning("lamp steps: not measured (%s) - rows held at gain 1", exc)
            return {c: dict(t) for c, t in self._lamp.items()}
        out: dict = {}
        for channel, t in fresh.items():
            held = self._lamp.setdefault(channel, {})
            last = max((r for r in held), default=None)
            shift = held[last] - t.get(last, 0.0) if last is not None else 0.0
            cur = dict(held)
            for r, v in t.items():
                if r not in held:
                    cur[r] = v + shift
            for r in range(row + 1):
                if r not in held and r in cur:
                    held[r] = cur[r]
            out[channel] = cur
        for channel, r, step in events:
            if (channel, r) not in self._lamp_seen:
                self._lamp_seen.add((channel, r))
                self.lamp_events.append((channel, r, step))
                log.warning("lamp %s: from row %d %s %.0f%% (its seams with the row before, against the other "
                            "channels') - leveled", channel, r, "dimmer by" if step > 0 else "brighter by",
                            100 * abs(np.expm1(-step)))
        return out

    def _release(self, row: int) -> bool:
        """Freeze rows up to `row` if the rows after them are in. Under the lock.

        "In" means arrived in every channel AND measured by the seam scout -
        the solve is only as good as the seams it has. A scout that falls
        more than SEAM_WAIT_S behind is not waited for again.
        """
        if row < self._released:
            return True
        if not self._closed:
            ahead = min(row + self._reg.lookahead, len(self._row_last) - 1)
            last = self._row_last[ahead]
            if not all(self._ready(i) for i in range(last + 1)):
                return False
            measured = self._reg.measured
            if measured is not None and not self._scout_late:
                behind = [f for i, f in self._field.items()
                          if i <= last and not measured(f)]
                if behind:
                    now = time.monotonic()
                    if self._seam_wait is None:
                        self._seam_wait = now
                    if now - self._seam_wait < SEAM_WAIT_S:
                        return False
                    # Once, not per row: a scout this far behind (or gone)
                    # would otherwise cost every row the whole wait.
                    self._scout_late = True
                    log.warning("seam registration: the seam scout is %d "
                                "field(s) behind - placing the rest of the run "
                                "with whatever seams it has measured",
                                len(behind))
            self._seam_wait = None
            self._freeze(row)
        else:
            self._freeze(len(self._row_last) - 1)
        return True

    def wait_for(self, y0: float, y1: float) -> bool:
        """Block until every field touching this band has arrived.

        False means the run was canceled. A closed gate returns True with
        whatever arrived: an aborted run still gets its partial archive.
        """
        with self._lock:
            while True:
                if self._aborted:
                    return False
                if self._held_at is not None:
                    if time.monotonic() - self._held_at < self.HOLD_MAX_S:
                        self._lock.wait(timeout=0.25)
                        continue
                    log.warning("stitched band writer held for %.0f s - "
                                "writing on", self.HOLD_MAX_S)
                    self._held_at = None
                want = self._touching(y0, y1)
                missing = [i for i in want if not self._ready(i)]
                if not missing:
                    if self._reg is None or not want:
                        return True
                    # Placing by seams: the band's rows must be frozen too.
                    if self._release(max(self._row_of[i] for i in want)):
                        return True
                    # Waiting on the seam scout, which does not notify.
                    self._lock.wait(timeout=0.05)
                    continue
                if self._closed:
                    log.info("stitched band at %.0f-%.0f: %d field(s) never "
                             "arrived - writing what the run captured",
                             y0, y1, len(missing))
                    if self._reg is not None and want:
                        self._release(max(self._row_of[i] for i in want))
                    return True
                if not self._lock.wait(timeout=FIELD_TIMEOUT_S):
                    log.warning("stitched band at %.0f-%.0f waited %.0f s for "
                                "%d field(s) - writing without them",
                                y0, y1, FIELD_TIMEOUT_S, len(missing))
                    if self._reg is not None and want:
                        # Whatever is there is placed - and frozen - now, so
                        # the next band cannot draw it somewhere else.
                        self._freeze(max(self._row_of[i] for i in want))
                    return True

    def warps(self) -> dict:
        """Warp fields for every seam the scout has finished so far.

        Placed by their seams, the fields' warps only bend (bend_only).
        """
        if self._store is None:
            return {}
        with self._lock:
            version = (len(self._tiles), self._released)
        if version == self._warp_version:
            return self._warps
        from .seamwarp import update_warps                  # noqa: PLC0415
        tiles = self.tiles()
        update_warps(self._warps, self._warp_applied, tiles, self._store,
                     self._tile_px, registered=self._reg is not None)
        if self._reg is not None and self._reg.gains:
            self._level_seams(tiles)
        self._warp_version = version
        return self._warps

    def _level_seams(self, tiles: list) -> None:
        """What each leveled channel's seams still disagree by once the
        frozen gains are in - about the constant step per direction - taken
        half by each field inside the overlap (seamwarp.FieldWarp
        .channel_levels), in place of the measuring channel's knot levels,
        which were read before any gain. A seam with no knots gets a flat
        edge to carry it."""
        from .seamwarp import LEVEL_MAX, FieldWarp, find_pairs, pair_key  # noqa: PLC0415
        with self._lock:
            gains = {c: dict(g) for c, g in self._gains.items()}
        tw, th = self._tile_px
        first: dict = {}
        for t in tiles:
            if t.source:
                first.setdefault(field_of(t.source), t)
        pairs = find_pairs(list(first.values()), tw, th)
        for channel in self._reg.gains:
            g = gains.get(channel, {})
            levels = self._store.levels(channel)
            for fid in first:
                if fid in g:
                    fw = self._warps.setdefault(fid, FieldWarp())
                    fw.channel_levels.setdefault(channel, {})
            for kind, (a, b) in pairs:
                key = pair_key(kind, a, b)
                fa, fb = key[0], key[1]
                if fa not in g or fb not in g or key not in levels:
                    continue
                lev = float(np.clip(np.exp(levels[key] - (g[fb] - g[fa])),
                                    1.0 / LEVEL_MAX, LEVEL_MAX))
                if kind == "x":
                    ea, eb, band = "r", "l", max(2.0, tw - abs(a.left - b.left))
                else:
                    ea, eb, band = "b", "t", max(2.0, th - abs(a.top - b.top))
                for fid, edge, mult in ((fa, ea, np.sqrt(1.0 / lev)), (fb, eb, np.sqrt(lev))):
                    fw = self._warps.setdefault(fid, FieldWarp())
                    if edge not in fw.edges:
                        z = np.zeros(2, np.float32)
                        fw.edges[edge] = (np.array([0.0, 1.0]), z, z.copy(), band,
                                          np.ones(2, np.float32), np.ones(2, np.float32))
                    fw.channel_levels.setdefault(channel, {})[edge] = float(mult)


def planned_corners(mosaic, positions) -> list:
    """Every planned field's (left, top) in mosaic pixels, in scan order.

    Taken from the grid the scan is ABOUT to walk, at the stage-lattice
    positions the archive renders from, so the canvas rectangle and each
    field's place in it are known before the first field exists.
    """
    return [mosaic._corner_pxf(x_um, y_um) for x_um, y_um in positions]


def canvas_rect(corners: list, tile_px: tuple[int, int],
                frame_px: tuple[int, int]) -> tuple:
    """(x0, y0, x1, y1, kx, ky, width, height) for the planned canvas.

    The same arithmetic stitch_jobs does on the fields it has, applied to the
    fields the run is going to have - so a streamed file and an end-of-scan
    one describe the same rectangle.
    """
    tw, th = tile_px
    fh, fw = frame_px
    kx, ky = fw / float(tw), fh / float(th)
    x0 = min(left for left, _ in corners)
    y0 = min(top for _, top in corners)
    width = max(1, int(round((max(left + tw for left, _ in corners) - x0) * kx)))
    height = max(1, int(round((max(top + th for _, top in corners) - y0) * ky)))
    return (x0, y0, x0 + width / kx, y0 + height / ky, kx, ky, width, height)
