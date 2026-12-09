"""The scan engine: move, autofocus, image every channel, save with metadata.

The loop order is deliberately XY -> autofocus -> channels, so each field is
focused once and then imaged in every wavelength before the stage moves. Doing
it the other way round would autofocus once per channel and triple the
autofocus overhead for no benefit.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import tifffile

from .adaptivefocus import AdaptiveFocus
from . import waits
from .camera import Camera, CameraError, SOFTWARE
from .finefocus import LEAD_S as FOCUS_LEAD_S
from .finefocus import sweep as fine_focus_sweep
from .finefocus import sweep_lazy as fine_focus_sweep_lazy
from .focus import plane_from_tuple
from .hardware import ChannelSpec, Scope, ScopeError
from .tiling import (
    GridSpec,
    Tile,
    compute_grid,
    default_filename,
    grid_to_dict,
    pixel_size_from_fov,
    write_tile_configuration,
)

log = logging.getLogger(__name__)


def _accepts(fn, name: str) -> bool:
    """Whether a callable takes the keyword `name` - the real stage and camera
    do, the test fakes and other hardware may not."""
    import inspect                                           # noqa: PLC0415
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


# A peak this far above its baseline is a real feature; anything shallower is
# mostly measurement noise. One constant, used both to clamp what the stage
# APPLIES (smooth_focus) and to tell the adaptive model which measurements may
# reset its trust (observe(weak=...)) - the two judgements must agree, or the
# stage refuses a measurement the model is punished for.
STRONG_PEAK = 1.5


def smooth_focus(measured_um: float, predicted_um: Optional[float],
                 contrast: float, smooth_um: float,
                 strong: float = STRONG_PEAK) -> float:
    """The focus to APPLY, given what was measured and what was expected.

    A weak-peaked verify (contrast under `strong`) is mostly measurement
    noise; letting it drag the stage tens of micrometers off the neighbors'
    surface creates the very focus difference the seams then blend across.
    Clamp such a measurement to within `smooth_um` of the prediction. A
    strong peak is a real feature and is honoured in full, and with no
    prediction there is nothing to clamp toward.
    """
    if (predicted_um is None or smooth_um <= 0 or contrast >= strong):
        return measured_um
    residual = measured_um - predicted_um
    if abs(residual) <= smooth_um:
        return measured_um
    return predicted_um + (smooth_um if residual > 0 else -smooth_um)


ProgressFn = Callable[["Progress"], None]
AbortFn = Callable[[], bool]
# (record, frame) for each image as it is saved, so a caller can build a live
# mosaic. Raising from it must not take the scan down - see run().
ImageFn = Callable[[dict, np.ndarray], None]


# The floor on how much of the USED area two neighbors must share: nothing,
# but they must meet - a crop that pulls the painted parts of two neighbors
# apart leaves unpainted gaps, which nobody asks for. Anything above that is
# the user's trade between fields and blend band. Was 5 % (a blend band at
# every seam) until 2026-10-03; by then a 5 % scan's fields were already
# placed by the calibrated geometry alone (gui.DEFAULT_OVERLAP_PCT), and the
# blend narrows with the overlap rather than failing (detail.ARCHIVE_RAMP_UM).
MIN_USED_OVERLAP = 0.0


def specimen_bin_for(mag: Optional[float]) -> int:
    """The empty-field test's pixel averaging for an objective (finefocus.specimen_smoothness's bin_px): 1 up to
    5x, 2 at 10x, 4 at 20x - the test asks whether neighboring pixels share structure, and at higher
    magnification a pixel is too small a part of a nucleus for its step to stand above shot noise. Shared by a
    scan's sweeps (ScanConfig.focus_profile) and the window's Auto focus / Fine focus buttons, which went without
    it until 2026-11-06: at 20x every button sweep read solid tissue as "nothing to focus on" (1.00x)."""
    mag = float(mag or 0.0)
    if mag <= 5.0:
        return 1
    return max(1, int(round(0.8 * mag / 4.0)))


@dataclass
class ScanConfig:
    corner_a: tuple[float, float]
    corner_b: tuple[float, float]
    fov_um: tuple[float, float]
    channels: list[ChannelSpec]
    output_dir: Path
    min_overlap: float = 0.10
    serpentine: bool = True
    autofocus: bool = True
    autofocus_timeout_ms: int = 10_000
    autofocus_scan: bool = False
    autofocus_recover: bool = True
    max_autofocus_failures: int = 5
    # Recovery needs a height known to work, and at the first field there is no
    # such height yet. Probe this many positions across the grid before saving
    # anything, so a failure at the first field has somewhere to fall back to.
    focus_seed_probes: int = 5
    # Where the IMAGE tries to find the specimen before the laser is asked: the
    # first field, then the grid's middle (then its quarter points, if more).
    # A whole slide opens on its empty corner, where one image sweep finds
    # nothing, and the laser seed that followed cost ~9 s from Start to the
    # first field plus a lock at each of the next four (2026-10-02: 8.9 s
    # against 1.1 s for a region that opens on tissue). Its middle is where
    # the specimen is. Two, because each failed probe costs ~1.5 s and a full
    # sweep of exposures when focus is far off and only the laser can help.
    image_seed_probes: int = 2
    # With the laser off, the image is the only way to find the specimen. When no normal sweep at those probes
    # sees anything - a slide that sits higher or lower than the last one, beyond the opening sweep's reach -
    # one sweep this wide, at this spacing, looks for it before the scan starts (2026-10-14: a re-seated slide's
    # 95 fields all read "nothing to focus on" and were imaged where the slide before was in focus).
    wide_focus_span_um: float = 600.0
    wide_focus_step_um: float = 30.0
    # Mid-scan, a lock has somewhere to fall back to, so it may not wait the
    # full autofocus timeout. Healthy locks took 0.4-1.4 s; referenced on the
    # tissue, a lock from above crawled for 4-10 s (2026-10-02) to a height
    # the image sweep then corrected anyway.
    recovery_lock_timeout_ms: int = 3_000
    # A field whose sweep saw nothing to focus on - bare glass between or
    # beside the sections - says nothing about where focus is, and relighting
    # the laser after it cost 4-10 s per occurrence on a whole slide
    # (2026-10-02). Only this many such fields in a row, which could mean
    # focus really is lost, relight it.
    flat_fields_before_laser: int = 3
    # z = a*x + b*y + c, in micrometers, from three or more focused points.
    # Applied after each XY move. Works with or without autofocus: on its own it
    # is a complete alternative, and combined it gives autofocus a good start.
    focus_plane: Optional[tuple[float, float, float]] = None
    # Image-based refinement after the HL04 has placed the stage. The HL04
    # tracks the coverslip; the tissue sits below it at a depth that varies, so
    # a short sweep scored on the image itself is what actually puts the
    # section in focus. Costs one short exposure per step per field.
    fine_focus: bool = False
    # A 60 um sweep put the peak at its own edge on real sections, so wider.
    # 50 ms of exposure: the sweep runs at the channel's full scan intensity,
    # where 50 ms lands around a tenth of range - ample to RANK frames, which
    # is all focusing needs - and the sweep is most of a field's light dose,
    # so its exposure is kept as short as the ranking allows. (An earlier
    # 150 ms default dated from testing at 10% LED, where 50 ms really was
    # too dim; at full intensity it is not.)
    fine_focus_span_um: float = 120.0
    fine_focus_steps: int = 9
    fine_focus_exposure_us: float = 50_000.0
    # Bin the sensor during a focus sweep. Not a compromise: measured on brain
    # sections the peak lands at the same height binned or not, and the
    # metric's contrast goes from 1.152 - on top of the min_contrast gate, so
    # sweeps were being thrown out as flat - to 4.771. See Camera.set_binning.
    # Saved images are restored to `image_binning` around the sweep.
    focus_binning: int = 2
    # Binning for the SAVED images - a scientific choice, not a default worth
    # guessing, so the GUI asks. 2x2 sums four wells: signal x4 against shot
    # noise x2, so a quarter of the exposure gives the same SNR per binned
    # pixel, and readout falls with the pixel count too. Measured on this rig
    # (BFS-U3-123S6M, 2026-08-21):
    #
    #   bin 1: readout 110-120 ms, 1300 ms exposure over 3 channels, 0.68 um/px
    #   bin 2: readout  40- 45 ms,  325 ms for the same SNR,          1.36 um/px
    #
    # The um/px are at the 5x objective and scale with magnification; the
    # readout and exposure figures do not depend on it.
    #
    # About half off a ~2.6 s field. It is NOT free: a spectrum of the sharpest
    # brain tile carries 2.2x the noise floor above the bin-2 Nyquist, so real
    # detail is lost on the sharpest fields. Three of four tiles showed only
    # noise there.
    image_binning: int = 1
    fine_focus_channel: Optional[str] = None      # None = first enabled channel
    fine_focus_min_contrast: float = 1.15
    # Measured optics vs nominal: true um/px = nominal um/px x this, per axis.
    # The nominal pixel size divides the FoV boxes by the sensor dimensions;
    # Check geometry measured the real optics at 0.9843 of that (x ratio
    # 0.99848 for y). The live mosaic has applied it since 2026-08-21 - but
    # TileConfiguration, the tiles' TIFF resolution tags and pixel_size_um
    # were all still written at NOMINAL scale, so the app's own stitcher
    # placed every pair ~1.6% of a step too close: +36.8 um of doubling at
    # every X seam and -30.8 at every Y seam of scan_20260823_201008,
    # constant to +/-0.5 um across the slide ("many seams are ghosted",
    # 2026-08-23). The preview looked right while the stitched files were
    # wrong, in both imaging modes, which is exactly that split.
    pixel_scale_x: float = 1.0
    pixel_scale_y: float = 1.0
    # Where recent image-verified work focused near this region, if known.
    # The first field's image seed starts its sweep from the CURRENT height,
    # and an objective parked hundreds of micrometers away used to make that
    # sweep escalate or fail into the laser ladder (tens of seconds). Moving
    # to the remembered plane first makes the one short sweep the common case.
    start_focus_hint_um: Optional[float] = None
    # Where the tissue sits from the laser lock on this slide - tissue height
    # minus lock height, um, negative below - as recent runs nearby measured it
    # (the window reads it from their records). None: assume
    # -tissue_below_glass_um. The lock-to-tissue distance depends on the
    # HL04's reference and the mounting, not on this instrument: 2026-10-02 it
    # was +380 um referenced on the coverslip and -60..+130 on the tissue, so
    # a fixed 65 um below left the first field's bracket short or pointing
    # the wrong way. Fields of THIS run that lock and then find their own peak
    # replace it as soon as there is one.
    lock_to_tissue_um: Optional[float] = None
    # Reuse neighboring fields' answers instead of sweeping the full span
    # everywhere: the tissue's offset from the laser lock varies slowly across
    # a slide, so most fields need only a short confirming sweep - or, once
    # the predictions have proven themselves, none at all.
    adaptive_focus: bool = True
    # How closely a prediction must match the measurement to count as
    # agreement; three in a row and the field is trusted with no sweep at
    # all. 10 um, not the original 5: this rig's specimen surface is ~8-9 um
    # rms rough, so 5 rarely earned trust on real tissue (8 trusts against 41
    # verifies on a typical run) while 10 roughly doubles it - about 10% off
    # the scan for ~3% on the worst-focused tiles, a trade the user chose
    # explicitly on 2026-08-21. Adjustable per scan from the Acquisition box.
    adaptive_tol_um: float = 10.0
    # Trusted fields between focus audits (AdaptiveFocus.verify_every), and
    # the unit its audit run-length growth scales from. Measured 2026-08-26,
    # paired seams on one 45-field region: 7 is quality-neutral against 4
    # (X -0.005 / Y -0.002 median over 38 shared seams) but on a region this
    # short the verify count barely moves (10 vs 12-13 - qualification, not
    # cadence, dominates) so the time saving sits inside the +/-0.1 s/field
    # run-to-run noise. At 10 the saving is real (verify x8, 1.00 s/field
    # against 1.22) and the X seams PAY for it: -1.6% median, worse on 63% -
    # too trusting. Never 10 without re-checking seams.
    #
    # 1 since 2026-10-01, judged on focus itself rather than on seams: against
    # a z-stack ground truth on a 108-field brain-slide region, three runs of
    # each interleaved, an audit after every trusted field (the interval still
    # doubling with passed audits, to at most 4) put 97.5% of fields within
    # the depth of field (95% CI 94.4-99.7) where 4 put 89.8% (83.6-95.4):
    # +7.7 points (1.5-14.2), paired P = 0.046, for 6 s more on a 54-s scan
    # (0.16 -> 0.21 s of focus per field). Trusting longer runs is what let
    # the prediction drift off the section between checks. Verifying every
    # field (no trust at all) reached 99.7% for a further 11 s - +2.2 points
    # over 1, not significant (P = 0.12). A replay of the scan on saved
    # z-stacks predicted all three within those intervals.
    focus_audit_every: int = 1
    # Fraction of each frame that reaches the stitched output. The rest is
    # still captured and still used for registration - it is simply not
    # painted, because the illuminator fills ~12.4 mm of this 17.5 mm sensor
    # and the frame's outer rim is dim, noisy after flat-fielding, and where
    # every seam lands. The grid steps by usable_fraction x fov, so coverage
    # and the blend band survive the crop. Measured 2026-08-26 at 385 nm:
    #
    #   crop   worst corner   noise there   tiles
    #   1.00       0.119         2.90x      1.00x
    #   0.95       0.166         2.46x      1.00x
    #   0.90       0.246         2.02x      1.06x
    #   0.85       0.358         1.67x      1.19x
    #
    # 1.0 keeps the old behavior.
    usable_fraction: float = 1.0
    # min_overlap is measured on the ORIGINAL frame. Cropped tiles must
    # still at least meet EACH OTHER (MIN_USED_OVERLAP): below zero overlap
    # of their usable areas, the crop would leave unpainted gaps.
    # The verify tier probes lazily: center and +/-15 um, extending a step
    # only when the peak sits on an end. Same +/-30 um capture and the same
    # three-point vertex as the fixed five-sample sweep - the two unused
    # samples were pure capture range, so a correct prediction stops paying
    # for them. Off = the fixed five-sample verify, kept for comparison.
    lazy_verify: bool = True
    # Smooth the focus surface (2026-08-21, the user's own proposal): a
    # verify sweep with a WEAK peak is mostly measurement noise - the logs
    # show neighbor-to-neighbor focus jumping +17/-13/+2/-16 um in a
    # random-walk pattern no real surface follows - and every such jump is a
    # focus DIFFERENCE the two sides of a seam then blend across. When a
    # weak-peaked verify disagrees with the neighbors' surface by more than
    # this, the applied focus is clamped to the surface +/- this margin; the
    # RAW measurement still feeds the model, so a real trend is learned and
    # followed. Strong peaks (>= 1.5x) are honoured in full - a decisive
    # measurement outranks any model. 0 disables.
    #
    # OFF since 2026-10-07 (was 6). Scored against z-stack truths, the weak
    # peaks it held back were not noise: on 460 clamped fields of the 14 4x
    # whole-slide runs of 2026-10-03 the raw measurement was off by a median
    # 2.43 um and the clamped height by 3.00 (88% against 85% within the
    # depth of field; the raw one closer on 51% of fields - a coin toss), so
    # it bought smoother focus between neighbors (a median step of 5.6 um
    # instead of 8.1, well inside +/-10 um) with focus. At 10x and 20x it did
    # real harm (see focus_profile). A positive value brings it back up to
    # 5x; above 5x focus_profile() keeps it off.
    focus_smooth_um: float = 0.0
    # Extra pause after the stage reports itself idle. It is belt and braces:
    # move_xy already waits on the controller's own settle criterion, which
    # since the 2026-08-20 retune is genuine rather than nominal - position
    # sampled for 500 ms after wait_until_idle returns shows 0.0 nm of drift.
    # Halved rather than removed, because the encoder measures the STAGE and
    # this pause also covers whatever the microscope frame is doing, which
    # nothing here can see.
    #
    # MEASURED on the specimen, 2026-08-23, and 25 ms is the knee - keep it.
    # Real 2320 um scan steps, 125 ms exposure at bin 2, three repeats per
    # point, each frame compared against one taken after a 500 ms settle at
    # the same place:
    #
    #     settle    worst shift      worst sharpness
    #       0 ms    0.11 px          0.899   <- 10% blur, plainly moving
    #       5 ms    0.16 px          0.970
    #      10 ms    0.10 px          0.978
    #      20 ms    0.12 px          0.983
    #      25 ms    0.08 px          0.997   <- settled
    #      40 ms    0.08 px          1.004
    #      80 ms    0.15 px          1.013
    #
    # The POSITION is already still at 0 ms - shift shows no trend at all,
    # 0.08-0.16 px everywhere including 80 ms, which is phase correlation's
    # own noise floor. What the pause buys is the FRAME ringing down, and
    # only sharpness sees it. Cutting to 10 ms would cost ~2% sharpness to
    # save 15 ms a field; cutting to 0 costs 10%. Metric scatter is ~1% (80 ms
    # reads above 40 ms), so treat 25 vs 40 as indistinguishable.
    settle_ms: float = 25.0
    pixel_format: str = "Mono16"
    gain_db: float = 0.0
    trigger: str = SOFTWARE
    trigger_pulse_ms: float = 10.0
    grab_timeout_ms: int = 15_000
    invert_stitch_x: bool = False
    invert_stitch_y: bool = False
    # What the run leaves on disk. Tiles are always written during the run -
    # the stitched images are built from them afterwards - and removed at the
    # end if only the stitched images were wanted. Recorded here so the sidecar
    # says what was kept.
    save_tiles: bool = True
    save_stitched: bool = True
    # How much the HL04 laser is used. "every" locks at every field (what the
    # scan did until 2026-08-19); "seed" locks only where the image sweep
    # cannot be trusted to find focus on its own - the first fields, and
    # recovery after a sweep fails; "off" never lights it, which needs the
    # specimen roughly in focus before the run starts. Measured on this
    # instrument: the lock costs ~1.4 s of the ~10 s field and its coverslip
    # reading predicts the tissue plane WORSE than the neighboring fields do
    # (median miss 8-12 um against 5 um), so "seed" is both faster and more
    # accurate on a contiguous scan.
    laser_af_mode: str = "seed"
    # Where the specimen sits below the coverslip the laser locks on, and how
    # wide to hunt for it. The laser returns to whatever plane the stored
    # autofocus reference names, which after a slide change - or with no
    # reference set at all - can be the glass itself. A scan therefore cannot
    # assume the lock has put it near the tissue: the FIRST field brackets
    # this range before its ordinary sweep. Measured on this instrument at
    # 40-90 um below the lock.
    tissue_below_glass_um: float = 65.0
    coarse_span_um: float = 200.0
    # Where this run's images go. Normally left None and a fresh
    # scan_<timestamp> folder is made inside output_dir. A run split across
    # several scan areas sets it, so every area lands in ONE timestamped
    # folder - scan_<timestamp>/area1, .../area2 - rather than each area
    # making its own folder with its own timestamp.
    run_dir: Optional[Path] = None
    # The objective's magnification, for focus_profile(). None = the settings
    # as given (what every scan did before 2026-10-06).
    objective_mag: Optional[float] = None

    def focus_profile(self) -> dict:
        """The focus sampling this objective needs, from the settings given.

        The verify step, the trust tolerance and the full sweep's step count
        were all tuned at 4-5x, where the depth of field is about +/-10 um.
        At 10x/0.45 it is about +/-2 um, and on 2026-10-06 (one brain section,
        55 fields, 1 um z-stack truth at every field, three runs) the 4x
        settings put 20% of fields within it, median 3.6 um off: a 15 um
        verify step fits its vertex badly on a curve whose top is ~12 um wide,
        and a 4 um trust tolerance lets a trusted field sit two depths of field
        off. With the step at 6 um (4 extensions, the same +/-30 um reach), the
        tolerance at 2 um and the full sweep at 10 um spacing: 40%, then 55%
        with the empty-field test scaled too (specimen_bin) - median 1.8 um,
        87% within 5 um, for ~7 s more on a 30 s scan.

        The verify step then went to 4 um (7 extensions, gate 1.01): the 6-um
        three-point vertex sat ~1 um deep on these flat-topped, asymmetric
        curves. Replayed on saved stacks of one section: 60 -> 71% in focus.
        On the instrument, two sections, both steps on the same grid, one
        z-stack truth each (2026-10-07): 62 -> 71% of 105 fields in focus
        (exact McNemar P = 0.031), median error 1.46 -> 1.05 um (Wilcoxon
        P = 0.001), for ~2 s more per section.

        The SPAN is not touched: it covers where focus might be - section
        thickness, tilt, surface roughness - none of which shrinks with the
        objective (2026-08-22). Only the sampling inside it follows the depth
        of field. Up to 5x everything is exactly as given.
        """
        mag = float(self.objective_mag or 0.0)
        if mag <= 5.0:
            return {"scale": 1.0, "verify_step_um": 15.0, "verify_extensions": 2,
                    "tol_um": float(self.adaptive_tol_um), "steps": int(self.fine_focus_steps),
                    "specimen_bin": 1, "verify_min_contrast": 1.06, "trust": True,
                    "smooth_um": float(self.focus_smooth_um)}
        k = 4.0 / mag                                   # 0.4 at 10x, 0.2 at 20x
        step = 10.0 * k                                 # 4 um at 10x
        return {"scale": k, "verify_step_um": step,
                "verify_extensions": max(2, int(np.ceil(28.0 / step - 1e-9))),
                "tol_um": float(self.adaptive_tol_um) * min(1.0, 1.25 * k),
                "steps": max(int(self.fine_focus_steps),
                             int(np.ceil(self.fine_focus_span_um / (25.0 * k) - 1e-9)) + 1),
                "specimen_bin": specimen_bin_for(mag),
                # The verify sweep's own flatness gate: the drop from its
                # middle sample to its ends grows with the square of the step,
                # so 1.06 at 15 um is ~1.005 at 4 um. Left at 1.06, it threw out
                # 14 of 55 good verify sweeps on a 10x section (a flat-topped
                # curve ~40 um wide; the full sweep each then cost moved
                # focus by 0-5 um) for 0.2 s a field. Floored at 1.01, the
                # setting measured with the 4-um step (2026-10-07).
                "verify_min_contrast": max(1.01, 1.0 + 0.06 * (step / 15.0) ** 2),
                # No trusted (unswept) fields: at 10x a prediction from the
                # neighbors misses by a median ~4 um against a +/-2 um depth
                # of field - 19% of 21 trusted fields were in focus on
                # 2026-10-06, the worst 28 um off, while the verified fields
                # of the same run were 66%. A verify costs ~0.2 s there.
                "trust": False,
                # No weak-peak clamp (focus_smooth_um). A verify sweep this fine
                # rarely reaches STRONG_PEAK on a flat-topped section, so the
                # clamp pulled good measurements back to the neighbors'
                # surface. Scored against z-stack truths (2026-10-07), the
                # clamped fields' raw measurements were off by a median 0.62 um
                # at 10x (32 fields, 91% within the depth of field) and the
                # clamped heights by 2.59 um (28%); at 20x 1.73 against 4.44 um
                # (27 fields; 85% against 48% at >=95% of the best sharpness).
                "smooth_um": 0.0}

    def active_channels(self) -> list[ChannelSpec]:
        return [c for c in self.channels if c.enabled]

    def field_um(self) -> tuple[float, float]:
        """The size one frame really covers on the slide, per axis.

        `fov_um` is the nominal field and the pixel scales are the measured
        correction to it, so this is what neighboring frames actually share.
        Spacing the grid by the nominal field instead left every overlap
        smaller than asked for by the scale error: on the 4x objective, at
        0.98 of nominal, a 10 % minimum came out as 8.3 % in Y
        (scan_20260929_160445), and Check geometry could not even measure
        those seams.
        """
        return (self.fov_um[0] * self.pixel_scale_x, self.fov_um[1] * self.pixel_scale_y)

    LASER_MODES = ("every", "seed", "off")

    def effective_laser_mode(self) -> str:
        """The mode actually in force.

        With the image sweep switched off there is nothing but the laser to
        focus with, so the sparing modes cannot apply.
        """
        mode = self.laser_af_mode if self.laser_af_mode in self.LASER_MODES else "seed"
        if not self.autofocus:
            return "off"
        if not self.fine_focus:
            return "every"
        return mode

    def validate(self) -> None:
        if self.laser_af_mode not in self.LASER_MODES:
            raise ValueError(f"laser_af_mode must be one of {self.LASER_MODES}, "
                             f"got {self.laser_af_mode!r}")
        if not (self.save_tiles or self.save_stitched):
            raise ValueError("nothing would be saved: keep the tile images, the "
                             "stitched images, or both")
        if not self.active_channels():
            raise ValueError("no channels enabled")
        names = [c.name for c in self.active_channels()]
        if len(set(names)) != len(names):
            raise ValueError(f"channel names must be unique, got {names}")
        if self.fov_um[0] <= 0 or self.fov_um[1] <= 0:
            raise ValueError(f"field of view must be positive, got {self.fov_um}")
        if not 0.0 <= self.min_overlap < 1.0:
            raise ValueError(f"overlap must be 0..1, got {self.min_overlap}")
        if self.fine_focus:
            if self.fine_focus_steps < 3:
                raise ValueError(
                    f"fine focus needs at least 3 steps, got {self.fine_focus_steps}")
            if self.fine_focus_span_um <= 0:
                raise ValueError(
                    f"fine focus span must be positive, got {self.fine_focus_span_um}")
            if self.fine_focus_channel is not None and \
                    self.fine_focus_channel not in [c.name for c in self.active_channels()]:
                raise ValueError(
                    f"fine focus channel {self.fine_focus_channel!r} is not an "
                    f"enabled channel")

    def fine_focus_spec(self) -> Optional[ChannelSpec]:
        """Which channel to focus on: the named one, else the first enabled."""
        active = self.active_channels()
        if not active:
            return None
        if self.fine_focus_channel is None:
            return active[0]
        return next((c for c in active if c.name == self.fine_focus_channel), active[0])


@dataclass
class Progress:
    tile_index: int
    n_tiles: int
    images_saved: int
    n_images: int
    elapsed_s: float
    eta_s: Optional[float]
    message: str = ""

    @property
    def fraction(self) -> float:
        return self.images_saved / self.n_images if self.n_images else 0.0


def new_run_dir(output_dir) -> Path:
    """An unused scan_<timestamp> folder under `output_dir`.

    The timestamp only resolves to the second, so aborting a scan and
    immediately restarting would otherwise collide; suffix rather than
    overwrite, because the existing directory holds real data. Returned but
    not created, so a caller can hang subfolders off it.
    """
    base = Path(output_dir) / f"scan_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    path, n = base, 1
    while path.exists():
        path = base.with_name(f"{base.name}_{n}")
        n += 1
    return path


class _TileWriter:
    """Writes tile TIFFs on their own thread, so a capture never waits on a disk.

    A frame is ~25 MB and takes about 40 ms to land; three channels per field
    made that ~0.12 s of every field spent watching a write finish, with the
    stage and the lamps idle. The camera hands back a fresh array each grab
    (`Camera.grab` copies), so the frame can simply be handed over - no extra
    copy, and nothing else refers to it.

    The queue is deliberately SHORT. It is not there to absorb a slow disk
    indefinitely - that would trade a bounded delay for unbounded memory at
    25 MB a frame - but to cover the gap between one write and the next
    capture. When it fills, submit() blocks, which is the correct behavior:
    the run slows to the speed of the disk instead of running out of memory.

    Failures are collected rather than raised on this thread, and the scan
    loop asks for them after each field. A write that fails still stops the
    run, just up to a few frames later than it used to - the cost of not
    waiting for every one.
    """

    def __init__(self, depth: int = 3) -> None:
        self.errors: list[tuple[str, Exception]] = []
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, depth))
        self._thread = threading.Thread(target=self._loop, name="zs-tilewriter",
                                        daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                write, path = item
                try:
                    write()
                except Exception as exc:                      # noqa: BLE001
                    log.error("writing %s failed: %s", path, exc)
                    self.errors.append((str(path), exc))
            finally:
                self._queue.task_done()

    def submit(self, write, path) -> None:
        """Queue one write. Blocks if the disk has fallen behind."""
        self._queue.put((write, path))

    def drain(self) -> None:
        """Wait until everything queued has been written."""
        self._queue.join()

    def close(self) -> None:
        """Finish what is queued, then stop the thread."""
        try:
            self._queue.put(None)
            self._queue.join()
        finally:
            self._thread.join(timeout=10.0)


def format_duration(seconds: float) -> str:
    """'45 s', '2 min 19 s', '1 h 05 min': a duration a person reads at a glance.

    Whole seconds, because that is what anyone timing a scan compares; the
    old '2.3 min' left the reader converting tenths of a minute.
    """
    s = max(0, int(round(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h} h {m:02d} min"
    return f"{m} min {sec:02d} s" if m else f"{sec} s"


# The most a run's recent lock-to-tissue measurements may disagree by and
# still be used: half a first-field bracket.
LOCK_OFFSET_SPREAD_UM = 100.0


@dataclass
class RunSummary:
    output_dir: Path
    n_tiles: int = 0
    n_images: int = 0
    failures: list[str] = field(default_factory=list)
    autofocus_misses: int = 0
    laser_locks: int = 0
    elapsed_s: float = 0.0
    aborted: bool = False
    # Tissue minus laser lock (um) as this run's locked fields measured it,
    # and over how many fields; None when no field both locked and swept.
    lock_to_tissue_um: Optional[float] = None
    lock_to_tissue_n: int = 0

    def describe(self) -> str:
        parts = [
            f"{self.n_images} image(s) from {self.n_tiles} tile(s) "
            f"in {format_duration(self.elapsed_s)}"
        ]
        if self.autofocus_misses:
            parts.append(f"{self.autofocus_misses} autofocus miss(es)")
        if self.laser_locks:
            parts.append(f"{self.laser_locks} laser lock(s)")
        if self.failures:
            parts.append(f"{len(self.failures)} failure(s)")
        if self.aborted:
            parts.append("ABORTED")
        return "; ".join(parts)


class Acquisition:
    def __init__(self, scope: Scope, camera: Camera, config: ScanConfig) -> None:
        self.scope = scope
        self.camera = camera
        self.config = config
        # Tissue minus lock, per field that locked and then found its own peak.
        self._lock_offsets: list[float] = []
        # The last focus sweep, so a field can tell "nothing here" from "lost".
        self._last_sweep = None
        # `min_overlap` is a fraction of the ORIGINAL frame - the overlap
        # registration actually gets, and the number a user can reason about
        # because it does not shift meaning when the crop changes. What has
        # to TILE, though, is the usable part, so convert:
        #
        #     step      = fov x (1 - min_overlap)
        #     used_ovl  = 1 - step / (usable x fov) = 1 - (1 - min_overlap)/f
        #
        # At usable_fraction 1.0 the two are identical, so nothing changes for
        # a scan that is not cropping. Below MIN_USED_OVERLAP the cropped
        # tiles would not meet at all - unpainted gaps - so the step is
        # tightened until they do, and it is said out loud.
        f = float(getattr(config, "usable_fraction", 1.0) or 1.0)
        used_overlap = 1.0 - (1.0 - config.min_overlap) / f if f < 1.0             else config.min_overlap
        if used_overlap < MIN_USED_OVERLAP:
            log.warning(
                "overlap %.1f%% of the frame leaves the USED areas %.1f%% "
                "apart at a %.0f%% crop - tightening the step so the tiles "
                "meet, as %.1f%% overlap would.",
                100 * config.min_overlap, 100 * (MIN_USED_OVERLAP - used_overlap),
                100 * f, 100 * (1.0 - f * (1.0 - MIN_USED_OVERLAP)))
            used_overlap = MIN_USED_OVERLAP
        field = config.field_um()
        grid_fov = (field[0] * f, field[1] * f)
        self.grid: GridSpec = compute_grid(
            config.corner_a, config.corner_b, grid_fov,
            used_overlap, config.serpentine,
        )
        self.records: list[dict] = []
        self._adaptive: Optional[AdaptiveFocus] = None
        self._focus_modes: dict[str, int] = {}

    # ------------------------------------------------------------------ helpers

    def estimate(self, per_tile_s: float = 3.0) -> str:
        n_img = len(self.grid) * len(self.config.active_channels())
        return (
            f"{self.grid.summary()}; {n_img} images; "
            f"~{len(self.grid) * per_tile_s / 60:.0f} min at {per_tile_s:.1f} s/tile"
        )

    def _run_dir(self) -> Path:
        """Where this run writes. A fresh directory, never reusing one."""
        if self.config.run_dir is not None:
            path = Path(self.config.run_dir)
            path.mkdir(parents=True, exist_ok=True)
            return path
        path = new_run_dir(self.config.output_dir)
        path.mkdir(parents=True)
        return path

    # ---------------------------------------------------------------------- run

    def run(
        self,
        on_progress: Optional[ProgressFn] = None,
        should_abort: Optional[AbortFn] = None,
        on_image: Optional[ImageFn] = None,
    ) -> RunSummary:
        cfg = self.config
        cfg.validate()
        channels = cfg.active_channels()
        out_dir = self._run_dir()
        summary = RunSummary(output_dir=out_dir)
        n_images_total = len(self.grid) * len(channels)
        started = time.time()

        # (time, images saved) samples, for a RECENT rate rather than the
        # whole-run average. A scan's opening fields are its most expensive -
        # the seed, the first learn sweeps, laser locks - before adaptive
        # focus starts trusting neighbors and skipping sweeps entirely.
        # Averaging over all of it kept the ETA anchored to a rate the scan
        # had already left behind: measured 2026-08-23, ~4.2 s/field early
        # against ~1.2 s/field once trusting, so the ETA read about three
        # times the pre-scan estimate and only crept down.
        rate_samples: list[tuple[float, int]] = []

        def report(msg: str, tile_i: int, saved: int) -> None:
            elapsed = time.time() - started
            eta = None
            if saved:
                rate_samples.append((elapsed, saved))
                # Over the last ~60 s of real work, but never fewer than a
                # handful of images, so the number is steady rather than
                # twitching with one slow field.
                cut = elapsed - 60.0
                base = next((s for s in rate_samples if s[0] >= cut),
                            rate_samples[0])
                if saved - base[1] < 5 and len(rate_samples) > 5:
                    base = rate_samples[-6]
                d_t, d_n = elapsed - base[0], saved - base[1]
                per_image = (d_t / d_n) if d_n > 0 else (elapsed / saved)
                eta = per_image * (n_images_total - saved)
            if on_progress:
                on_progress(Progress(tile_i, len(self.grid), saved, n_images_total,
                                     elapsed, eta, msg))

        jsonl = (out_dir / "records.jsonl").open("w", encoding="utf-8")
        saved = 0
        consecutive_af_failures = 0
        # Set after enough consecutive lock failures in the sparing modes:
        # from then on the scan stops asking the laser at all. The image
        # focus is the primary in those modes, and each failed lock costs
        # ~6 s of retry ladder.
        laser_given_up = False
        last_good_z: Optional[float] = None
        # Where the laser last locked (coverslip), distinct from last_good_z
        # (tissue, after fine focus): the lock must start from the former.
        last_lock_z: Optional[float] = None
        self._lock_offsets = []
        # Consecutive fields whose sweep saw nothing to focus on.
        flat_run = 0
        self._last_sweep = None
        plane = plane_from_tuple(cfg.focus_plane)
        if plane is not None:
            log.info("using focus plane: z = %.6g*x + %.6g*y + %.4f",
                     plane.a, plane.b, plane.c)
        prof = cfg.focus_profile()
        self._focus_profile = prof
        if prof["scale"] < 1.0:
            log.info("focus sampled for %.6gx: verify step %.1f um x%d, trust within %.1f um, "
                     "full sweep %d steps over %.0f um, empty-field test on %dx%d-averaged frames",
                     cfg.objective_mag, prof["verify_step_um"], prof["verify_extensions"],
                     prof["tol_um"], prof["steps"], cfg.fine_focus_span_um,
                     prof["specimen_bin"], prof["specimen_bin"])
        self._adaptive = AdaptiveFocus(cfg.fine_focus_span_um,
                                       prof["steps"],
                                       tol_um=prof["tol_um"],
                                       verify_every=cfg.focus_audit_every) \
            if (cfg.fine_focus and cfg.adaptive_focus) else None
        if self._adaptive is not None and not prof["trust"]:
            self._adaptive.trust_after = 10 ** 9           # every field verifies
        # (tile index, focus the previous field was captured at) while focus
        # is already on its way to that tile's prediction - _preposition_focus.
        self._prepos: Optional[tuple] = None
        self._focus_modes: dict[str, int] = {}
        # Seconds per phase, so a finished run can say where its time went
        # rather than being guessed at from log timestamps afterwards.
        self.timing: dict[str, float] = {}
        # Whether the camera is currently binned for focus. Owned by run();
        # anything that bins MUST route through this flag so the restore
        # before the captures can never be skipped.
        self._camera_binned = False
        # The imaging binning is applied AFTER configure() - see run()'s camera
        # setup. Setting it here, before, was undone by configure()'s
        # _reset_to_full_sensor while this flag went on claiming the sensor was
        # binned: in FAST mode (image_binning 2) the flag then made the first
        # focus sweep skip its own set_binning, so the seed swept at FULL
        # resolution. Measured 2026-08-23: 143 ms per grab against 71 at bin 2,
        # which is exactly the longer LED pulse the user could see, and only on
        # the first sweep - the per-field restore put the sensor right for
        # every field after it.
        laser_mode = cfg.effective_laser_mode()
        # The laser is optional hardware. Without it every lock request came
        # back "no autofocus is connected", which counted as a focus miss and
        # needed three consecutive failures before the run stopped asking -
        # three phantom misses in the summary and three warnings that read
        # like a fault rather than a microscope that simply has no laser on
        # it. Ask the instrument once instead.
        if laser_mode != "off" and not self.scope.info.autofocus:
            if cfg.fine_focus:
                log.info("no autofocus device is connected - focusing from "
                         "the image alone for this run")
                laser_mode = "off"
            else:
                log.warning(
                    "no autofocus device is connected and the image sweep is "
                    "switched off - nothing can focus this run; every field "
                    "will keep whatever height it starts at")
        # Set when the pre-scan image probe anchored the run; the per-tile
        # "not predicted yet" locks are then redundant. Defined here because
        # every path through the tile loop reads it.
        seeded_by_image = False
        # The seed's raw lock height when the fallback was moved off it by a
        # learned distance - the first unlocked field looks there too.
        seed_lock_z: Optional[float] = None
        seed_done: Optional[tuple] = None      # (tile index, its sweep result)
        # In the sparing modes the laser is lit only when the image sweep
        # cannot be relied on: at the start, and after a field that failed to
        # find a peak. This flag is that "cannot be relied on" state.
        laser_due = True
        if laser_mode != "every":
            log.info("laser autofocus: %s", {
                "seed": "first fields and recovery only - neighboring fields "
                        "predict focus better than the coverslip lock does",
                "off": "off - focus comes from the image alone; the specimen "
                       "must be roughly in focus before the run",
            }[laser_mode])

        writer = _TileWriter()

        def raise_write_errors() -> None:
            """Surface a failed write at the next field boundary."""
            if writer.errors:
                path, exc = writer.errors[0]
                raise OSError(f"could not write {path}: {exc}") from exc

        try:
            self.camera.configure(
                exposure_us=channels[0].exposure_us,
                gain_db=cfg.gain_db,
                pixel_format=cfg.pixel_format,
                trigger=cfg.trigger,
            )
            # AFTER configure, which resets the sensor to full frame. The flag
            # and the hardware have to agree from the very first sweep, or the
            # sweep skips a binning it never actually got.
            try:
                self.camera.set_binning(max(1, int(cfg.image_binning)))
                self._camera_binned = cfg.image_binning > 1
            except Exception as exc:  # noqa: BLE001
                self._camera_binned = False
                log.warning("could not set imaging binning %s: %s",
                            cfg.image_binning, exc)
            self.camera.start()
            # The autofocus laser is deliberately NOT switched on for the whole
            # run. It lands on the sensor as a saturated spot near the middle of
            # every frame, so it must only be lit while measuring focus, never
            # during an exposure. autofocus_once() switches it on per field and
            # off again, leaving it dark for the captures that follow.

            # Nothing is saved until a focus height is known to work, so a
            # failure at the very first field has somewhere to recover to.
            if laser_mode == "off":
                # No laser to find the specimen: the run starts from wherever
                # the operator left focus (or from the fitted plane), and the
                # first field's full sweep takes it from there.
                try:
                    last_good_z = self.scope.position_um()[2]
                    log.info("starting focus taken from the current height "
                             "(%.1f um) - the laser is off", last_good_z)
                except Exception as exc:  # noqa: BLE001
                    log.warning("could not read the starting focus: %s", exc)
                if (last_good_z is not None and cfg.fine_focus and cfg.adaptive_focus
                        and cfg.image_seed_probes > 0):
                    got = self._image_start(last_good_z, should_abort)
                    if got is None:
                        summary.failures.append(
                            "no focus found for this region: nothing to focus on within a "
                            f"{cfg.wide_focus_span_um:.0f} um sweep - the slide may sit far higher or "
                            "lower than the last one, or lie upside down (coverslip down); its fields were "
                            "imaged from the starting height")
                    else:
                        last_good_z, seed_done = got
                        if seed_done is None:
                            seeded_by_image = True
            elif cfg.autofocus:
                report("finding a starting focus", 0, 0)
                # Image first, laser second. The operator frames the region
                # with the live view, so a run almost always STARTS within a
                # sweep of the specimen - and on this rig the image is the
                # more reliable focus authority anyway (the 2026-08-21 log:
                # ~12 s of laser hunting, twice failing from where the sensor
                # "saw glass", before the image focused the field in 2 s).
                # One sweep costs ~1.5 s when it works; the laser ladder
                # stays as the fallback for a start nowhere near focus.
                # Adaptive focus is required: it is what carries the seed
                # forward as a prediction. Without it every field sweeps from
                # its neighbor's height and the per-field lock is the only
                # anchor - that configuration keeps its laser choreography.
                if (laser_mode == "seed" and cfg.fine_focus
                        and cfg.adaptive_focus):
                    tiles = list(self.grid)
                    first = tiles[0]
                    # The first field, then the middle and quarter points of
                    # the grid: a whole slide opens on its empty corner, and
                    # its middle is where the specimen almost certainly is.
                    spread = [tiles[i] for i in dict.fromkeys(
                        (len(tiles) // 2, len(tiles) // 4, (3 * len(tiles)) // 4))
                        if 0 < i < len(tiles)]
                    probes = ([first] + spread)[:max(1, cfg.image_seed_probes)]
                    z_from: Optional[float] = None
                    for k, ptile in enumerate(probes):
                        try:
                            self.scope.move_xy(ptile.x_um, ptile.y_um)
                            if k == 0:
                                if cfg.start_focus_hint_um is not None:
                                    here = self.scope.position_um()[2]
                                    if abs(here - cfg.start_focus_hint_um) > 50.0:
                                        log.info("starting the focus seed from the "
                                                 "remembered plane %.1f um (the axis "
                                                 "was at %.1f)",
                                                 cfg.start_focus_hint_um, here)
                                        self.scope.move_focus(cfg.start_focus_hint_um)
                                z_from = self.scope.position_um()[2]
                            elif z_from is not None:
                                # Every probe sweeps from the same height: the
                                # last one's sweep left focus somewhere arbitrary.
                                self.scope.move_focus(z_from)
                            if cfg.settle_ms:
                                time.sleep(cfg.settle_ms / 1000.0)
                            probe = self._follow_edge(self._fine_focus(should_abort),
                                                      should_abort)
                        except Exception as exc:  # noqa: BLE001
                            log.debug("image seed at %s failed (%s)", ptile.index, exc)
                            continue
                        if probe is not None and probe.moved:
                            last_good_z = probe.best_z
                            seeded_by_image = True
                            if ptile.index == first.index:
                                # The seed swept THIS field and found its peak,
                                # so the field's own opening sweep would measure
                                # the same thing again from the same height: on
                                # 2026-08-23 17:52 the seed moved -26.8 um and the
                                # [learn] sweep that followed moved -2.5, four
                                # seconds later. Hand the measurement on instead.
                                seed_done = (first.index, probe)
                            elif self._adaptive is not None:
                                # Measured, so the neighbors may lean on it.
                                self._adaptive.observe(ptile.x_um, ptile.y_um,
                                                       probe.best_z)
                            # The laser exists to seed; the image just did.
                            # Leave it dark unless a later field loses focus.
                            laser_due = False
                            log.info("starting focus from the image at %s: "
                                     "%.1f um (%s) - laser seed not needed",
                                     ptile.index, probe.best_z, probe.detail)
                            break
                        log.info("image seed: nothing to focus on at %s (%s)",
                                 ptile.index, probe.detail if probe is not None else "")
                    if not seeded_by_image and z_from is not None:
                        try:
                            self.scope.move_focus(z_from)     # where the laser starts
                        except Exception:  # noqa: BLE001
                            pass
                if not seeded_by_image:
                    log.info("looking for a starting focus height...")
                    last_good_z = self._seed_focus(plane, cfg.focus_seed_probes)
                    summary.laser_locks += 1
                    off, src = self.lock_to_tissue_um()
                    if last_good_z is not None and off is not None:
                        # The lock found the glass (or wherever the reference
                        # points); the height to fall back to is the tissue.
                        log.info("starting focus: the tissue sits %+.1f um from "
                                 "the lock (%s) - %.1f um", off, src,
                                 last_good_z + off)
                        seed_lock_z = last_good_z
                        last_good_z += off
                if last_good_z is None and laser_mode == "seed":
                    # The laser is the anchor here, not the focus. Without it
                    # the image sweep still has somewhere to start - wherever
                    # the operator left the objective - and a scan that can
                    # focus itself should not be stopped by a sulking sensor.
                    try:
                        last_good_z = self.scope.position_um()[2]
                    except Exception:  # noqa: BLE001
                        last_good_z = None
                    log.warning("the laser did not lock anywhere in this region; "
                                "focusing from the image alone, starting at %s",
                                f"{last_good_z:.1f} um" if last_good_z is not None
                                else "the current height")
                    summary.failures.append(
                        "the autofocus laser did not lock anywhere in the scan "
                        "region - the scan focused from the image alone")
                if last_good_z is None:
                    summary.aborted = True
                    message = (
                        "autofocus did not lock anywhere in the scan region, even "
                        "after hunting for the coverslip across the whole tracking "
                        "band, so nothing was imaged. Either the region is off the "
                        "coverslip, or the tracking band (set with the AF "
                        "reference) does not reach the glass here - slide tilt "
                        "can move it by hundreds of micrometers across a slide. "
                        "Drive to this region, press 'Auto focus' there to "
                        "re-anchor the reference, and start again."
                    )
                    summary.failures.append(message)
                    log.error("%s", message)
                    return summary

            report("starting", 0, 0)

            # The stage is only needed until the last frame of a field is in
            # hand; everything after - preview, report, sidecar, the writer -
            # is stage-free. So the NEXT field's move is issued right after
            # the last grab (see the end of the channel loop) and this
            # loop-top block finds it already in flight, paying only the
            # remainder of the travel. Measured 0.27 s of move per field,
            # ~0.1 s of which hides under the field's own tail this way.
            tiles = list(self.grid)
            premoved = None                    # tile index a move is in flight for

            for tile_i, tile in enumerate(tiles):
                if should_abort and should_abort():
                    summary.aborted = True
                    break

                try:
                    with self._timed("move"):
                        # The binning switch for the coming focus sweep rides
                        # inside the stage move: the switch touches only the
                        # camera and the move only the stage, so the ~70 ms
                        # stop-set-start disappears into the ~250 ms of travel.
                        # A scope that cannot split command from wait (test
                        # fakes, other stages) just moves; the sweep then bins
                        # for itself and everything still works.
                        split = hasattr(self.scope, "wait_xy_idle")
                        if premoved == tile.index:
                            pass                    # already on its way there
                        elif split:
                            self.scope.move_xy(tile.x_um, tile.y_um, wait=False)
                        else:
                            self.scope.move_xy(tile.x_um, tile.y_um)
                        premoved = None
                        if cfg.fine_focus and cfg.focus_binning > 1 \
                                and not self._camera_binned:
                            try:
                                self.camera.set_binning(cfg.focus_binning)
                                self._camera_binned = True
                            except Exception as exc:      # noqa: BLE001
                                log.warning("focus binning unavailable (%s); "
                                            "sweeping at full resolution", exc)
                        if split and hasattr(self.scope, "wait_xy_arrived"):
                            # On target and still, not the controller's idle:
                            # that comes 120-230 ms later, spent settling at
                            # a position already right (Scope.wait_xy_arrived).
                            self.scope.wait_xy_arrived(tile.x_um, tile.y_um)
                        elif split:
                            self.scope.wait_xy_idle()
                except ScopeError as exc:
                    summary.failures.append(f"{tile.index}: move failed: {exc}")
                    log.error("tile %s move failed: %s", tile.index, exc)
                    continue

                # Put focus on the fitted plane before anything else, so the
                # field is already close even if autofocus is off or fails.
                if plane is not None:
                    target_z = plane.z_at(tile.x_um, tile.y_um)
                    try:
                        self.scope.move_focus(target_z)
                    except Exception as exc:  # noqa: BLE001
                        summary.failures.append(f"{tile.index}: focus plane move failed: {exc}")
                        log.error("tile %s focus plane move failed: %s", tile.index, exc)

                if cfg.settle_ms:
                    with self._timed("settle"):
                        waits.sleep(cfg.settle_ms / 1000.0)

                # Whether to light the laser for this field. In "seed" mode
                # that is only where the neighbors cannot place the sweep -
                # the opening fields, and after one that found no peak.
                want_lock = False
                if laser_mode == "every":
                    want_lock = True
                elif laser_mode == "seed":
                    predicted = (self._adaptive.confident(tile.x_um, tile.y_um)
                                 if self._adaptive is not None else False)
                    # "Not predicted yet" only justifies a lock when nothing
                    # else anchored the opening fields. When the image seeded
                    # the run, the first field's learn sweep anchors from that
                    # height directly - a lock before it would re-introduce
                    # the very laser wait the image seed just removed.
                    want_lock = laser_due or (not predicted
                                              and not seeded_by_image)
                # A laser having a bad day must not tax the whole scan: each
                # failure costs ~6 s (retry ladder: lock, sensor search sweep,
                # band hunt), and on 2026-08-21 a run paid that on field after
                # field while the image focus was carrying the scan perfectly
                # well. In seed mode the laser is a convenience, not a
                # dependency - after enough consecutive failures, stop asking.
                # "every" mode keeps its own abort semantics below.
                if (laser_given_up and laser_mode != "every"):
                    want_lock = False

                af_ok, af_detail = (True, "disabled" if not want_lock else "")
                lock_here: Optional[float] = None      # where THIS field locked
                self._last_sweep = None                # this field's last sweep
                if want_lock:
                    summary.laser_locks += 1
                    # Lock from where the laser LAST locked, not from where
                    # fine focus left the objective. The tissue sits 50-70 um
                    # below the coverslip on this slide; starting the sensor
                    # from down there it cannot see the glass, fails, hunts,
                    # and finds an artefact at the band edge instead. One in
                    # three fields was failing this way and then imaged with
                    # no fine focus at all - those were the soft tiles.
                    if last_lock_z is not None and plane is None:
                        try:
                            with self._timed("prefocus"):
                                self.scope.move_focus(last_lock_z)
                        except Exception as exc:  # noqa: BLE001
                            log.debug("could not pre-position for the lock: %s", exc)
                    with self._timed("laser"):
                        # Mid-scan there is almost always a good height to
                        # fall back to, so a failed lock must fail FAST: the
                        # deep search ladder cost ~21 s per failing field on
                        # 2026-08-21 - twice, on fields the image then
                        # focused in 2 s - and it is only worth running when
                        # there is nothing to recover to.
                        recovering = last_good_z is not None or plane is not None
                        af_ok, af_detail = self.scope.autofocus_once(
                            (min(cfg.autofocus_timeout_ms, cfg.recovery_lock_timeout_ms)
                             if recovering else cfg.autofocus_timeout_ms),
                            cfg.autofocus_scan,
                            search_if_lost=not recovering,
                        )
                    if af_ok:
                        try:
                            last_lock_z = self.scope.position_um()[2]
                            lock_here = last_lock_z
                        except Exception:  # noqa: BLE001
                            pass
                    if af_ok:
                        consecutive_af_failures = 0
                        # last_good_z is updated after fine focus, below, so a
                        # recovering field lands on the tissue plane rather than
                        # on the coverslip above it.
                    else:
                        summary.autofocus_misses += 1
                        consecutive_af_failures += 1
                        log.warning("tile %s autofocus: %s", tile.index, af_detail)
                        if (laser_mode != "every" and not laser_given_up
                                and consecutive_af_failures >= 3):
                            laser_given_up = True
                            log.warning(
                                "the laser has failed %d fields in a row - "
                                "leaving it off for the rest of this scan and "
                                "focusing from the image alone (it was only "
                                "seeding; the neighbors carry it from here)",
                                consecutive_af_failures)

                        # A failed autofocus can leave the focus axis parked
                        # against its tracking limit. Left there, EVERY later
                        # field fails too and the rest of the scan is recorded
                        # at one wrong height - which is exactly how a whole
                        # run ends up focused on the coverslip. Put focus back
                        # where it last worked so the next field can recover.
                        if cfg.autofocus_recover and last_good_z is not None:
                            try:
                                self.scope.move_focus(last_good_z)
                                log.info("  focus returned to %.1f um", last_good_z)
                            except Exception as exc:  # noqa: BLE001
                                log.warning("  could not restore focus: %s", exc)

                        # A run that depends on the laser cannot continue
                        # without it. One that only uses it to recover can:
                        # the image sweep is the primary there, and a lock
                        # that will not take is a reason to lean on the
                        # neighbors, not to stop.
                        if (laser_mode == "every"
                                and consecutive_af_failures >= cfg.max_autofocus_failures):
                            summary.aborted = True
                            message = (
                                f"stopped after {consecutive_af_failures} autofocus "
                                f"failures in a row at {tile.index}: {af_detail}"
                            )
                            summary.failures.append(message)
                            log.error("%s", message)
                            break

                # The HL04 has put the coverslip where it belongs; this puts the
                # tissue underneath it in focus. Only worth doing where the
                # coarse step succeeded - refining around a height that is
                # already hundreds of micrometers out would just sweep a blur.
                ff_shift: Optional[float] = None
                ff_detail = ""
                ff_mode = ""
                # Fine focus runs whether or not the laser locked. When it did
                # not, focus has just been returned to the last GOOD tissue
                # height (or sits on the plane), which is a better place to
                # sweep from than anywhere else - and imaging blind from there
                # is exactly how the soft tiles were made. Only the adaptive
                # bookkeeping is skipped, since there is no lock to measure an
                # offset against.
                anchored = False
                if seed_done is not None and seed_done[0] == tile.index:
                    # Reuse the seed's sweep of this very field: the axis has
                    # not moved since, and sweeping again costs a full pass to
                    # re-measure a peak already in hand.
                    result = seed_done[1]
                    seed_done = None
                    ff_mode, ff_detail = "seeded", result.detail
                    ff_shift = result.shift_um if result.moved else None
                    anchored = bool(result.moved)
                    self._focus_modes["seeded"] = \
                        self._focus_modes.get("seeded", 0) + 1
                    if result.moved and self._adaptive is not None:
                        self._adaptive.observe(tile.x_um, tile.y_um,
                                               result.best_z)
                elif cfg.fine_focus and (af_ok or last_good_z is not None or plane is not None):
                    try:
                        if af_ok:
                            with self._timed("focus"):
                                ff_shift, ff_detail, ff_mode, anchored = \
                                    self._adaptive_fine_focus(tile, should_abort,
                                                              locked=want_lock)
                            seed_lock_z = None
                        else:
                            with self._timed("focus"):
                                result = self._follow_edge(
                                    self._fine_focus(should_abort), should_abort)
                                if ((result is None or not result.moved)
                                        and seed_lock_z is not None):
                                    # Nothing at the learned distance. Referenced
                                    # on the tissue, where the lock lands depends
                                    # on the side it comes from (2026-10-02: from
                                    # far below 159 um under the tissue, from near
                                    # it 140-156 um over), so a distance learned
                                    # from one can point the other way: look from
                                    # the lock itself before giving up.
                                    log.info("tile %s: nothing at the learned "
                                             "distance - sweeping from the lock "
                                             "itself (%.1f um)", tile.index, seed_lock_z)
                                    self.scope.move_focus(seed_lock_z)
                                    result = self._follow_edge(
                                        self._fine_focus(should_abort), should_abort)
                            seed_lock_z = None
                            self._focus_modes["no-lock"] = self._focus_modes.get("no-lock", 0) + 1
                            if result is not None and result.empty:
                                ff_mode = "empty"
                                ff_detail = result.detail
                            elif result is not None:
                                ff_mode = "no-lock"
                                ff_detail = result.detail
                                ff_shift = result.shift_um if result.moved else None
                                anchored = bool(result.moved)
                                if result.moved and self._adaptive is not None:
                                    # Measured without a lock, but measured: the
                                    # neighbors should still learn from it.
                                    self._adaptive.observe(tile.x_um, tile.y_um,
                                                           result.best_z)
                    except (CameraError, ScopeError) as exc:
                        summary.failures.append(f"{tile.index}: fine focus failed: {exc}")
                        log.error("tile %s fine focus failed: %s", tile.index, exc)
                    else:
                        if ff_shift is not None:
                            log.info("tile %s fine focus [%s] %+.1f um (%s)",
                                     tile.index, ff_mode, ff_shift, ff_detail)
                        elif ff_detail:
                            log.debug("tile %s fine focus [%s]: %s",
                                      tile.index, ff_mode, ff_detail)
                # Nothing here established a focus height: relight the laser
                # at the next field rather than predicting from a field that
                # never found its own peak.
                if not cfg.fine_focus:
                    laser_due = False
                elif anchored:
                    laser_due = False
                    flat_run = 0
                else:
                    last = self._last_sweep
                    flat = (last is not None and not last.moved
                            and (last.empty or last.contrast < cfg.fine_focus_min_contrast))
                    flat_run = flat_run + 1 if flat else 0
                    # Nothing here to focus on is not focus lost: the laser can
                    # only find the coverslip, and the next field's own sweep
                    # sets its focus from the neighbors. Several in a row may be.
                    laser_due = not (flat and last_good_z is not None
                                     and flat_run < cfg.flat_fields_before_laser)
                    if flat and not laser_due:
                        log.info("tile %s: nothing to focus on - the laser stays "
                                 "dark (the neighbors still place the next field)",
                                 tile.index)
                # A field that locked and then found its own peak has measured
                # this slide's lock-to-tissue distance; a trusted field never
                # swept, so it measured nothing.
                if (lock_here is not None and anchored
                        and ff_mode not in ("", "trust", "empty", "seeded")):
                    try:
                        off = self._focus_um() - lock_here
                    except Exception:  # noqa: BLE001
                        off = float("nan")
                    if np.isfinite(off) and abs(off) <= 1500.0:
                        self._lock_offsets.append(float(off))
                        log.info("tile %s: tissue %+.1f um from the laser lock",
                                 tile.index, off)

                # Read WHILE the first channel exposes rather than before it.
                # A stage readback is 48 ms of serial round-trip and the stage
                # does not move again until this field is finished, so the
                # answer is identical whenever it is taken - it just need not
                # be waited for. Joined before the first record is built, which
                # is the first moment the numbers are actually needed.
                readback: dict = {}

                def read_position() -> None:
                    try:
                        readback["pos"] = self.scope.position_um()
                    except Exception:  # noqa: BLE001
                        readback["pos"] = (tile.x_um, tile.y_um, float("nan"))

                reader = threading.Thread(target=read_position,
                                          name="zs-readback", daemon=True)
                with self._timed("readback"):
                    reader.start()

                def stage_position() -> tuple:
                    """The readback, waited for at the point of first use."""
                    if not readback:
                        reader.join(timeout=5.0)
                    return readback.get("pos",
                                        (tile.x_um, tile.y_um, float("nan")))

                if self._camera_binned and cfg.image_binning != cfg.focus_binning:
                    # Must happen before ANY real capture, whatever route the
                    # field took to get here - a sweep-binned save looks like
                    # a normal image and is not. Restores to the IMAGING
                    # binning, which is not necessarily 1.
                    #
                    # SKIPPED when the imaging and focus binnings are the
                    # same (FAST mode: both 2): the sensor is already right,
                    # and set_binning pays a full acquisition stop/start
                    # regardless of whether the value changes - a measured
                    # 0.08 s no-op on every field of the 2026-08-23 runs.
                    with self._timed("unbin"):
                        try:
                            self.camera.set_binning(cfg.image_binning)
                        except Exception as exc:              # noqa: BLE001
                            raise CameraError(
                                f"could not restore imaging binning "
                                f"{cfg.image_binning} after the focus sweep: "
                                f"{exc}") from exc
                        self._camera_binned = cfg.image_binning > 1
                # The sweep's final move was fire-and-forget so its settle
                # could hide under the binning restore above (when one runs).
                # The capture below must not start until the axis is truly
                # still - this is that wait, ~16 ms on an axis that has
                # already arrived, and it must happen whether or not the
                # binning needed restoring.
                if hasattr(self.scope, "wait_focus_arrived"):
                    # At the target, not the controller's idle 65 ms later
                    # (Scope.wait_focus_arrived).
                    with self._timed("settle"):
                        self.scope.wait_focus_arrived()
                elif hasattr(self.scope, "wait_focus_idle"):
                    with self._timed("settle"):
                        self.scope.wait_focus_idle()

                # A frame's exposure is over long before the frame is: the
                # sensor still reads it out for ~16 ms at bin 2 (Camera.grab's
                # after_exposure). This channel's lamp goes off in that window,
                # unwaited, and after the field's LAST exposure the stage
                # leaves for the next field under the last readout.
                #
                # Dark during the readout matters, not just for dose: this
                # global-shutter sensor still collects a little light while
                # it reads out (measured 2026-09-29, frames lit through the
                # readout vs dark from +2 ms: 385 none, 473 +0.9%, 568 +1.0%
                # overall and up to ~3% in dim background - a haze spread
                # across the frame, not signal). Lit through a readout while
                # the stage is already moving, that haze would be a smear.
                # So frames are now ~1% dimmer in 473/568 than before this
                # change, mostly where the tissue is dim.
                #
                # The next lamp is NOT lit in the readout: the camera's 25 ms
                # trigger hold-off paces the channels whatever the lamps do,
                # so lit early it only waited that out lit (177 ms a field
                # either way). It is lit as the hold-off ends instead
                # (_light). Hardware triggering and cameras without the hook
                # keep the plain sequence.
                overlapped = (cfg.trigger != "hardware"
                              and _accepts(self.camera.grab, "after_exposure"))
                nxt_tile = (tiles[tile_i + 1] if tile_i + 1 < len(tiles)
                            and hasattr(self.scope, "wait_xy_idle") else None)

                def premove(field_z: float) -> None:
                    """Send the stage - and focus, where the next field's height
                    is predicted - on to the next field."""
                    nonlocal premoved
                    if nxt_tile is None or (should_abort and should_abort()):
                        return
                    try:
                        self.scope.move_xy(nxt_tile.x_um, nxt_tile.y_um, wait=False)
                        premoved = nxt_tile.index
                    except Exception as exc:  # noqa: BLE001
                        premoved = None
                        log.debug("move prefetch declined: %s", exc)
                        return
                    self._preposition_focus(nxt_tile, field_z, plane)

                for spec in channels:
                    if should_abort and should_abort():
                        summary.aborted = True
                        break

                    def after_exposure(spec=spec) -> None:
                        with self._timed("  led_off"):
                            self._lamp_off(spec)
                        if spec is channels[-1]:
                            # The readback must be in hand before the stage
                            # leaves, or the departing position would be
                            # recorded against these images.
                            premove(stage_position()[2])

                    try:
                        with self._timed("capture"):
                            with self._timed("  cam_cfg"):
                                self._apply_camera(spec.exposure_us, spec.gain_db)
                            with self._timed("  led_on"):
                                self._light(spec)
                            if cfg.trigger == "hardware":
                                self.scope.trigger_camera(cfg.trigger_pulse_ms)
                            with self._timed("  grab"):
                                if overlapped:
                                    frame = self.camera.grab(
                                        cfg.grab_timeout_ms, after_exposure=after_exposure)
                                else:
                                    frame = self.camera.grab(cfg.grab_timeout_ms)
                    except (CameraError, ScopeError) as exc:
                        summary.failures.append(f"{tile.index} ch{spec.name}: {exc}")
                        log.error("tile %s channel %s failed: %s", tile.index, spec.name, exc)
                        self.scope.channel_off(spec)
                        continue
                    finally:
                        if not overlapped:
                            with self._timed("leds"):
                                self.scope.channel_off(spec)

                    ax, ay, az = stage_position()
                    # Without the exposure hook the stage leaves here instead,
                    # under this frame's preview/report/writer tail (~0.1 s of
                    # the measured 0.27 s move). Position was read FIRST -
                    # launching before the readback would record the
                    # departing stage's coordinates against this image.
                    if not overlapped and spec is channels[-1]:
                        premove(az)
                    # Recorded after fine focus, so the height a later failure
                    # falls back to is one that actually had the tissue in
                    # focus. A field focused from its neighbors counts: it was
                    # measured on the image, which is the thing being focused on.
                    if (af_ok or anchored) and az == az:      # az != NaN
                        last_good_z = az
                    record = {
                        "tile": tile.index,
                        "row": tile.row,
                        "col": tile.col,
                        "channel": spec.name,
                        "target_x_um": tile.x_um,
                        "target_y_um": tile.y_um,
                        "actual_x_um": ax,
                        "actual_y_um": ay,
                        "actual_z_um": az,
                        "exposure_us": spec.exposure_us,
                        "intensity": spec.intensity,
                        "led_channel": spec.led_channel,
                        "filter_position": spec.filter_position,
                        "laser_used": want_lock,
                        "autofocus_ok": af_ok,
                        "autofocus_detail": af_detail,
                        "laser_lock_z_um": lock_here,
                        "fine_focus_shift_um": ff_shift,
                        "fine_focus_mode": ff_mode,
                        "fine_focus_detail": ff_detail,
                        "timestamp": datetime.now().isoformat(timespec="milliseconds"),
                    }
                    fname = default_filename(tile, spec.name)
                    # Handed to the writer thread rather than written here.
                    # `record` is copied because the loop goes on to add
                    # "file" to it and the description must match what the
                    # sidecar says was captured.
                    with self._timed("save"):
                        path = out_dir / fname
                        writer.submit(
                            (lambda p=path, f=frame, r=dict(record):
                             self._save(p, f, r)), path)
                    record["file"] = fname
                    with self._timed("sidecar"):
                        self.records.append(record)
                        jsonl.write(json.dumps(record) + "\n")
                        jsonl.flush()
                    saved += 1
                    if on_image is not None:
                        # A display fault must never cost the run: the image is
                        # already on disk by this point. The full path travels
                        # under a private key so it never reaches the sidecar,
                        # which records the filename relative to its folder.
                        #
                        # Handed to the writer's queue rather than run here:
                        # the thumbnail work needs neither the stage nor the
                        # camera, and inline it cost the acquisition thread a
                        # measured 0.05 s per field. The writer preserves
                        # order, its close() drains before the run finishes,
                        # and the frame is shared read-only with _save exactly
                        # as it already was.
                        def show(rec=({**record,
                                       "_path": str(out_dir / fname)}),
                                 f=frame):
                            try:
                                on_image(rec, f)
                            except Exception as exc:  # noqa: BLE001
                                log.warning("live mosaic update failed: %s",
                                            exc)
                        with self._timed("preview"):
                            writer.submit((lambda s=show: s()), out_dir / fname)
                    with self._timed("report"):
                        report(f"{tile.index} ch{spec.name}", tile_i + 1, saved)

                raise_write_errors()
                if summary.aborted:
                    break

            summary.n_tiles = len({r["tile"] for r in self.records})
            summary.n_images = saved
            if self._lock_offsets:
                summary.lock_to_tissue_um = float(np.median(self._lock_offsets))
                summary.lock_to_tissue_n = len(self._lock_offsets)
                log.info("tissue from the laser lock: %+.1f um (median of %d "
                         "field(s), %+.1f to %+.1f)", summary.lock_to_tissue_um,
                         summary.lock_to_tissue_n, min(self._lock_offsets),
                         max(self._lock_offsets))
            if self._focus_modes:
                tally = ", ".join(f"{k} x{v}" for k, v in
                                  sorted(self._focus_modes.items()))
                log.info("adaptive focus: %s%s", tally,
                         f" ({self._adaptive.describe()})" if self._adaptive else "")
            # Measured, not guessed: the next optimisation should start here.
            timing = self.describe_timing(summary.n_tiles, time.time() - started)
            if timing:
                log.info("%s", timing)

        finally:
            # Before anything else that touches the folder: the sidecars read
            # the first tile back to record its pixel size, and a caller that
            # is told the run finished must find every file on disk.
            try:
                writer.close()
            except Exception as exc:                          # noqa: BLE001
                log.error("finishing tile writes failed: %s", exc)
            if writer.errors:
                log.error("%d tile(s) failed to write; first: %s",
                          len(writer.errors), writer.errors[0][1])
            jsonl.close()
            try:
                self.scope.all_leds_off()
            except Exception as exc:  # noqa: BLE001
                log.warning("all_leds_off failed: %s", exc)
            try:
                if self.config.autofocus:
                    self.scope.enable_laser(False)
            except Exception as exc:  # noqa: BLE001
                log.warning("laser off failed: %s", exc)
            try:
                self.camera.stop()
            except Exception as exc:  # noqa: BLE001
                log.warning("camera stop failed: %s", exc)
            # An abort can land mid focus-sweep with the sensor still binned;
            # without this the live preview inherits that state and fails.
            try:
                self.camera.set_binning(1)
            except Exception as exc:  # noqa: BLE001
                log.warning("binning restore failed: %s", exc)
            self._camera_binned = False

            summary.elapsed_s = time.time() - started
            try:
                self._write_sidecars(out_dir, summary)
            except Exception as exc:  # noqa: BLE001
                log.error("writing sidecars failed: %s", exc)

        return summary

    # --------------------------------------------------------------- fine focus

    # The lamp's own "on" round trip through the controller (led_on 0.03 s a
    # three-channel field, measured 2026-09-29).
    LAMP_ON_S = 0.010
    # How long a lamp is lit before its exposure starts - none. Measured
    # 2026-09-29 at a tissue field, the frame mean against a 30 ms lead:
    #
    #   lead     0      2      5      8 ms
    #   385    0.976  0.985  0.992  0.996
    #   473    0.994  0.996  0.998  1.000
    #   568    0.997  0.998  0.999  0.998
    #
    # but the light that a lead adds is not a sharper image: at 385 the
    # binned gradient energy over the mean fell as the lead grew (lead 0:
    # 1.015 of the old sequence's, 5 ms: 0.974, 30 ms: 0.955, 12 rounds) -
    # the specimen's emission changes over its first tens of milliseconds
    # lit. The old sequence lit ~1 ms ahead, so 0 keeps the images as they
    # were, and costs neither time nor dose. What matters is that it is the
    # same for every frame, which the dark hold-off now guarantees.
    # (Switching OFF needs no margin: off at the nominal end, or even 2 ms
    # before it, lost nothing.)
    LAMP_LEAD_S = 0.0

    def _light(self, spec: ChannelSpec) -> None:
        """Light a capture lamp LAMP_LEAD_S before its trigger, and no sooner.

        The camera's trigger hold-off (camera.MIN_TRIGGER_INTERVAL_S) paces
        the channels whatever the lamps do, and served lit it is dose with no
        signal. So it is served dark, with only the lamp's round trip and its
        lead overlapping its end - the trigger comes no later than it would
        have. Where the hold-off has already run out (a field's first frame),
        the lead is waited for here instead.
        """
        remaining = getattr(self.camera, "holdoff_remaining_s", None)
        if remaining is not None:
            waits.sleep(remaining() - self.LAMP_ON_S - self.LAMP_LEAD_S)
        self.scope.select_channel(spec)
        # The trigger then comes at whichever is later, this or the end of
        # the hold-off - never sooner than the lead.
        waits.sleep(self.LAMP_LEAD_S)

    def _lamp_off(self, spec: ChannelSpec) -> None:
        """Switch a lamp off without waiting for the controller's reply
        where the scope can (Scope.channel_off); otherwise wait."""
        if _accepts(self.scope.channel_off, "wait"):
            self.scope.channel_off(spec, wait=False)
        else:
            self.scope.channel_off(spec)

    # A first field's peak found beyond its sweep and this far from the grid's middle's (swept from the operator's
    # height) is not the specimen's: the middle's is taken (_image_start).
    START_MIDDLE_AGREE_UM = 20.0

    def _middle_check(self, t, z0: float, first_probe, should_abort: Optional[AbortFn] = None,
                      first_index=None):
        """_image_start's check of a first field's far peak at the grid's middle `t`: (height, None) to start from
        the middle's peak instead, or None - the first field's stands (the middle agrees, or sees nothing)."""
        try:
            self.scope.move_xy(t.x_um, t.y_um)
            self.scope.move_focus(z0)
            if self.config.settle_ms:
                time.sleep(self.config.settle_ms / 1000.0)
            mid = self._follow_edge(self._fine_focus(should_abort), should_abort)
        except Exception as exc:  # noqa: BLE001
            log.debug("start focus: the middle check at %s failed (%s)", t.index, exc)
            return None
        if mid is None or mid.empty or not mid.moved:
            log.info("start focus: the middle (%s) sees nothing - the first field's %.1f um stands", t.index,
                     first_probe.best_z)
            return None
        if abs(mid.best_z - first_probe.best_z) <= self.START_MIDDLE_AGREE_UM:
            log.info("start focus: the middle (%s) agrees, %.1f um", t.index, mid.best_z)
            return None
        log.warning("start focus: the first field's peak (%.1f um, %+.0f um from the starting height, beyond its "
                    "sweep) is not the middle's (%s: %.1f um) - starting from the middle's; the first field's "
                    "was something else in focus (dust on the coverslip?)", first_probe.best_z,
                    first_probe.best_z - z0, t.index, mid.best_z)
        if self._adaptive is not None:
            self._adaptive.observe(t.x_um, t.y_um, mid.best_z)
        # and when the scan reaches the first field, its sweep finding that height again is not fed to the model
        # (it put a trusted neighbor 23 um off in the simulation)
        self._rejected_start = (first_index, first_probe.best_z)
        return mid.best_z, None

    def _image_start(self, z0: float, should_abort: Optional[AbortFn] = None):
        """With the laser off: where to start focusing, from the image. The first field's sweep, then the grid's
        middle (image_seed_probes, as the laser's seed does), from `z0`; and if no normal sweep there sees the
        specimen, one wide sweep (wide_focus_span_um at wide_focus_step_um) at the middle, then a normal one where
        it was sharpest. Returns (height, (tile index, sweep) for the first field to take as its own, or None), or
        None - nothing found anywhere, focus back at `z0`."""
        cfg = self.config
        tiles = list(self.grid)
        if not tiles:
            return None
        first = tiles[0]
        spread = [tiles[i] for i in dict.fromkeys(
            (len(tiles) // 2, len(tiles) // 4, (3 * len(tiles)) // 4)) if 0 < i < len(tiles)]
        probes = ([first] + spread)[:max(1, cfg.image_seed_probes)]

        def settle():
            if cfg.settle_ms:
                time.sleep(cfg.settle_ms / 1000.0)
        for k, t in enumerate(probes):
            if should_abort is not None and should_abort():
                return None
            try:
                self.scope.move_xy(t.x_um, t.y_um)
                if k:
                    self.scope.move_focus(z0)           # each probe from the same height
                settle()
                probe = self._follow_edge(self._fine_focus(should_abort), should_abort)
            except Exception as exc:  # noqa: BLE001
                log.debug("image start at %s failed (%s)", t.index, exc)
                continue
            if probe is not None and probe.moved:
                if t.index == first.index and getattr(probe, "followed", 0) and spread:
                    # The first field's peak lay beyond its sweep, far from where the operator left focus: on an
                    # empty corner that is as likely dust on the coverslip as the specimen (1 Dec 2026, 10x: a
                    # peak 94 um above the tissue, and two rows imaged on it). The grid's middle, where the
                    # specimen almost certainly is, says which - swept from the operator's height.
                    mid = self._middle_check(spread[0], z0, probe, should_abort, first.index)
                    if mid is not None:
                        return mid
                    try:                                    # the first field's stands: back where its sweep was
                        self.scope.move_xy(t.x_um, t.y_um)
                        self.scope.move_focus(probe.best_z)
                    except Exception as exc:  # noqa: BLE001
                        log.debug("start focus: back to the first field failed (%s)", exc)
                        return probe.best_z, None
                log.info("starting focus from the image at %s: %.1f um (%s)", t.index, probe.best_z,
                         probe.detail)
                if t.index == first.index:
                    return probe.best_z, (first.index, probe)       # the first field's own sweep
                if self._adaptive is not None:
                    self._adaptive.observe(t.x_um, t.y_um, probe.best_z)
                return probe.best_z, None
            log.info("image start: nothing to focus on at %s (%s)", t.index,
                     probe.detail if probe is not None else "")
        # Nothing within a normal sweep at any probe: the slide sits further off. One wide sweep at the middle.
        t = probes[-1]
        lo, hi = self.scope.info.focus_limits_um
        half = cfg.wide_focus_span_um / 2.0
        if hi > lo:
            half = max(0.0, min(half, z0 - lo, hi - z0))
        if half <= cfg.fine_focus_span_um / 2.0:
            return None                                 # no room beyond the normal sweep
        steps = int(np.ceil(2.0 * half / max(cfg.wide_focus_step_um, 1.0))) + 1
        try:
            self.scope.move_xy(t.x_um, t.y_um)
            self.scope.move_focus(z0)
            settle()
            wide = self._fine_focus(should_abort, span_um=2.0 * half, steps=steps, centre_z=z0)
            found = None
            if wide is not None and wide.moved and not wide.empty:
                fine = self._follow_edge(self._fine_focus(should_abort), should_abort)
                found = fine.best_z if fine is not None and fine.moved else wide.best_z
        except Exception as exc:  # noqa: BLE001
            log.warning("the wide focus search failed: %s", exc)
            found = None
        if found is None:
            try:
                self.scope.move_focus(z0)
            except Exception:  # noqa: BLE001
                pass
            log.warning("starting focus: nothing to focus on within %.0f um of %.1f um at %d place(s) - the "
                        "slide may sit far higher or lower than the last, or lie upside down; scanning from "
                        "%.1f um",
                        2.0 * half, z0, len(probes), z0)
            return None
        log.warning("starting focus: nothing to focus on within a normal sweep of %.1f um; a wide sweep "
                    "(%.0f um, %d steps) at %s found the specimen at %.1f um (%+.1f um) - the slide sits higher "
                    "or lower than the last", z0, 2.0 * half, steps, t.index, found, found - z0)
        if self._adaptive is not None:
            self._adaptive.observe(t.x_um, t.y_um, found)
        return found, None

    def _follow_edge(self, result, should_abort: Optional[AbortFn] = None,
                     limit: int = 8):
        """Sweep on past the window's edge while the peak keeps landing there.

        A field with no lock sweeps from wherever focus was left - after a far
        start, from where a wandering lock happened to land - and a peak at
        the window's edge means the tissue lies beyond it. Taken as it was,
        the far start of 2026-10-02 saved its first field 86 um off focus at
        such an edge. Each further sweep is centered on the edge just found;
        eight of them reach ~540 um at the default span, past the 306 um a
        wrong-way learned distance once left the first field (2026-10-02).
        """
        if result is None or result.empty or not (result.at_edge and result.moved):
            return result
        start, last, n = result.start_z, result, 0
        while n < limit and last.at_edge and last.moved and not last.empty:
            if should_abort is not None and should_abort():
                break
            try:
                nxt = self._fine_focus(should_abort)
            except Exception as exc:  # noqa: BLE001
                log.debug("following the focus slope stopped: %s", exc)
                break
            if nxt is None or nxt.empty or not nxt.moved:
                break
            n += 1
            last = nxt
        if n == 0:
            return result
        last.start_z = start
        last.followed = n                    # how many sweeps past the first window (_image_start asks)
        last.detail += (f" (followed the slope {n} sweep(s) past the first "
                        f"window's edge)")
        return last

    def lock_to_tissue_um(self) -> tuple[Optional[float], str]:
        """Tissue minus laser lock, um, and where the number came from.

        This run's own measurements win (the median of the latest nine, so a
        slide whose mounting thickness drifts is followed); before there are
        any, the figure from recent runs the window passed in; else None.
        """
        if self._lock_offsets:
            recent = self._lock_offsets[-9:]
            if max(recent) - min(recent) > LOCK_OFFSET_SPREAD_UM:
                # The lock itself is wandering (referenced on the tissue, its
                # signal is nearly flat: 2026-10-02 two fields measured +36
                # and -179 um). No distance from it means anything - neither
                # this run's nor a remembered one.
                return None, ""
            return (float(np.median(recent)),
                    f"measured by {len(self._lock_offsets)} field(s) of this run")
        if self.config.lock_to_tissue_um is not None:
            return float(self.config.lock_to_tissue_um), "recent runs on this slide"
        return None, ""

    def _focus_um(self) -> float:
        """Where the focus axis is: one serial round trip (Scope.focus_um)
        rather than position_um's three, where the scope offers it."""
        if hasattr(self.scope, "focus_um"):
            return self.scope.focus_um()
        return self.scope.position_um()[2]

    def _focus_nowait(self, z_um: float) -> None:
        """Command focus without waiting, where the capture's own arrival
        wait covers it; a scope that cannot split them just moves."""
        if hasattr(self.scope, "wait_focus_arrived"):
            self.scope.move_focus(z_um, wait=False)
        else:
            self.scope.move_focus(z_um)

    def _focus_to(self, z_um: float) -> float:
        """Move focus and wait until it is THERE, not until the controller
        says idle ~65 ms later (Scope.wait_focus_arrived). Returns the height
        it was sent to - clipped to travel - so a sweep can be centered there
        without reading the axis back."""
        if hasattr(self.scope, "wait_focus_arrived"):
            sent = self.scope.move_focus(z_um, wait=False)
            self.scope.wait_focus_arrived()
        else:
            sent = self.scope.move_focus(z_um)
        return float(sent) if isinstance(sent, (int, float)) else z_um

    def _preposition_focus(self, tile, field_z: float, plane) -> None:
        """Send focus to the next field's predicted height while the stage
        travels there, instead of after it arrives.

        `predict`, not `plan`: plan() counts a trusted field towards the next
        audit, and it will be asked again for real when the field comes. The
        height this field was captured at is kept so the next field's
        reported shift stays measured from where the axis was, as before.
        """
        self._prepos = None
        if (self._adaptive is None or plane is not None
                or not self.config.fine_focus
                or not hasattr(self.scope, "wait_focus_arrived")):
            return
        z = self._adaptive.predict(tile.x_um, tile.y_um)
        if z is None:
            return
        try:
            self.scope.move_focus(z, wait=False)
            self._prepos = (tile.index, field_z, float(z))
        except Exception as exc:  # noqa: BLE001
            log.debug("focus pre-position declined: %s", exc)

    def _adaptive_fine_focus(self, tile, should_abort: Optional[AbortFn] = None,
                             locked: bool = False
                             ) -> tuple[Optional[float], str, str, bool]:
        """Fine focus with only as much sweeping as the evidence requires.

        Returns (shift applied or None, detail, mode, anchored). `anchored` is
        False when the field ended without a measured peak - nothing here
        established where focus is, so the next field cannot lean on this one
        and the laser is worth relighting.

        Everything works in absolute focus height. The laser lock, when it
        ran, has already moved the axis; where it did not, the axis is wherever
        the last field left it, and the prediction is what places the sweep.
        """
        adaptive = self._adaptive

        def bump(mode):
            self._focus_modes[mode] = self._focus_modes.get(mode, 0) + 1

        if adaptive is None:
            result = self._fine_focus(should_abort)
            bump("full")
            if result is None:
                return (None, "", "full", False)
            return (result.shift_um if result.moved else None, result.detail, "full",
                    result.moved)

        # Where the axis sat before this field's focus step - what the shift
        # reported below is measured from. With focus pre-positioned during
        # the travel here, that is the previous field's height, already known.
        prepos, self._prepos = self._prepos, None
        if (prepos is not None and prepos[0] == tile.index and not locked
                and np.isfinite(prepos[1])):
            z_start = float(prepos[1])
        else:
            z_start = self._focus_um()
        plan = adaptive.plan(tile.x_um, tile.y_um)

        if locked and not plan.known:
            # Nothing nearby has been measured yet and the laser has just put
            # focus wherever the stored reference says. That reference may name
            # the coverslip - it does when none was ever set for this slide -
            # so the specimen can sit a full sweep-width below. Bracket the
            # range it is known to occupy before sweeping normally; from a
            # good reference this simply confirms what the lock already knew.
            cfg = self.config
            # Around the distance this slide has shown (this run's locked
            # fields, else recent runs nearby) first, then the default - a
            # remembered distance goes stale when the HL04 is re-referenced.
            off, src = self.lock_to_tissue_um()
            centres = []
            if off is not None:
                centres.append((off, src))
            if off is None or abs(off + cfg.tissue_below_glass_um) > 0.25 * cfg.coarse_span_um:
                centres.append((-cfg.tissue_below_glass_um, "the default"))
            for off_c, why in centres:
                self.scope.move_focus(z_start + off_c)
                coarse = self._fine_focus(should_abort, span_um=cfg.coarse_span_um,
                                          steps=self.config.fine_focus_steps)
                bump("bracket")
                if coarse is not None and coarse.moved:
                    log.info("tile %s bracketed the specimen %+.0f um from the "
                             "lock (searched around %+.0f um, %s)", tile.index,
                             coarse.best_z - z_start, off_c, why)
                    self.scope.move_focus(coarse.best_z)
                    break
            else:
                self.scope.move_focus(z_start)      # nothing found; leave it be

        if plan.mode == "trust":
            # The prediction has earned its keep: go to the predicted height,
            # no exposures at all. This is the fast path the tiers exist to
            # reach. Commanded, not waited for: the capture's own arrival
            # wait covers it, 65 ms sooner than the controller's idle - and
            # when the height was pre-positioned it is already there - and then
            # not sent again: the same height a second time cost a 12 ms round
            # trip on every trusted field (timeline, 2026-10-12), and the
            # arrival wait already has that target.
            if not (prepos is not None and prepos[0] == tile.index and not locked
                    and prepos[2] == plan.target_um):
                self._focus_nowait(plan.target_um)
            bump("trust")
            return (plan.target_um - z_start,
                    f"trusted neighbors, focus {plan.target_um:.1f} um, no sweep",
                    "trust", True)

        had_prediction = plan.known
        centre = None
        if had_prediction:
            # Start the sweep - short or full - where the answer is expected
            # to be, not where the axis happens to be sitting. After a laser
            # lock that is the coverslip, 40-90 um above the tissue on this
            # slide, and a sweep centered there would waste half its window on
            # glass. Usually already there: pre-positioned during the travel,
            # which a field step outlasts several times over (focus on target
            # ~23 ms, the step ~150 ms) - sending it again and reading it back
            # cost ~23 ms a field for nothing (2026-10-03 timeline).
            if (prepos is not None and len(prepos) > 2 and prepos[0] == tile.index
                    and not locked and abs(prepos[2] - plan.target_um) < 0.05
                    and np.isfinite(prepos[1]) and abs(prepos[2] - prepos[1]) < 30.0):
                centre = float(prepos[2])
            else:
                centre = self._focus_to(plan.target_um)

        use_lazy = self.config.lazy_verify and plan.mode == "verify"
        result = self._fine_focus(should_abort, span_um=plan.span_um or None,
                                  steps=plan.steps or None, lazy=use_lazy,
                                  centre_z=centre)
        bump(plan.mode)
        if result is None:
            return (None, "", plan.mode, False)

        escalated = False
        # A narrow verify sweep that saw a flat curve has NOT confirmed the
        # prediction - it has failed to see a peak inside its window. Leaving
        # the tile at the predicted height as if it were checked produced a
        # whole soft column (scan_20260819_110053: every c001 tile declined at
        # 1.14x and sat 20-40 um off focus). Only a LEARN-width sweep is
        # entitled to conclude "nothing to focus on here".
        if result.empty:
            # There is nothing in this field to focus on. Widening the sweep
            # would find nothing more slowly, and reporting it as a failed
            # prediction would blame the neighbors for a gap in the slide.
            adaptive.observe(tile.x_um, tile.y_um, None)
            bump("empty")
            return (None, result.detail, "empty", False)

        # The lazy sweep judges its own flatness (its three points sit high
        # on the curve, where the honest peak-to-edge ratio is only ~1.1), so
        # for it "declined and not empty" already means "escalate".
        if use_lazy:
            flat_verify = not result.moved
        else:
            flat_verify = (plan.mode == "verify" and not result.moved
                           and result.contrast < self.config.fine_focus_min_contrast
                           and plan.span_um < self.config.fine_focus_span_um)
        if result.at_edge or flat_verify:
            escalated = True
            bump("escalate")
            narrow = (result.at_edge and plan.span_um
                      and plan.span_um < 0.8 * self.config.fine_focus_span_um)
            if narrow:
                # The peak is just outside the window and the edge says which
                # side. Slide the SAME window onto the best sample - a handful
                # of steps - instead of paying for the full sweep. Only if that
                # fails too is the wide search worth its seconds.
                nearby = self._fine_focus(
                    should_abort, span_um=plan.span_um, steps=plan.steps,
                    centre_z=self._focus_to(result.best_z))
                if nearby is not None and nearby.moved and not nearby.at_edge:
                    result = nearby
                    bump("extend")
                else:
                    wider = self._fine_focus(
                        should_abort,
                        centre_z=self._focus_to((nearby or result).best_z))
                    result = wider if wider is not None else (nearby or result)
            else:
                # A flat sweep has not seen a peak at all; only a full-width
                # one is entitled to conclude there is nothing here.
                result = self._fine_focus(should_abort, centre_z=self._focus_to(
                    result.best_z if result.at_edge else plan.target_um))
            if result is None:
                return (None, "escalation to the full sweep failed", plan.mode, False)

        measured = result.best_z if result.moved else None
        rej = getattr(self, "_rejected_start", None)
        if (measured is not None and rej is not None and rej[0] == tile.index
                and abs(measured - rej[1]) <= self.START_MIDDLE_AGREE_UM):
            log.info("tile %s: its peak %.1f um is the height the start rejected (not the specimen) - not taken "
                     "as a measurement", tile.index, measured)
            measured = None
        # The FINAL result's own at_edge, not `or escalated`: an escalation
        # that ENDED with a clean interior peak has already paid the full
        # sweep, and its measurement is the most trustworthy of the run - if
        # it agrees with the prediction, that is agreement, and resetting the
        # streak for it on top of the sweep it cost was double punishment (21
        # escalations on the 2026-08-23 whole-slide run, each wiping trust
        # even when the wide sweep landed within tolerance). A weak peak is
        # the same judgment smooth_focus makes below, shared via STRONG_PEAK.
        adaptive.observe(tile.x_um, tile.y_um, measured,
                         predicted_um=(plan.target_um if had_prediction else None),
                         at_edge=result.at_edge,
                         weak=result.contrast < STRONG_PEAK)
        mode = f"{plan.mode}+escalated" if escalated else plan.mode
        detail = result.detail
        applied_z = result.best_z
        # Focus smoothing - see ScanConfig.focus_smooth_um. The model has
        # just been fed the RAW measurement above; only what the stage now
        # sits at is clamped.
        prof = getattr(self, "_focus_profile", None) or self.config.focus_profile()
        clamped = smooth_focus(result.best_z, plan.target_um if had_prediction
                               else None, result.contrast,
                               prof.get("smooth_um", self.config.focus_smooth_um)) \
            if (plan.mode == "verify" and result.moved and not escalated) \
            else result.best_z
        if abs(clamped - applied_z) > 0.5:
            self._focus_nowait(clamped)             # the capture waits for it
            detail += (f" (smoothed {applied_z:.1f} -> {clamped:.1f}: weak "
                       f"peak, trusting the neighbors' surface)")
            applied_z = clamped
        shift = (applied_z - z_start) if result.moved else \
            ((plan.target_um - z_start) if had_prediction else None)
        # A sweep that found no peak leaves this field unanchored, however
        # confident the prediction that placed it was.
        return (shift, detail, mode, bool(result.moved))

    def _seed_focus(self, plane, probes: int = 5) -> Optional[float]:
        """Find a focus height autofocus agrees with, before any image is saved.

        When autofocus fails the scan falls back to the last height that
        worked - but at the first field there is no such height, so a run that
        opened with a failure photographed its first tile 512 um off the
        specimen with nothing to recover to. Probing a few positions spread
        across the grid rather than just the first one means an empty corner
        does not decide the outcome.
        """
        tiles = list(self.grid)
        if not tiles:
            return None
        probes = max(1, min(probes, len(tiles)))
        step = (len(tiles) - 1) / max(probes - 1, 1)
        indices = sorted({int(round(i * step)) for i in range(probes)})

        for i in indices:
            tile = tiles[i]
            try:
                self.scope.move_xy(tile.x_um, tile.y_um)
                if plane is not None:
                    self.scope.move_focus(plane.z_at(tile.x_um, tile.y_um))
                if self.config.settle_ms:
                    time.sleep(self.config.settle_ms / 1000.0)
                # The medium ladder only: plain lock, then the sensor's own
                # search sweep. NOT the band hunt - it costs ~14 s per failed
                # probe, and this loop's whole design is that moving to the
                # next spread-out probe beats digging in at a bad one (the
                # band hunt twice "saw glass" at a height that then failed to
                # lock anyway, while the next probe locked in 4 s).
                ok, detail = self.scope.autofocus_once(
                    self.config.autofocus_timeout_ms, self.config.autofocus_scan,
                    hunt_band=False)
            except Exception as exc:  # noqa: BLE001
                log.warning("  %s: %s", tile.index, exc)
                continue
            if ok:
                try:
                    z = self.scope.position_um()[2]
                except Exception as exc:  # noqa: BLE001
                    log.warning("  could not read focus after locking: %s", exc)
                    continue
                log.info("starting focus established at %.1f um (locked at %s)",
                         z, tile.index)
                return z
            log.info("  %s did not lock: %s", tile.index, detail)

        # Every spread probe failed cheaply; only now is the expensive band
        # hunt justified, once, at the grid's middle - the case it exists for
        # is slide tilt having carried the glass out of the capture window
        # everywhere the quick passes looked.
        mid = tiles[len(tiles) // 2]
        try:
            self.scope.move_xy(mid.x_um, mid.y_um)
            log.info("  no probe locked - one deep search at %s", mid.index)
            ok, detail = self.scope.autofocus_once(
                self.config.autofocus_timeout_ms, self.config.autofocus_scan)
            if ok:
                z = self.scope.position_um()[2]
                log.info("starting focus established at %.1f um (deep search "
                         "at %s)", z, mid.index)
                return z
            log.info("  deep search did not lock either: %s", detail)
        except Exception as exc:  # noqa: BLE001
            log.warning("  deep search failed: %s", exc)
        return None

    @contextmanager
    def _timed(self, phase: str):
        """Add however long the block takes to this run's phase total."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.timing[phase] = self.timing.get(phase, 0.0) + (time.perf_counter() - start)

    def describe_timing(self, n_tiles: int,
                        elapsed_s: Optional[float] = None) -> str:
        """Where a run's seconds went, per field.

        `elapsed_s` turns this from a list of phases into a budget: whatever
        the wall clock holds that the phases do not is reported as
        "unaccounted", because a phase list that only ever sums what it
        already knows about cannot show you the part nobody instrumented.
        """
        if not self.timing or n_tiles <= 0:
            return ""
        parts = [f"{name.strip()} {total / n_tiles:.2f}" for name, total
                 in sorted(self.timing.items(), key=lambda kv: -kv[1])]
        # Phases whose name is indented sit INSIDE another phase - they break
        # a big one down rather than adding to it, so counting them in the
        # total would report more seconds than the run actually took.
        accounted = sum(v for k, v in self.timing.items()
                        if not k.startswith(" ")) / n_tiles
        tail = f"(accounted {accounted:.2f}"
        if elapsed_s:
            per_field = elapsed_s / n_tiles
            tail += (f" of {per_field:.2f} wall clock, "
                     f"unaccounted {max(per_field - accounted, 0.0):.2f}")
        return f"seconds per field: {', '.join(parts)} {tail})"

    def _apply_camera(self, exposure_us: float, gain_db: float) -> None:
        """Exposure and gain for the next grab.

        Each channel carries its own gain; the camera is only written when it
        changes, since it is a node write on the device per call.
        """
        self.camera.set_exposure(exposure_us)
        current = getattr(getattr(self.camera, "info", None), "gain_db", None)
        if current is not None and abs(float(current) - float(gain_db)) <= 1e-6:
            return
        set_gain = getattr(self.camera, "set_gain", None)
        if set_gain is not None:
            set_gain(float(gain_db))

    def _fine_focus(self, should_abort: Optional[AbortFn] = None,
                    span_um: Optional[float] = None,
                    steps: Optional[int] = None,
                    lazy: bool = False,
                    centre_z: Optional[float] = None):
        """Sweep the focus axis and settle where the image is sharpest.

        Uses one channel and a short exposure: focus only needs enough signal
        to rank frames against each other, not the exposure the saved image
        wants. `span_um`/`steps` override the configured sweep - the adaptive
        tiers use that to buy a three-step confirmation instead of the full
        nine when the neighbors already know the answer. `centre_z` is where
        the caller has just put the axis and waited for it (_focus_to); the
        sweep centers there without reading the axis back.
        """
        cfg = self.config
        prof = getattr(self, "_focus_profile", None) or cfg.focus_profile()
        spec = cfg.fine_focus_spec()
        if spec is None:
            return None
        at_centre = centre_z is not None
        if centre_z is None:
            try:
                centre_z = self._focus_um()
            except Exception as exc:  # noqa: BLE001
                log.warning("fine focus: could not read focus position: %s", exc)
                return None
        start_z = centre_z

        lamp_ms: list[float] = []
        moved_at: dict = {}                  # when move_nowait last sent focus
        overlapped = (cfg.trigger != "hardware"
                      and _accepts(self.camera.grab, "after_exposure"))

        def grab(then: Optional[float] = None):
            # `then`: the next sweep height, when the sweep already knows it -
            # the focus is sent there the moment this exposure is over, so the
            # move and its lead run inside this frame's readout instead of
            # after it (see finefocus.sweep's grab_then).
            #
            # The lamp is lit around the exposure and nothing else. Held on for
            # the whole sweep it burned ~2.5 s of UV per field - most of the
            # field's entire light dose - with the moves and settles lit for
            # nobody (2026-08-23). And held on through a verify sweep it biased
            # the answer (2026-09-29, 28 sweeps each way from +-10 um starts):
            # the first frame, lit fresh, carries more contrast than frames lit
            # for tens of ms (LAMP_LEAD_S), so the sweep leaned toward where it
            # started - error vs start slope 0.26 held against 0.07 pulsed.
            #
            # The pulse costs no time now: the lamp comes on as the camera's
            # trigger hold-off and the focus move's lead both run out - the
            # lead is waited for HERE, dark, rather than in the sweep - and
            # goes off unwaited the moment the exposure is over, inside the
            # readout (Camera.grab's after_exposure).
            holdoff = getattr(self.camera, "holdoff_remaining_s", None)
            dark = holdoff() if holdoff is not None else 0.0
            if "t" in moved_at:
                dark = max(dark, FOCUS_LEAD_S
                           - (time.perf_counter() - moved_at.pop("t")))
            waits.sleep(dark - self.LAMP_ON_S)
            if holdoff is None:
                # Serve the trigger hold-off in the DARK: grab() would otherwise
                # wait it out with the lamp already lit (2026-08-23).
                waiter = getattr(self.camera, "wait_until_triggerable", None)
                if waiter is not None:
                    waiter()
            waited = time.perf_counter()
            self.scope.select_channel(spec)
            lit = time.perf_counter()
            off: dict = {}

            def after_exposure() -> None:
                off["at"] = time.perf_counter()
                self._lamp_off(spec)
                off["done"] = time.perf_counter()
                if then is not None:
                    move_nowait(then)                # dark: the lamp is already off
            try:
                if cfg.trigger == "hardware":
                    self.scope.trigger_camera(cfg.trigger_pulse_ms)
                if overlapped:
                    return self.camera.grab(cfg.grab_timeout_ms,
                                            after_exposure=after_exposure)
                return self.camera.grab(cfg.grab_timeout_ms)
            finally:
                if "at" not in off:              # no hook ran: off now, waited
                    off["at"] = time.perf_counter()
                    self.scope.channel_off(spec)
                    off["done"] = time.perf_counter()
                    if then is not None:
                        move_nowait(then)
                # How long the specimen was actually lit for this frame, split
                # into the parts that can each be blamed: turning the lamp ON
                # (serial), lit until the off was sent (trigger + exposure,
                # and the readout too where there is no hook), and turning it
                # OFF (serial). A pulse much longer than the exposure is dose
                # spent on nothing, and knowing WHICH part is long is the
                # difference between fixing it and guessing (2026-08-23).
                lamp_ms.append((1000.0 * (lit - waited),
                                1000.0 * (off["at"] - lit),
                                1000.0 * (off["done"] - off["at"])))

        # ScopeInfo defaults the travel to (0.0, 0.0), which is a truthy tuple;
        # passing that through would reject every step in the sweep.
        travel = self.scope.info.focus_limits_um
        limits = travel if travel and travel[1] > travel[0] else None

        try:
            if cfg.focus_binning > 1 and not self._camera_binned:
                try:
                    self.camera.set_binning(cfg.focus_binning)
                    self._camera_binned = True
                except Exception as exc:                      # noqa: BLE001
                    # A sweep at full resolution is slower, not wrong. Never
                    # let this stop a scan.
                    log.warning("focus binning unavailable (%s); "
                                "sweeping at full resolution", exc)
            self._apply_camera(cfg.fine_focus_exposure_us, spec.gain_db)
            # What the camera is ACTUALLY set to, not what the config asked
            # for. A grab far longer than the exposure has to be explained by
            # one of these, and reading them costs nothing next to the sweep.
            try:
                raw = self.camera._require()
                log.debug("sweep camera: exposure %.0f ms, bin %s, fps %.1f, "
                          "hold-off %.0f ms",
                          raw.ExposureTime.GetValue() / 1000.0,
                          raw.BinningHorizontal.GetValue(),
                          raw.AcquisitionResultingFrameRate.GetValue(),
                          1000.0 * getattr(self.camera,
                                           "_min_trigger_interval_s", 0.0))
            except Exception:  # noqa: BLE001
                pass

            def move_nowait(z: float) -> None:
                self.scope.move_focus(z, wait=False)
                moved_at["t"] = time.perf_counter()

            # Only where the scope can actually split command from wait. The
            # test fakes cannot, and fall back to the settled path unchanged.
            try:
                supports = "wait" in __import__("inspect").signature(
                    self.scope.move_focus).parameters
            except (TypeError, ValueError):
                supports = False

            if lazy:
                self._last_sweep = fine_focus_sweep_lazy(
                    move=self.scope.move_focus,
                    grab=grab,
                    move_nowait=move_nowait if supports else None,
                    grab_then=(lambda z: grab(then=z)) if supports else None,
                    lead_s=0.0,                  # grab() waits it, dark
                    centre_z=start_z,
                    step_um=prof["verify_step_um"],
                    min_contrast=prof["verify_min_contrast"],
                    max_extensions=prof["verify_extensions"],
                    specimen_bin=prof["specimen_bin"],
                    settle_s=cfg.settle_ms / 1000.0,
                    limits=limits,
                    should_abort=should_abort,
                    # Lazy sweeps are verify sweeps: centered on a
                    # prediction, so two specimen-free frames there mean
                    # a gap between sections, not a badly-placed sweep.
                    early_empty=True,
                    at_centre=at_centre,
                )
                return self._last_sweep
            self._last_sweep = fine_focus_sweep(
                move=self.scope.move_focus,
                grab=grab,
                move_nowait=move_nowait if supports else None,
                grab_then=(lambda z: grab(then=z)) if supports else None,
                lead_s=0.0,                      # grab() waits it, dark
                centre_z=start_z,
                span_um=cfg.fine_focus_span_um if span_um is None else span_um,
                steps=prof["steps"] if steps is None else steps,
                specimen_bin=prof["specimen_bin"],
                settle_s=cfg.settle_ms / 1000.0,
                min_contrast=cfg.fine_focus_min_contrast,
                limits=limits,
                should_abort=should_abort,
            )
            return self._last_sweep
        finally:
            self._report_lamp(lamp_ms, cfg.fine_focus_exposure_us)
            # Not waited for: whatever lights the specimen next waits for its
            # own "on", which the controller cannot answer before this.
            self._lamp_off(spec)

    def _report_lamp(self, lamp_ms: list, exposure_us: float) -> None:
        """Say how long the specimen was actually lit per focus frame.

        The exposure is only part of the pulse - the trigger, the readout and
        anything else inside the grab are lit too. A pulse much longer than
        the exposure is dose spent on nothing, and the user could see the
        difference by eye before any timer measured it (2026-08-23). Logged
        once per sweep, at INFO only when the overhead is worth noticing.
        """
        if not lamp_ms:
            return
        want = exposure_us / 1000.0
        n = len(lamp_ms)
        on = sum(p[0] for p in lamp_ms) / n
        grab = sum(p[1] for p in lamp_ms) / n
        off = sum(p[2] for p in lamp_ms) / n
        worst = max(p[0] + p[1] + p[2] for p in lamp_ms)
        line = ("focus lamp: %d frame(s), %.0f ms mean / %.0f ms worst per "
                "pulse (lamp on %.0f + grab %.0f + lamp off %.0f), "
                "exposure %.0f ms" % (n, on + grab + off, worst, on, grab,
                                      off, want))
        if worst > want + 60.0:
            log.info("%s - %.0f ms of that is not exposure", line, worst - want)
        else:
            log.debug("%s", line)
        lamp_ms.clear()

    # ------------------------------------------------------------------ outputs

    def _pixel_size(self, image_px: tuple[int, int]) -> tuple[float, float]:
        """True um per pixel: the nominal FoV division times the measured scale."""
        px = pixel_size_from_fov(self.config.fov_um, image_px)
        return (px[0] * self.config.pixel_scale_x,
                px[1] * self.config.pixel_scale_y)

    def _save(self, path: Path, frame: np.ndarray, record: dict) -> None:
        px = self._pixel_size((frame.shape[1], frame.shape[0]))
        tifffile.imwrite(
            str(path),
            frame,
            description=json.dumps(record),
            resolution=(1.0 / px[0], 1.0 / px[1]),
            metadata={"unit": "um", "axes": "YX"},
        )

    def _write_sidecars(self, out_dir: Path, summary: RunSummary) -> None:
        """Write acquisition.json plus one TileConfiguration per channel.

        Stitching positions come from the ACTUAL stage readback rather than the
        requested grid, so any small positioning error is reflected in the
        seed positions Fiji starts from.
        """
        by_channel: dict[str, list[Tile]] = {}
        for rec in self.records:
            by_channel.setdefault(rec["channel"], []).append(
                Tile(row=rec["row"], col=rec["col"],
                     x_um=rec["actual_x_um"], y_um=rec["actual_y_um"])
            )

        px = (0.0, 0.0)
        if self.records:
            first = out_dir / self.records[0]["file"]
            try:
                shape = tifffile.imread(str(first)).shape
                px = self._pixel_size((shape[1], shape[0]))
            except Exception as exc:  # noqa: BLE001
                log.warning("could not read back %s for pixel size: %s", first, exc)

        for channel, tiles in by_channel.items():
            if px[0] > 0 and px[1] > 0:
                write_tile_configuration(
                    out_dir / f"TileConfiguration_ch{channel}.txt",
                    tiles, channel, px,
                    invert_x=self.config.invert_stitch_x,
                    invert_y=self.config.invert_stitch_y,
                )

        cfg = asdict(self.config)
        cfg["output_dir"] = str(self.config.output_dir)
        # run_dir is a Path too on area scans - it crashed the whole sidecar
        # write ("Object of type WindowsPath is not JSON serializable",
        # 2026-08-21 23:38) and the run then had no acquisition.json at all.
        if cfg.get("run_dir") is not None:
            cfg["run_dir"] = str(cfg["run_dir"])
        cfg["channels"] = [asdict(c) for c in self.config.channels]

        (out_dir / "acquisition.json").write_text(
            json.dumps(
                {
                    "created": datetime.now().isoformat(timespec="seconds"),
                    "config": cfg,
                    "grid": grid_to_dict(self.grid),
                    "pixel_size_um": {"x": px[0], "y": px[1]},
                    "camera": asdict(self.camera.info),
                    "devices": self.scope.info.devices,
                    "summary": {
                        "n_tiles": summary.n_tiles,
                        "n_images": summary.n_images,
                        "elapsed_s": summary.elapsed_s,
                        "autofocus_misses": summary.autofocus_misses,
                        "failures": summary.failures,
                        "aborted": summary.aborted,
                    },
                    "records": self.records,
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
