"""PySide6 front end for the tile-scan acquisition.

Threading rule: hardware is touched from exactly one place at a time. Long
operations (stage moves, autofocus, live preview, the scan) each run on a
worker; the GUI thread only ever issues short queries, and skips even those
while a worker owns the connection.
"""

from __future__ import annotations

import inspect
import json
import logging
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PySide6.QtCore import (QByteArray, QEvent, QObject, QSettings, Qt, QThread,
                            QTimer, QUrl, Signal)
from PySide6.QtGui import (QAction, QDesktopServices, QIcon, QImage, QKeySequence, QPixmap,
                           QShortcut)
from PySide6.QtWidgets import (
    QAbstractScrollArea,
    QAbstractSpinBox,
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
    QFormLayout,
    QGridLayout, QHBoxLayout, QHeaderView, QLabel, QMainWindow, QMessageBox,
    QPlainTextEdit, QProgressBar, QProgressDialog, QPushButton, QScrollArea, QSizePolicy, QSlider, QTabWidget,
    QSpinBox,
    QSplitter, QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget,
)

from . import accel
from .acquisition import (
    MIN_USED_OVERLAP, Acquisition, Progress, RunSummary, ScanConfig, specimen_bin_for,
    format_duration, new_run_dir,
)
from .camera import SOFTWARE, Camera, CameraError, list_cameras
from .darkframe import FRAMES, DarkReference, from_captures as dark_from_captures
from .detail import DetailRenderer, TilePlacement, plan_from_mosaic
from .finefocus import sweep as finefocus_sweep
from .focus import fit_plane
from .hardware import (DEFAULT_HL04_HOST, ChannelSpec, Scope, ScopeError, discover_hl04,
                       list_serial_ports, verified_hl04)
from .imagewindow import open_images
from .manual import show_manual
from .updatesdialog import UpdatesButton
from .mosaic import Mosaic, display_colour
from .regions import Region, from_drag, next_name, summarise, total_area_mm2
from .seamwarp import (SeamWarpStore, field_of, find_pairs, measure_levels,
                       measure_rigid, measure_seam, pair_key, seam_residuals,
                       solve_positions, warps_from_store)
from .stitch import (StitchJob, frame_shape, remove_tiles, stitch_jobs,
                     stitch_workers, tilted_profiles, write_job)
from .stream import BandGate, Registration, canvas_rect, planned_corners
from .shiftcal import (measure_offsets, shift_offsets,
                       solve_profile)
from . import flatpost
from . import pyspin_setup

#: the camera box without PySpin (the installer's PySpin page left empty): what is missing and what adds it
NO_PYSPIN_TEXT = ("PySpin is not installed, so the camera cannot be used. Install PySpin... below adds it "
                  "(with the Spinnaker SDK from Teledyne FLIR). Earlier scans can still be opened and stitched.")
from . import uniformcal
from . import findtissue
from .stitchcheck import (measure_geometry, measure_lattice, resolve_rotation_sign,
                          signed_rotation)
from .autoexposure import AUTO_FLAT, AUTO_TARGET, find_exposure, rounded_us
from .calibration import Calibration
from .tiling import compute_grid
from .widgets import (
    EnhanceBar, EnhanceWorker, RegisterWorker,
    BAD_COLOR, BORDER, INPUT_BG, SURFACE, WARN_COLOR,
    CollapsibleSection, ImageView, MsSpinBox, RangeSlider, StatusChip,
    build_stylesheet,
    hline, led_button_qss, row,
)

log = logging.getLogger("fathomscan")

# Placeholders shown before you connect. On connect the table is rebuilt from
# what the illuminator reports for itself - each channel's own
# lamp.wavelength.peak - so a channel is never mislabeled, whatever these say.
# Do not treat this order as fact: it has already changed once, when the lamps
# were physically re-seated. Trust the hardware, not this list.
MULTIBAND_FILTER = 1

DEFAULT_CHANNELS = [
    ChannelSpec("385", led_channel=1, filter_position=MULTIBAND_FILTER, intensity=1.0, exposure_us=300_000),
    ChannelSpec("473", led_channel=2, filter_position=MULTIBAND_FILTER, intensity=1.0, exposure_us=500_000),
    ChannelSpec("568", led_channel=3, filter_position=MULTIBAND_FILTER, intensity=1.0, exposure_us=500_000),
]


def default_exposure_us(peak_nm: Optional[float]) -> float:
    """Full LED, no gain, and an exposure long enough to fill the range.

    Measured on the 2026-08-17 sections at 10% LED and 36 dB of gain: 385 nm
    reached the 99th percentile at 70% of an 8-bit range in 50 ms, while 473
    and 568 reached only 24% and 12% in 30 ms. Dropping 36 dB costs a factor of
    63 and raising the LED to full recovers 10, so 385 needs about 300 ms and
    the visible channels roughly twice that. Tissue autofluoresces strongly
    under UV, which is why the shortest exposure is the ultraviolet one.
    """
    return 300_000.0 if peak_nm is not None and peak_nm < 420 else 500_000.0


# Channel table columns.
CH_ON, CH_NAME, CH_LED, CH_FILTER, CH_INTENSITY, CH_EXPOSURE, CH_GAIN = range(7)
# Short headers: the panel is narrow and the numbers need the room. A per-row
# "Test" button used to sit at the end; the lamp buttons above the image do the
# same thing better, so the column is gone and the width went to the values.
CH_HEADERS = ["On", "nm", "LED", "Filter", "Power", "Exp. (ms)", "Gain"]
# The three numeric columns are spin boxes, so the mouse wheel edits them.
CH_SPINS = {
    CH_INTENSITY: dict(lo=0.0, hi=1.0, decimals=2, step=0.05, width=52,
                       tip="Illumination power, as a fraction of this lamp's maximum flux"),
    # Held in microseconds like every exposure, shown in milliseconds
    # (widgets.MsSpinBox) - "20", not "20000".
    CH_EXPOSURE: dict(lo=10.0, hi=5_000_000.0, decimals=0, step=5_000.0, width=64,
                      tip="Exposure for this channel during a scan, in milliseconds"),
    CH_GAIN: dict(lo=0.0, hi=48.0, decimals=1, step=1.0, width=52,
                  tip="Camera gain for this channel, in dB - for the scan, and for the\n"
                      "preview while this channel's lamp is held. Leave at 0 unless\n"
                      "the channel is too dim for a practical exposure: gain\n"
                      "amplifies the read noise along with the signal, and each\n"
                      "gain needs its own dark reference."),
}

SETTINGS_ORG = "FathomScan"
SETTINGS_APP = "FathomScan"


def make_settings() -> QSettings:
    """The app's settings store - or, under test, a scratch one.

    Every MainWindow, including the dozens the test suites build, used to
    share the user's real settings; a test that saved from a blank window
    erased the marked corners and the measured pixel scale from the real
    store. With FATHOMSCAN_SETTINGS_FILE set, everything reads and writes an
    ini file there instead and the user's settings cannot be touched.
    """
    path = os.environ.get("FATHOMSCAN_SETTINGS_FILE")
    if path:
        return QSettings(path, QSettings.IniFormat)
    return QSettings(SETTINGS_ORG, SETTINGS_APP)

# Bump when a default changes in a way that must override what an existing
# install has already stored. Settings are saved on exit and restored on
# launch, so without this a corrected default never reaches a machine that has
# run the app before: the Mono8/36 dB imaging settings survived three attempts
# to change them, and two scans went out at 8 bits after the default was fixed.
CONFIG_VERSION = 16          # 16: minimum overlap 10 -> 5 %
#                              15: image mode (saved-image binning)
#                              13: settle 50 -> 25 ms after the stage retune
# Extra pause after the stage reports idle. Was 50 ms, chosen when an X move
# rang for half a second; after the 2026-08-20 servo retune the stage is
# measurably still (0.0 nm of drift over 500 ms) the moment it reports idle.
DEFAULT_SETTLE_MS = 25

# Measured on this instrument from three separate runs (2026-08-17): moving the
# stage in -X moves the specimen further along the image X axis, so the tile
# layout is mirrored in X relative to the stage coordinates. Y is not.
# Re-measure with "Check stitch geometry" after any change to the optics.
DEFAULT_FLIP_X = True
DEFAULT_FLIP_Y = False
# The camera's angle to the stage, measured on this instrument across every
# run (scan_20260817_151509 onward): 3.70 deg, sign settled by registration
# residual (6 um at -3.70 vs 152 um at 0). It is a property of the mount, so
# it is in force from the first tile of a run rather than discovered at the
# end - a scan laid out at 0 deg showed every row stepped until the post-run
# measurement re-placed it. Re-measured after each run and updated if the
# mount has moved.
#
# 2026-08-21: the camera was physically squared on the mount (3.73 -> 0.22
# deg), so -3.70 is stale by an order of magnitude and would step every row
# of a fresh config. Re-measured with signed_rotation(), which accounts for
# flip_x/flip_y rather than leaving the sign to be guessed:
#
#   scan_20260821_153747 (tissue)  +0.2047 deg, spread ~0,     77 pairs
#   scan_20260821_172738 (bubbles) +0.2054 deg, spread 0.022,  12 pairs
#
# Stored as 0.20, not the measured 0.205, because rot_spin has two decimals
# - a default the widget cannot represent would drift on every config
# round-trip. The 0.005 deg dropped is 0.3 px across a 3347 px step.
#
# POSITIVE. An earlier hand-tuned -0.22 was found while the field of view
# was still 1.3% wrong (see DEFAULT_FOV_SCALE), i.e. while every seam also
# carried a -44 px horizontal error - picking the rotation that made a
# doubly-broken seam look least bad can land on the wrong sign. With the
# scale right, two scans agree and the residual goes to zero:
#   scale 0.9869 alone      -> dx 0 px, dy -14 px
#   scale + rotation 0.24   -> dx 0 px, dy   0 px
DEFAULT_TILE_ROTATION_DEG = 0.20
# Likewise the measured-over-configured pixel scale. 1.0 would place every
# tile ~1.3% too large.
#
# 0.9846, chosen by minimising the MEDIAN SEAM RESIDUAL over 12 pairs on two
# independent brain scans, which agree on a clean minimum:
#
#   scale        0.9800  0.9825  0.9846  0.9869  0.9890  0.9915
#   fresh 3x3      11.1     4.0    3.4     9.1    15.1    22.0  px
#   46-field       13.1     5.2    2.0     8.2    15.1    22.1  px
#
# An earlier 0.9869 came from a single pair on the UNIFORM BUBBLE slide,
# whose correlations are known-unreliable (its Y axis implied 107.8%, which
# the credibility gate rejects). One pair on a bad sample beat twelve pairs
# on a good one in my judgment; it should not have. measure_geometry read
# 0.9846 on the fresh brain scan and agrees.
#
# Measured effect on real seams (scan_20260821_185301, fresh tiles):
#   uncorrected (pre-2026-08-21)  median 32.06 um, p90 36.21
#   scale 0.9869 + rotation       median  6.21 um, p90  6.81
#   scale 0.9846 + rotation       median  ~1.4-2.3 um
#
# This value only ever reached a scan from 2026-08-21: _reset_fov_scale hung
# off valueChanged, which fires for setValue() as well as for typing, so the
# field computed from the camera on connect looked like a hand edit and threw
# the measurement away every startup. See _set_fov_boxes.
DEFAULT_FOV_SCALE = 0.9846
# The two axes do not calibrate identically: fov_x and fov_y are independent
# numbers (sensor width x pitch / mag and height x pitch / mag), and the
# measured Y scale is 0.15% below X. Swept per axis with a rotation-aware
# referee on two independent brain scans (2026-08-21), clean V-shaped minima:
#
#             0.9800  0.9815  0.9831  0.9846  0.9861      (median |along|, um)
#   X 200120   13.5     9.5     5.4     1.4     2.7   -> 0.9846
#   X 185301    9.5     6.8     2.7     1.4     4.1   -> 0.9846
#   Y 200120    6.1     3.4     0.0     2.7     5.4   -> 0.9831
#   Y 185301    4.7     2.0     0.7     2.7     5.4   -> 0.9831
#
# Applied as a RATIO on top of the shared fov_scale rather than a second
# user-facing scale: Check geometry re-measures and adopts the shared value,
# and this constant carries the axis split (0.9831 / 0.9846). Before it, Y
# seams carried a uniform ~2.7 um along-step error that a shared multiplier
# could not zero without breaking X.
FOV_SCALE_Y_RATIO = 0.9831 / 0.9846


PREVIEW_MAX_WIDTH = 1100

# Overlap between neighboring fields. Registration needs a band it can match
# in, and blending needs one to fade across, but every extra percent is area
# imaged twice, and fields come in whole rows and columns: 184 rather than
# 200 at 10% for a 25 x 55 mm slide. On 2026-09-30, with the stage
# calibrated, a 5% scan stitched as cleanly as a 10% one, but its strips were
# too thin for fine registration (0 of 102 fields refined, against 62 of 114
# at 10%), so that mosaic rests on the calibrated geometry alone. Measuring
# the geometry itself wants 10%: thin strips can lock onto the wrong content
# (see _implied_scale). Less than 5% is the user's call, down to fields that
# just meet (acquisition.MIN_USED_OVERLAP): it drops a row or column only
# where the area's size allows, and narrows every seam's blend band.
DEFAULT_OVERLAP_PCT = 5.0

# Exposure for the focus sweep only. 50 ms was measured to be marginal: on a
# sparse field the sharpness curve reached only 1.12-1.21x against the 1.15x
# gate, so the sweep declared "nothing to focus on here" and escalated to a
# full-width one - 14% of all fields. 100 ms takes a sparse field to 1.63x for
# 50 ms more per step, which the escalations it avoids pay for several times
# over. It is the focus frames only; the saved images keep their own exposure.
DEFAULT_FOCUS_EXPOSURE_US = 100_000.0
# What a scan is for, as a (label, binning, exposure divisor) table.
#
# 2x2 binning sums four wells: signal x4 against shot noise x2, so a QUARTER
# of the exposure holds the same noise per binned pixel. Readout falls with
# the pixel count too - measured 110-120 ms at bin 1 against 40-45 ms at
# bin 2 on the BFS-U3-123S6M (2026-08-21). Three channels, 1300 ms of
# exposure between them, at the 5x objective - the pixel sizes scale with
# magnification, the timings do not:
#
#   Full detail  bin 1, /1   0.68 um/px   ~2.6 s
#   Fast         bin 2, /4   1.36 um/px   ~1.3 s   same noise
#   Sensitive    bin 2, /1   1.36 um/px   ~2.4 s   half the noise
#
# Two choices since 2026-10-21 - full resolution, or 2x2 binning (the user:
# "it is just binning or full resolution"). Fast and Sensitive took the same
# images at the same exposure, the channel table showing the exposure used
# in both; they differed only in what switching did to that column (a
# quarter, or nothing), and Sensitive's "nothing" put four times the light
# in each pixel at the exposure set unbinned (473 at 500 ms clipped half a
# scan's tissue). Switching to 2x2 now always takes a quarter - the picture
# as bright as before - and Sensitive's half the noise is that exposure
# raised again, watched in the live view, which bins as the scan does.
#
# These supersede the 3.16 / 1.97 / 2.94 first recorded here, which predate a
# week of speed work: two 3-channel slides averaged 1.27 s/field (176 and 243
# fields, 2026-08-24 and 2026-08-27), not 1.97.
#
# Where a field's second goes, averaged over those two: focus 0.42, capture
# 0.42, move 0.24, settle 0.08, laser 0.03, leds 0.03. Focus and capture are
# equal on average but focus is what VARIES - 0.29 against 0.54 s on those
# two runs, while the move was 0.24 s on both. So a field is not repeatable
# to better than a few tenths, and nine 3-channel runs span 1.19 to 2.51
# s/field. Read these as the shape of the trade, not a spec.
#
# Sensitive costs nearly what Full detail costs: the readout saving is real
# but small beside the exposure, so the signal comes close to free. The cost
# is resolution, and it is real: the sharpest brain tile measured 2.2x the
# noise floor above the bin-2 Nyquist.
IMAGE_MODES = [
    ("Full resolution - no binning", 1, 1),
    ("2x2 binning", 2, 4),
]

# Trust tolerance: see ScanConfig.adaptive_tol_um for why 10.
DEFAULT_ADAPTIVE_TOL_UM = ScanConfig.adaptive_tol_um

# Jog steps. XY crosses a field, Z crosses a depth of field - they are two
# different scales and used to share one box.
DEFAULT_STEP_XY_UM = 1000.0
DEFAULT_STEP_Z_UM = 50.0
# Which way the focus axis raises the objective. On this rig focus position
# grows as the objective comes down onto the slide, so "Z up" (the button and
# PgUp) is a NEGATIVE move: it lifts the objective away from the slide.
FOCUS_UP_SIGN = -1

# Objectives above this magnification need a closest focus before anything moves the focus by itself: a 10x has
# ~4 mm of working distance and a 20x ~1 mm, and the laser's surface search walks millimeters. On 20 Oct 2026 a
# 10x ran with the whole 0-25 mm focus travel open, as no limit had ever been set for it in the window.
LENS_CAP_ABOVE_MAG = 5.0
# The objectives the bar at the top offers before any of them has a calibration: the lab's Nikon 4x, 10x and 20x.
LENS_DEFAULTS = (4.0, 10.0, 20.0)


def _mag_of_tag(tag: str) -> Optional[float]:
    """The magnification an objective tag names ("10x", "2p5x"), or None."""
    try:
        m = float(str(tag).rstrip("x").replace("p", "."))
    except ValueError:
        return None
    return m if m > 0 else None
# Which way the stage axes move what the user sees for the pad's arrows and
# the arrow keys. A +X move takes the stage LEFT on this rig and +Y takes it
# DOWN (the user, 9 Oct 2026: "Clicking right arrow head moves the stage
# left. Clicking upward arrow head moves the stage down"), so right and up
# are negative moves.
JOG_RIGHT_SIGN = -1
JOG_UP_SIGN = -1

# The "Stitch on" choice that matches on every channel together.
STITCH_ON_ALL = "all"

# Where the specimen sits relative to the coverslip the laser locks on.
# Measured across every scan on this instrument: 40-90 um below it. Auto focus
# brackets that range rather than sweeping symmetrically about the glass, which
# would spend half its window inside the coverslip and still miss the deep end.
TISSUE_BELOW_GLASS_UM = ScanConfig.tissue_below_glass_um
COARSE_SPAN_UM = ScanConfig.coarse_span_um   # 35 um above to 165 um below the glass
COARSE_STEPS = 9
# How far either side of the coverslip lock the bracket may hunt before giving
# up. One fixed 200 um window below the glass was not enough and, worse, was
# not enough in one DIRECTION: on 2026-08-21 the specimen sat +312 um from the
# lock (scan log, peak 9.84x) while the bracket searched 21285-21485 and
# reported "nothing to focus on" - correctly, for where it looked. The sign
# is not something to assume: which way "below the glass" runs in stage
# coordinates depends on the mount, and the laser can also lock a different
# reflection than the one intended. So walk outward BOTH ways instead.
COARSE_SEARCH_UM = 700.0
# How far a SECOND pass reaches when the first finds nothing. It costs
# nothing on a slide that focuses, because the hunt breaks out at the first
# bracketed peak and never gets here; only a failing hunt pays, and a failing
# hunt has already spent its time. 2026-08-25 spent 17 s on ten windows, so
# the extra reach is worth about that again - cheap against a scan that would
# otherwise start unfocused.
COARSE_SEARCH_WIDE_UM = 1600.0
# Seed for the distance between the stack's two glass reflections, until the
# instrument has measured its own. 1.26 mm was measured at one XY on
# 2026-08-23 (locks at 21589 and 22849) - it is slide plus coverslip, so it
# changes with the consumables and must not stay a constant.
SURFACE_GAP_SEED_UM = 1260.0
# Contrast the REFINING sweep must show, once the coarse pass has bracketed a
# peak. Lower than the detecting sweep's 1.15 for a structural reason, not a
# fudge: contrast is peak/median, and a narrow sweep centered on the peak has
# half its samples near the top, so its ratio is necessarily smaller than a
# wide sweep's over the same specimen. The lazy sweep is 1.06 for exactly this
# reason (finefocus.py). Detection has already happened by then; asking the
# refinement to repeat it threw away a good focus on 2026-08-23 at 1.1488x.
REFINE_MIN_CONTRAST = 1.05

# The autonomous escape from a wrong focus plane. Auto focus anchors on the
# laser lock and hunts outward taking the FIRST bracketed peak - so a sharp
# glint AT the glass (dirt, the coverslip surface itself) wins by search
# order and the tissue further out is never even swept. Once that wrong plane
# is taught as the reference the error sustains itself: every press locks
# there and hunts +/-700 um around it (2026-08-23, four presses running).
# Recent IMAGE-VERIFIED focus heights - scan tiles whose sweeps found real
# peaks, earlier successful presses - are the one record the laser cannot
# poison. When a press's answer disagrees with that history, the historical
# plane is swept too IN THE SAME PRESS, and the sharper peak wins: same
# field, same lamp, same exposure, so the two scores are directly
# comparable. History proposes; the measurement disposes - a stale history
# loses the comparison and changes nothing.
HISTORY_RADIUS_UM = 5000.0     # closer than this counts as "measured here"
HISTORY_REACH_UM = 60000.0     # same-holder reach; the sweep arbitrates anyway
HISTORY_MIN_VOTES = 8          # 3 fields from one bad scan must not decide
HISTORY_MAX_AGE_H = 48.0       # older scans may be a different sample
HISTORY_DISAGREE_UM = 150.0    # closer than this is drift, not disagreement
HISTORY_WIN_MARGIN = 1.15      # history must win clearly, not by noise
HISTORY_BASIN_UM = 400.0       # a rival that wanders further left the proposal
# The polish sweep spans +/-20 um AROUND A PEAK, where the curve is nearly
# flat by construction - its top/median lands ~1.03x on real tissue, and the
# 1.05 refinement gate silently rejected every polish on 2026-08-23 16:47,
# teaching references from the 25-um coarse parabola instead. The polish is
# bounded (60 um acceptance, reverts on escape), so it needs no detection
# gate at all - only "not perfectly flat".
POLISH_MIN_CONTRAST = 1.01
# Two sharpness peaks can sit within noise of each other (measured 16:47:
# 0.00481 vs 0.00474, 112 um apart - one good focus, one visibly soft, and
# consecutive presses flipped between them). When the winner is that close,
# sharpness has no opinion - the verified history does.
# 0.90, not 0.95: the measured twin case sat at a 0.952 sample ratio - right
# ON a 0.95 threshold - and the far twin was visibly soft, so the near peak
# deserves clear headroom. A far peak >10% sharper is a real difference and
# still wins.
NEAR_PEAK_MARGIN = 0.90
# A WELL-SUPPORTED remembered plane is a stronger statement about focus than
# one sweep's maximum. 2026-08-23 17:21: the sweep peaked 57 um above a plane
# backed by 77 verified measurements and the result was visibly soft; the
# user corrected by hand to within 7 um of the remembered plane. The metric
# was not lying - 0.01212 really is 28% above 0.00944 - it just does not peak
# where this specimen looks best, and no threshold on sharpness alone can
# know that. So: near the remembered plane, sharpness must win DECISIVELY to
# move off it; far from it, sharpness is unopposed (a moved sample reads 0.31
# of peak at 100 um out, nowhere near this bar).
HISTORY_STRONG_VOTES = 16
HISTORY_PRIOR_UM = 150.0       # beyond this, a different plane, not a bias
# Below this the disagreement is the sweep's own 25 um grid, which the polish
# pass resolves properly - the prior has no business overriding a difference
# finer than the measurement. 40 um is two depths of field at 5x, and the
# case that motivated this was 57.
HISTORY_PRIOR_MIN_GAP_UM = 40.0
HISTORY_PRIOR_RATIO = 0.74     # measured 0.779 in the case above
NEAR_PEAK_UM = 60.0            # how close to the proposal "near" means

# How much the HL04 laser is used during a scan. The label is what the user
# picks; the value goes into ScanConfig.laser_af_mode.
# "every" is kept and it is NOT dead weight, despite being slower and less
# accurate than "seed" on a healthy run (measured: the coverslip lock predicts
# the tissue plane by 8-12 um where the neighbors manage 5, and costs ~1.4 s
# a field). Two things need it. It is the only mode that works with the image
# sweep OFF - validate() promotes any mode to "every" when fine_focus is off,
# because then the laser is the ONLY thing focusing - and it is how the laser
# gets exercised at every field when the sensor itself is under suspicion,
# which this instrument has needed repeatedly (a lock that fails at one XY and
# succeeds 7 mm away is only visible if every field tries).
LASER_MODES = [
    ("Laser AF: first fields and recovery", "seed"),
    ("Laser AF: every field (needed with image focus off)", "every"),
    ("Laser AF: off (focus from the image only)", "off"),
]


def to_qimage(frame: np.ndarray) -> QImage:
    """Render a mono frame for display, auto-scaled to its own min/max."""
    a = frame.astype(np.float32)
    lo, hi = float(a.min()), float(a.max())
    scaled = np.zeros(a.shape, np.uint8) if hi <= lo else ((a - lo) * (255.0 / (hi - lo))).astype(np.uint8)
    scaled = np.ascontiguousarray(scaled)
    h, w = scaled.shape
    return QImage(scaled.data, w, h, w, QImage.Format_Grayscale8).copy()


def prepare_preview(frame: np.ndarray, max_width: int = PREVIEW_MAX_WIDTH):
    """Turn a full camera frame into a small 8-bit image plus its statistics.

    Runs on the acquisition thread, never the GUI thread. Converting all 12.3
    megapixels and then scaling the result down to a ~1000 px label cost about
    73 ms per frame and left the interface unusable; subsampling first is an
    order of magnitude cheaper and looks identical at preview size.

    Statistics are still measured on the original frame, so saturation warnings
    reflect the real data rather than the thinned copy.
    """
    stats = frame_stats(frame)

    # Ceiling division, so the result is genuinely no wider than max_width
    # (floor would leave 4096 px at a stride of 3 = 1366 px).
    step = max(1, -(-frame.shape[1] // max_width))
    small = frame[::step, ::step]

    eight_bit = display_8bit(small.astype(np.float32))
    # The picture is stretched from its darkest pixel to its brightest, so a frame clipped over half its tissue
    # looks as good as one well inside the range: its saturated pixels drawn red, as they will be in the scan
    # (2026-10-21: 473 at 500 ms looked fine live, and 53 % of the scan's tissue was clipped).
    full = float(np.iinfo(frame.dtype).max) if np.issubdtype(frame.dtype, np.integer) else 1.0
    clipped = small >= full * SATURATED_AT
    if SHOW_SATURATED and clipped.any():
        rgb = np.repeat(eight_bit[..., None], 3, -1)
        rgb[clipped] = (255, 0, 0)
        return np.ascontiguousarray(rgb), stats
    return np.ascontiguousarray(eight_bit), stats


# The live view's display (the bar's Display; 6 Nov 2026, user: at 20x the cells were hard to see over the
# section's bright background). Only the picture changes - nothing saved, measured or focused on uses it.
#   "full": darkest pixel black, brightest white (as before)
#   "percentile": black and white at those percentiles, so a few bright pixels no longer gray out the rest
#   "background": a blur ~3 cells wide (bg_um) taken off first - the out-of-focus glow and neuropil go to black and
#                 cell bodies stand out; white at white_pct of what is left
# fov_um: the field's width, so bg_um is micrometers whatever the objective and binning (set by the window).
LIVE_DISPLAY = {"mode": "full", "black_pct": 1.0, "white_pct": 99.5, "bg_um": 30.0, "fov_um": None}
LIVE_DISPLAY_MODES = (("full", "Full range"), ("percentile", "Percentiles"), ("background", "Background removed"))


def live_background(a: np.ndarray, sigma_px: float) -> np.ndarray:
    """A Gaussian blur of `a` (sigma `sigma_px`), cheaply: on block means, then bilinear back - a live frame's
    worth in a few ms, where the blur at full size took ~40."""
    from scipy import ndimage                                  # noqa: PLC0415
    k = max(1, int(sigma_px // 4))
    h, w = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    if h < 2 * k or w < 2 * k:
        return ndimage.gaussian_filter(a, max(sigma_px, 0.5), mode="nearest")
    m = a[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3))
    m = ndimage.gaussian_filter(m, max(sigma_px / k, 0.5), mode="nearest")
    ys = (np.arange(a.shape[0]) + 0.5) / k - 0.5
    xs = (np.arange(a.shape[1]) + 0.5) / k - 0.5
    return ndimage.map_coordinates(m, np.meshgrid(ys, xs, indexing="ij"), order=1, mode="nearest").astype(np.float32)


def display_8bit(a: np.ndarray, settings: Optional[dict] = None) -> np.ndarray:
    """A preview (float32) to 8 bits as LIVE_DISPLAY (or `settings`) says."""
    d = LIVE_DISPLAY if settings is None else settings
    mode = d.get("mode", "full")
    if mode == "background":
        fov = d.get("fov_um")
        um_px = float(fov) / a.shape[1] if fov else 1.0
        from scipy import ndimage                              # noqa: PLC0415
        # a pixel's worth of smoothing too: with the glow gone, single-pixel shot noise is what is left between cells
        a = ndimage.gaussian_filter(a, 1.0) - live_background(a, max(1.0, float(d.get("bg_um", 30.0)) / um_px))
        lo = 0.0
        hi = float(np.percentile(a, d.get("white_pct", 99.5)))
    elif mode == "percentile":
        lo, hi = (float(v) for v in np.percentile(a, [d.get("black_pct", 1.0), d.get("white_pct", 99.5)]))
    else:
        lo, hi = float(a.min()), float(a.max())
    if hi <= lo:
        return np.zeros(a.shape, np.uint8)
    return (np.clip((a - lo) * (255.0 / (hi - lo)), 0.0, 255.0)).astype(np.uint8)


SATURATED_AT = 0.995               # of full scale: a pixel counted, and drawn, as saturated
SHOW_SATURATED = True              # the live view's saturated pixels drawn red (the bar's "Saturation in red")


def frame_stats(frame: np.ndarray) -> str:
    """Exposure guidance from a subsample - full frames are 12 MPix."""
    sample = frame[::4, ::4]
    full = float(np.iinfo(frame.dtype).max) if np.issubdtype(frame.dtype, np.integer) else 1.0
    saturated = float((sample >= full * SATURATED_AT).mean() * 100.0)
    warn = "   ** SATURATED **" if saturated > 0.1 else ""
    return (f"min {sample.min():6.0f}   max {sample.max():6.0f}   "
            f"mean {sample.mean():8.1f}   saturated {saturated:5.2f}%{warn}")


class LogBridge(QObject):
    """Carries log lines to the GUI thread."""

    message = Signal(str)


class QtLogHandler(logging.Handler):
    """Routes log records into the log pane, from any thread.

    Worker threads log constantly during a scan (one warning per autofocus
    miss). Touching a QWidget from a non-GUI thread is undefined behavior and
    crashes the process, so records are emitted as a Qt signal instead: because
    the bridge lives in the GUI thread, Qt queues cross-thread emissions
    automatically and the widget is only ever written from the right thread.
    """

    def __init__(self, bridge: LogBridge) -> None:
        super().__init__()
        self._bridge = bridge

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._bridge.message.emit(self.format(record))
        except Exception:  # noqa: BLE001
            pass


class LiveWorker(QThread):
    """Free-running preview.

    The grab timeout is deliberately short. It is the only point at which the
    loop notices it has been asked to stop, so a long timeout would leave this
    thread grabbing from the camera while the scan thread is reconfiguring it -
    two threads in PySpin at once, which crashes the process natively.
    """

    GRAB_TIMEOUT_MS = 250

    frame_ready = Signal(object, str)     # small 8-bit image, statistics text
    failed = Signal(str)

    def __init__(self, camera: Camera) -> None:
        super().__init__()
        self.camera = camera
        self._stop = False
        self._awaiting_gui = False
        # The last frame at FULL resolution and depth. Only the 8-bit preview
        # is emitted, so without this a capture would save the thumbnail the
        # screen happens to be showing. Keeping it costs nothing: grab()
        # already returns an owned copy (np.array(..., copy=True) in
        # camera.py), so this is a reference, not another 24 MB.
        self.last_full: Optional[np.ndarray] = None

    def stop(self) -> None:
        self._stop = True

    def frame_consumed(self) -> None:
        """Called by the GUI once it has drawn a frame, so the next one is sent."""
        self._awaiting_gui = False

    def run(self) -> None:
        try:
            while not self._stop:
                try:
                    frame = self.camera.grab_latest(timeout_ms=self.GRAB_TIMEOUT_MS)
                except CameraError:
                    continue          # timeout or transient - re-check _stop
                if self._stop:
                    break
                # Drop frames rather than queue them: a camera faster than the
                # display would otherwise build an ever-growing backlog of
                # stale images and make the window feel laggy.
                if self._awaiting_gui:
                    continue
                self.last_full = frame
                small, stats = prepare_preview(frame)
                self._awaiting_gui = True
                self.frame_ready.emit(small, stats)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class JogWorker(QThread):
    """Runs one stage move off the GUI thread.

    The stage reports itself busy for ~750 ms after even a tiny move while its
    closed loop settles. Waiting for that on the GUI thread froze the window.
    """

    done = Signal(str)

    def __init__(self, scope: Scope, dx: float, dy: float, dz: float) -> None:
        super().__init__()
        self.scope = scope
        self.delta = (dx, dy, dz)

    def run(self) -> None:
        try:
            self.scope.jog(*self.delta)
            self.done.emit("")
        except Exception as exc:  # noqa: BLE001
            self.done.emit(f"{type(exc).__name__}: {exc}")


# The most of a calibration frame that may sit at full scale before the
# frames are refused.
#
# MEASURED rather than guessed (2026-08-25). Synthetic frames from a known
# profile, clipped by a controlled fraction, solved, and the result compared
# with the truth - error in the recovered profile, median / 90th / worst:
#
#     clipped   0.00%   3.47 / 7.39 / 12.38 %   <- the method's own floor
#               1.04%   3.41 / 7.38 / 12.41 %
#               2.46%   3.39 / 7.38 / 12.47 %
#               9.69%   3.64 / 7.73 / 12.96 %
#              25.45%   4.78 / 11.93 / 18.91 %
#
# Up to ~2.5% is indistinguishable from none - the solver's Huber
# reweighting absorbs it. Damage appears near 10% and is plain at 25%. The
# first value here was 0.5%, which refused the instrument at 1.0% and 1.6%
# and would have cost another round of re-measuring for no gain.
MAX_CALIBRATION_SATURATION = 0.03


def _saturated_fraction(frames, full: float = 65535.0) -> float:
    """Fraction of all the pixels in `frames` sitting at full scale."""
    if not frames:
        return 0.0
    import numpy as _np                                    # noqa: PLC0415
    hit = total = 0
    for f in frames:
        a = _np.asarray(f)
        # A sample is enough to see 25% clipping, and these are 3 Mpx each.
        flat = a.ravel()[::17]
        hit += int((flat >= full * 0.995).sum())
        total += int(flat.size)
    return (hit / total) if total else 0.0


def _layout_height(lay) -> int:
    """How tall a layout's contents want to be, nested layouts included."""
    total = 0
    for i in range(lay.count()):
        item = lay.itemAt(i)
        if item is None:
            continue
        if item.widget() is not None:
            total += item.widget().sizeHint().height()
        elif item.layout() is not None:
            total += _layout_height(item.layout())
        elif item.spacerItem() is not None:
            total += item.spacerItem().sizeHint().height()
        if i:
            total += max(lay.spacing(), 0)
    margins = lay.contentsMargins()
    return total + margins.top() + margins.bottom()


class TaskWorker(QThread):
    """Runs any callable off the GUI thread (autofocus, go-to-position, ...)."""

    done = Signal(str, object)

    def __init__(self, fn: Callable, *args) -> None:
        super().__init__()
        self._fn = fn
        self._args = args

    def run(self) -> None:
        try:
            self.done.emit("", self._fn(*self._args))
        except Exception as exc:  # noqa: BLE001
            self.done.emit(f"{type(exc).__name__}: {exc}", None)


class StitchWorker(QThread):
    """Writes the stitched images after a run, and removes the tiles if asked.

    Off the GUI thread: a slide-sized stitch is minutes of rendering. Tiles are
    removed only after every stitched image of their folder is on disk, and
    only once the geometry measurement has finished reading them.
    """

    progressed = Signal(float, str)
    done = Signal(str, object)

    def __init__(self, jobs, delete_tiles: bool, wait_for=None,
                 warp_store=None, gate=None) -> None:
        super().__init__()
        self.jobs = list(jobs)
        self.delete_tiles = bool(delete_tiles)
        self._wait_for = wait_for            # threading.Event, or None
        self._abort = False
        self.warp_store = warp_store         # seams measured during the scan
        self.gate = gate                     # stream.BandGate, while scanning

    def abort(self) -> None:
        self._abort = True

    def run(self) -> None:
        sources, removed = [], 0
        try:
            for i, job in enumerate(self.jobs):
                prefix = (f"region {i + 1}/{len(self.jobs)}: " if len(self.jobs) > 1 else "")
                sources.extend(write_job(
                    job,
                    progress=lambda f, msg, p=prefix, i=i: self.progressed.emit(
                        (i + f) / max(len(self.jobs), 1),
                        f"Writing stitched images... {p}{msg}"),
                    should_abort=lambda: self._abort,
                    warp_store=self.warp_store, gate=self.gate,
                    # After the scan the machine is the stitch's: bands in
                    # parallel. During it (a gate), one thread, so the scan
                    # keeps its cores.
                    workers=stitch_workers() if self.gate is None else 1))
            if self.delete_tiles and not self._abort:
                if self._wait_for is not None and not self._wait_for.wait(180.0):
                    log.warning("geometry measurement still running - tiles kept")
                else:
                    for job in self.jobs:
                        removed += remove_tiles(job)
            self.done.emit("", {"sources": sources, "removed": removed,
                                "jobs": [j.describe() for j in self.jobs]})
        except Exception as exc:  # noqa: BLE001
            if not getattr(self, "superseded", False):   # said by _on_stitch_done
                log.error("stitching failed: %s", exc)
            self.done.emit(f"{type(exc).__name__}: {exc}",
                           {"sources": sources, "removed": removed})


class CalibrationReporter(QObject):
    """A worker's voice on the GUI thread.

    Signals cross threads safely where direct widget calls do not, so the
    capture can say where it has got to and hand over each frame it takes -
    which is what turns a minute of silent stage motion into something a
    person can watch.
    """

    progressed = Signal(int, int, str)          # done, total, what
    framed = Signal(object, str)                # preview image, statistics


class SeamScout(threading.Thread):
    """Registers every seam, and measures its warp, WHILE the scan runs (seamwarp.py).

    Each new seam's rigid shift (measure_rigid) first - it places the fields
    (solve_positions; a streamed writer waits for it) - then its knots for
    the blend band when no field is waiting, X seams before Y.

    A seam is measurable the moment both of its tiles are on disk, and a
    field takes ~a second to acquire, most of it stage-settle and exposure
    the CPU spends waiting - so the measurement rides the idle cores and the
    stitch that follows only fills in the scan's tail. One daemon thread,
    lowest possible coupling: the GUI pushes placements, the thread owns its
    own renderer and cache, results go into a locked store the stitcher
    reads. Wrong or missing results cost nothing but a re-measure later.
    """

    def __init__(self, store: SeamWarpStore, tile_px: tuple[int, int],
                 rotation_deg: float, ramp_px, scale: float,
                 um_per_out_px: float, profiles: Optional[dict] = None,
                 tile_pxf: Optional[tuple] = None, darks: Optional[dict] = None,
                 level_channels: tuple = ()) -> None:
        super().__init__(daemon=True, name="seam-scout")
        # Channels whose seam brightness ratios are measured for the fields'
        # gains (seamwarp.measure_levels; stream.Registration.gains), each
        # once both fields of a seam are on disk in every one of them; the
        # dark references, as the stitched file subtracts them.
        self.level_channels = tuple(level_channels)
        self.darks = dict(darks) if darks else None
        self._fields: dict = {}                  # field -> {channel: placement}
        self._placed_fields: set = set()         # fields in _placed
        # The stored lamp profile, so a seam's brightness ratio measures the
        # LAMP's pulse-to-pulse output and not its vignette (seamwarp).
        self.profiles = dict(profiles or {})
        self.store = store
        self.tile_px = tile_px
        # Exact extent for geometry (Mosaic.tile_pxf): the stitch renders
        # with it, so the seams must be measured with it too.
        self.tile_pxf = tile_pxf
        self.rotation_deg = float(rotation_deg)
        self.ramp_px = ramp_px
        self.scale = float(scale)
        self.um_per_out_px = float(um_per_out_px)
        self.queue: queue.Queue = queue.Queue()
        # NOT named _stop: threading.Thread has a private _stop() METHOD that
        # join() calls internally - shadowing it with a bool made every
        # scout.join() raise "'bool' object is not callable", which escaped
        # _on_scan_done and silently killed the stitch of a whole run
        # (2026-08-23; test_scan_done.py holds the door shut now).
        self._stopping = False
        # A quarter of the viewer's budget: enough for a tile and its two
        # measurable neighbors, small enough to live beside a running scan.
        # Twice that with leveling: a seam's brightness is read in every channel.
        self.renderer = DetailRenderer(cache_size=16 if level_channels else 8,
                                       cache_bytes=(256 if level_channels else 128) * 1024 * 1024)
        self._placed: list[TilePlacement] = []
        self._channel: Optional[str] = None
        self.measured = 0
        self.registered = 0
        # Seams whose knots are still to measure. A field's rigid shifts are
        # measured the moment it arrives - they place it, and a streamed
        # writer waits for them - and its knots (which only bend the blend
        # band) whenever no field is waiting: a field's full set is ~0.6 s of
        # work against a field every ~0.55 s, so knots trail, and X seams go
        # first. Taken in arrival order, the Y seams' knots (thin whole-slide
        # overlaps, never measured before 3 Oct) crowded out the X seams'
        # and only 137 of 307 seams had any by the end of a whole slide
        # (reg_1), against all 147 X seams before.
        self._knots_due: dict = {"x": deque(), "y": deque()}
        # Set at the end of a run: what is still queued gets its rigid
        # shifts - they place the last fields - and not its knots.
        self._finishing = False
        # Fields whose seams with every field before them are measured
        # (stream.Registration.measured).
        self._done: set = set()
        # Knots are measured on KNOT_WORKERS threads at once. One thread
        # kept up at 4x, where a field brings ~0.3 s of seam work every
        # ~0.6 s; at 10x the overlaps are larger and fields faster, and one
        # thread measured 10-18 of a section's 94 seams during the scan,
        # leaving the rest - 16-23 s - for after it (2026-10-06). Two threads
        # measured 55-62 during the scan, three all 94 (finish 23 -> 10 s)
        # for ~1 s more scanning on that 38-s section. Each seam
        # is measured from its own two tiles and stored under its own key,
        # so the order they finish in changes nothing.
        from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415
        self._knot_pool = ThreadPoolExecutor(max_workers=self.KNOT_WORKERS,
                                             thread_name_prefix="seam-knots")
        self._knots_busy: set = set()
        self._count_lock = threading.Lock()

    KNOT_WORKERS = 3

    def push(self, placement: TilePlacement) -> None:
        self.queue.put(placement)

    def processed(self, field: str) -> bool:
        return field in self._done

    def stop(self) -> None:
        self._stopping = True
        self.queue.put(None)

    def finish(self) -> None:
        """Measure what is still queued - rigid shifts only - then stop."""
        self._finishing = True
        self.queue.put(None)

    def _measure_knots(self, kind: str, a, b, key: tuple) -> None:
        if self.store.get(key) is not None:
            return
        try:
            # measure_seam, not measure_pair: the verification pass rides
            # the idle cores here instead of costing a minute after the scan.
            knots = measure_seam(self.renderer, kind, a, b, self.tile_px,
                                 self.rotation_deg, self.ramp_px, self.scale,
                                 self.um_per_out_px, profiles=self.profiles,
                                 tile_pxf=self.tile_pxf)
            self.store.put(key, knots)
            with self._count_lock:
                self.measured += 1
        except Exception as exc:  # noqa: BLE001
            log.debug("seam scout: %s", exc)

    def _complete(self, field: str) -> bool:
        have = self._fields.get(field, {})
        return all(c in have for c in self.level_channels)

    def _measure_levels(self, field: str) -> None:
        """Every seam of `field` with a field complete in every leveled
        channel, its brightness ratio per channel (seamwarp.measure_levels)."""
        tw, th = self.tile_pxf if self.tile_pxf else self.tile_px
        for kind, (a, b) in find_pairs(self._placed, tw, th):
            fa, fb = field_of(a.source), field_of(b.source)
            if field not in (fa, fb) or not (self._complete(fa) and self._complete(fb)):
                continue
            key = pair_key(kind, a, b)
            if self.store.has_levels(key):
                continue
            pairs = {c: (self._fields[fa][c], self._fields[fb][c]) for c in self.level_channels}
            rigid = self.store.rigid_shifts().get(key)
            try:
                self.store.put_levels(key, measure_levels(
                    self.renderer, pairs, self.rotation_deg, (tw, th),
                    profiles=self.profiles, darks=self.darks, shift=rigid))
            except Exception as exc:  # noqa: BLE001
                self.store.put_levels(key, {})
                log.debug("seam scout (levels): %s", exc)

    def run(self) -> None:
        try:
            self._run()
        finally:
            # Knots already being measured finish (they are short); none
            # start - what is left is measured after the scan.
            self._knot_pool.shutdown(wait=not self._stopping)

    def _run(self) -> None:
        tw, th = self.tile_pxf if self.tile_pxf else self.tile_px
        while not self._stopping:
            self._knots_busy = {f for f in self._knots_busy if not f.done()}
            due = self._knots_due["x"] or self._knots_due["y"]
            if due and not self._finishing and self.queue.empty():
                if len(self._knots_busy) < self.KNOT_WORKERS:
                    self._knots_busy.add(self._knot_pool.submit(
                        self._measure_knots, *due.popleft()))
                    continue
                try:
                    item = self.queue.get(timeout=0.02)
                except queue.Empty:
                    continue
            else:
                item = self.queue.get()
            if item is None or self._stopping:
                break
            # One channel is enough - the field's channels share the optics -
            # and the first one to arrive picks itself.
            if self._channel is None:
                self._channel = item.channel
            fid = field_of(item.source) if item.source else None
            if self.level_channels and fid is not None:
                self._fields.setdefault(fid, {})[item.channel] = item
            if item.channel != self._channel:
                # A field's last channel completes it: its seams' brightness
                # now, and only then is it processed (its gains wait for it).
                if self.level_channels and fid in self._placed_fields \
                        and self._complete(fid):
                    self._measure_levels(fid)
                    self._done.add(fid)
                continue
            self._placed.append(item)
            if fid is not None:
                self._placed_fields.add(fid)
            for kind, (a, b) in find_pairs(self._placed, tw, th):
                if a is not item and b is not item:
                    continue
                key = pair_key(kind, a, b)
                if self._stopping:
                    break
                # The whole overlap's rigid shift first: it is what places
                # the field (seamwarp.measure_rigid), ~50 ms, and a streamed
                # writer may be waiting for it.
                if not self.store.has_rigid(key):
                    try:
                        self.store.put_rigid(key, measure_rigid(
                            self.renderer, a, b, self.rotation_deg, (tw, th)))
                        self.registered += 1
                    except Exception as exc:  # noqa: BLE001
                        self.store.put_rigid(key, None)
                        log.debug("seam scout (rigid): %s", exc)
                if self.store.get(key) is None:
                    self._knots_due["x" if kind == "x" else "y"].append((kind, a, b, key))
            if item.source:
                if not self.level_channels:
                    self._done.add(field_of(item.source))
                elif self._complete(fid):
                    self._measure_levels(fid)
                    self._done.add(fid)


def combine_summaries(summaries: list[RunSummary]) -> RunSummary:
    """Roll several region runs into one result for the finished dialog."""
    if len(summaries) == 1:
        return summaries[0]
    total = RunSummary(output_dir=summaries[0].output_dir.parent)
    for s in summaries:
        total.n_tiles += s.n_tiles
        total.n_images += s.n_images
        total.autofocus_misses += s.autofocus_misses
        total.elapsed_s += s.elapsed_s
        total.aborted = total.aborted or s.aborted
        total.failures.extend(s.failures)
    return total


def _geometry_and_lattice(folder: Path):
    """Check geometry's two measurements of one scan, on a worker thread:
    the coarse one (scale to a few percent, flips) and the lattice from every
    seam (pitch and signed camera angle, with their errors). A lattice that
    fails to measure leaves the coarse answer standing."""
    report = measure_geometry(folder)
    try:
        lattice = measure_lattice(folder)
    except Exception as exc:  # noqa: BLE001
        log.warning("lattice measurement failed: %s", exc)
        lattice = None
    return report, lattice


class ScanWorker(QThread):
    progressed = Signal(object)
    finished_ok = Signal(object)
    failed = Signal(str)
    # channel, x_um, y_um, thumbnail, saved-file path, fine copy. Reducing a
    # 12 MP frame is the expensive part, so it happens here; the GUI thread
    # registers and pastes the result. The path is what lets the viewer fetch
    # real resolution later instead of magnifying a thumbnail; the fine copy
    # (a quarter of the camera's resolution, or None) is what the second
    # registration pass places the field with - the thumbnail alone is only
    # good to a mosaic pixel, a cell's width at full resolution.
    tile_ready = Signal(str, float, float, object, str, object)
    # The scan owns the camera, so there is no preview stream while it runs.
    # Every captured field is sent here instead, which is what the Live view
    # shows during a scan - and it is the real acquired frame, so it is the
    # right thing to judge focus and exposure on.
    frame_preview = Signal(object, str)

    def __init__(self, acquisitions, mosaic: Optional[Mosaic] = None) -> None:
        """`acquisitions` is one run, or several - one per region of interest.

        Regions are separate runs rather than one grid with gaps, so each gets
        its own folder and its own TileConfiguration and stitches on its own.
        """
        super().__init__()
        self.acquisitions = ([acquisitions] if isinstance(acquisitions, Acquisition)
                             else list(acquisitions))
        self.mosaic = mosaic
        self._abort = False

    @property
    def acquisition(self) -> Acquisition:
        return self.acquisitions[0]

    def abort(self) -> None:
        self._abort = True

    def _on_image(self, record: dict, frame) -> None:
        small, stats = prepare_preview(frame)
        self.frame_preview.emit(small, f"{record['tile']} ch{record['channel']}   {stats}")
        if self.mosaic is None:
            return
        # prepare() only reads the fixed geometry, so calling it from this
        # thread cannot race the GUI thread's use of the planes.
        path = record.get("_path", "")
        thumb, fine = self.mosaic.prepare(frame)
        self.tile_ready.emit(record["channel"], record["actual_x_um"],
                             record["actual_y_um"], thumb, str(path), fine)

    def run(self) -> None:
        try:
            summaries = []
            for i, acq in enumerate(self.acquisitions):
                if self._abort:
                    break
                if len(self.acquisitions) > 1:
                    log.info("--- region %d of %d ---", i + 1, len(self.acquisitions))
                summaries.append(acq.run(
                    on_progress=self.progressed.emit,
                    should_abort=lambda: self._abort,
                    on_image=self._on_image,
                ))
            if not summaries:
                self.failed.emit("nothing was scanned")
                return
            self.finished_ok.emit(combine_summaries(summaries))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")


class SquareCameraDialog(QDialog):
    """Turn the camera in its mount, watching the angle fall.

    Stays open across measurements on purpose. The measurement gives a
    MAGNITUDE and not a sign - the sign flips between the X and Y pairs and
    again on a mirrored axis, so averaging signed values canceled a real
    3.7 degree rotation to zero (see stitchcheck.py). Which way to turn can
    therefore only be found by turning and looking again, so the previous
    reading has to survive on screen for the new one to mean anything.

    Squaring the camera does NOT make scans faster: 10% and 7% min_overlap
    measured within 0.2% of each other over six interleaved paired runs,
    because a wider step costs as much in focus prediction as it saves in
    fields. What it buys is stitch quality - Fiji's Grid/Collection only
    translates, so an off-square camera accumulates drift no software setting
    can undo.
    """

    NOISE_DEG = 0.1          # below this a change is not a change
    SQUARE_DEG = 0.5         # below this, stop turning

    measure_requested = Signal()
    # Emitted with the signed degrees when the user asks for the measured
    # value to be written into the Rotate box. A button, not an automatic
    # write: the Rotate value is the user's setting, and a measurement jitter
    # near zero silently rewriting it would be worse than the typing it saves.
    apply_requested = Signal(float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Square the camera")
        self.setModal(False)          # hands on the camera, eyes on the number
        self._history: list[dict] = []

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Point the objective at specimen, then measure. Turn the camera a\n"
            "little in its mount and measure again - the sign cannot be\n"
            "measured, so which way to turn is found by trying."))

        self.reading = QLabel("not measured yet")
        font = self.reading.font()
        font.setPointSize(max(font.pointSize() + 6, 16))
        font.setBold(True)
        self.reading.setFont(font)
        layout.addWidget(self.reading)

        self.verdict = QLabel("")
        self.verdict.setWordWrap(True)
        layout.addWidget(self.verdict)

        self.detail = QLabel("")
        self.detail.setWordWrap(True)
        layout.addWidget(self.detail)

        self.history_view = QPlainTextEdit()
        self.history_view.setReadOnly(True)
        self.history_view.setFixedHeight(96)
        self.history_view.setPlaceholderText("readings appear here")
        layout.addWidget(self.history_view)

        row = QHBoxLayout()
        self.btn_measure = QPushButton("Measure")
        self.btn_measure.setToolTip(
            "Acquire a small patch at the current position and measure how far\n"
            "the camera sits off square. Takes about 40 seconds.")
        self.btn_measure.clicked.connect(self.measure_requested.emit)
        row.addWidget(self.btn_measure)
        self.btn_apply = QPushButton("Set Rotate")
        self.btn_apply.setToolTip(
            "Write the measured value into the Rotate box. Enabled once a\n"
            "measurement has resolved which sign stitches better.")
        self.btn_apply.setEnabled(False)
        self._signed: Optional[float] = None
        self.btn_apply.clicked.connect(
            lambda: self.apply_requested.emit(self._signed)
            if self._signed is not None else None)
        row.addWidget(self.btn_apply)
        row.addStretch(1)
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.close)
        row.addWidget(btn_close)
        layout.addLayout(row)

    def set_busy(self, busy: bool) -> None:
        self.btn_measure.setEnabled(not busy)
        self.btn_measure.setText("Measuring..." if busy else "Measure again")

    def show_error(self, message: str) -> None:
        self.reading.setText("not measurable")
        self.verdict.setText(message)
        self.detail.setText("")
        self._signed = None
        self.btn_apply.setEnabled(False)
        self.btn_apply.setText("Set Rotate")

    def show_reading(self, result: dict) -> None:
        rot = result.get("rotation_deg")
        if rot is None:
            self.show_error(
                "No usable tile pairs - the patch had no specimen in it. Move "
                "to somewhere with tissue and measure again.")
            return

        # The measurement gives a magnitude; the SIGN is resolved by laying
        # the patch's own tiles out both ways and keeping the one that
        # registers better. A DECISIVE resolution says exactly what to type.
        # A WEAK one must not command: the dialog once admitted "may flip
        # between runs" in small print while its headline, advice and button
        # all instructed "+0.23" at a user already holding an equally good
        # -0.22 - every element has to carry the same confidence. When weak,
        # a standing setting at the right magnitude WINS: churn is the enemy.
        signed = result.get("rotation_signed")
        advantage = result.get("sign_advantage")
        decisive = signed is not None and (advantage or 0.0) >= 1.008
        current = result.get("current_rotation")
        keeps_current = (not decisive and current is not None
                         and abs(current) > 0.05
                         and abs(abs(current) - rot) <= 0.06)

        self._signed = None if keeps_current else signed
        self.btn_apply.setEnabled(self._signed is not None)
        if self._signed is None:
            self.btn_apply.setText("Set Rotate")
        elif decisive:
            self.btn_apply.setText(f"Set Rotate to {signed:+.2f}")
        else:
            self.btn_apply.setText(f"Try {signed:+.2f} (either sign works)")

        headline = f"{rot:.2f} deg off square"
        if decisive:
            headline += f"   (Rotate box: {signed:+.2f})"
        elif keeps_current:
            headline += f"   (your {current:+.2f} is fine)"
        self.reading.setText(headline)
        self.verdict.setText(self._verdict(rot, signed if decisive else None,
                                           kept=current if keeps_current else None))
        bits = []
        if signed is not None and advantage:
            # The advantage is a ratio of mean seam-correlation peaks at
            # quarter resolution - the scale where the user actually sees
            # seams. 1.5% there is a systematic, visible win; below ~0.8%
            # the patch could go either way between runs.
            pct = (advantage - 1.0) * 100.0
            if decisive:
                bits.append(f"sign checked on the patch at seam resolution: "
                            f"{signed:+.2f} agrees {pct:.1f}% better than "
                            f"{-signed:+.2f}")
            elif keeps_current:
                bits.append(f"sign within noise ({signed:+.2f} by only "
                            f"{pct:.1f}%) - at this angle either sign stitches "
                            f"the same, so keep {current:+.2f} and stop here")
            else:
                bits.append(f"sign weakly favors {signed:+.2f} ({pct:.1f}%) "
                            f"- either sign works at this angle")
        elif rot >= 0.05:
            bits.append("sign undecided on this patch - if the stitch looks "
                        "worse after typing it, flip the sign")
        if result.get("fov_scale"):
            bits.append(f"implied fov_scale {result['fov_scale']:.4f}")
        if result.get("pairs"):
            bits.append(f"pairs X {result['pairs'][0]}, Y {result['pairs'][1]}")
        self.detail.setText("\n".join(bits))

        self._history.append(result)
        self.history_view.setPlainText("\n".join(
            f"{i + 1}.  {h['rotation_deg']:5.2f} deg"
            for i, h in enumerate(self._history)))
        self.history_view.verticalScrollBar().setValue(
            self.history_view.verticalScrollBar().maximum())

    def _verdict(self, rot: float, signed: Optional[float] = None,
                 kept: Optional[float] = None) -> str:
        if rot < self.SQUARE_DEG:
            if kept is not None:
                return (f"Square enough (under {self.SQUARE_DEG:.1f} deg), and "
                        f"the Rotate box already holds {kept:+.2f} - nothing "
                        f"to change. Changing the sign back and forth is what "
                        f"ghosts seams, not the sign itself.")
            if signed is not None:
                return (f"Square enough (under {self.SQUARE_DEG:.1f} deg). "
                        f"Typing {signed:+.2f} in the Rotate box removes the "
                        f"residual; then re-check the field of view.")
            return (f"Square enough (under {self.SQUARE_DEG:.1f} deg). Set the "
                    f"Rotate box to {rot:.2f} with either sign, then re-check "
                    f"the field of view.")
        if not self._history:
            return ("No previous reading. Turn the camera a little either way "
                    "and measure again - if the number goes up, turn back.")
        delta = rot - self._history[-1]["rotation_deg"]
        if abs(delta) < self.NOISE_DEG:
            return (f"No real change ({delta:+.2f} deg is inside the noise) - "
                    f"turn it further.")
        if delta < 0:
            return f"BETTER by {-delta:.2f} deg - keep turning the same way."
        return f"WORSE by {delta:.2f} deg - turn the OTHER way."


class MainWindow(QMainWindow):
    def _show_atlas_order(self) -> None:
        """The choice of how sections are numbered, as saved (the atlas window may have changed it), in both
        'Sections mounted' boxes (under 'After finding' and under 'Then register ...')."""
        v = str(make_settings().value("atlas/reading_order", "rows"))
        for name in ("cmb_atlas_order", "cmb_atlas_order_find"):
            if hasattr(self, name):
                cmb = getattr(self, name)
                cmb.setCurrentIndex(max(0, cmb.findData(v)))

    def _set_atlas_order(self, cmb) -> None:
        make_settings().setValue("atlas/reading_order", cmb.currentData())
        self._show_atlas_order()

    def _after_find_value(self) -> str:
        """What one click on the Find button does, from the two settings behind it."""
        if not self.chk_find_then_scan.isChecked():
            return "approve"
        return "register" if hasattr(self, "chk_atlas_after") and self.chk_atlas_after.isChecked() else "scan"

    def _show_after_find(self) -> None:
        """'After finding' shows the two settings behind it ('Then register ...' can also change under
        Acquisition); 'Sections mounted' under it only when the sections are registered."""
        if not hasattr(self, "cmb_after_find"):
            return
        v = self._after_find_value()
        self.cmb_after_find.blockSignals(True)
        self.cmb_after_find.setCurrentIndex(max(0, self.cmb_after_find.findData(v)))
        self.cmb_after_find.blockSignals(False)
        self.row_order_find.setVisible(v == "register")
        if hasattr(self, "row_order_acq"):
            self.row_order_acq.setEnabled(self.chk_atlas_after.isChecked() and self.chk_atlas_after.isEnabled())

    def _after_find_chosen(self, _i: int = 0) -> None:
        """'After finding' chosen: one click finds the tissue and shows the areas, or scans them, or scans and
        registers them ('Then register ...' under Acquisition follows, so both say the same)."""
        v = self.cmb_after_find.currentData()
        self.chk_find_then_scan.setChecked(v != "approve")
        if v in ("scan", "register") and hasattr(self, "chk_atlas_after"):
            self.chk_atlas_after.setChecked(v == "register")
        self._show_after_find()

    def changeEvent(self, event) -> None:                       # noqa: N802
        if event.type() == QEvent.ActivationChange and self.isActiveWindow():
            self._show_atlas_order()
        super().changeEvent(event)

    def __init__(self, restore: bool = True, auto_camera: bool = True,
                 auto_stage: bool = True) -> None:
        """The auto_* flags are switched off by tests so a run is reproducible
        and does not touch real hardware."""
        super().__init__()
        self._restore_enabled = restore
        self.setWindowTitle("FathomScan")
        self.setWindowIcon(app_icon())
        # On the application, not on this window: message boxes and file dialogs
        # are separate top-level windows, and a stylesheet set here reaches only
        # this one - which left every popup in the default light palette.
        app = QApplication.instance()
        (app or self).setStyleSheet(build_stylesheet())
        # Sized from the screen rather than a fixed 1560 x 980: on a laptop
        # panel, or a Remote Desktop session at the client's resolution, that
        # guess is wider than the desktop and the right-hand controls fall
        # off the edge.
        self.resize(*self._default_window_size())

        self.settings = make_settings()
        self.scope: Optional[Scope] = None
        self.camera: Optional[Camera] = None
        self.live: Optional[LiveWorker] = None
        self.scan: Optional[ScanWorker] = None
        self.jog: Optional[JogWorker] = None
        self._tasks: list[TaskWorker] = []
        self._pending_jog = [0.0, 0.0, 0.0]
        self.corner_a: Optional[tuple[float, float]] = None
        self.corner_b: Optional[tuple[float, float]] = None
        self._fov_p1: Optional[tuple[float, float]] = None
        self._focus_points: list[tuple[float, float, float]] = []
        self._focus_plane = None
        self.sections: dict[str, CollapsibleSection] = {}
        self._led_buttons: list[QPushButton] = []
        self._led_intensity: list[QDoubleSpinBox] = []
        self._led_exposure: list[QDoubleSpinBox] = []
        self._syncing = False
        self.mosaic: Optional[Mosaic] = None
        self._view_mode = "live"
        self._mosaic_autoscaled: dict[str, bool] = {}
        self._last_frame: Optional[tuple] = None
        self._last_scan_dir: Optional[Path] = None
        self._resume_live = False
        self.regions: list[Region] = []
        self.holder: list[Region] = []           # where "the slide holder" searches for tissue
        self.last_position: Optional[tuple[float, float, float]] = None
        # Measured-over-configured pixel scale, from Check geometry. The
        # configured field of view assumes the objective is exactly its nominal
        # power; this rig measures ~1.4% off, and at that error every seam in
        # the mosaic needs a shift that accumulates along each row. Applied to
        # the mosaic's field of view so content and canvas agree.
        # Per-machine calibration, the authority over every baked-in default.
        # Starts UNCALIBRATED (scale 1.0, ratio 1.0, rotation 0.0) on a fresh
        # machine rather than inheriting the development rig's numbers - a
        # wrong correction is worse than none, and it is silent. This rig's
        # own measurements are migrated in from the legacy stored config the
        # first time this runs (see _migrate_legacy_calibration).
        self.calibration = Calibration(self._flat_ref_dir() / "calibration.json")
        self._fov_scale = 1.0
        self._fov_scale_y_ratio = 1.0
        self._geometry_calibrated = False
        # Tiles arrive once per channel, so three land in quick succession per
        # field. Compositing costs tens of milliseconds on the GUI thread, so
        # the bursts are collapsed into one repaint. User-driven redraws stay
        # immediate - only this automatic path is coalesced.
        self._mosaic_timer = QTimer(self)
        self._mosaic_timer.setSingleShot(True)
        self._mosaic_timer.setInterval(120)
        self._mosaic_timer.timeout.connect(self._render_mosaic)
        # Real resolution is fetched from disk, so a wheel gesture must not
        # start a read per notch.
        self._detail = DetailRenderer()
        self._stitcher: Optional[StitchWorker] = None
        self._image_windows: list = []
        self._enhancer: Optional[EnhanceWorker] = None
        self._registrar: Optional[RegisterWorker] = None
        # Set while the post-run geometry measurement is reading tiles; the
        # stitcher waits on it before removing any.
        self._geometry_idle = threading.Event()
        self._geometry_idle.set()
        # Kept alive between measurements: squaring the camera is a loop of
        # turn-and-look, and the previous reading is what makes the next one
        # mean anything.
        self._square_dialog: Optional[SquareCameraDialog] = None
        self._detail_busy = False
        self._detail_rect = None
        # Bumped whenever the canvas is re-placed; a detail render stamped with
        # an older value is discarded on arrival rather than painted.
        self._mosaic_generation = 0
        # The mosaic layout the detail overlay on screen was drawn against.
        # -1 rather than 0 so the very first render always draws detail.
        self._mosaic_layout_seen = -1
        self._detail_generation = 0
        self._detail_timer = QTimer(self)
        self._detail_timer.setSingleShot(True)
        self._detail_timer.setInterval(180)
        self._detail_timer.timeout.connect(self._fetch_detail)
        # Read-ahead: once the view has settled and what was asked for is on
        # screen, quietly load the frames a pan would want next. Longer than
        # the fetch delay on purpose - this must never be the reason the thing
        # the user actually asked for is late.
        self._prefetch_timer = QTimer(self)
        self._prefetch_timer.setSingleShot(True)
        self._prefetch_timer.setInterval(400)
        self._prefetch_timer.timeout.connect(self._prefetch_detail)
        self._prefetching = False
        # Settings were written only on a clean exit, so a crash or a kill lost
        # whatever had been marked since launch - corners especially, which are
        # slow to set and easy to lose. Anything worth keeping saves itself.
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(1500)
        self._save_timer.timeout.connect(self._persist_settings)

        self._build_ui()
        self._install_logging()
        self._install_shortcuts()
        # Qt sends wheel events to whatever spin box sits under the cursor,
        # focused or not, so scrolling the settings panel silently edits
        # values on the way past. That is how Rotate reached -20.00 - its
        # own floor - between scans on 2026-08-22, ruining the stitch until
        # a Square camera measurement put it back. Scroll wheels now only
        # reach a spin box that has been clicked into.
        QApplication.instance().installEventFilter(self)

        self.pos_timer = QTimer(self)
        self.pos_timer.timeout.connect(self._refresh_position)
        self.pos_timer.start(700)

        # Slower than the position readout: a cube is changed by hand, so
        # 1.5 s is imperceptible, and this is one more blocking serial round
        # trip competing with everything else on COM3.
        self.filter_timer = QTimer(self)
        self.filter_timer.timeout.connect(self._refresh_filter)
        self.filter_timer.start(1500)

        self._set_connected(False)
        self._set_camera_connected(False)
        self._refresh_areas()
        self._update_summary()
        if restore:
            self._restore_settings()
        # Whatever was restored - or defaulted - has to fit the screen in
        # front of the user now, which is often not the one it was saved on.
        self._fit_to_screen()
        screen = self.screen()
        if screen is not None:
            # A Remote Desktop session can change resolution while running,
            # when the client window is resized or reconnected.
            screen.availableGeometryChanged.connect(
                lambda _rect: self._fit_to_screen())
        # Calibration is the authority over anything the legacy config held;
        # migrate that config's numbers into the file once, then load the
        # objective in force.
        self._migrate_legacy_calibration()
        self._load_objective_calibration()

        # Both come up on their own, so the instrument is usable immediately.
        # A small progress window says what is being connected while it
        # happens - the camera takes a couple of seconds, the stage a few
        # more, and a window that looks frozen meanwhile reads as broken.
        self._startup_dialog = None
        if auto_camera or auto_stage:
            QTimer.singleShot(250, lambda: self._startup_connect(auto_camera, auto_stage))

    @staticmethod
    def _available_rect():
        """The usable area of the screen the window is on, or None."""
        app = QApplication.instance()
        if app is None:
            return None
        screen = app.primaryScreen()
        return None if screen is None else screen.availableGeometry()

    def _default_window_size(self) -> tuple:
        """A window that fits the desktop it opens on."""
        rect = self._available_rect()
        if rect is None:
            return (1560, 980)
        return (max(900, min(1560, rect.width() - 40)),
                max(600, min(980, rect.height() - 80)))

    def _fit_to_screen(self) -> None:
        """Keep the window inside the screen it is actually on.

        Geometry saved on one display is meaningless on another, and Qt will
        happily restore a window larger than the desktop or positioned off
        its edge - which is exactly what "the GUI is partially collapsed"
        looks like over Remote Desktop.
        """
        screen = self.screen()
        rect = screen.availableGeometry() if screen is not None else \
            self._available_rect()
        if rect is None or rect.width() < 200:
            return
        width = min(self.width(), rect.width() - 20)
        height = min(self.height(), rect.height() - 40)
        if width != self.width() or height != self.height():
            self.resize(max(720, width), max(520, height))
        frame = self.frameGeometry()
        x = min(max(frame.x(), rect.x()), max(rect.x(), rect.right() - frame.width()))
        y = min(max(frame.y(), rect.y()), max(rect.y(), rect.bottom() - frame.height()))
        if (x, y) != (frame.x(), frame.y()):
            self.move(x, y)
        self._fit_splitter(rect)

    def _fit_splitter(self, rect) -> None:
        """Leave the image room, whatever split was restored.

        A splitter position saved on a wide desktop can hand the controls
        most of a narrow one, squeezing the picture down to a sliver.
        """
        sizes = self.splitter.sizes()
        if len(sizes) != 2 or sum(sizes) <= 0:
            return
        total = sum(sizes)
        # The controls carry a minimum width so nothing is clipped, but on a
        # narrow window that minimum alone can claim two thirds of it. The
        # panel scrolls, so letting it shrink loses nothing and gives the
        # picture the room.
        panel_widget = self.splitter.widget(0)
        cap = max(300, int(total * 0.45))
        if panel_widget is not None and panel_widget.minimumWidth() > cap:
            panel_widget.setMinimumWidth(cap)
            sizes = self.splitter.sizes()
            total = sum(sizes) or total
        # GROW to the width the controls actually need, not just shrink
        # toward a floor. This only ever shrank, so the panel sat at its
        # 360 px floor on a 1920 px window while the controls needed 445 -
        # the channel table's exposure column, the output path and the hint
        # text were all cut off, at every window size (reported 2026-08-25).
        want = getattr(self, "_panel_width_wanted", 0) or sizes[0]
        # Up to 55%, not 45%: with the Acquisition section open the controls
        # genuinely need ~690 px, and 45% of a 1280 px Remote Desktop window
        # is 576 - enough to keep clipping the table this is meant to show.
        # The image still keeps the larger half at every size, and the panel
        # only claims this much while a section that needs it is open.
        panel = min(max(sizes[0], want), int(total * 0.55))
        panel = max(panel, min(300, total // 2))
        if panel != sizes[0]:
            self.splitter.setSizes([panel, total - panel])

    # ------------------------------------------------------------------- build

    @staticmethod
    def _unpin_panel_width(controls: QWidget) -> None:
        """Stop one long menu entry deciding how wide the whole panel is.

        Qt sizes a combo box to its LONGEST item, and this panel holds
        several with sentences in them - "Laser AF: first fields and
        recovery", and once the image mode's. Two of them carried
        minimum widths of 665 and 509 px, which pushed the controls' minimum
        to 885: wider than the panel is ever given, so the channel table's
        exposure column, the output path and the hint text were cut off with
        no way to reach them (reported 2026-08-25).

        Asking for a minimum measured in CHARACTERS lets them shrink with the
        panel and elide, while the drop-down still shows every entry in full -
        which is where the text is actually read.
        """
        for combo in controls.findChildren(QComboBox):
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(12)
            combo.setSizePolicy(QSizePolicy.Expanding, combo.sizePolicy().verticalPolicy())
        # A sentence-long label pins the panel to the width of its longest
        # line for the same reason. Wrapping costs a little height, which
        # this panel has - it already scrolls vertically - and buys back the
        # width the table needs. Section headers are left alone: their text
        # says what the section IS, and eliding that to fit is a worse trade
        # than the pixels are worth.
        for label in controls.findChildren(QLabel):
            if not label.wordWrap() and label.minimumSizeHint().width() > 300:
                label.setWordWrap(True)

    def _build_ui(self) -> None:
        splitter = QSplitter(Qt.Horizontal)

        controls = self._build_controls()
        self._unpin_panel_width(controls)
        scroll = QScrollArea()
        scroll.setWidget(controls)
        scroll.setWidgetResizable(True)
        self._settings_scroll = scroll          # the wheel never edits a value in here (eventFilter)
        # AsNeeded, not AlwaysOff: with it off, anything wider than the panel
        # is not merely clipped but UNREACHABLE - on a window too narrow to
        # give the controls their width there was no way to get at the
        # right-hand edge of the channel table at all. The bar only appears
        # when the panel is genuinely too narrow to fit them.
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setFrameShape(QScrollArea.NoFrame)
        # Width the controls actually need, so nothing is clipped at the edge.
        panel_width = max(430, controls.sizeHint().width() + 28)
        # Remembered for _fit_splitter, which otherwise has no way to know
        # how wide is wide enough and can only shrink.
        self._panel_width_wanted = panel_width
        # Never wider than a slice of the actual desktop: a 560 px minimum on
        # a 1024 px Remote Desktop screen leaves the image less than half the
        # window and pushes the rest off the edge.
        rect = self._available_rect()
        cap = 560 if rect is None else max(320, min(560, int(rect.width() * 0.42)))
        scroll.setMinimumWidth(min(panel_width, cap))

        splitter.addWidget(scroll)
        splitter.addWidget(self._build_view())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([panel_width, max(500, self.width() - panel_width)])
        self.splitter = splitter
        self.setCentralWidget(splitter)

        # The scan's clock, a permanent widget so no status message can
        # replace it: the elapsed time used to ride in the message, and the
        # streaming stitch's progress lines overwrote it for the whole scan
        # (user request 2026-09-29). Ticks on a timer, so it keeps counting
        # through a long focus sweep, and on through the stitch afterwards.
        self.chip_scan = StatusChip("Scan")
        self.chip_scan.setVisible(False)
        self.chip_stage = StatusChip("Stage")
        self.chip_camera = StatusChip("Camera")
        self.chip_af = StatusChip("Autofocus")
        for chip in (self.chip_scan, self.chip_stage, self.chip_camera, self.chip_af):
            self.statusBar().addPermanentWidget(chip)
        self.statusBar().showMessage("Ready")
        self._scan_t0: Optional[float] = None        # monotonic, at Start
        self._scan_took_s: Optional[float] = None    # Start -> last field
        self._scan_eta: Optional[tuple[float, float]] = None
        self._scan_regions = 1
        self._scan_stitch_pending: set = set()
        self._scan_stitch_error = ""
        # (name, callable) run once a scan's stitch is written - the post-run
        # steps that would otherwise compete with it (_on_scan_done).
        self._after_scan_stitch: list = []
        self._atlas_prep = None             # fathomscan.atlasprep, while a scan's slides are prepared
        self._atlas_prep_folders: list = []
        self._atlas_prep_wanted = False
        self._after_atlas_steps: list = []
        self._scan_clock = QTimer(self)
        self._scan_clock.setInterval(1000)
        self._scan_clock.timeout.connect(self._tick_scan_clock)

        # Two menus, by what they are for: File looks at images and keeps the settings; DEPTH registers brain
        # sections to an atlas. (They were one list of four look-alike "Open... / Register..." entries.)
        file_menu = self.menuBar().addMenu("&File")
        depth_menu = self.menuBar().addMenu("&DEPTH")
        for menu, label, slot, shortcut, tip in (
            (file_menu, "View the &last scan", self._open_last_scan, None,
             "The scan just made, all its channels merged, in a viewer of its own."),
            (file_menu, "View &images...", self._open_images, "Ctrl+I",
             "Any saved images in a viewer of their own. Pick several to merge them as channels."),
            (file_menu, None, None, None, None),
            (file_menu, "&Save settings...", self._save_config, "Ctrl+S",
             "Write every setting of this window to a file."),
            (file_menu, "&Load settings...", self._load_config, "Ctrl+O",
             "Read the settings back from such a file."),
            (file_menu, None, None, None, None),
            (file_menu, "&Quit", self.close, "Ctrl+Q", None),
            (depth_menu, "Register the &last scan (automatic)", self._register_last_scan, None,
             "One click: every slide of the last scan is opened as one brain, its sections are found and\n"
             "placed in the atlas by DEPTH, and the brain is rebuilt in 3D. Asks for a scan's folder if\n"
             "none was made in this session."),
            (depth_menu, "&Register scans or images...", self._open_atlas, None,
             "Choose the slides yourself - scans of any day, or images from another microscope - and open\n"
             "them in the atlas window. Nothing is placed until you ask."),
        ):
            if label is None:
                menu.addSeparator()
                continue
            act = QAction(label, self)
            act.triggered.connect(slot)
            if shortcut:
                act.setShortcut(QKeySequence(shortcut))
            if tip:
                act.setToolTip(tip)
            menu.addAction(act)
        file_menu.setToolTipsVisible(True)
        depth_menu.setToolTipsVisible(True)

        view_menu = self.menuBar().addMenu("&View")
        for label, expand in (("&Expand all", True), ("&Collapse all", False)):
            act = QAction(label, self)
            act.triggered.connect(lambda _=False, e=expand: self._set_all_sections(e))
            view_menu.addAction(act)

        # The manual, from the menu and F1, and from a button in plain sight at
        # the right-hand end of the menu bar: the calibrations, the focus modes
        # and the troubleshooting are explained there, and a Help menu is easy
        # to overlook.
        help_menu = self.menuBar().addMenu("&Help")
        self.act_manual = QAction("&User manual", self)
        self.act_manual.setShortcut(QKeySequence("F1"))
        self.act_manual.triggered.connect(self._open_manual)
        help_menu.addAction(self.act_manual)
        self.btn_manual = QToolButton()
        self.btn_manual.setObjectName("manualButton")
        self.btn_manual.setText("Manual")
        self.btn_manual.setToolTip("Open the FathomScan user manual (F1)")
        self.btn_manual.clicked.connect(self._open_manual)
        # Updates beside it: FathomScan itself and, when installed, DEPTH (the atlas part)
        self.btn_updates = UpdatesButton(["FathomScan", "DEPTH"], make_settings, self._busy_for_update)
        self.act_updates = QAction("Check for &updates...", self)
        self.act_updates.triggered.connect(self.btn_updates.open)
        help_menu.addAction(self.act_updates)
        corner = self._corner = QWidget()           # kept: Qt alone would let Python drop it
        corner_lay = QHBoxLayout(corner)
        corner_lay.setContentsMargins(0, 0, 0, 0)
        corner_lay.setSpacing(4)
        corner_lay.addWidget(self.btn_updates)
        corner_lay.addWidget(self.btn_manual)
        self.menuBar().setCornerWidget(corner, Qt.TopRightCorner)
        self._build_objective_bar()

    def _busy_for_update(self) -> str:
        """Why FathomScan cannot close for an update just now, or ''."""
        scan = getattr(self, "scan", None)
        if scan is not None and scan.isRunning():
            return "A scan is running."
        stitcher = getattr(self, "_stitcher", None)
        if stitcher is not None and stitcher.isRunning():
            return "The scan is still being stitched."
        return ""

    def _open_manual(self) -> None:
        """Help > User manual (F1), and the Manual button: the manual of this copy of FathomScan,
        in the web browser."""
        show_manual(self)

    @staticmethod
    def _form() -> QFormLayout:
        """Form layout whose fields shrink with the panel instead of overflowing it."""
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignRight)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(6)
        return form

    def _sec_calibration(self) -> CollapsibleSection:
        """Field of view and Illumination reference, nested and foldable.

        Sub-sections rather than one long panel: the two are measured
        independently, at different times, and each is long enough that having
        the other unfolded beneath it buries what you came for.
        """
        sec = self._section("calibration", "Calibration  -  per objective")
        hint = QLabel(
            "Measured once for each objective and then left alone. Geometry "
            "puts tiles in the right place; the illumination reference makes "
            "their brightness match.")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        sec.add_widget(hint)
        sec.add_widget(self._sec_fov())
        sec.add_widget(self._sec_flat_ref())
        return sec

    def _section(self, key: str, title: str) -> CollapsibleSection:
        sec = CollapsibleSection(title, expanded=False)
        sec.toggled_by_user.connect(lambda _=False: self._save_section_states())
        # Opening a section changes how wide the panel needs to be - the
        # Acquisition one holds the channel table and asks for far more than
        # the folded panel does. Without this the panel keeps the width it
        # was given when everything was shut, and the table is cut off.
        sec.toggled_by_user.connect(lambda _=False: self._refit_panel())
        self.sections[key] = sec
        return sec

    def _refit_panel(self) -> None:
        """Re-run the split after the panel's needs change.

        Authoritative in BOTH directions: opening a section that needs the
        room takes it, and folding it gives the room back to the picture.
        Only-ever-growing left the panel at its widest for the rest of the
        session once Acquisition had been opened once.

        Deliberately not applied when the SCREEN changes (_fit_splitter
        handles that): there, a width the user dragged to should survive.
        """
        if getattr(self, "splitter", None) is None:
            return
        sizes = self.splitter.sizes()
        if len(sizes) != 2 or sum(sizes) <= 0:
            return
        total = sum(sizes)
        self._panel_width_wanted = want = self._panel_width_needed()
        panel = max(min(want, int(total * 0.55)), min(300, total // 2))
        if panel != sizes[0]:
            self.splitter.setSizes([panel, total - panel])
        self._fit_splitter(self._available_rect())

    def _panel_width_needed(self) -> int:
        """How wide the controls want to be, as they stand now."""
        scroll = self.splitter.widget(0) if getattr(self, "splitter", None) else None
        inner = scroll.widget() if scroll is not None else None
        if inner is None:
            return 0
        bar = scroll.verticalScrollBar()
        pad = (bar.sizeHint().width() if bar is not None else 16) + 12
        return max(430, inner.sizeHint().width() + pad)

    def _build_controls(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setContentsMargins(10, 10, 18, 10)   # right margin clears the scrollbar
        outer.setSpacing(7)

        outer.addWidget(self._sec_connection())
        # Both calibrations under one heading, each still foldable on its own:
        # they are the things measured ONCE per objective and then left alone,
        # so they belong together and out of the way of the controls used every
        # scan (user request, 2026-08-23).
        outer.addWidget(self._sec_calibration())
        outer.addWidget(self._sec_camera())
        outer.addWidget(self._sec_stage())
        outer.addWidget(self._sec_region())
        outer.addWidget(self._sec_acquisition())
        outer.addStretch(1)
        return page

    # --- sections

    def _find_hl04(self) -> None:
        """Fill the host list from an SNMP broadcast, on a worker."""
        self.btn_hl04_find.setEnabled(False)
        self.statusBar().showMessage("Searching for HL04 heads...")
        typed = self.hl04_edit.currentText().strip()
        typed = typed.split()[0] if typed else ""

        def search():
            # The head does not always answer SNMP itself (2026-10-07: only the
            # printers did, while it took connections on port 27), so the
            # address in the box and the factory one are asked directly too.
            found = discover_hl04(timeout_s=2.5)
            extra = [(a, "") for a in dict.fromkeys((typed, DEFAULT_HL04_HOST))
                     if a and a not in {f[0] for f in found}]
            return found + extra, verified_hl04(found + extra)
        self._run_async(search, self._find_hl04_done)

    def _find_hl04_done(self, error: str, result: object) -> None:
        """Offer only what listens on the HL04 port.

        Office printers answer the same SNMP broadcast. On 2026-10-07 the head
        was still starting when Find ran, the first printer's address went into
        the box, and every launch after that tried the printer first. Now an
        address goes into the box only when it accepts the HL04 port; with none
        that does, the configured address is left as it is.
        """
        self.btn_hl04_find.setEnabled(True)
        found, heads = result if (not error and result) else ([], [])
        if error or not found:
            msg = error or "no SNMP responders - is the head powered and on this network?"
            log.warning("HL04 discovery: %s", msg)
            self.statusBar().showMessage(f"HL04 discovery: {msg}")
            return
        typed = self.hl04_edit.currentText().strip()
        current = typed.split()[0] if typed else ""
        log.info("HL04 discovery: %d SNMP responder(s): %s; listening on the HL04 port: %s",
                 len(found), ", ".join(a for a, _ in found),
                 ", ".join(a for a, _ in heads) or "none")
        if not heads:
            msg = (f"no HL04 found - {len(found)} other device(s) answered (printers?); "
                   f"the address stays {current or 'as it was'}. Is the head powered up?")
            log.warning("HL04 discovery: %s", msg)
            self.statusBar().showMessage(f"HL04 discovery: {msg}")
            return
        self.hl04_edit.clear()
        for addr, name in heads:
            self.hl04_edit.addItem(f"{addr}" + (f"  ({name})" if name else ""))
        # itemData-free: connect() parses the leading address token.
        self.hl04_edit.setEditText(heads[0][0])
        if current and all(a != current for a, _ in heads):
            log.info("the previously configured %s did not answer", current)
        self.statusBar().showMessage(
            f"Found {len(heads)} HL04 head(s); using {heads[0][0]}")

    def _sec_flat_ref(self) -> CollapsibleSection:
        """Illumination calibration, per objective.

        Its own box rather than a button on the mosaic bar (user, 2026-08-22):
        it is a deliberate, occasional calibration with a procedure, and a
        bare button gave no way to know whether the objective in force had
        ever been calibrated.
        """
        sec = self._section("flatref", "Illumination reference  -  per objective")

        # The uniform slide leads since 2026-10-02: the walk's references on
        # this rig had each tile's top and bottom 9-25% apart (two tissue scans,
        # the same tissue in both tiles of every overlap), and Measure on a
        # uniform slide brought that to within 0.4-2%. The walk stays for when
        # no uniform slide is to hand (it had led since 2026-09-30, ahead of
        # Store from this scan, which cannot tell a sloped slide from a tilted
        # lamp).
        how = QLabel(
            "Corrects the lamp's uneven field - what makes tile corners dark "
            "and seams show. Measured per OBJECTIVE, in this order:\n\n"
            "1. Take dark reference: lamps off, a few seconds, one for each "
            "gain the channels use.\n"
            "2. With a uniform fluorescent slide: put an even, bright part of "
            "it under the objective, focus on it and press Measure on a "
            "uniform slide. It defocuses away from the slide, photographs a "
            "grid and half-frame pairs for each channel, and separates the "
            "lamp from the slide's own unevenness.\n"
            "3. Without one: focus on tissue with plenty of structure and "
            "press Measure illumination (move specimen): it photographs this "
            "field at 16 positions for each channel and works out the lamp "
            "from how the picture changes.\n\n"
            "Store from this scan keeps the profile a scan of a uniform slide "
            "estimated, but cannot tell a sloped slide from a tilted lamp.\n\n"
            "Every later scan at this objective divides by the stored profile. "
            "A profile from the walk is fine-tuned by each completed scan; one "
            "measured on a uniform slide is left as measured. Redo after "
            "changing objective, moving an LED or changing camera settings.")
        how.setObjectName("hint")
        how.setWordWrap(True)
        sec.add_widget(how)

        self.lbl_flat_ref = QLabel("")
        self.lbl_flat_ref.setObjectName("hint")
        self.lbl_flat_ref.setWordWrap(True)
        sec.add_widget(self.lbl_flat_ref)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        self.btn_flat_ref = QPushButton("Store from this scan")
        self.btn_flat_ref.setToolTip(
            "Save the current scan's measured illumination profile as the "
            "reference for the objective in the Objective box.")
        self.btn_flat_ref.clicked.connect(self._save_flat_reference)
        row.addWidget(self.btn_flat_ref, 1)
        self.btn_flat_clear = QPushButton("Forget")
        self.btn_flat_clear.setToolTip(
            "Discard the stored profile for this objective; scans go back to "
            "self-calibrating from their own tiles.")
        self.btn_flat_clear.clicked.connect(self._clear_flat_reference)
        self.btn_dark_ref = QPushButton("Take dark reference")
        self.btn_dark_ref.setToolTip(
            "Grab a few frames with every lamp off and store what the camera\n"
            "reads by itself - its black level, plus any dark current.\n"
            "\n"
            "That pedestal has to come off before the lamp profile divides, or\n"
            "it is divided too: where the profile falls to 0.21, as it does in\n"
            "one corner of this rig, the pedestal lands five times over and no\n"
            "lamp reference can take it out again.\n"
            "\n"
            "Nothing moves and nothing is switched on, so it takes seconds.")
        self.btn_dark_ref.clicked.connect(self._take_dark_reference)
        row.addWidget(self.btn_flat_clear)
        holder = QWidget()
        holder.setLayout(row)
        self.btn_shift_cal = QPushButton("Measure illumination (move specimen)")
        self.btn_shift_cal.setToolTip(
            "Photograph the field in view at 16 positions per channel, moving\n"
            "the stage by up to three quarters of a frame, and solve the lamp\n"
            "profile from how the picture changes. Needs tissue with structure\n"
            "in focus; replaces the stored profile for this objective.\n"
            "Take the dark reference first - the solve subtracts it.")
        self.btn_shift_cal.clicked.connect(self._calibrate_illumination)
        self.btn_uniform_cal = QPushButton("Measure on a uniform slide")
        self.btn_uniform_cal.setToolTip(
            "With a uniform fluorescent slide under the objective and in focus:\n"
            "move the focus away from the slide so its grain blurs, photograph a\n"
            "grid of positions and half-frame pairs for each channel, and solve the\n"
            "lamp profile apart from the slide's own unevenness - the pairs measure\n"
            "the tilt a sloped slide would otherwise hide. Replaces the stored\n"
            "profile for this objective; runs do not fine-tune it afterwards.\n"
            "Take the dark reference first.")
        self.btn_uniform_cal.clicked.connect(self._measure_uniform_slide)
        # In the order the text above gives: dark, the uniform slide, the walk,
        # then storing a scan's own estimate.
        sec.add_widget(self.btn_dark_ref)
        sec.add_widget(self.btn_uniform_cal)
        sec.add_widget(self.btn_shift_cal)
        sec.add_widget(holder)
        self._refresh_flat_ref_status()
        return sec

    def _sec_connection(self) -> CollapsibleSection:
        sec = self._section("connection", "Stage connection")
        form = self._form()
        self.port_edit = QComboBox()
        self.port_edit.setEditable(True)
        # The machine's REAL ports, from the registry - the hard-coded
        # COM3/COM4/COM5 was one more development-rig assumption. Editable
        # regardless, and COM3 stays first when present so this rig's saved
        # configs keep working unchanged.
        ports = list_serial_ports() or ["COM3"]
        self.port_edit.addItems(ports)
        self.hl04_edit = QComboBox()
        self.hl04_edit.setEditable(True)
        self.hl04_edit.addItems(["169.254.66.83"])
        self.btn_hl04_find = QPushButton("Find")
        self.btn_hl04_find.setToolTip(
            "Search the network for HL04 autofocus heads by SNMP broadcast\n"
            "(the HL04 answers neither ping nor mDNS, and its DHCP/link-\n"
            "local address changes between sessions). Responders fill this\n"
            "list; connect also tries this automatically when the saved\n"
            "address stops answering.")
        self.btn_hl04_find.clicked.connect(self._find_hl04)
        self.use_af = QCheckBox("Use HL04 autofocus")
        self.use_af.setChecked(True)
        self.auto_home = QCheckBox("Home axes if unreferenced")
        self.auto_home.setChecked(True)
        self.auto_home.setToolTip(
            "After a power cycle the controllers report positions they have\n"
            "not measured - on 2026-08-23 that read as a stage at the exact\n"
            "corner of its travel, and every autofocus railed against limits\n"
            "computed from those fictional numbers. When an axis reports no\n"
            "reference position, home it at connect: focus first, so the\n"
            "objective retracts before anything moves laterally.\n\n"
            "Turn this off on a machine whose focus axis homes TOWARDS the\n"
            "sample, and home it by hand in Zaber Launcher instead.")
        self.btn_connect = QPushButton("Connect stage")
        self.btn_connect.setProperty("accent", True)
        self.btn_connect.clicked.connect(self._toggle_connect)
        form.addRow("Serial port", self.port_edit)
        hl04_row = QHBoxLayout()
        hl04_row.setContentsMargins(0, 0, 0, 0)
        hl04_row.addWidget(self.hl04_edit, 1)
        hl04_row.addWidget(self.btn_hl04_find)
        hl04_holder = QWidget()
        hl04_holder.setLayout(hl04_row)
        form.addRow("HL04 host", hl04_holder)
        form.addRow("", self.use_af)
        form.addRow("", self.auto_home)
        sec.add_layout(form)
        sec.add_widget(self.btn_connect)
        self.lbl_devices = QLabel("Not connected.")
        self.lbl_devices.setObjectName("hint")
        self.lbl_devices.setWordWrap(True)
        sec.add_widget(self.lbl_devices)
        return sec

    def _sec_camera(self) -> CollapsibleSection:
        sec = self._section("camera", "Camera")
        form = self._form()
        self.cam_combo = QComboBox()
        self.btn_refresh_cams = QPushButton("Rescan")
        self.btn_refresh_cams.clicked.connect(self._rescan_cameras)
        form.addRow("Device", row(self.cam_combo, self.btn_refresh_cams, stretch_last=False))

        # No gain box here, for the same reason the exposure box went: each
        # channel's row carries its own gain, a lamp press loads that row
        # into the camera and a scan applies it per frame, so a camera-wide
        # gain only ever set the preview - and read 3 dB while every saved
        # image was taken at 0 (2026-09-30). One gain per channel, in the
        # table; the preview shows what the scan will capture.
        self.fmt_combo = QComboBox()
        self.fmt_combo.addItems(["Mono16", "Mono8"])
        # Orientation belongs to the app, not to the camera's volatile state.
        # 2026-08-23: a PC restart power-cycled the camera, it came back from
        # its boot user set with both reverses off, and left-right / top-
        # bottom motion in the viewer had silently swapped - while flip_x /
        # flip_y and the rotation were still calibrated for the old
        # orientation. Set here, saved with the settings, re-applied at every
        # camera open.
        self.chk_rev_x = QCheckBox("Reverse X")
        self.chk_rev_y = QCheckBox("Reverse Y")
        for box in (self.chk_rev_x, self.chk_rev_y):
            box.setToolTip(
                "Mirror the sensor readout left-right / top-bottom.\n\n"
                "Set these so the image moves the way you expect when you\n"
                "jog the stage. They are re-applied every time the camera\n"
                "opens, so a power cycle cannot change the orientation\n"
                "behind your back - which also keeps Flip X / Flip Y and the\n"
                "measured rotation valid.\n\n"
                "Changing them invalidates the stitch layout: re-run Check\n"
                "geometry afterwards.")
            box.toggled.connect(lambda _=False: self._apply_camera_reverse())
        form.addRow("Pixel format", self.fmt_combo)
        form.addRow("Orientation", row(self.chk_rev_x, self.chk_rev_y))
        sec.add_layout(form)

        self.btn_cam_connect = QPushButton("Connect camera")
        self.btn_cam_connect.clicked.connect(self._toggle_camera)
        self.btn_live = QPushButton("Start live")
        self.btn_live.setCheckable(True)
        self.btn_live.setProperty("accent", True)
        self.btn_live.clicked.connect(self._toggle_live)
        sec.add_widget(row(self.btn_cam_connect, self.btn_live))

        # How the camera sits in its mount is a property of the camera, so it
        # belongs here rather than in the stitch bar - which is also hidden
        # until a scan creates a mosaic, and squaring the camera is something
        # done BEFORE scanning.
        self.btn_square = QPushButton("Square camera")
        self.btn_square.setToolTip(
            "Acquire a small patch here and report how far the camera sits off\n"
            "square to the stage, then keep the window open while you turn it\n"
            "in its mount - it says whether each turn helped, which is the only\n"
            "way to find the direction (the measurement gives a magnitude, not\n"
            "a sign).\n\n"
            "This is a stitch-quality fix, not a speed one: Fiji's stitching\n"
            "only translates, so an off-square camera accumulates drift - 3.7\n"
            "deg is 65 um per millimeter traveled - that the Rotate box undoes\n"
            "in the preview but not in the saved tiles.")
        self.btn_square.clicked.connect(self._square_camera)
        sec.add_widget(self.btn_square)

        self.lbl_camera = QLabel("Connecting...")
        self.lbl_camera.setObjectName("hint")
        self.lbl_camera.setWordWrap(True)
        sec.add_widget(self.lbl_camera)
        # Only without PySpin (the installer's PySpin page left empty, or the SDK installed later): adds it here.
        self.btn_pyspin = QPushButton("Install PySpin...")
        self.btn_pyspin.setToolTip("Install the camera's Python package (PySpin, from Teledyne FLIR's Spinnaker\n"
                                   "download) into FathomScan, then restart FathomScan to use the camera.")
        self.btn_pyspin.clicked.connect(lambda: self._install_pyspin())
        self.btn_pyspin.setVisible(not pyspin_setup.pyspin_installed())
        sec.add_widget(self.btn_pyspin)
        return sec

    def _sec_stage(self) -> CollapsibleSection:
        sec = self._section("stage", "Stage")
        self.lbl_pos = QLabel("X --- | Y --- | Z ---")
        self.lbl_pos.setObjectName("readout")
        sec.add_widget(self.lbl_pos)

        # Separate steps: a stage jog crosses fields, a focus jog crosses a
        # depth of field. One value for both meant retyping it constantly.
        self.step_spin = QDoubleSpinBox()
        self.step_spin.setRange(0.1, 20_000.0)
        self.step_spin.setValue(DEFAULT_STEP_XY_UM)
        self.step_spin.setSuffix(" um")
        self.step_spin.setSingleStep(100.0)
        self.step_spin.setToolTip("How far the arrow buttons and the arrow keys move X and Y.")
        self.step_z_spin = QDoubleSpinBox()
        self.step_z_spin.setRange(0.1, 5_000.0)
        self.step_z_spin.setValue(DEFAULT_STEP_Z_UM)
        self.step_z_spin.setSuffix(" um")
        self.step_z_spin.setSingleStep(10.0)
        self.step_z_spin.setToolTip(
            "How far the Z buttons and PgUp/PgDn move focus. The depth of field\n"
            "here is a few tens of micrometers, so this is the useful scale.")
        step_form = self._form()
        step_form.addRow("Step XY", self.step_spin)
        step_form.addRow("Step Z", self.step_z_spin)
        sec.add_layout(step_form)

        # Compact directional pad; the trailing stretch column keeps it from
        # being pulled apart when the panel is wide.
        pad = QGridLayout()
        pad.setSpacing(4)
        for text, r, c, dx, dy in (("▲", 0, 1, 0, JOG_UP_SIGN), ("▼", 2, 1, 0, -JOG_UP_SIGN),
                                   ("◀", 1, 0, -JOG_RIGHT_SIGN, 0), ("▶", 1, 2, JOG_RIGHT_SIGN, 0)):
            btn = QPushButton(text)
            btn.setFixedSize(40, 30)
            btn.clicked.connect(lambda _=False, x=dx, y=dy: self._jog(x, y, 0))
            pad.addWidget(btn, r, c)
        for text, r, dz, tip in (("Z ▲", 0, FOCUS_UP_SIGN, "Raise the objective, away from the slide (PgUp)."),
                                 ("Z ▼", 2, -FOCUS_UP_SIGN, "Lower the objective, toward the slide (PgDn).")):
            btn = QPushButton(text)
            btn.setFixedSize(52, 30)
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _=False, z=dz: self._jog(0, 0, z))
            pad.addWidget(btn, r, 4)
        self.btn_stop = QPushButton("STOP")
        self.btn_stop.setProperty("danger", True)
        # Wide enough for its word: at 40 px it read "STOF".
        self.btn_stop.setFixedSize(max(40, self.btn_stop.sizeHint().width()), 30)
        self.btn_stop.clicked.connect(self._emergency_stop)
        pad.addWidget(self.btn_stop, 1, 1)
        pad.setColumnMinimumWidth(3, 10)
        pad.setColumnStretch(5, 1)
        sec.add_layout(pad)

        hint = QLabel("Arrow keys jog XY, PgUp/PgDn jog focus.")
        hint.setObjectName("hint")
        sec.add_widget(hint)
        sec.add_widget(hline())

        # Drive straight to a position, rather than jogging towards it.
        goto_form = self._form()
        self.goto_x = QDoubleSpinBox()
        self.goto_y = QDoubleSpinBox()
        self.goto_z = QDoubleSpinBox()
        for spin, tip in ((self.goto_x, "Target X"), (self.goto_y, "Target Y"),
                          (self.goto_z, "Target focus height")):
            spin.setRange(-1_000_000.0, 1_000_000.0)
            spin.setDecimals(1)
            spin.setSingleStep(100.0)
            spin.setSuffix(" um")
            spin.setToolTip(tip)
        self.goto_z.setSingleStep(10.0)
        goto_form.addRow("Go to X", self.goto_x)
        goto_form.addRow("Y", self.goto_y)
        goto_form.addRow("Z", self.goto_z)
        sec.add_layout(goto_form)
        self.btn_goto_here = QPushButton("Copy current position")
        self.btn_goto_here.setToolTip("Fill the three boxes with where the stage is now.")
        self.btn_goto_here.clicked.connect(self._goto_fill_current)
        self.btn_goto_xyz = QPushButton("Go to position")
        self.btn_goto_xyz.setProperty("accent", True)
        self.btn_goto_xyz.setToolTip(
            "Move X and Y first, then focus - so the objective never travels\n"
            "towards the slide while the stage is still moving under it.")
        self.btn_goto_xyz.clicked.connect(self._goto_xyz)
        sec.add_widget(row(self.btn_goto_here, self.btn_goto_xyz))

        # Off-screen home for the controls that used to fill the rest of this
        # box. They keep working - their values are persisted and read by the
        # autofocus, the scan and the stage code - they are just not shown.
        self._stage_legacy = QWidget()
        legacy = QVBoxLayout(self._stage_legacy)
        legacy.setContentsMargins(0, 0, 0, 0)
        self._stage_legacy.hide()

        self.band_spin = QDoubleSpinBox()
        self.band_spin.setRange(50.0, 5000.0)
        self.band_spin.setValue(500.0)
        self.band_spin.setSingleStep(100.0)
        self.band_spin.setDecimals(0)
        self.band_spin.setPrefix("+/- ")
        self.band_spin.setSuffix(" um")
        self.band_spin.setToolTip(
            "Half-width of the tracking band placed around the reference. The "
            "loop refuses to run outside it, so it must cover how much the "
            "coverslip height varies across your scan - slide tilt is the usual "
            "cause. Widen it if autofocus reports Limit Error part-way through a "
            "scan; narrow it to stop a misbehaving loop traveling far."
        )
        self.lbl_af = QLabel("Autofocus band: unknown")
        self.lbl_af.setObjectName("hint")
        self.lbl_af.setWordWrap(True)
        legacy.addWidget(self.band_spin)
        legacy.addWidget(self.lbl_af)

        self.btn_laser = QPushButton("HL04 laser")
        self.btn_laser.setCheckable(True)
        self.btn_laser.setToolTip(
            "The HL04 autofocus laser. It appears in the camera as a bright ringed "
            "spot on the optical axis that does not move with the stage - which "
            "is normal, not damage. Autofocus switches it on only while measuring."
        )
        self.btn_laser.clicked.connect(self._toggle_laser)

        self.btn_focus_once = QPushButton("Autofocus once")
        self.btn_focus_once.clicked.connect(self._focus_once)
        # The only escape from a reference taught at the wrong plane. Auto
        # focus starts from the laser lock, so once the reference is wrong
        # every press re-confirms it: the lock drives to the wrong height, the
        # image hunt searches +/-700 um around THAT, and stores what it finds
        # there (2026-08-23, a reference a millimeter high that survived four
        # presses). Focusing by eye and declaring THIS plane in focus is the
        # one input the loop cannot second-guess.
        self.btn_set_ref = QPushButton("Set reference here")
        self.btn_set_ref.setToolTip(
            "Declare the CURRENT focus height to be in focus, and center the\n"
            "autofocus band on it. Focus on the specimen by eye in the live\n"
            "view first.\n\n"
            "Rarely needed: Auto focus hunts past glass-adjacent planes and\n"
            "cross-checks its answer against recent verified focus heights,\n"
            "so it recovers from a wrong reference by itself. This button is\n"
            "the manual override for when that history is wrong too - a new\n"
            "sample, or a field where the comparison picked the wrong plane.")
        self.btn_set_ref.clicked.connect(self._set_reference_here)
        self.btn_goto_a = QPushButton("Go to A")
        self.btn_goto_a.clicked.connect(lambda: self._goto_corner("a"))
        self.btn_goto_b = QPushButton("Go to B")
        self.btn_goto_b.clicked.connect(lambda: self._goto_corner("b"))
        self.btn_goto_saved = QPushButton("Go to saved position")
        self.btn_goto_saved.setToolTip(
            "Return to where the stage was when the settings were last saved,\n"
            "including focus. Restored across sessions - nothing moves on its\n"
            "own, this is the only thing that acts on it.")
        self.btn_goto_saved.setEnabled(False)
        self.btn_goto_saved.clicked.connect(self._goto_saved)
        offset_hint = QLabel(
            "Autofocus returns to the height where the reference was last set, "
            "so setting it with your specimen sharp is all that is normally "
            "needed. This offset shifts the target away from that plane - use "
            "it to image a fixed depth into the section."
        )
        offset_hint.setObjectName("hint")
        offset_hint.setWordWrap(True)
        legacy.addWidget(offset_hint)

        offset_form = self._form()
        self.offset_spin = QDoubleSpinBox()
        self.offset_spin.setRange(-2000.0, 2000.0)
        self.offset_spin.setDecimals(1)
        self.offset_spin.setSingleStep(5.0)
        self.offset_spin.setSuffix(" um")
        self.offset_spin.setToolTip(
            "Added to the focus height after every autofocus. Positive moves "
            "the objective toward the slide (the way Z ▼ goes). Leave at 0 unless you want to "
            "image away from the reference plane."
        )
        self.offset_spin.valueChanged.connect(self._offset_changed)
        offset_form.addRow("Focus offset", self.offset_spin)
        legacy.addLayout(offset_form)
        self.lbl_af_offset = QLabel("Autofocus targets the reference plane exactly.")
        self.lbl_af_offset.setObjectName("hint")
        self.lbl_af_offset.setWordWrap(True)
        legacy.addWidget(self.lbl_af_offset)

        self.btn_af_diag = QPushButton("Diagnose autofocus")
        self.btn_af_diag.setToolTip(
            "Measures whether the autofocus loop settles in one spot and "
            "whether it returns to the same height at the same place. "
            "Distinguishes a runaway control loop from the sensor picking a "
            "different reflection. Takes about a minute; the stage is returned "
            "to where it started."
        )
        self.btn_af_diag.clicked.connect(self._diagnose_autofocus)
        self.btn_sensor_range = QPushButton("Where does the sensor see glass?")
        self.btn_sensor_range.setToolTip(
            "Steps focus through a window around the current height and reports "
            "where the HL04 detects a surface. Use it to confirm the sensor is "
            "really seeing the coverslip before trusting a reference. Focus is "
            "returned to where it started."
        )
        self.btn_sensor_range.clicked.connect(self._scan_sensor_range)
        legacy.addWidget(row(self.btn_focus_once, self.btn_laser))
        # VISIBLE, not in the hidden legacy column: this is the manual
        # override for when autofocus and the eye disagree, and it was
        # useless sitting in a container the user cannot see (2026-08-23).
        sec.add_widget(self.btn_set_ref)
        legacy.addWidget(row(self.btn_af_diag, self.btn_sensor_range))
        legacy.addWidget(row(self.btn_goto_a, self.btn_goto_b))
        legacy.addWidget(self.btn_goto_saved)

        legacy.addWidget(hline())
        fm_label = QLabel(
            "Focus map: focus by eye at three or more spread-out spots and add "
            "each one. A slide is flat, so the fitted plane holds focus across "
            "the whole scan without the laser."
        )
        fm_label.setObjectName("hint")
        fm_label.setWordWrap(True)
        legacy.addWidget(fm_label)

        self.btn_add_focus = QPushButton("Add focus point here")
        self.btn_add_focus.clicked.connect(self._add_focus_point)
        self.btn_clear_focus = QPushButton("Clear")
        self.btn_clear_focus.clicked.connect(self._clear_focus_points)
        legacy.addWidget(row(self.btn_add_focus, self.btn_clear_focus))
        self.lbl_focus_map = QLabel("Focus map: no points")
        self.lbl_focus_map.setObjectName("hint")
        self.lbl_focus_map.setWordWrap(True)
        legacy.addWidget(self.lbl_focus_map)
        self.chk_use_plane = QCheckBox("Use focus map during scans")
        self.chk_use_plane.setToolTip(
            "Move focus onto the fitted plane at every field. Can be used "
            "instead of autofocus, or together with it as a starting point."
        )
        legacy.addWidget(self.chk_use_plane)
        legacy.addWidget(hline())

        self.chk_home_focus = QCheckBox("also home focus")
        self.chk_home_focus.setToolTip(
            "Off by default: the home sensor sits at MINIMUM travel, so homing "
            "focus drives the objective to the bottom of its range."
        )
        legacy.addWidget(self.chk_home_focus)
        return sec

    def _home_axes(self) -> None:
        if self.scope is None:
            return
        with_focus = self.chk_home_focus.isChecked()
        warning = (
            "\n\nWARNING: focus will also be homed. Zaber's home sensor is at the "
            "MINIMUM travel position, so the focus stage will drive to the bottom "
            "of its range - make sure the objective cannot reach the slide."
            if with_focus else ""
        )
        if QMessageBox.question(
            self, "Home axes",
            "The stage will travel to its limit sensors.\n\n"
            f"Axes: X, Y{', focus' if with_focus else ''}\n"
            "Check nothing can collide first." + warning + "\n\nProceed?",
        ) != QMessageBox.Yes:
            return
        log.info("homing%s...", " (including focus)" if with_focus else "")
        self._busy(True)
        self._run_async(self.scope.home, self._home_done, True, True, with_focus)

    def _home_done(self, error: str, result: object) -> None:
        self._busy(False)
        if error:
            log.error("homing failed: %s", error)
            self._warn("Homing failed", error)
        else:
            log.info("%s", result)
        self._refresh_position()

    def _sec_region(self) -> CollapsibleSection:
        sec = self._section("region", "Scan region  -  WHERE to scan")
        intro = QLabel("The rectangle of slide to image. Drive to one corner of your "
                       "specimen and mark A, then the opposite corner and mark B. "
                       "Corners are tile centers.\n\n"
                       "For several separate areas, press 'Add this area' after "
                       "marking each pair. Each one is scanned and stitched on its "
                       "own, into its own folder.")
        intro.setObjectName("hint")
        intro.setWordWrap(True)
        sec.add_widget(intro)

        self.btn_corner_a = QPushButton("Mark corner A here")
        self.btn_corner_a.clicked.connect(lambda: self._set_corner("a"))
        self.btn_corner_b = QPushButton("Mark corner B here")
        self.btn_corner_b.clicked.connect(lambda: self._set_corner("b"))
        sec.add_widget(row(self.btn_corner_a, self.btn_corner_b))
        self.lbl_corners = QLabel("A: not set\nB: not set")
        self.lbl_corners.setObjectName("readout")
        sec.add_widget(self.lbl_corners)

        # Several areas on one slide: mark a pair of corners, add it, mark the
        # next. With none added the marked pair is the scan, exactly as before.
        self.btn_add_area = QPushButton("Add this area")
        self.btn_add_area.setToolTip(
            "Keep the corners now marked as one scan area and clear them for the\n"
            "next. Each area is scanned, stitched and saved on its own, in its\n"
            "own folder under the output folder.")
        self.btn_add_area.clicked.connect(self._add_area)
        self.btn_del_area = QPushButton("Remove last")
        self.btn_del_area.clicked.connect(self._remove_last_area)
        self.btn_clear_areas = QPushButton("Clear all")
        self.btn_clear_areas.clicked.connect(self._clear_areas)
        sec.add_widget(row(self.btn_add_area, self.btn_del_area, self.btn_clear_areas))

        # Find the tissue instead of marking corners: a quick one-channel look
        # over the search areas (findtissue.py), then one tight area per slide.
        find = QLabel("Or let FathomScan find the tissue: it looks over the search areas "
                      "quickly in the focus channel - the focus stays where it is - and "
                      "proposes the smallest areas that hold all of it.")
        find.setObjectName("hint")
        find.setWordWrap(True)
        sec.add_widget(find)
        form_find = self._form()
        self.cmb_search = QComboBox()
        self.cmb_search.addItem("the slide holder (saved coverslips)", "holder")
        self.cmb_search.addItem("the areas listed above", "areas")
        self.cmb_search.addItem("the marked corners", "corners")
        self.cmb_search.setToolTip(
            "Where to look. Search whole coverslips (save them once as the slide holder)\n"
            "and no section is cut off; the proposal then replaces the areas listed.")
        form_find.addRow("Search", self.cmb_search)
        # Which slides of the holder: one button per saved coverslip, all on by
        # default; only those on are searched, and so scanned.
        self.slot_row = QWidget()
        self.slot_lay = QHBoxLayout(self.slot_row)
        self.slot_lay.setContentsMargins(0, 0, 0, 0)
        self.slot_buttons: list = []
        self.holder_slots: Optional[set] = None          # None: all of them
        form_find.addRow("Slots", self.slot_row)
        self.cmb_search.currentIndexChanged.connect(lambda _i: self._refresh_holder())
        self.cmb_survey_every = QComboBox()
        self.cmb_survey_every.addItem("everything, without stopping (fastest)", 0)
        self.cmb_survey_every.addItem("every other field, stopping (checkerboard)", 2)
        self.cmb_survey_every.addItem("every field, stopping", 1)
        self.cmb_survey_every.setToolTip(
            "Without stopping, the stage glides along each column of fields while the\n"
            "camera takes frames on the fly, with a short exposure: every part of the\n"
            "search is seen, in about a third of the time.\n"
            "Stopping at fields: the checkerboard looks at every other field, then\n"
            "wherever tissue runs over the edge of a field; a piece smaller than a field\n"
            "lying wholly inside a field that was skipped can be missed.")
        form_find.addRow("Look at", self.cmb_survey_every)
        self.spin_survey_margin = QDoubleSpinBox()
        self.spin_survey_margin.setRange(0.0, 3000.0)
        self.spin_survey_margin.setDecimals(0)
        self.spin_survey_margin.setSingleStep(50.0)
        self.spin_survey_margin.setValue(findtissue.MARGIN_UM)
        self.spin_survey_margin.setSuffix(" um")
        self.spin_survey_margin.setToolTip("How far each proposed area reaches past the tissue.")
        form_find.addRow("Margin", self.spin_survey_margin)
        self.chk_survey_split = QCheckBox("One area per group of sections, not per slide")
        self.chk_survey_split.setToolTip(
            "Skips the empty glass between separate groups of sections. Leave it off\n"
            "for a series to register to an atlas: each area is read as one slide.")
        form_find.addRow("", self.chk_survey_split)
        self.chk_find_then_scan = QCheckBox("Then scan the areas found, without asking")
        self.chk_find_then_scan.setToolTip(
            "One click for the lot: the tissue is looked for, the proposed areas are used as\n"
            "they are (not shown for approval - the overviews are saved in tissue_surveys for a\n"
            "look later) and the scan starts at once. With 'Then register the brain sections to\n"
            "an atlas' ticked too (under Acquisition), the sections are then placed in\n"
            "the atlas and the brain rebuilt in 3D: slides to atlas from one click.")
        self.chk_find_then_scan.toggled.connect(
            lambda _on: (self._refresh_find_button(), self._show_after_find(), self._save_soon()))
        self.chk_find_then_scan.setParent(sec)               # set by 'After finding' below; not shown itself
        self.chk_find_then_scan.hide()
        # What one click on the Find button does, in one choice (12 Dec 2026: two checkboxes in two boxes
        # were hard to read). Registering ticks 'Then register ...' under Acquisition, which also serves
        # scans started with Start.
        self.cmb_after_find = QComboBox()
        self.cmb_after_find.addItem("show the areas for approval", "approve")
        self.cmb_after_find.addItem("scan them", "scan")
        self.cmb_after_find.addItem("scan them and register to an atlas", "register")
        self.cmb_after_find.setToolTip(
            "What one click on the button below does once the tissue is found:\n"
            "- show the areas for approval: the proposed areas are drawn; scan them with Start;\n"
            "- scan them: the areas are used as they are and the scan starts at once (the\n"
            "  overviews are saved in tissue_surveys for a look later);\n"
            "- scan them and register to an atlas: then the sections are placed in the atlas and\n"
            "  the brain rebuilt in 3D - slides to atlas from one click. This ticks 'Then\n"
            "  register the brain sections to an atlas' under Acquisition.")
        self.cmb_after_find.activated.connect(lambda _i: (self._after_find_chosen(), self._save_soon()))
        form_find.addRow("After finding", self.cmb_after_find)
        self.cmb_atlas_order_find = QComboBox()
        self.cmb_atlas_order_find.addItem("in rows", "rows")
        self.cmb_atlas_order_find.addItem("in columns", "columns")
        self.cmb_atlas_order_find.setToolTip(
            "The order the sections were mounted on each slide, from the first section cut:\n"
            "rows from the top, left to right within a row, or columns from the left, top to\n"
            "bottom within a column. DEPTH numbers the sections in this order and places the\n"
            "series by it. The same choice as under 'Then register ...' and beside 'Reading\n"
            "order' in the atlas window.")
        self.cmb_atlas_order_find.activated.connect(lambda _i: self._set_atlas_order(self.cmb_atlas_order_find))
        self.row_order_find = QWidget()
        lay_of = QHBoxLayout(self.row_order_find)
        lay_of.setContentsMargins(0, 0, 0, 0)
        lay_of.addWidget(QLabel("Sections mounted"))
        lay_of.addWidget(self.cmb_atlas_order_find)
        lay_of.addStretch(1)
        self.row_order_find.hide()
        form_find.addRow("", self.row_order_find)
        sec.add_layout(form_find)
        self.btn_find_tissue = QPushButton("Find the tissue")
        self.btn_find_tissue.setToolTip(
            "Look over the search areas and propose scan areas that hold all the tissue.")
        self.btn_find_tissue.clicked.connect(self._find_tissue)
        self.btn_save_holder = QPushButton("Save areas as the slide holder")
        self.btn_save_holder.setToolTip(
            "Keep the areas listed above - one per coverslip, each a little larger\n"
            "than its coverslip - as where 'the slide holder' searches.")
        self.btn_save_holder.clicked.connect(self._save_holder)
        sec.add_widget(row(self.btn_find_tissue, self.btn_save_holder))
        self.lbl_holder = QLabel()
        self.lbl_holder.setObjectName("hint")
        self.lbl_holder.setWordWrap(True)
        sec.add_widget(self.lbl_holder)
        self._refresh_holder()

        self.lbl_areas = QLabel()
        self.lbl_areas.setObjectName("hint")
        self.lbl_areas.setWordWrap(True)
        sec.add_widget(self.lbl_areas)

        form = self._form()
        self.overlap_spin = QDoubleSpinBox()
        self.overlap_spin.setRange(0.0, 90.0)
        self.overlap_spin.setValue(DEFAULT_OVERLAP_PCT)
        self.overlap_spin.setSuffix(" %")
        self.overlap_spin.valueChanged.connect(self._update_summary)
        form.addRow("Minimum overlap (of frame)", self.overlap_spin)
        # The dim rim of every frame, kept out of the picture. The illuminator
        # fills about 12.4 mm of this 17.5 mm sensor, so the outer rim is dim,
        # noisy once the flat divides by ~0.12 there, and is where every seam
        # lands. Minimum overlap applies to the USABLE part, so the full-frame
        # overlap registration sees becomes (1 - usable) + usable x overlap.
        # Measured 2026-08-26: 100% leaves the worst corner at 0.119 of peak,
        # 90% at 0.246, for 6% more tiles.
        self.usable_spin = QDoubleSpinBox()
        self.usable_spin.setRange(50.0, 100.0)
        self.usable_spin.setDecimals(0)
        self.usable_spin.setSingleStep(5.0)
        self.usable_spin.setValue(100.0)
        self.usable_spin.setSuffix(" %")
        self.usable_spin.setToolTip(
            "How much of each frame reaches the stitched picture. "
            "The rest is still captured and still used to register tiles to "
            "each other - it is simply not painted, because the frame's outer "
            "rim is the dimmest and noisiest part and is where seams land. "
            "Minimum overlap applies to this usable part, so the scan steps "
            "closer together and registration gets more overlap than asked "
            "for. 100% keeps every pixel.")
        self.usable_spin.valueChanged.connect(self._update_summary)
        form.addRow("Use center of frame", self.usable_spin)
        # What the two settings come to together. The overlap is entered on
        # the ORIGINAL frame - what registration sees, and a number that does
        # not shift meaning when the crop changes - but what has to TILE is
        # the used area, and that derived figure decides whether the seams
        # have a blend band. Show it rather than leave it to be worked out.
        self.lbl_overlap_used = QLabel()
        self.lbl_overlap_used.setObjectName("hint")
        self.lbl_overlap_used.setWordWrap(True)
        sec.add_layout(form)
        sec.add_widget(self.lbl_overlap_used)
        self.overlap_spin.valueChanged.connect(self._update_overlap_hint)
        self.usable_spin.valueChanged.connect(self._update_overlap_hint)
        self._update_overlap_hint()
        return sec

    def _update_overlap_hint(self) -> None:
        """Spell out what the overlap and crop settings mean together."""
        lbl = getattr(self, "lbl_overlap_used", None)
        if lbl is None:
            return
        o = self.overlap_spin.value() / 100.0
        f = max(self.usable_spin.value() / 100.0, 1e-6)
        used = 1.0 - (1.0 - o) / f if f < 1.0 else o
        band = self._field_um()[0] * (f - (1.0 - o))
        if f >= 1.0:
            lbl.setStyleSheet("")
            lbl.setText(f"Tiles share {100 * o:.0f}% of each frame "
                        f"({band:.0f} um), all of it painted.")
            return
        if used < MIN_USED_OVERLAP:
            need = 100.0 * (1.0 - f * (1.0 - MIN_USED_OVERLAP))
            lbl.setStyleSheet("color: #c0392b;")
            lbl.setText(
                f"The USED areas would not meet - gaps of "
                f"{100 * (MIN_USED_OVERLAP - used):.1f}%. The step will be "
                f"tightened so they do, as {need:.1f}% overlap would.")
            return
        lbl.setStyleSheet("")
        lbl.setText(
            f"Registration sees {100 * o:.0f}% of each frame; "
            f"{100 * used:.0f}% of the used area overlaps and is blended "
            f"({band:.0f} um band).")

    def _sec_fov(self) -> CollapsibleSection:
        sec = self._section("fov", "Field of view  -  HOW BIG one image is")
        intro = QLabel(
            "The size of a single camera image on the sample. This depends only "
            "on the objective, not on your specimen - measure it once per "
            "objective and it stays valid."
        )
        intro.setObjectName("hint")
        intro.setWordWrap(True)
        sec.add_widget(intro)

        form = self._form()
        self.fov_x = QDoubleSpinBox()
        self.fov_x.setRange(1.0, 100_000.0)
        self.fov_x.setValue(2826.0)     # 4096 px x 3.45 um / 5x
        self.fov_x.setSuffix(" um")
        self.fov_y = QDoubleSpinBox()
        self.fov_y.setRange(1.0, 100_000.0)
        self.fov_y.setValue(2070.0)     # 3000 px x 3.45 um / 5x
        self.fov_y.setSuffix(" um")
        for wdg in (self.fov_x, self.fov_y):
            wdg.valueChanged.connect(self._update_summary)
            # fov_scale is a measured correction ON TOP of these boxes. A
            # manual edit is a recalibration, and keeping the old multiplier
            # under a new base silently compounds the two: on 2026-08-21 a
            # typed 2867.2 under a stale-then-poisoned scale placed tiles at
            # an effective 3014 um against a true 2781, seaming every stitch.
            wdg.valueChanged.connect(self._reset_fov_scale)
        form.addRow("Width", self.fov_x)
        form.addRow("Height", self.fov_y)

        self.sensor_px = QDoubleSpinBox()
        self.sensor_px.setRange(0.5, 20.0)
        self.sensor_px.setDecimals(2)
        self.sensor_px.setSingleStep(0.05)
        self.sensor_px.setValue(3.45)   # Sony IMX253 in the BFS-U3-123S6M
        self.sensor_px.setSuffix(" um")
        self.sensor_px.setToolTip(
            "Physical size of one camera pixel, from the sensor's data sheet.\n"
            "Filled in automatically for known camera models.")
        form.addRow("Sensor pixel", self.sensor_px)

        # Typed here, not read from the HL04. The HL04 reports whatever its
        # objective-1 parameters were configured with, cached at connect and
        # never re-read - so with 5x/10x/20x on the turret it happily
        # returned 5x for a 20x and computed a field FOUR TIMES too large,
        # which steps whole tiles apart with no overlap at all. The value is
        # seeded from the HL04 when it offers one, and is the user's from
        # then on.
        self.obj_mag = QDoubleSpinBox()
        self.obj_mag.setRange(0.5, 200.0)
        self.obj_mag.setDecimals(2)
        self.obj_mag.setSingleStep(1.0)
        self.obj_mag.setValue(5.0)
        self.obj_mag.setSuffix("x")
        self.obj_mag.setToolTip(
            "Magnification of the objective actually on the turret.\n\n"
            "Nothing detects this - change the objective and change it here,\n"
            "then press Compute from objective. Getting it wrong scales the\n"
            "whole scan: a 20x entered as 5x makes every tile step 4x too\n"
            "far and the fields never overlap.\n\n"
            "After changing objective also re-run Check geometry and re-press\n"
            "Flat ref: the measured scale and the lamp profile are both\n"
            "per-objective.")
        self._objective_edited = False
        self._span_following = False
        self.obj_mag.valueChanged.connect(
            lambda _v: setattr(self, "_objective_edited", True))
        self.obj_mag.valueChanged.connect(self._objective_changed)
        # Sent to the HL04 automatically - on editingFinished, NOT
        # valueChanged: the device switches objectives while it writes, and
        # valueChanged fires on every arrow click and every digit typed, so
        # stepping 5 -> 20 would have written fifteen times. editingFinished
        # is one write per deliberate change (Enter, or leaving the box).
        # A "Send to HL04" button was tried first and dropped on the user's
        # point that a sync you can forget is worse than none, because the
        # stale value then looks authoritative.
        self.obj_mag.editingFinished.connect(self._sync_objective_to_hl04)
        # Chosen in the bar at the top of the window (_select_objective), which brings the objective's whole set
        # with it; the box stays the one value everything reads, out of sight.
        self.obj_mag.setVisible(False)
        lbl_obj = QLabel("chosen in the bar at the top of the window")
        lbl_obj.setObjectName("hint")
        form.addRow("Objective", row(lbl_obj, self.obj_mag))
        # The closest the focus may come to the slide with this objective -
        # per objective, as the calibrations are. 0: no limit (a 4x cannot
        # reach the glass in the focus travel; a 20x has ~1 mm to spare).
        self._focus_caps: dict = {}
        self.spin_focus_cap = QDoubleSpinBox()
        self.spin_focus_cap.setRange(0.0, 100000.0)
        self.spin_focus_cap.setDecimals(0)
        self.spin_focus_cap.setSingleStep(10.0)
        self.spin_focus_cap.setSuffix(" um")
        self.spin_focus_cap.setSpecialValueText("no limit")
        self.spin_focus_cap.setToolTip(
            "Never focus nearer the slide than this, with this objective: no move,\n"
            "focus sweep, autofocus hunt, jog or laser tracking band goes past it.\n"
            "Kept per objective. Focus on the specimen with the objective, then\n"
            "press 'Here + 300 um'. 'no limit' for objectives with a long working\n"
            "distance.")
        self.spin_focus_cap.editingFinished.connect(self._focus_cap_edited)
        self.btn_focus_cap_here = QPushButton(f"Here + {self.FOCUS_CAP_MARGIN_UM:.0f} um")
        self.btn_focus_cap_here.setToolTip(
            f"Set the closest focus to {self.FOCUS_CAP_MARGIN_UM:.0f} um nearer the slide than the focus now -\n"
            "focus on the specimen first. Room for the focus sweeps and a slide's\n"
            "tilt, well short of the coverslip.")
        self.btn_focus_cap_here.clicked.connect(self._focus_cap_here)
        form.addRow("Closest focus", row(self.spin_focus_cap, self.btn_focus_cap_here))
        sec.add_layout(form)

        self.btn_fov_calc = QPushButton("Compute from objective")
        self.btn_fov_calc.setToolTip(
            "Field of view = image size in pixels x sensor pixel / magnification.\n"
            "Assumes a 1x camera adapter; if yours differs, verify once with the\n"
            "two-step measurement below.")
        self.btn_fov_calc.clicked.connect(self._fov_from_objective)
        sec.add_widget(self.btn_fov_calc)
        sec.add_widget(hline())

        howto = QLabel(
            "Or measure it: pick ONE feature and watch it move across the image.\n"
            "1. Put that feature in the TOP-LEFT of the image, press step 1.\n"
            "2. Move the stage until the SAME feature is in the BOTTOM-RIGHT, press step 2.\n"
            "The distance the stage traveled is the size of one image."
        )
        howto.setObjectName("hint")
        howto.setWordWrap(True)
        sec.add_widget(howto)

        self.lbl_fov_check = QLabel("")
        self.lbl_fov_check.setObjectName("hint")
        self.lbl_fov_check.setWordWrap(True)
        sec.add_widget(self.lbl_fov_check)

        self.btn_fov1 = QPushButton("1. Feature at top-left")
        self.btn_fov1.clicked.connect(self._fov_mark_1)
        self.btn_fov2 = QPushButton("2. Same feature at bottom-right")
        self.btn_fov2.clicked.connect(self._fov_mark_2)
        sec.add_widget(row(self.btn_fov1, self.btn_fov2))
        return sec

    def _channel_table(self, sec: CollapsibleSection) -> None:
        """The channel table, at the top of the Acquisition box."""
        self.tbl = QTableWidget(0, len(CH_HEADERS))
        self.tbl.setHorizontalHeaderLabels(CH_HEADERS)
        self.tbl.verticalHeader().setVisible(False)
        header = self.tbl.horizontalHeader()
        # The numeric cells hold real QDoubleSpinBoxes, and Qt sizes a column to
        # its ITEMS - a cell widget's own width never reaches ResizeToContents,
        # and Stretch splits the space equally, so the widest spin box (exposure,
        # six digits plus the step buttons) was always the one that got squeezed
        # and rendered "300000" as "30000". Each numeric column is therefore
        # pinned to what its widget actually asks for, measured after the rows
        # are filled, and the name column absorbs whatever room is left over.
        for col in (CH_ON, CH_LED, CH_FILTER):
            header.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(CH_NAME, QHeaderView.Stretch)
        for col in (CH_INTENSITY, CH_EXPOSURE, CH_GAIN):
            header.setSectionResizeMode(col, QHeaderView.Fixed)
        self.tbl.setMaximumHeight(190)
        self._fill_rows(DEFAULT_CHANNELS)
        self.tbl.itemChanged.connect(self._on_table_edited)
        sec.add_widget(self.tbl)
        hint = QLabel("Which channels the scan captures, and with what. Scroll on "
                      "a value to change it. Live illumination controls sit above "
                      "the image.")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        sec.add_widget(hint)
        sec.add_widget(hline())

    def _sec_acquisition(self) -> CollapsibleSection:
        sec = self._section("acquisition", "Acquisition")
        self._channel_table(sec)
        self.out_dir = QLabel(str(Path.home() / "Documents" / "FathomScan"))
        self.out_dir.setObjectName("readout")
        self.out_dir.setWordWrap(True)
        btn_dir = QPushButton("Output folder...")
        btn_dir.clicked.connect(self._choose_dir)
        btn_open = QPushButton("Open saved images...")
        btn_open.setToolTip(
            "Open saved images in their own window: merge the channels, set the\n"
            "brightness and contrast, and save the result. Pick several files at\n"
            "once to merge them.")
        btn_open.clicked.connect(self._open_images)
        sec.add_widget(row(btn_dir, btn_open))
        sec.add_widget(self.out_dir)

        self.chk_save_tiles = QCheckBox("Save individual tile images")
        self.chk_save_tiles.setChecked(False)
        self.chk_save_tiles.setToolTip(
            "Keep every captured frame as its own TIFF, with records.jsonl and\n"
            "the Fiji TileConfiguration files. Unticked, the tiles are removed\n"
            "once the stitched images have been written.")
        self.chk_save_stitched = QCheckBox("Save stitched images")
        self.chk_save_stitched.setChecked(True)
        self.chk_save_stitched.setToolTip(
            "After the run, write one full-resolution stitched image per\n"
            "channel (stitched_ch*.tif, BigTIFF) from the registered\n"
            "placements - exactly what the zoomed view shows. Written in the\n"
            "background; the status bar reports progress.")
        self.chk_save_tiles.toggled.connect(
            lambda on: self._guard_save_choice(self.chk_save_tiles, self.chk_save_stitched, on))
        self.chk_save_stitched.toggled.connect(
            lambda on: self._guard_save_choice(self.chk_save_stitched, self.chk_save_tiles, on))
        sec.add_widget(self.chk_save_tiles)
        sec.add_widget(self.chk_save_stitched)
        self.chk_atlas_after = QCheckBox("Then register the brain sections to an atlas")
        self.chk_atlas_after.setToolTip(
            "For coronal brain sections: while the scan runs, each slide's sections\n"
            "are found and read by DEPTH as soon as its stitched images are written;\n"
            "when the scan ends, the atlas window opens on all the scanned slides (in\n"
            "the order they were scanned), places them automatically and rebuilds the\n"
            "brain in 3D. For a scan already made: DEPTH > Register the last scan.")
        self.chk_atlas_after.toggled.connect(
            lambda _on: (self._refresh_find_button(), self._show_after_find(), self._save_soon()))
        # How the sections lie on each slide, which is the order DEPTH numbers them in and places the series by:
        # DEPTH's own setting (atlas/reading_order, in this program's settings), shared with its window's choice
        # beside 'Reading order' and read by fathomscan.atlasprep when it finds the sections during the scan.
        self.cmb_atlas_order = QComboBox()
        self.cmb_atlas_order.addItem("in rows", "rows")
        self.cmb_atlas_order.addItem("in columns", "columns")
        self.cmb_atlas_order.setToolTip(
            "The order the sections were mounted on each slide, from the first section cut:\n"
            "rows from the top, left to right within a row, or columns from the left, top to\n"
            "bottom within a column. DEPTH numbers the sections in this order and places the\n"
            "series by it. The same choice as beside 'Reading order' in the atlas window.")
        self._show_atlas_order()
        self.cmb_atlas_order.activated.connect(lambda _i: self._set_atlas_order(self.cmb_atlas_order))
        order_row = QWidget()
        order_lay = QHBoxLayout(order_row)
        order_lay.setContentsMargins(22, 0, 0, 0)
        order_lay.addWidget(QLabel("Sections mounted"))
        order_lay.addWidget(self.cmb_atlas_order)
        order_lay.addStretch(1)
        from . import _depth                                    # noqa: PLC0415
        if not _depth.available():                              # the atlas part is DEPTH's, and DEPTH is not here
            self.chk_atlas_after.setEnabled(False)
            self.chk_atlas_after.setToolTip(_depth.MISSING)
            order_row.setEnabled(False)
            item = self.cmb_after_find.model().item(self.cmb_after_find.findData("register"))
            item.setEnabled(False)
            item.setToolTip(_depth.MISSING)
        sec.add_widget(self.chk_atlas_after)
        sec.add_widget(order_row)
        self.row_order_acq = order_row
        self._show_atlas_order()
        self._show_after_find()

        form = self._form()
        self.laser_mode = QComboBox()
        for label, value in LASER_MODES:
            self.laser_mode.addItem(label, value)
        self.laser_mode.setToolTip(
            "How much the HL04 laser is used.\n\n"
            "The laser measures the COVERSLIP; what a field needs is the height\n"
            "where its TISSUE is sharp. Measured on this instrument, predicting\n"
            "that height from the fields already scanned nearby misses by a\n"
            "median 5 um, while going via the laser lock misses by 8-12 um - so\n"
            "on a continuous scan the laser costs ~1.4 s per field and makes the\n"
            "prediction worse.\n\n"
            "First fields and recovery (recommended): the laser anchors the\n"
            "opening fields and any field whose image sweep found no peak;\n"
            "the rest focus from their neighbors.\n"
            "Every field: the old behavior - use it if the sections are far\n"
            "apart, or the slide is not flat.\n"
            "Off: nothing lights the laser. Focus the specimen by hand (or set\n"
            "a focus map) before starting.")
        self.laser_mode.currentIndexChanged.connect(lambda _=0: self._update_summary())
        self.laser_mode.currentIndexChanged.connect(lambda _=0: self._save_soon())
        # Not a control any more, and deliberately so (2026-08-21): raster
        # order costs 1433 mm of travel against serpentine's 754 on a full
        # slide - 13 full-width flybacks, ~90 s of pure motion - and buys
        # nothing back. The ADR stages are direct-drive with no leadscrew
        # backlash, so alternating direction costs no repeatability, and the
        # scan's own focus prediction prefers serpentine anyway: consecutive
        # fields stay adjacent, where a raster flyback lands the next field
        # a row-width away from its predecessor with nothing nearby measured.
        # Kept as a field on the window so config restore, the scan config and
        # the tests all keep working; it is simply always on.
        self.chk_snake = QCheckBox("Serpentine path (less travel)")
        self.chk_snake.setChecked(True)
        self.chk_snake.setVisible(False)
        self.settle_spin = QSpinBox()
        self.settle_spin.setRange(0, 5000)
        self.settle_spin.setValue(DEFAULT_SETTLE_MS)
        self.settle_spin.setSuffix(" ms")
        form.addRow("Focus", self.laser_mode)
        form.addRow("Extra settle", self.settle_spin)
        sec.add_layout(form)
        sec.add_widget(hline())

        self.chk_fine = QCheckBox("Refine focus on the image")
        # On by default: the HL04 tracks the coverslip and the tissue sits
        # below it, so without this a run focuses on glass at every field.
        self.chk_fine.setChecked(True)
        self.chk_fine.setToolTip(
            "After the HL04 locks, sweep a short range and keep the sharpest\n"
            "frame. The HL04 tracks the coverslip; your sections sit below it\n"
            "at a depth that varies, so this is what actually focuses the\n"
            "tissue. Fields with nothing to focus on are left alone.")
        self.chk_fine.stateChanged.connect(lambda _=0: self._update_summary())
        sec.add_widget(self.chk_fine)

        fine_form = self._form()
        self.fine_span = QDoubleSpinBox()
        self.fine_span.setRange(2.0, 500.0)
        self.fine_span.setValue(120.0)
        self.fine_span.setSuffix(" um")
        self.fine_span.setSingleStep(10.0)
        self.fine_span.setToolTip("Total height swept, centered on the autofocus result.")
        self.fine_steps = QSpinBox()
        self.fine_steps.setRange(3, 31)
        self.fine_steps.setValue(9)
        self.fine_steps.valueChanged.connect(lambda _=0: self._update_summary())
        # What the sweep resolves, stated rather than silently adjusted - see
        # _objective_changed for why the span is NOT scaled automatically.
        self.lbl_focus_step = QLabel("")
        self.lbl_focus_step.setObjectName("hint")
        self.lbl_focus_step.setWordWrap(True)
        self.fine_span.valueChanged.connect(
            lambda _=0: self._refresh_focus_step_hint())
        self.fine_steps.valueChanged.connect(
            lambda _=0: self._refresh_focus_step_hint())
        self.fine_exp = MsSpinBox()               # microseconds, shown as ms
        self.fine_exp.setRange(100.0, 2_000_000.0)
        self.fine_exp.setValue(DEFAULT_FOCUS_EXPOSURE_US)
        self.fine_exp.setSingleStep(1_000.0)
        self.fine_exp.setToolTip(
            "Exposure while searching. Focus only has to rank frames against\n"
            "each other, so this can be far shorter than the imaging exposure.")
        self.fine_channel = QComboBox()
        self.fine_channel.setToolTip("Which channel to focus on. Pick the brightest.")
        fine_form.addRow("Sweep", self.fine_span)
        fine_form.addRow("Steps", self.fine_steps)
        fine_form.addRow("Focus exposure", self.fine_exp)
        fine_form.addRow("Focus channel", self.fine_channel)
        sec.add_layout(fine_form)

        self.chk_adaptive = QCheckBox("Adaptive (reuse neighbors' focus)")
        self.chk_adaptive.setChecked(True)
        self.chk_adaptive.setToolTip(
            "Adjacent fields focus at nearly the same offset from the laser\n"
            "lock, so most fields need only a short confirming sweep - and\n"
            "once predictions have proven themselves, none at all. Any\n"
            "surprise escalates straight back to the full sweep.")
        fine_form.addRow("", self.chk_adaptive)

        self.adaptive_tol = QDoubleSpinBox()
        self.adaptive_tol.setRange(1.0, 40.0)
        self.adaptive_tol.setDecimals(1)
        self.adaptive_tol.setSingleStep(1.0)
        self.adaptive_tol.setSuffix(" um")
        self.adaptive_tol.setValue(DEFAULT_ADAPTIVE_TOL_UM)
        self.adaptive_tol.setToolTip(
            "How closely a prediction must match the measured focus to count\n"
            "as agreement. Three agreements in a row and a field is trusted -\n"
            "no sweep at all, the fastest a field can be.\n\n"
            "Larger trusts sooner and scans faster; smaller keeps every field\n"
            "on a measured height. On this rig the specimen surface is ~8-9 um\n"
            "rms rough, so 5 um rarely earns trust on tissue and 10 roughly\n"
            "doubles how often it does - about 10% off the scan for ~3% on\n"
            "the worst-focused tiles (10 um off peak loses ~3% sharpness).")
        fine_form.addRow("", self.lbl_focus_step)
        fine_form.addRow("Trust tolerance", self.adaptive_tol)

        # What the scan is FOR. Binning trades resolution for speed and
        # sensitivity at a rate that is measured, not guessed (see
        # ScanConfig.image_binning), but whether that trade is acceptable
        # depends on the science, so it is asked rather than defaulted.
        self.image_mode = QComboBox()
        for label, binning, exp_div in IMAGE_MODES:
            self.image_mode.addItem(label, (binning, exp_div))
        self.image_mode.setToolTip(
            "Full resolution, or 2x2 binning for the scan's images - and the live view, which is\n"
            "binned the same way, so it shows what a scan will record (saturated pixels in red).\n\n"
            "2x2 binning adds four sensor wells into each pixel: four times the light for twice\n"
            "the shot noise, and a quarter of the pixels to read out (~42 ms a frame against\n"
            "~115 ms). Switching to it quarters the exposures, so the picture stays as bright\n"
            "and the noise the same, in about half the time; switching back multiplies them by\n"
            "four again. Raise an exposure afterwards for less noise - watch the red.\n\n"
            "The cost is resolution, and it is real: a spectrum of the sharpest brain tile\n"
            "carries 2.2x the noise floor above the 2x2 Nyquist limit. Choose full resolution\n"
            "when sub-micron structure matters.")
        self.image_mode.currentIndexChanged.connect(self._on_image_mode)
        # (shown at the top of the window, beside the objective: _build_objective_bar)

        self.btn_fine_test = QPushButton("Test fine focus here")
        self.btn_fine_test.setToolTip(
            "Run one sweep at the current position and print the sharpness curve.")
        self.btn_fine_test.clicked.connect(self._test_fine_focus)
        sec.add_widget(self.btn_fine_test)

        for wdg in (self.fine_span, self.fine_steps, self.fine_exp,
                    self.fine_channel, self.btn_fine_test, self.chk_adaptive,
                    self.adaptive_tol):
            wdg.setEnabled(self.chk_fine.isChecked())
        self.chk_fine.toggled.connect(
            lambda on: [w.setEnabled(on) for w in
                        (self.adaptive_tol,
                         self.fine_span, self.fine_steps, self.fine_exp,
                         self.fine_channel, self.btn_fine_test, self.chk_adaptive)])
        sec.add_widget(hline())

        self.lbl_summary = QLabel("Set corner A and corner B to size the scan.")
        self.lbl_summary.setObjectName("summary")
        self.lbl_summary.setWordWrap(True)
        sec.add_widget(self.lbl_summary)

        self.progress = QProgressBar()
        sec.add_widget(self.progress)
        self.btn_start = QPushButton("Start scan")
        self.btn_start.setProperty("accent", True)
        self.btn_start.clicked.connect(self._start_scan)
        self.btn_abort = QPushButton("Abort")
        self.btn_abort.setProperty("danger", True)
        self.btn_abort.clicked.connect(self._abort_scan)
        self.btn_abort.setEnabled(False)
        sec.add_widget(row(self.btn_start, self.btn_abort))
        return sec

    def _build_view(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 10, 10, 10)
        lay.setSpacing(7)

        lay.addWidget(self._scrollable_strip(self._build_illumination_bar()))

        self.view = ImageView()
        self.view.setText("Camera preview")
        self.view.setToolTip("Scroll to zoom, drag to pan, double-click to fit.")
        self.view.view_changed.connect(self._on_view_changed)
        # The picture takes whatever width is left, and can give it all
        # back: without this the view's own hint kept the window wide.
        self.view.setMinimumWidth(0)
        self.view.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        lay.addWidget(self.view, 1)

        self._build_mosaic_bar()          # built here, shown as a tab below

        self.lbl_stats = QLabel("no frame yet")
        self.lbl_stats.setObjectName("readout")
        lay.addWidget(self.lbl_stats)

        self.log_box = QPlainTextEdit()
        self.log_box.setObjectName("log")
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(4000)
        self.log_box.setMinimumHeight(150)

        # The log and the mosaic's image controls share this strip. Stacking
        # them (pre-2026-08-21) meant the controls, once shown at scan start,
        # squeezed the log to nothing with no way back - reported as "the tab
        # under the viewer changed from log to image controller and cannot
        # switch back". Tabs give both a full-height home and put the choice
        # where it belongs. The scan still surfaces the controls when the
        # mosaic appears; the Log tab is one click away and nothing ever
        # forces the selection afterwards.
        self.bottom_tabs = QTabWidget()
        self.bottom_tabs.addTab(self.log_box, "Log")
        self.bottom_tabs.addTab(self._scrollable_strip(self.mosaic_bar),
                                "Image controls")
        self.bottom_tabs.setTabEnabled(1, False)   # nothing to control yet
        self.bottom_tabs.setCurrentIndex(0)
        lay.addWidget(self.bottom_tabs)
        return page

    # ------------------------------------------------------------- scan mosaic

    def _build_mosaic_bar(self) -> QWidget:
        """Display controls for the scan mosaic. Hidden until there is one."""
        self.mosaic_bar = QWidget()
        self.mosaic_bar.setObjectName("mosaicBar")
        self.mosaic_bar.setStyleSheet(
            f"QWidget#mosaicBar {{ background:{SURFACE}; border:1px solid {BORDER}; "
            f"border-radius:6px; }}")
        outer = QVBoxLayout(self.mosaic_bar)
        outer.setContentsMargins(10, 7, 10, 7)
        outer.setSpacing(5)

        header = QHBoxLayout()
        header.setSpacing(8)
        self.btn_view_live = QPushButton("Live")
        self.btn_view_mosaic = QPushButton("Mosaic")
        for btn, mode in ((self.btn_view_live, "live"), (self.btn_view_mosaic, "mosaic")):
            btn.setCheckable(True)
            btn.setFixedWidth(78)
            btn.clicked.connect(lambda _=False, m=mode: self._set_view_mode(m))
            header.addWidget(btn)
        self.lbl_mosaic = QLabel("no scan yet")
        # Rewritten on EVERY tile placed, and a QLabel's minimum width follows
        # its text - so each add() resized the whole window a few pixels as
        # the describe()/alignment strings changed length (reported
        # 2026-08-21). Ignored width = the label renders in whatever space
        # the layout gives it and never drives the window's geometry.
        self.lbl_mosaic.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.lbl_mosaic.setMinimumWidth(0)
        self.lbl_mosaic.setObjectName("hint")
        header.addWidget(self.lbl_mosaic)
        header.addStretch(1)

        # Stage axes need not share a handedness with image axes, and which way
        # round it goes depends on the optics. These drive the mosaic AND the
        # TileConfiguration Fiji reads, so what is on screen is what will
        # stitch - set them once by eye and they persist.
        self.chk_flip_x = QCheckBox("Flip X")
        self.chk_flip_x.setChecked(DEFAULT_FLIP_X)
        self.chk_flip_y = QCheckBox("Flip Y")
        self.chk_flip_y.setChecked(DEFAULT_FLIP_Y)
        for box in (self.chk_flip_x, self.chk_flip_y):
            box.setToolTip(
                "Mirror the tile layout. Use these if the mosaic comes out\n"
                "mirrored or upside down - the same setting is written into\n"
                "TileConfiguration.txt, so Fiji stitches the way this looks.")
            box.toggled.connect(lambda _=False: self._apply_mosaic_flips())
            header.addWidget(box)

        self.chk_align = QCheckBox("Align seams")
        self.chk_align.setChecked(True)
        self.chk_align.setToolTip(
            "Match each new tile against the ones already placed instead of\n"
            "trusting the stage coordinate alone. Stage positioning error and\n"
            "any camera rotation are not in the readback, which is what makes\n"
            "the seams show.")
        self.chk_align.toggled.connect(self._apply_mosaic_align)
        header.addWidget(self.chk_align)

        header.addWidget(QLabel("Rotate"))
        self.rot_spin = QDoubleSpinBox()
        self.rot_spin.setRange(-20.0, 20.0)
        # Three decimals: at a 3 mm step, 0.01 deg is 0.5 um across every
        # seam, and Check geometry now measures the angle to ~0.002 deg - a
        # two-decimal box could not hold the -0.085 it found (2026-09-30).
        self.rot_spin.setDecimals(3)
        self.rot_spin.setSingleStep(0.1)
        self.rot_spin.setSuffix(" deg")
        self.rot_spin.setFixedWidth(96)
        # 0.0 = uncalibrated, not this development rig's 0.20: the real
        # value loads per objective from calibration.json right after the
        # window restores, and a fresh machine must not inherit another
        # camera's mount angle.
        self.rot_spin.setValue(0.0)
        # A deliberate hand edit IS a calibration - record it as one.
        self.rot_spin.editingFinished.connect(self._store_rotation_calibration)
        self.rot_spin.setToolTip(
            "Turn every tile by this angle before placing it, to undo a camera\n"
            "that sits off square to the stage. Shifting tiles cannot fix a\n"
            "rotation, so without this the seams stay open at the tile corners.\n"
            "'Check geometry' measures the angle for you.")
        self.rot_spin.valueChanged.connect(self._apply_mosaic_rotation)
        header.addWidget(self.rot_spin)

        header.addWidget(QLabel("Stitch on"))
        self.stitch_channel = QComboBox()
        self.stitch_channel.setFixedWidth(84)
        self.stitch_channel.setToolTip(
            "Which channel the tile registration is measured on. The answer is\n"
            "then used for every channel, so the wavelengths stay registered\n"
            "with each other - they share one cube and one exposure position,\n"
            "and measuring each separately would pull them apart.\n"
            "One channel gives that channel perfect seams; the others keep a\n"
            "1-2 um chromatic residual at tile edges that is in the frames\n"
            "themselves. 'all' matches on every channel together, for runs\n"
            "where the chosen one has little in it.")
        self.stitch_channel.currentIndexChanged.connect(self._apply_stitch_channel)
        header.addWidget(self.stitch_channel)

        self.chk_flatten = QCheckBox("Flat-field")
        self.chk_flatten.setChecked(True)
        self.chk_flatten.setToolTip(
            "Divide out the illumination falloff, estimated from the fields\n"
            "themselves - the specimen changes between fields and averages\n"
            "away, the lamp's vignetting does not. This removes the cause of\n"
            "the bright-center, dark-corner tiling rather than hiding it.")
        self.chk_flatten.toggled.connect(self._apply_mosaic_flatten)
        header.addWidget(self.chk_flatten)

        # The lamp reference moved out of this bar and into its own
        # "Illumination reference" section (2026-08-22): it is a per-objective
        # calibration with a procedure, and a bare button here could not say
        # whether the objective in force had ever been calibrated.

        self.chk_blend = QCheckBox("Blend")
        self.chk_blend.setChecked(True)
        self.chk_blend.setToolTip(
            "Fade tiles into each other across the overlap instead of cutting\n"
            "one off at the other's edge, so any leftover falloff has no step\n"
            "for the eye to catch.")
        self.chk_blend.toggled.connect(self._apply_mosaic_blend)
        header.addWidget(self.chk_blend)

        self.btn_geometry = QPushButton("Check geometry")
        self.btn_geometry.setToolTip(
            "Measure the stage-to-image mapping from a finished scan.\n"
            "Correlates overlapping tiles to report which Flip boxes belong\n"
            "ticked, whether the field of view is right, and whether the\n"
            "camera sits square to the stage. Run it after any optical change.")
        self.btn_geometry.clicked.connect(self._check_geometry)
        header.addWidget(self.btn_geometry)


        self.btn_auto_all = QPushButton("Auto all")
        self.btn_auto_all.setToolTip(
            "Set every channel's black and white points from the tiles acquired "
            "so far. Display only - the saved images are untouched.")
        self.btn_auto_all.clicked.connect(self._auto_levels_all)
        header.addWidget(self.btn_auto_all)

        # Picking regions is its own step in the workflow, so it gets its own
        # row: one long strip of unrelated controls reads badly.
        outer.addLayout(header)
        header = QHBoxLayout()
        header.setSpacing(8)

        # Bleed-through (unmix.py): a fluorophore that also shows in another channel through the one multiband
        # cube - tdTomato in 473 - taken off what is shown, and kept beside the scan's images for the image
        # window and the atlas window. Display only here: the tiles and stitched files are as scanned.
        self.btn_unmix = QPushButton("Bleed-through...")
        self.btn_unmix.setToolTip(
            "Take a fixed fraction of one channel off another, in the picture here and,\n"
            "kept beside the scan's images (bleedthrough.json), in the image window and the\n"
            "atlas window - for a fluorophore that also shows in another channel (tdTomato in\n"
            "the 473 channel through this microscope's multiband filter). The stitched files\n"
            "are not changed. Can be set to apply after every scan.")
        self.btn_unmix.clicked.connect(self._unmix_dialog)
        header.addWidget(self.btn_unmix)
        self.lbl_unmix = QLabel("")
        self.lbl_unmix.setObjectName("hint")
        header.addWidget(self.lbl_unmix)
        header.addStretch(1)
        outer.addLayout(header)

        self.mosaic_rows = QVBoxLayout()
        self.mosaic_rows.setContentsMargins(0, 0, 0, 0)
        self.mosaic_rows.setSpacing(3)
        outer.addLayout(self.mosaic_rows)

        # Display processing, the same controls the image viewer has. Nothing
        # here reaches the saved tiles or the stitched images - it is what is
        # on screen, so a scan can be watched denoised without the archive
        # being touched.
        self.enhance_bar = EnhanceBar(compact=True)
        self.enhance_bar.changed.connect(self._apply_enhancement)
        outer.addWidget(self.enhance_bar)

        self._mosaic_widgets: dict[str, dict] = {}
        # Shown as the 'Image controls' tab; enabled when a mosaic exists.
        return self.mosaic_bar

    def _refresh_strip_height(self, bar: QWidget, settled: bool = False) -> None:
        """Let a wrapped strip grow to fit contents added after it was wrapped.

        _scrollable_strip caps the height at what the bar wanted AT THE TIME,
        which is right for a fixed strip and wrong for one that gains rows.
        """
        area = getattr(bar, "_strip_area", None)
        if area is None:
            return
        # ACTIVATE the layout before measuring. The rows were added moments
        # ago and the layout has not recomputed, so sizeHint still describes
        # the old contents: on the SECOND scan it returned 74 where the rows
        # need 157, the strip was pinned to 92 px, and the 473 and 568 rows
        # fell outside the viewport. First scan fine, every scan after it
        # broken - which is exactly what the user reported.
        lay = bar.layout()
        if lay is not None:
            lay.invalidate()
            lay.activate()
        bar.adjustSize()
        wanted = bar.sizeHint().height() + 18
        # And never smaller than the contents themselves need, whatever the
        # layout claims. Walked RECURSIVELY: the channel rows live in a
        # NESTED QVBoxLayout, and itemAt().widget() returns None for a layout
        # item - so a flat sum silently skipped every row, which is the whole
        # thing this is meant to protect.
        # Only while the layout may still be stale. Once settled, sizeHint
        # is accurate and the generous walk would just waste vertical space.
        if lay is not None and not settled:
            wanted = max(wanted, _layout_height(lay) + 18)
        # A MINIMUM as well as a maximum. Without one the splitter can
        # squeeze the strip to whatever height its saved state says, and
        # that state outlives every restart - which is why the 568 nm row
        # stayed missing across eight of them while the code that builds it
        # was demonstrably correct. Capped so it cannot swallow a short
        # screen; past the cap the scrollbar takes over.
        cap = 260
        try:
            screen = area.screen() or QApplication.primaryScreen()
            if screen is not None:
                cap = max(120, int(screen.availableGeometry().height() * 0.35))
        except Exception:  # noqa: BLE001
            pass
        h = min(wanted, cap)
        area.setMinimumHeight(h)
        area.setMaximumHeight(max(h, wanted))
        if not settled:
            # Measure once more when the layout has actually settled. The
            # walk above is deliberately generous - it must never leave a row
            # outside the viewport - but summing sizeHints over-counts, and
            # on a short window that spends space the picture needs. One turn
            # of the event loop later, sizeHint is accurate.
            QTimer.singleShot(0, lambda: self._refresh_strip_height(bar, True))

    def _rebuild_mosaic_rows(self) -> None:
        """One row per channel: show/hide, black and white levels, auto."""
        while self.mosaic_rows.count():
            item = self.mosaic_rows.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
            elif item.layout():
                while item.layout().count():
                    sub = item.layout().takeAt(0)
                    if sub.widget():
                        sub.widget().deleteLater()
        self._mosaic_widgets = {}
        if self.mosaic is None:
            return

        for name, view in self.mosaic.views.items():
            holder = QWidget()
            lay = QHBoxLayout(holder)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(6)

            box = QCheckBox(f"{name} nm")
            box.setChecked(view.visible)
            box.setFixedWidth(84)
            r, g, b = view.colour
            box.setStyleSheet(f"QCheckBox {{ color: rgb({r},{g},{b}); font-weight:600; }}")
            box.toggled.connect(lambda on, n=name: self._on_channel_visible(n, on))
            lay.addWidget(box)

            # One track, two handles: black point on the left, white on the
            # right, the display window filled in the channel's color.
            rng = RangeSlider(1000, colour=view.colour)
            rng.setValues(int(round(view.black * 1000)), int(round(view.white * 1000)))
            rng.setToolTip("Drag the left handle for the black point, the right\n"
                           "for the white point. The filled span is what is shown.")
            rng.valuesChanged.connect(
                lambda lo, hi, n=name: self._on_range_changed(n, lo, hi))
            lay.addWidget(rng, 1)
            readout = QLabel("")
            readout.setObjectName("hint")
            readout.setFixedWidth(88)
            lay.addWidget(readout)

            auto = QPushButton("Auto")
            auto.setFixedWidth(58)
            auto.clicked.connect(lambda _=False, n=name: self._auto_levels(n))
            lay.addWidget(auto)

            self.mosaic_rows.addWidget(holder)
            self._mosaic_widgets[name] = {"box": box, "auto": auto,
                                          "range": rng, "readout": readout}
            self._update_range_readout(name)
        # The strip is now a row per channel taller than when it was wrapped.
        self._refresh_strip_height(self.mosaic_bar)

    def _sync_mosaic_sliders(self, channel: Optional[str] = None) -> None:
        """Push level values back onto the range sliders without re-triggering."""
        if self.mosaic is None:
            return
        names = [channel] if channel else list(self._mosaic_widgets)
        for name in names:
            widgets = self._mosaic_widgets.get(name)
            view = self.mosaic.views.get(name)
            if not widgets or view is None:
                continue
            rng = widgets["range"]
            rng.blockSignals(True)
            rng.setValues(int(round(view.black * 1000)), int(round(view.white * 1000)))
            rng.blockSignals(False)
            self._update_range_readout(name)

    def _update_range_readout(self, channel: str) -> None:
        widgets = self._mosaic_widgets.get(channel)
        view = self.mosaic.views.get(channel) if self.mosaic else None
        if not widgets or view is None:
            return
        widgets["readout"].setText(f"{view.black * 100:.0f} - {view.white * 100:.0f} %")

    def _on_range_changed(self, channel: str, lo: int, hi: int) -> None:
        if self.mosaic is None:
            return
        view = self.mosaic.views[channel]
        view.black, view.white = lo / 1000.0, hi / 1000.0
        view.clamp()
        self._update_range_readout(channel)
        self._render_mosaic()

    def _on_channel_visible(self, channel: str, visible: bool) -> None:
        if self.mosaic is None:
            return
        self.mosaic.views[channel].visible = visible
        self._render_mosaic()

    def _on_level_changed(self, channel: str, key: str, value: int) -> None:
        """Set one end of a channel's window (kept for tests and scripts;
        the UI drives both ends together through _on_range_changed)."""
        if self.mosaic is None:
            return
        view = self.mosaic.views[channel]
        setattr(view, key, value / 1000.0)
        view.clamp()
        self._sync_mosaic_sliders(channel)
        self._render_mosaic()

    def _auto_levels(self, channel: str) -> None:
        if self.mosaic is None or not self.mosaic.auto_levels(channel):
            return
        self._sync_mosaic_sliders(channel)
        self._render_mosaic()

    def _auto_levels_all(self) -> None:
        if self.mosaic is None:
            return
        self.mosaic.auto_levels_all()
        self._sync_mosaic_sliders()
        self._render_mosaic()

    def _check_geometry(self) -> None:
        """Measure the stage-to-image mapping from a scan on disk.

        Orientation was argued over three times before it was measured; this
        makes measuring it a button rather than an afternoon.
        """
        start = self._last_scan_dir or Path(self.out_dir.text())
        chosen = QFileDialog.getExistingDirectory(
            self, "Scan folder to measure", str(start))
        if not chosen:
            return
        log.info("--- measuring stitch geometry ---")
        self._busy(True)
        self._run_async(_geometry_and_lattice, self._geometry_done, Path(chosen))

    # What a lattice measurement must move before Check geometry offers it:
    # three standard errors, and never less than shows at a seam - 0.01 % of
    # pitch is 0.3 um over a 3 mm step, 0.005 deg is 0.27 um across it.
    LATTICE_MIN_PAIRS = 8
    LATTICE_MIN_SCALE = 1e-4
    LATTICE_MIN_DEG = 0.005
    # The X and Y seams each give the camera angle, and differ only by the
    # stage axes' own non-orthogonality (0.009 deg on this rig). More than
    # this and one of them is wrong; the answer is not offered.
    LATTICE_MAX_AXIS_DEG = 0.05

    def _lattice_verdict(self, lat) -> tuple[str, Optional[tuple[float, float, float]]]:
        """(explanation, (fov_scale, y_ratio, rotation) to offer, or None)."""
        if not lat.measured or min(lat.n_x, lat.n_y) < self.LATTICE_MIN_PAIRS:
            return (f"Lattice: too few seams with texture to measure it precisely "
                    f"({lat.n_x} X, {lat.n_y} Y of {lat.tried}) - run Check geometry "
                    f"on a scan with more tissue.", None)
        implied = lat.implied_calibration()
        if implied is None:
            return ("Lattice: this scan does not record the calibration it was "
                    "placed with, so there is nothing to correct against.", None)
        new_scale, new_ratio = implied
        angle = float(lat.angle_deg)
        lines = [lat.describe()[0]]
        if abs(lat.angle_x_deg - lat.angle_y_deg) > self.LATTICE_MAX_AXIS_DEG:
            lines.append(f"  the X and Y seams disagree on the camera angle "
                         f"({lat.angle_x_deg:+.3f} vs {lat.angle_y_deg:+.3f} deg) - "
                         f"not offering it")
            return "\n".join(lines), None
        cur_x = self._fov_scale
        cur_y = self._fov_scale * self._fov_scale_y_ratio
        new_y = new_scale * new_ratio
        d_x, d_y = new_scale / cur_x - 1.0, new_y / cur_y - 1.0
        d_a = angle - self.rot_spin.value()
        rel_x = lat.se_um_per_px_x / lat.um_per_px_x
        rel_y = lat.se_um_per_px_y / lat.um_per_px_y
        lines += [
            f"  pixel X {lat.um_per_px_x:.5f} +/- {lat.se_um_per_px_x:.5f} um - "
            f"{100 * d_x:+.3f}% against the calibration in force",
            f"  pixel Y {lat.um_per_px_y:.5f} +/- {lat.se_um_per_px_y:.5f} um - "
            f"{100 * d_y:+.3f}%",
            f"  camera angle {angle:+.3f} +/- {lat.se_angle_deg:.3f} deg "
            f"(in force {self.rot_spin.value():+.3f}; X seams {lat.angle_x_deg:+.3f}, "
            f"Y seams {lat.angle_y_deg:+.3f})"]
        rad = np.radians(d_a)
        seam = max(float(np.hypot(lat.step_x_um * d_x, lat.step_x_um * rad)),
                   float(np.hypot(lat.step_y_um * d_y, lat.step_y_um * rad)))
        lines.append(f"  placed from the stage, that lattice puts a seam up to "
                     f"{seam:.1f} um from where it really is")
        significant = (abs(d_x) > max(3 * rel_x, self.LATTICE_MIN_SCALE)
                       or abs(d_y) > max(3 * rel_y, self.LATTICE_MIN_SCALE)
                       or abs(d_a) > max(3 * lat.se_angle_deg, self.LATTICE_MIN_DEG))
        if not significant:
            lines.append("  the calibration in force agrees within the measurement")
            return "\n".join(lines), None
        return "\n".join(lines), (new_scale, new_ratio, round(angle, 3))

    def _apply_lattice(self, scale: float, ratio: float, angle: float) -> None:
        """Adopt a lattice measurement: pitch, Y ratio and camera angle."""
        tag = self._objective_tag()
        self._fov_scale, self._fov_scale_y_ratio = float(scale), float(ratio)
        self.calibration.set_value(tag, "fov_scale", self._fov_scale)
        self.calibration.set_value(tag, "fov_scale_y_ratio", self._fov_scale_y_ratio)
        self._geometry_calibrated = True
        self.rot_spin.setValue(angle)                  # re-places the live mosaic
        self._store_rotation_calibration()
        log.info("calibration for %s from the lattice: fov_scale %.5f, ratio %.5f, "
                 "rotation %+.3f deg", tag, self._fov_scale, self._fov_scale_y_ratio, angle)
        self._refresh_flat_ref_status()
        self._save_soon()

    def _geometry_done(self, error: str, result: object) -> None:
        self._busy(False)
        if error:
            log.error("could not measure the geometry: %s", error)
            self._warn("Check geometry", error)
            return
        report, lattice = result if isinstance(result, tuple) else (result, None)
        self._adopt_scale(report)
        for line in report.describe():
            log.info("%s", line)
        advice = []
        for axis, axis_result, box in (("X", report.x, self.chk_flip_x),
                                       ("Y", report.y, self.chk_flip_y)):
            if axis_result.flip is not None and axis_result.flip != box.isChecked():
                advice.append(f"Flip {axis} should be "
                              f"{'ticked' if axis_result.flip else 'unticked'}")
        if advice:
            log.warning("the current settings disagree: %s", "; ".join(advice))
        text = "\n".join(report.describe())

        # The lattice, when every seam could be used, supersedes the coarse
        # angle below: it is signed, and precise enough to correct a
        # calibration by hundredths of a percent and thousandths of a degree.
        if lattice is not None:
            verdict, offer = self._lattice_verdict(lattice)
            for line in verdict.splitlines():
                log.info("%s", line)
            if offer is not None:
                answer = QMessageBox.question(
                    self, "Stitch geometry",
                    f"{text}\n\n{verdict}\n\nApply this pitch, Y ratio and camera "
                    f"angle to the calibration? Scans from now on place their "
                    f"tiles with it.")
                if answer == QMessageBox.Yes:
                    self._apply_lattice(*offer)
                return
            if lattice.measured and min(lattice.n_x, lattice.n_y) >= self.LATTICE_MIN_PAIRS:
                QMessageBox.information(self, "Stitch geometry", f"{text}\n\n{verdict}")
                return

        # The measured angle is exactly what the mosaic's rotation wants, and
        # reading it off a dialog to type into a spin box is a needless step.
        measured = report.rotation_deg
        if measured is not None and measured > 0.3 and \
                abs(measured - abs(self.rot_spin.value())) > 0.15:
            answer = QMessageBox.question(
                self, "Stitch geometry",
                f"{text}\n\nApply {measured:.2f} deg to the mosaic so the tiles "
                f"are turned square before they are placed?\n\n"
                f"This affects the preview only - the saved images and "
                f"TileConfiguration.txt are unchanged, and Fiji's stitching "
                f"cannot rotate. Squaring the camera in its mount is still the "
                f"real fix.")
            if answer == QMessageBox.Yes:
                # Sign is not recoverable from the measurement, so try one and
                # let the picture decide; the spin box flips it in a click.
                self.rot_spin.setValue(measured)
            return
        QMessageBox.information(self, "Stitch geometry", text)

    # ------------------------------------------------------------ square camera

    # A 3x3 patch: measure_geometry needs neighbors along BOTH stage axes, and
    # nine fields is the smallest grid that has them. The span is 1.4 fields,
    # which forces exactly three tiles per axis at a 30% step - generous
    # overlap, because a correlation is only as good as the area it has.
    SQUARE_PATCH_FIELDS = 1.4
    SQUARE_OVERLAP = 0.20

    def _square_camera(self) -> None:
        """Open the turn-and-measure window.

        Separate from 'Check geometry', which measures a scan already on disk.
        This one acquires its own patch, so it can be run repeatedly with a
        hand on the camera - which is what squaring the mount actually takes.
        """
        if not self._lens_ready('Square camera'):
            return
        if self._square_dialog is None:
            self._square_dialog = SquareCameraDialog(self)
            self._square_dialog.measure_requested.connect(self._square_camera_measure)
            self._square_dialog.apply_requested.connect(self._square_camera_apply)
        self._square_dialog.show()
        self._square_dialog.raise_()
        self._square_dialog.activateWindow()

    def _square_camera_apply(self, signed_deg: float) -> None:
        """Write the resolved angle into the Rotate box, at the user's click.

        setValue drives _apply_mosaic_rotation, so the live mosaic re-places
        under the new angle exactly as if it had been typed.
        """
        log.info("Rotate set to %+.3f deg from the Square camera measurement",
                 signed_deg)
        self.rot_spin.setValue(signed_deg)
        self._store_rotation_calibration()

    def _square_camera_measure(self) -> None:
        if self.scope is None or self.camera is None:
            self._warn("Not ready", "Connect the stage and the camera first.")
            return
        spec = self._focus_channel_spec()
        if spec is None:
            self._warn("No channel", "Enable a channel to measure on first.")
            return
        # Squaring is a LOOP - measure, turn, measure - so the preview has to
        # come back between measurements or there is no way to see what the
        # objective is pointed at while turning. Same slot and same helper the
        # AF-reference procedure uses; the two cannot overlap, both being
        # gated behind _busy.
        self._af_ref_restore = {
            "live": self.live is not None,
            "led": next((i for i, b in enumerate(self._led_buttons)
                         if b.isChecked()), None),
        }
        # Two threads inside PySpin on one camera takes the process down.
        if not self._stop_live():
            self._af_ref_restore = None
            self._warn("Camera busy", "The live preview did not stop. Disconnect "
                                      "and reconnect the camera, then retry.")
            return
        self._all_leds_off()
        log.info("--- measuring camera angle on %s nm ---", spec.name)
        self._busy(True)
        if self._square_dialog is not None:
            self._square_dialog.set_busy(True)
        # Everything the worker needs, read HERE: the worker must not touch
        # widgets (this application has already lost a scan to a cross-thread
        # Qt read), and the first version of this did exactly that.
        params = {
            "fov": (self.fov_x.value(), self.fov_y.value()),
            "serpentine": self.chk_snake.isChecked(),
            "fine_focus": self.chk_fine.isChecked(),
            "fine_span": self.fine_span.value(),
            "fine_steps": self.fine_steps.value(),
            "fine_exp": self.fine_exp.value(),
            "adaptive": self.chk_adaptive.isChecked(),
            "adaptive_tol": self.adaptive_tol.value(),
            "image_binning": self.image_binning(),
            "settle_ms": float(self.settle_spin.value()),
            "pixel_format": self.fmt_combo.currentText(),
            "gain_db": spec.gain_db,
            # for the sign resolution, which lays the patch out exactly as
            # the live mosaic would
            "flip_x": self.chk_flip_x.isChecked(),
            "flip_y": self.chk_flip_y.isChecked(),
            "fov_scale": self._fov_scale,
        }
        self._run_async(self._do_square_camera, self._square_camera_done,
                        spec, params)

    def _do_square_camera(self, spec: ChannelSpec, p: dict) -> dict:
        """Worker-thread body: acquire a patch here, then measure it.

        A real Acquisition rather than a hand-rolled grab loop, because
        measure_geometry reads a scan FOLDER - tiles, records.jsonl and
        acquisition.json - and going through the acquisition path means the
        patch is focused and written exactly as a scan's tiles are. A defocused
        patch would correlate badly and report an angle that is really a
        focus problem.
        """
        fov = p["fov"]
        x, y, _z = self.scope.position_um()
        half = (fov[0] * self.SQUARE_PATCH_FIELDS / 2.0,
                fov[1] * self.SQUARE_PATCH_FIELDS / 2.0)

        def span(centre, reach, limits):
            """Keep the patch on the stage; near a limit it slides, not shrinks -
            a shrunken span would quietly drop to a 2x2 or 1x3 grid and measure
            one axis or none."""
            lo, hi = limits
            a, b = centre - reach, centre + reach
            if a < lo:
                a, b = lo, min(lo + 2 * reach, hi)
            elif b > hi:
                a, b = max(hi - 2 * reach, lo), hi
            return a, b

        ax, bx = span(x, half[0], self.scope.info.x_limits_um)
        ay, by = span(y, half[1], self.scope.info.y_limits_um)

        root = Path(tempfile.mkdtemp(prefix="fathomscan_square_"))
        try:
            scan = ScanConfig(
                corner_a=(ax, ay), corner_b=(bx, by), fov_um=fov,
                channels=[spec], output_dir=root,
                min_overlap=self.SQUARE_OVERLAP,
                serpentine=p["serpentine"],
                autofocus=False, laser_af_mode="off",
                fine_focus=p["fine_focus"],
                fine_focus_span_um=p["fine_span"],
                fine_focus_steps=p["fine_steps"],
                fine_focus_exposure_us=p["fine_exp"],
                fine_focus_channel=spec.name,
                adaptive_focus=p["adaptive"],
                adaptive_tol_um=p["adaptive_tol"],
                image_binning=p["image_binning"],
                settle_ms=p["settle_ms"],
                pixel_format=p["pixel_format"],
                gain_db=p["gain_db"],
                save_tiles=True, save_stitched=False,
            )
            scan.validate()
            summary = Acquisition(self.scope, self.camera, scan).run()
            report = measure_geometry(summary.output_dir)
            measured = [a.um_per_px for a in (report.x, report.y) if a.measured]
            scale = (float(np.mean(measured)) / report.um_per_px_configured
                     if measured and report.um_per_px_configured else None)
            # The user asked the obvious question - why guess a sign when the
            # seams know it - and they were right. signed_rotation reads the
            # angle DIRECTLY: each X-neighbor's content sits atan(dy/step)
            # off, each Y-neighbor the negation, flips derived from the
            # records. Anchored against the Mosaic's own compensation on
            # synthetic ground truth (residual 0.1 vs 18.3 um for the two
            # signs), and on real scans it agreed with itself to 0.035 deg
            # over 85 pairs. The old try-both resolver stays as a fallback
            # for a patch too sparse to measure directly.
            signed = None
            advantage = None
            spread = None
            # Initialised HERE, beside its siblings: it was set only inside
            # the branch that measures directly, so a patch too sparse for
            # signed_rotation took the fallback and then raised NameError
            # building the result - killing the whole measurement in a slot
            # that logs nothing.
            seam_pairs = 0
            direct = signed_rotation(summary.output_dir, fov,
                                     flip_x=p["flip_x"], flip_y=p["flip_y"],
                                     fov_scale=p["fov_scale"] or 1.0,
                                     channel=spec.name)
            if direct is not None:
                signed, spread, n_pairs = direct
                seam_pairs = n_pairs
                # The dialog's decisive/weak split keys off `advantage`;
                # a tight direct measurement is the most decisive evidence
                # there is, so map spread onto that scale.
                advantage = 1.05 if spread <= 0.1 else 1.0
                log.info("camera angle measured SIGNED from the seams: "
                         "%+.2f deg (spread %.3f over %d pairs)",
                         signed, spread, n_pairs)
            elif report.rotation_deg is not None:
                resolved = resolve_rotation_sign(
                    summary.output_dir, report.rotation_deg, fov,
                    flip_x=p["flip_x"], flip_y=p["flip_y"],
                    fov_scale=p["fov_scale"] or 1.0, channel=spec.name)
                if resolved is not None:
                    signed, advantage = resolved
                    log.info("rotation sign resolved on the patch itself: "
                             "%+.2f deg (%.1f%% better seam agreement than "
                             "%+.2f)", signed, (advantage - 1) * 100, -signed)
                else:
                    # Silence here cost a morning: the 12:41 run resolved
                    # nothing, said nothing, and the user went back to
                    # toggling the Rotate box by hand mid-scan.
                    log.info("rotation sign could not be resolved on this "
                             "patch (the two signs agree within noise) - at "
                             "%.2f deg either works; do not change Rotate "
                             "mid-scan to compare them", report.rotation_deg)
            return {
                "rotation_deg": report.rotation_deg,
                "rotation_signed": signed,
                "sign_advantage": advantage,
                "rotation_pairs": seam_pairs,
                "fov_scale": scale,
                "pairs": (report.x.n_pairs, report.y.n_pairs),
                "lines": report.describe(),
                # For _adopt_scale in the done handler: this 20%-overlap
                # patch is the CLEANEST scale measurement the instrument
                # makes, and on 2026-08-21 one measured a perfect 0.679
                # um/px while the config sat poisoned at an effective 3014 -
                # displaying it without adopting it left the very next scan
                # seamed. The credibility guards still apply.
                "report": report,
            }
        finally:
            # The patch is a measurement, not data. Leaving nine fields of it
            # in the temp folder after every turn of the camera is litter.
            shutil.rmtree(root, ignore_errors=True)
            try:
                self.scope.channel_off(spec)
            except Exception as exc:                      # noqa: BLE001
                log.debug("could not turn %s off: %s", spec.name, exc)

    def _square_camera_done(self, error: str, result: object) -> None:
        self._busy(False)
        if self._square_dialog is not None:
            self._square_dialog.set_busy(False)
        if error:
            log.error("camera angle measurement failed: %s", error)
            if self._square_dialog is not None:
                self._square_dialog.show_error(error)
            else:
                self._warn("Square the camera", error)
            return
        for line in result.get("lines", []):
            log.info("%s", line)
        rot = result.get("rotation_deg")
        if rot is not None:
            log.info("camera is %.2f deg off square", rot)
        # The patch is the cleanest scale measurement made anywhere (20%
        # overlap, both axes); adopt it under the same credibility guards as
        # the post-scan path, so a good measurement actually heals a poisoned
        # fov_scale instead of just being displayed next to it.
        if result.get("report") is not None:
            self._adopt_scale(result["report"])
        # A DECISIVELY resolved sign is applied without a click. The original
        # contract was button-only ("a user setting must not be rewritten on
        # measurement jitter") - but decisive is not jitter by construction
        # (>=0.8% seam-agreement margin), and a day of hand-stewarding the
        # sign produced five mid-scan Rotate toggles and a ghosted stitch.
        # The weak case still only arms the button.
        signed = result.get("rotation_signed")
        advantage = result.get("sign_advantage") or 0.0
        pairs = int(result.get("rotation_pairs") or 0)
        delta = (abs(self.rot_spin.value() - signed)
                 if signed is not None else 0.0)
        if (signed is not None and advantage >= 1.008 and delta > 0.05):
            # Adopt only a change LARGER than scan-to-scan scatter. Measured
            # 2026-08-21: per-scan rotation estimates scatter ~+-0.08 deg
            # (an aborted 4-tile bubble scan wrote 0.13 over a 77-pair 0.205),
            # so adopting every reading walks the calibration around and each
            # stitch inherits the previous scan's noise. A mount that really
            # moved (the physical re-square was 3.5 deg) clears this easily.
            current = self.rot_spin.value()
            flips = (signed * current < 0
                     and abs(abs(signed) - abs(current)) < 0.15)
            if delta <= 0.15:
                log.info("measured rotation %+.2f deg is within scan-to-scan "
                         "scatter of the current %+.2f - keeping the "
                         "calibrated value", signed, current)
            elif flips:
                # Same magnitude, opposite sign. The scatter guard cannot see
                # this - a +0.22/-0.22 flip is a 0.44 delta - and it flipped
                # ten times across 2026-08-22, every scan undoing the last.
                # Sign is also where the two measurement paths disagree:
                # signed_rotation reads +0.2047 over 77 pairs with near-zero
                # spread, while this seam-correlation resolver keeps saying
                # -0.22. A flip changes the whole layout, so it needs a human:
                # the Square camera dialog applies it on a click.
                log.warning("measured rotation %+.2f deg is the current "
                            "%+.2f with the sign flipped - NOT applying it "
                            "automatically. Use Square camera to change the "
                            "sign deliberately if the stitch needs it.",
                            signed, current)
            elif pairs and pairs < self.MIN_ROTATION_PAIRS:
                # Precise is not the same as right. On 2026-08-24 the Square
                # camera patch - six tiles, twelve pairs, taken while the
                # focus was still hunting +/-25 um after an AF reset -
                # reported +0.44 deg with a spread of 0.022, and it was
                # adopted. The same routine on a 112-tile scan of the same
                # slide read +0.68 over 200 pairs, and refereeing the seams
                # put the truth at +0.63: every tile was ~5 px out at every
                # seam, which is what the user saw as doubling. A handful of
                # pairs can agree with each other and still be wrong
                # together, so a small patch may propose but not decide.
                log.warning("measured rotation %+.2f deg comes from only %d "
                            "seam pair(s) - NOT applying it automatically. "
                            "Run a scan and let the post-scan measurement "
                            "judge it, or press Apply in Square camera to "
                            "take it anyway.", signed, pairs)
            elif abs(signed - current) > self.AUTO_APPLY_MAX_DEG:
                # Same reasoning as the post-scan pass: a mount does not swing
                # degrees between measurements. On 2026-08-22 this auto-applied
                # -3.70 deg four times over a camera squared to 0.22. A real
                # re-square still lands - the dialog's Apply button is armed
                # and spells out the number - but not behind the user's back.
                log.warning("measured rotation %+.2f deg is %.1f deg from the "
                            "%+.2f in force - NOT applying it automatically. "
                            "Press Apply in Square camera if the mount really "
                            "moved.", signed, abs(signed - current), current)
            else:
                log.info("applying the resolved rotation %+.2f deg to the "
                         "Rotate box (was %+.2f)", signed, self.rot_spin.value())
                self.rot_spin.setValue(signed)
                self._store_rotation_calibration()
        if self._square_dialog is not None:
            # The dialog defers a weak sign to the setting already in force -
            # for that it has to know what is in force.
            result["current_rotation"] = self.rot_spin.value()
            self._square_dialog.show_reading(result)
        self._refresh_position()

    def _apply_mosaic_flips(self) -> None:
        if self.mosaic is None:
            return
        if self.mosaic.set_flips(self.chk_flip_x.isChecked(),
                                 self.chk_flip_y.isChecked()):
            log.info("mosaic layout: flip X %s, flip Y %s",
                     self.chk_flip_x.isChecked(), self.chk_flip_y.isChecked())
            self._render_mosaic()

    def _apply_mosaic_align(self) -> None:
        if self.mosaic is None:
            return
        if self.mosaic.set_align(self.chk_align.isChecked()):
            log.info("%s", self.mosaic.alignment_summary())
            self._render_mosaic()

    def _auto_rotation(self, folder) -> None:
        """Measure the camera's angle from the run and apply it.

        The angle is a property of the mount, so once a run has been made there
        is no reason to make anyone read it off a dialog and type it in.
        Measuring reads frames off disk, so it happens on a worker.
        """
        if self.mosaic is None or not self.chk_align.isChecked():
            return
        folder = Path(folder)
        if not (folder / "records.jsonl").exists():
            # A run split across regions writes into subfolders; any one of
            # them measures the same camera.
            subs = sorted(folder.glob("*/records.jsonl"))
            if not subs:
                return
            folder = subs[0].parent
        self._tiles_reading()
        self._run_async(measure_geometry, self._auto_rotation_done, folder)

    def _tiles_reading(self) -> None:
        """A post-run step has started reading the run's tiles: hold removal.

        Counted, because two steps read them - the geometry measurement and
        the flat refinement - and the stitcher's wait (`_geometry_idle`) must
        last until BOTH are done. The flat refinement used to read unguarded;
        harmless while a stitch took minutes, a race once it took seconds.
        """
        self._tile_readers = getattr(self, "_tile_readers", 0) + 1
        self._geometry_idle.clear()

    def _tiles_read(self) -> None:
        self._tile_readers = max(0, getattr(self, "_tile_readers", 0) - 1)
        if not self._tile_readers:
            self._geometry_idle.set()

    @staticmethod
    def _implied_scale(report) -> Optional[float]:
        """Measured-over-configured pixel scale from a geometry report.

        None unless the measurement is CREDIBLE, which takes more than being
        inside 0.9-1.1: on 2026-08-21 two 5%-overlap scans measured um/px 7%
        high on BOTH axes - thin strips locking onto the wrong content, in
        agreement with each other - and the adopted scale then misplaced every
        tile by ~200 um and seamed the whole stitch. The lens has one
        magnification, so a real change moves X and Y together and cleanly;
        an axis that disagrees with its sibling or with its own pairs is a
        failed measurement, not news about the optics.
        """
        configured = getattr(report, "um_per_px_configured", 0.0)
        if not configured:
            return None
        axes = [axis for axis in (report.x, report.y)
                if getattr(axis, "um_per_px", None)]
        if not axes:
            return None
        for axis in axes:
            # The same criterion measure_geometry uses for its own warning
            # note: the pairs of this axis did not agree with each other.
            if axis.spread_px > abs(axis.along_px) * 0.1:
                log.info("not adopting the measured pixel scale: the %s pairs "
                         "disagree by %.0f px - the measurement failed, the "
                         "optics did not change", axis.axis, axis.spread_px)
                return None
        if len(axes) < 2:
            # One axis cannot vouch for itself: the whole credibility test is
            # that both axes, measured independently, imply the same
            # magnification. A one-axis report is exactly what a thin scan
            # with too little tissue produces.
            log.info("not adopting the measured pixel scale: only one axis "
                     "was measurable, and one axis cannot corroborate itself")
            return None
        a, b = (axis.um_per_px for axis in axes)
        if abs(a - b) / max(a, b) > 0.015:
            log.info("not adopting the measured pixel scale: X and Y imply "
                     "%.4f vs %.4f um/px (%.1f%% apart) - one magnification "
                     "cannot do that, so the measurement is bad",
                     a, b, 100.0 * abs(a - b) / max(a, b))
            return None
        scale = float(np.mean([axis.um_per_px for axis in axes])) / configured
        return scale if 0.9 <= scale <= 1.1 else None

    def _set_fov_boxes(self, w: float, h: float) -> None:
        """Write the FoV boxes WITHOUT it counting as a hand edit.

        QDoubleSpinBox.valueChanged fires for setValue() exactly as it does
        for typing, and _reset_fov_scale hangs off that signal. So every
        programmatic write - including the field computed from the camera on
        connect - looked like a recalibration and threw the measured
        fov_scale away.

        Measured 2026-08-21: the reset fired TWELVE times in one afternoon,
        every one of them logging "field of view edited" with nobody having
        edited anything, twice within four seconds of starting a scan. The
        consequence is that fov_scale was 1.0 for every scan ever run, the
        mosaic placed tiles at nominal scale, and every seam carried a fixed
        offset that registration then had to fight tile by tile - visible as
        doubled features once a sample without enough contrast stopped
        registration from hiding it.
        """
        for wdg, v in ((self.fov_x, w), (self.fov_y, h)):
            wdg.blockSignals(True)
            try:
                wdg.setValue(float(v))
            finally:
                wdg.blockSignals(False)
        self._update_summary()        # blocked above, so run it explicitly

    def _reset_fov_scale(self) -> None:
        """A hand-edited FoV invalidates the measured correction factor."""
        if getattr(self, "_in_config_restore", False):
            return                    # a restore is not a hand-edit
        if abs(self._fov_scale - 1.0) < 1e-9:
            return
        log.info("field of view edited - the measured fov_scale (%.4f) is for "
                 "the OLD numbers and has been reset to 1.0; the next Check "
                 "geometry or Square camera re-measures it", self._fov_scale)
        self._fov_scale = 1.0
        self._fov_scale_y_ratio = 1.0
        self._geometry_calibrated = False
        tag = self._objective_tag()
        self.calibration.set_value(tag, "fov_scale", None)
        self.calibration.set_value(tag, "fov_scale_y_ratio", None)
        self._refresh_flat_ref_status()
        self._save_soon()

    def _adopt_scale(self, report) -> None:
        scale = self._implied_scale(report)
        if scale is None or abs(scale - self._fov_scale) < 0.002:
            return
        # Adopt only a change larger than scan-to-scan scatter. Per-scan
        # optima measured 2026-08-21 straddle the calibrated value by
        # ~+-0.0023 (0.9846 vs a 46-field 0.9869), so adopting every
        # credible reading rewrites a sweep-calibrated number with one
        # scan's noise. A real recalibration event - objective or adapter
        # change - moves the scale by whole percents and clears this.
        if abs(scale - self._fov_scale) <= 0.005:
            log.info("measured pixel scale %.2f%% is within scan-to-scan "
                     "scatter of the calibrated %.2f%% - keeping it",
                     100.0 * scale, 100.0 * self._fov_scale)
            return
        log.info("measured pixel scale is %.1f%% of configured - the mosaic "
                 "will place tiles at the measured scale from the next scan "
                 "(this is what made every seam need a shift)",
                 100.0 * scale)
        self._fov_scale = scale
        tag = self._objective_tag()
        self.calibration.set_value(tag, "fov_scale", scale)
        # The per-axis split rides along when both axes were credible: the
        # ratio is as much a property of this objective as the scale is.
        try:
            ux = getattr(report.x, "um_per_px", None)
            uy = getattr(report.y, "um_per_px", None)
            if ux and uy:
                self._fov_scale_y_ratio = float(uy / ux)
                self.calibration.set_value(tag, "fov_scale_y_ratio",
                                           self._fov_scale_y_ratio)
        except Exception:  # noqa: BLE001
            pass
        self._geometry_calibrated = True
        self._refresh_flat_ref_status()
        self._save_soon()

    # How far this automatic post-scan pass may move the camera angle, and
    # how well the candidate must agree at the seams. Both added 2026-08-22
    # after it adopted 51.34, 59.37 and 16.51 deg on a camera squared to
    # 0.22, at seam agreements of 0.025-0.056. 5 deg still covers a real
    # mount slip (the 3.7 deg era was genuine); 0.25 matches the floor
    # registration itself demands of a correlation peak.
    AUTO_ROTATION_MAX_DEG = 5.0
    AUTO_ROTATION_MIN_SCORE = 0.25
    # How far a Square camera result may move the box WITHOUT a click.
    # Tighter than the post-scan bound on purpose: re-squaring a camera
    # is someone standing at the microscope turning it, and they can
    # press Apply. Anything past a nudge arms the button instead.
    AUTO_APPLY_MAX_DEG = 1.0
    # Seam pairs a rotation measurement needs before it may change the
    # calibration on its own. The Square camera patch is six tiles - about a
    # dozen pairs - and a dozen pairs can agree with each other and still be
    # wrong together; see the note where this is enforced.
    MIN_ROTATION_PAIRS = 40

    def _auto_rotation_done(self, error: str, report: object) -> None:
        self._tiles_read()
        if error or report is None or self.mosaic is None:
            if error:
                log.debug("could not measure the camera angle: %s", error)
            return
        self._adopt_scale(report)
        measured = getattr(report, "rotation_deg", None)
        if measured is None or measured < 0.3:
            return
        current = self.rot_spin.value()
        if abs(abs(current) - measured) < 0.05:
            # The magnitude has not moved and the sign was settled when this
            # angle was adopted; deciding it again means re-placing the whole
            # mosaic three times on the GUI thread, seconds per hundred fields,
            # to arrive at the same answer.
            log.info("camera angle re-measured at %.2f deg; the %+.2f deg in force "
                     "still fits", measured, current)
            return
        # A camera bolted in a C-mount does not swing tens of degrees between
        # scans. On 2026-08-22 this path adopted 51.34, 59.37, 16.51 and
        # -3.70 deg on a camera physically squared to 0.22 - each one a
        # failed measurement on a sparse or badly-registered run, each one
        # silently re-laying the whole mosaic. Anything past a few degrees is
        # a mount that was physically moved, which is a deliberate act and
        # belongs to Square camera, not to an automatic post-scan pass.
        if abs(measured) > self.AUTO_ROTATION_MAX_DEG:
            log.warning("camera measured %.2f deg off square - beyond the "
                        "%.1f deg this automatic pass will adopt. Keeping "
                        "%+.2f deg; use Square camera if the mount really "
                        "moved.", measured, self.AUTO_ROTATION_MAX_DEG, current)
            return
        degrees, score = self.mosaic.best_rotation(measured)
        # And it must actually agree at the seams. Every wild adoption above
        # scored 0.025-0.056 where registration itself refuses anything under
        # 0.25 - the number was never evidence, it was noise with a sign.
        if score < self.AUTO_ROTATION_MIN_SCORE:
            log.warning("camera angle %.2f deg agrees at the seams by only "
                        "%.3f (needs %.2f) - not adopting it; keeping %+.2f deg",
                        measured, score, self.AUTO_ROTATION_MIN_SCORE, current)
            return
        if abs(degrees - current) < 0.05:
            log.info("camera angle re-measured at %.2f deg; the %+.2f deg in force "
                     "still fits best", measured, current)
            return
        # The angle already in force is the accumulated evidence of every
        # previous run; one run only displaces it if it is clearly better
        # there, judged the same way - by how far registration has to move
        # tiles. Otherwise a sparse or featureless run could flip the sign.
        if abs(current) > 1e-6:
            keep = self.mosaic.registration_residual(current)
            take = self.mosaic.registration_residual(degrees)
            if not take < 0.5 * keep:
                log.info("camera angle re-measured at %.2f deg (candidate %+.2f, "
                         "residual %.0f um) - keeping %+.2f deg (residual %.0f um)",
                         measured, degrees, take, current, keep)
                return
        if abs(degrees) < 1e-6:
            log.info("camera measured %.2f deg off square, but turning the tiles "
                     "did not improve the layout - leaving them as they are",
                     measured)
            return
        log.info("camera is %.2f deg off square; turning the tiles %+.2f deg "
                 "(seam agreement %.3f)", measured, degrees, score)
        self.rot_spin.setValue(degrees)
        self._store_rotation_calibration()

    def _apply_mosaic_rotation(self) -> None:
        if self.mosaic is None:
            return
        if self.mosaic.set_rotation(self.rot_spin.value()):
            log.info("%s", self.mosaic.alignment_summary())
            self._render_mosaic()

    def _apply_stitch_channel(self) -> None:
        if self.mosaic is None:
            return
        if self.mosaic.set_reference_channel(self._stitch_reference()):
            log.info("%s", self.mosaic.alignment_summary())
            self._render_mosaic()

    def _apply_enhancement(self, enhancement) -> None:
        """Display processing changed: redraw the mosaic through it."""
        if self.mosaic is None:
            return
        if self.mosaic.set_enhancement(enhancement):
            log.info("display processing: %s", enhancement.describe())
            self._render_mosaic()          # redraws now, processes in the background

    def _apply_mosaic_flatten(self) -> None:
        if self.mosaic is None:
            return
        if self.mosaic.set_flatten(self.chk_flatten.isChecked()):
            log.info("%s", self.mosaic.alignment_summary())
            self._render_mosaic()

    def _apply_mosaic_blend(self) -> None:
        if self.mosaic is None:
            return
        if self.mosaic.set_blend(self.chk_blend.isChecked()):
            log.info("%s", self.mosaic.alignment_summary())
            self._render_mosaic()

    def _stitch_reference(self) -> Optional[str]:
        """The channel registration is measured on; None means all of them."""
        text = self.stitch_channel.currentText()
        return None if not text or text == STITCH_ON_ALL else text

    def _refill_stitch_channel(self, specs) -> None:
        """Keep the reference-channel list in step, preferring the shortest.

        The ultraviolet channel is the default because tissue autofluoresces
        strongly under it, so it has structure to register on even where a
        stain did not take.
        """
        previous = self.stitch_channel.currentText()
        names = [s.name for s in specs if s.enabled]
        self.stitch_channel.blockSignals(True)
        self.stitch_channel.clear()
        self.stitch_channel.addItems(names + [STITCH_ON_ALL])
        if previous and previous in names + [STITCH_ON_ALL]:
            self.stitch_channel.setCurrentText(previous)
        elif names:
            def wavelength(name):
                try:
                    return float(name)
                except ValueError:
                    return 1e9
            self.stitch_channel.setCurrentText(min(names, key=wavelength))
        self.stitch_channel.blockSignals(False)

    def _set_view_mode(self, mode: str) -> None:
        self._view_mode = mode
        self.btn_view_live.setChecked(mode == "live")
        self.btn_view_mosaic.setChecked(mode == "mosaic")
        if mode == "mosaic":
            self._render_mosaic()
        elif self._last_frame is not None:
            # During a scan the camera belongs to the acquisition, so there is
            # no preview stream - but every field is captured, and the last one
            # is the most useful thing this view can show.
            self._show_frame(*self._last_frame)
        elif self.live is None:
            self.view.setText("Camera preview")

    def _start_mosaic(self, acqs, specs: list[ChannelSpec]) -> Mosaic:
        """Create the mosaic for a run and show its controls.

        One canvas spanning every region, so several regions are seen where
        they sit on the slide rather than as unrelated pictures.
        """
        if isinstance(acqs, Acquisition):
            acqs = [acqs]
        self._refill_stitch_channel(specs)
        colours = {spec.name: display_colour(spec.name, i)
                   for i, spec in enumerate(specs)}
        # The measured scale, not the configured one: the objective is ~1.5%
        # off its nominal power on this rig, and pasting content at the wrong
        # scale is what made every seam need a shift that grew along the row.
        # Y additionally carries its own anisotropy - see FOV_SCALE_Y_RATIO.
        fov = (acqs[0].config.fov_um[0] * self._fov_scale,
               acqs[0].config.fov_um[1] * self._fov_scale
               * self._fov_scale_y_ratio)
        self.mosaic = Mosaic(
            positions=[(t.x_um, t.y_um) for a in acqs for t in a.grid],
            fov_um=fov,
            channels=[s.name for s in specs],
            colours=colours,
            flip_x=self.chk_flip_x.isChecked(),
            flip_y=self.chk_flip_y.isChecked(),
            align=self.chk_align.isChecked(),
            rotation_deg=self.rot_spin.value(),
            reference_channel=self._stitch_reference(),
            flatten=self.chk_flatten.isChecked(),
            blend=self.chk_blend.isChecked(),
        )
        self.mosaic.usable_fraction = self.usable_spin.value() / 100.0
        # Both of the slow parts run on workers; this thread only paints.
        self.mosaic.defer_enhancement = True
        self.mosaic.defer_registration = True
        self.mosaic.set_enhancement(self.enhance_bar.enhancement())
        self._apply_flat_references()
        self._apply_dark_reference()
        self._rebuild_mosaic_rows()
        self.bottom_tabs.setTabEnabled(1, True)
        self.bottom_tabs.setCurrentIndex(1)   # surface the controls once; the
                                              # user can switch back any time
        self.lbl_mosaic.setText(self.mosaic.describe())
        self._unmix_root = None               # this scan's folder, once it has finished
        self._show_unmix()
        self._set_view_mode("mosaic")
        log.info("live mosaic: %s", self.mosaic.describe())
        return self.mosaic

    def _on_tile_ready(self, channel: str, x_um: float, y_um: float, thumb,
                       source: str = "", fine=None) -> None:
        """A tile arrived from the scan worker. Runs on the GUI thread."""
        if self.mosaic is None:
            return
        if not self.mosaic.add(channel, x_um, y_um, thumb, source or None, fine=fine):
            return
        if getattr(self, "_streams", None) and source:
            try:
                self._stream_tile(channel, x_um, y_um, source)
            except Exception as exc:  # noqa: BLE001
                log.warning("streaming stitch stopped taking fields: %s", exc)
                streams, self._streams = self._streams, []
                for stream in streams:
                    try:
                        stream["gate"].close()
                    except Exception:  # noqa: BLE001
                        pass
        scout = getattr(self, "_seam_scout", None)
        if scout is not None and source:
            try:
                # The lattice corner - the exact position the stitcher will
                # render this tile at, whatever registration later shows the
                # preview.
                left_f, top_f = self.mosaic._corner_pxf(x_um, y_um)
                tw, th = self.mosaic.tile_px()
                scout.push(TilePlacement(channel=channel, source=source,
                                         left=left_f, top=top_f,
                                         tile_w=tw, tile_h=th))
            except Exception as exc:  # noqa: BLE001
                log.debug("seam scout push: %s", exc)
        self._start_registration()
        # The first tile of each channel sets sensible levels, so the mosaic is
        # visible immediately instead of black until someone presses Auto. A
        # field is laid down only once all its channels are in, so this waits
        # until there is something on the canvas to take levels from.
        if not self._mosaic_autoscaled.get(channel):
            if self.mosaic.auto_levels(channel):
                self._mosaic_autoscaled[channel] = True
                self._sync_mosaic_sliders(channel)
        self.lbl_mosaic.setText(f"{self.mosaic.describe()}   "
                                f"{self.mosaic.alignment_summary()}")
        if self._view_mode == "mosaic" and not self._mosaic_timer.isActive():
            self._mosaic_timer.start()

    # ------------------------------------------------------- detail on demand

    def _on_view_changed(self) -> None:
        """Zoom or pan happened: consider fetching real resolution.

        Coalesced, because a wheel gesture fires this many times and each fetch
        reads frames off disk.
        """
        if self.mosaic is None or self._view_mode != "mosaic":
            self.view.clear_detail()
            return
        # Whatever detail is showing was drawn for the previous view, so it is
        # stale the moment this fires. Drop it now rather than leaving an
        # overlay from an old zoom sitting over the picture until the
        # replacement arrives.
        self.view.clear_detail()
        self._schedule_detail()

    def _schedule_detail(self) -> None:
        """Ask for a detail render WITHOUT dropping what is on screen.

        The difference matters during a scan: the view has not moved, so the
        overlay is still geometrically right and only misses the newest
        tiles. Clearing it here - which _render_mosaic did by routing through
        _on_view_changed - blanked the picture back to the coarse mosaic once
        per arriving field and then re-sharpened it, which is the flicker the
        user reported. Keep it up until its replacement is ready.
        """
        if self.mosaic is None or self._view_mode != "mosaic":
            return
        self._prefetch_timer.stop()          # the view moved; that guess is stale
        # Below 1:1 the thumbnail already has more pixels than the screen is
        # showing, so there is nothing to gain.
        # The thumbnail holds one pixel per ~15 camera pixels, so it is already
        # coarser than the screen at 1:1 - as soon as a thumbnail pixel covers
        # more than a screen pixel the real frames are worth fetching. Below
        # that the whole slide is on screen and the thumbnail is the right
        # thing to show.
        if self.view.scale_factor() < 0.9:
            self._detail_timer.stop()
            return
        self._detail_timer.start()

    def _fetch_detail(self) -> None:
        if self.mosaic is None or self._view_mode != "mosaic" or self._detail_busy:
            return
        rect = self.view.visible_rect()
        vp = self.view.viewport().size()
        if rect.width() <= 0 or vp.width() < 2:
            return
        # Snapshot on this thread: the mosaic keeps growing during a scan.
        plan = plan_from_mosaic(self.mosaic)
        if not plan.tiles:
            return
        self._detail_busy = True
        self._detail_rect = rect
        # Stamp the request with the mosaic's state at the moment the plan was
        # snapshotted. During a scan tiles arrive every few seconds and each one
        # re-places the mosaic (flat-field re-estimate, finalise, a flip or a
        # rotation change) - a render still in flight was built from the OLD
        # placements, and painting it over the freshly re-placed canvas shows
        # every nucleus twice, once from each layout, offset by the move.
        # That doubled the whole field at cell scale, well away from any seam.
        self._detail_generation = self._mosaic_generation
        gen = self._detail_generation
        self._run_async(self._detail.render,
                        lambda err, rgb, g=gen: self._detail_ready(err, rgb, g),
                        plan, rect.left(), rect.top(), rect.right(), rect.bottom(),
                        min(vp.width(), 2400), min(vp.height(), 2400))

    def _detail_ready(self, error: str, rgb, generation: int = -1) -> None:
        self._detail_busy = False
        if error:
            log.debug("detail render failed: %s", error)
            return
        if rgb is None or self._view_mode != "mosaic":
            return
        if generation != self._mosaic_generation:
            # Built from a layout that no longer exists. Discard it and, if the
            # view is still zoomed in, fetch a fresh one for the current layout.
            self._on_view_changed()
            return
        rgb = np.ascontiguousarray(rgb)
        h, w, _ = rgb.shape
        image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self.view.set_detail(QPixmap.fromImage(image), self._detail_rect)
        self._prefetch_timer.start()

    def _prefetch_detail(self) -> None:
        """Warm the cache with the frames just outside the view.

        Skipped while a scan is running: the tile writer is using the disk for
        work that cannot be redone, and a read-ahead is by definition something
        nobody is waiting for.
        """
        if (self.mosaic is None or self._view_mode != "mosaic"
                or self._detail_busy or self._prefetching or self.scan is not None):
            return
        if self.view.scale_factor() < 0.9:
            return
        rect = self.view.visible_rect()
        if rect.width() <= 0:
            return
        plan = plan_from_mosaic(self.mosaic)
        if not plan.tiles:
            return
        # One viewport beyond each edge - the next pan, whichever way it goes.
        mx, my = rect.width(), rect.height()
        self._prefetching = True
        self._run_async(self._detail.prefetch,
                        self._prefetch_ready,
                        plan, rect.left() - mx, rect.top() - my,
                        rect.right() + mx, rect.bottom() + my)

    def _prefetch_ready(self, error: str, count: object) -> None:
        self._prefetching = False
        if error:
            log.debug("detail prefetch failed: %s", error)

    def _start_registration(self) -> None:
        """Match the next completed field against its neighbors, off-thread."""
        if self.mosaic is None or self._registrar is not None or not self.mosaic.ready:
            return
        job = self.mosaic.ready.pop(0)
        worker = RegisterWorker(self.mosaic, job)
        worker.done.connect(lambda j, answer, w=worker: self._registration_ready(j, answer, w))
        self._registrar = worker
        self._tasks.append(worker)
        worker.start()

    def _registration_ready(self, job, answer, worker) -> None:
        worker.wait(2000)
        if worker in self._tasks:
            self._tasks.remove(worker)
        if self._registrar is worker:
            self._registrar = None
        if self.mosaic is not None:
            if job.get("layout") == self.mosaic.layout_version:
                dx, dy, refined, used_all = answer
                self.mosaic.place_field(job, dx, dy, refined, used_all)
                self.lbl_mosaic.setText(f"{self.mosaic.describe()}   "
                                        f"{self.mosaic.alignment_summary()}")
                if self._view_mode == "mosaic" and not self._mosaic_timer.isActive():
                    self._mosaic_timer.start()
            else:
                # A flip, an angle change or a re-place happened while this ran;
                # the layout it was measured against no longer exists.
                log.debug("dropping a field registered against an old layout")
        self._start_registration()          # anything queued behind it

    def _start_enhancement(self) -> None:
        """Process the planes on a thread, if any of them need it.

        The picture is drawn from whatever is ready now - unprocessed at
        first - and redrawn when the worker lands. Nothing waits.
        """
        if self.mosaic is None or self._enhancer is not None:
            return
        pending = self.mosaic.pending_enhancement()
        if pending is None:
            return
        planes, keys, enhancement = pending
        worker = EnhanceWorker(planes, keys, enhancement)
        worker.done.connect(lambda out, k, w=worker: self._enhancement_ready(out, k, w))
        self._enhancer = worker
        self._tasks.append(worker)
        worker.start()

    def _enhancement_ready(self, results, keys, worker) -> None:
        worker.wait(2000)
        if worker in self._tasks:
            self._tasks.remove(worker)
        if self._enhancer is worker:
            self._enhancer = None
        if self.mosaic is not None and results and self.mosaic.install_enhanced(results, keys):
            self._render_mosaic()
        else:
            # Either it was stale or a plane moved on while it ran; if there is
            # still work outstanding, this picks it up.
            self._start_enhancement()

    def _render_mosaic(self) -> None:
        if self.mosaic is None or self._view_mode != "mosaic":
            return
        self.view.set_um_per_px(self.mosaic.display_um_per_px())
        rgb = np.ascontiguousarray(self.mosaic.render())
        self._start_enhancement()
        h, w, _ = rgb.shape
        image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self.view.setPixmap(QPixmap.fromImage(image))
        # Only a LAYOUT change invalidates the detail overlay. Clearing it on
        # every render - which during a scan is every arriving tile - dropped
        # the view back to the coarse mosaic and then re-rendered it sharp
        # again, so the picture flickered between resolutions once per field.
        # Tiles arriving do not move what is already placed; a re-place, a
        # rotation or a flip does, and those bump layout_version. When the
        # layout is unchanged the stale detail stays on screen until its
        # replacement is ready, so the view only ever gets sharper.
        layout = getattr(self.mosaic, "layout_version", 0)
        if layout != self._mosaic_layout_seen:
            self._mosaic_layout_seen = layout
            self._mosaic_generation += 1
            self.view.clear_detail()
        # Schedule, do not clear: the view has not moved.
        self._schedule_detail()

    def _install_logging(self) -> None:
        self._log_bridge = LogBridge()
        self._log_bridge.message.connect(self._append_log)   # queued from workers
        handler = QtLogHandler(self._log_bridge)
        handler.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-7s %(message)s", "%H:%M:%S"))
        root = logging.getLogger()
        root.addHandler(handler)
        root.setLevel(logging.INFO)

        # A crash-resistant copy on disk, so a failure that kills the window
        # still leaves the last log lines behind.
        try:
            # Honours FATHOMSCAN_DATA_DIR for the same reason the settings and
            # the calibration do: a test suite that builds windows must not
            # write into the instrument's real log. On 2026-08-23 it did, and
            # test output interleaved with a live scan made a genuine camera
            # fault considerably harder to read.
            log_dir = Path(os.environ.get("FATHOMSCAN_DATA_DIR")
                           or Path.home() / "Documents" / "FathomScan")
            log_dir.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_dir / "fathomscan.log", encoding="utf-8")
            file_handler.setFormatter(logging.Formatter(
                "%(asctime)s %(levelname)-7s [%(threadName)s] %(name)s: %(message)s"))
            root.addHandler(file_handler)
            log.info("--- session started, logging to %s ---", log_dir / "fathomscan.log")
        except Exception as exc:  # noqa: BLE001
            log.warning("file logging unavailable: %s", exc)

    def eventFilter(self, obj, event):
        """Keep wheel events off a control the pointer is only passing over.

        See the note at installEventFilter: a scroll over the settings panel
        would otherwise walk whatever control it passed. In the settings panel
        the wheel never adjusts a control, even one clicked into
        (_in_settings_panel); elsewhere clicking into a box first still lets
        the wheel adjust it.

        Sliders are included as well as spin boxes and combos - the gamma
        slider sets how the picture is judged, and it was reachable.

        The event is handed to the scroll area BEHIND the control rather
        than dropped. Dropping it protected the values but left the wheel
        dead over most of the panel: 25 of its visible widgets are spin
        boxes, so scrolling anywhere near the middle of it did nothing at
        all, which reads as a broken window rather than a careful one.
        """
        if (event.type() == QEvent.Resize and obj is getattr(
                getattr(self, "illum_bar", None), "_strip_area", None)):
            QTimer.singleShot(0, self._fit_led_rows)
        if event.type() == QEvent.Wheel and isinstance(
                obj, (QAbstractSpinBox, QComboBox, QSlider)) and (
                    not obj.hasFocus() or self._in_settings_panel(obj)):
            area = obj.parentWidget()
            while area is not None and not isinstance(area, QAbstractScrollArea):
                area = area.parentWidget()
            if area is not None:
                # The viewport is a plain QWidget, so this cannot come back
                # through the branch above and loop.
                QApplication.sendEvent(area.viewport(), event)
            else:
                event.ignore()
            return True
        return super().eventFilter(obj, event)

    def _in_settings_panel(self, obj) -> bool:
        """Is this control in the left settings panel? There the wheel never edits a value, focused or not:
        a box clicked into keeps its focus, and scrolling the panel past it again changed it (user, 12 Oct
        2026). Elsewhere - dialogs, the image controls - a control that has been clicked into still takes the
        wheel."""
        panel = getattr(self, "_settings_scroll", None)
        return panel is not None and panel.isAncestorOf(obj)

    def _install_shortcuts(self) -> None:
        for keys, delta in (
            ("Left", (-JOG_RIGHT_SIGN, 0, 0)), ("Right", (JOG_RIGHT_SIGN, 0, 0)),
            ("Up", (0, JOG_UP_SIGN, 0)), ("Down", (0, -JOG_UP_SIGN, 0)),
            ("PgUp", (0, 0, FOCUS_UP_SIGN)), ("PgDown", (0, 0, -FOCUS_UP_SIGN)),
        ):
            sc = QShortcut(QKeySequence(keys), self)
            sc.activated.connect(lambda d=delta: self._jog(*d))

    # ----------------------------------------------------------------- helpers

    def _append_log(self, text: str) -> None:
        self.log_box.appendPlainText(text)

    def _warn(self, title: str, text: str) -> None:
        QMessageBox.warning(self, title, text)

    def _warn_stage(self, text: str) -> None:
        """The stage did not connect: the reason, and Zaber Launcher's download page a click away (the stage is
        reached through Launcher's message router, so a PC without Launcher cannot connect)."""
        box = QMessageBox(QMessageBox.Warning, "Stage connection failed",
                          f"{text}\n\nFathomScan reaches the stage through Zaber Launcher. If it is not installed, "
                          "install it, set up the stage there, then press Connect stage again. If the stage is on "
                          "another serial port, choose it under Stage.", parent=self)
        get = box.addButton("Get Zaber Launcher...", QMessageBox.ActionRole)
        box.addButton(QMessageBox.Close)
        box.exec()
        if box.clickedButton() is get:
            QDesktopServices.openUrl(QUrl(pyspin_setup.LAUNCHER_PAGE))

    def _install_pyspin(self, reason: str = "") -> None:
        """The window that installs PySpin into FathomScan's Python; Restart FathomScan in it starts it again."""
        dlg = pyspin_setup.PySpinDialog(self, restart=self._restart_program, reason=reason)
        dlg.exec()
        if dlg.installed:
            self.lbl_camera.setText("PySpin is installed. Restart FathomScan to use the camera.")
            self.btn_pyspin.setVisible(False)

    def _restart_program(self) -> None:
        """FathomScan closed (as by its window's close button, which may refuse while a scan runs) and started
        again."""
        why = self._busy_for_update()                # (a running scan or stitch: closing would stop it)
        if why:
            QMessageBox.information(self, "Restart FathomScan", f"{why}\n\nRestart FathomScan when it has finished: "
                                    "PySpin is installed and is used from then on.")
            return
        if not self.close():
            return
        try:
            subprocess.Popen(pyspin_setup.restart_command(), cwd=str(Path.home()),
                             creationflags=getattr(subprocess, "DETACHED_PROCESS", 0)
                             | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0), close_fds=True)
        except OSError as exc:
            log.error("FathomScan could not start again: %s", exc)
        QApplication.instance().quit()

    def _set_all_sections(self, expanded: bool) -> None:
        for sec in self.sections.values():
            sec.set_expanded(expanded)
        self._save_section_states()

    def _set_test_buttons_enabled(self, on: bool) -> None:
        """Enable or disable the lamp buttons above the image."""
        for btn in self._led_buttons:
            btn.setEnabled(on)

    def _set_connected(self, on: bool) -> None:
        for wdg in (self.btn_corner_a, self.btn_corner_b, self.btn_start, self.btn_fov1,
                    self.btn_fov2, self.btn_stop, self.step_spin, self.step_z_spin,
                    self.btn_goto_xyz, self.btn_goto_here, self.btn_focus_once,
                    self.btn_set_ref,
                    self.btn_goto_a, self.btn_goto_b, self.btn_home, self.filter_combo,
                    self.btn_laser, self.btn_add_focus,
                    self.btn_af_diag, self.offset_spin, self.btn_sensor_range,
                    self.band_spin, self.btn_focus_now):
            wdg.setEnabled(on)
        self.btn_goto_saved.setEnabled(on and self.last_position is not None)
        self._set_test_buttons_enabled(on)
        if on:
            # Push the remembered offset onto the newly attached scope; it was
            # restored into the spin box before any hardware existed.
            self._offset_changed(self.offset_spin.value())
            self._refresh_af_label()
            self._refresh_offset_label()
        self.btn_connect.setText("Disconnect stage" if on else "Connect stage")
        detail = "connected" if on else "not connected"
        self.chip_stage.set_state(on, detail)
        if not on:
            self.chip_af.set_state(False, "n/a")

    def _set_camera_connected(self, on: bool) -> None:
        for btn in self._live_buttons():
            btn.setEnabled(on)
        self.btn_cam_connect.setText("Disconnect camera" if on else "Connect camera")
        if not on:
            self.chip_camera.set_state(False, "not connected")

    def _busy(self, busy: bool) -> None:
        for wdg in (self.btn_connect, self.btn_start, self.btn_corner_a,
                    self.btn_corner_b, self.btn_fov1, self.btn_fov2, self.btn_focus_once,
                    self.btn_set_ref,
                    self.btn_goto_a, self.btn_goto_b, self.btn_cam_connect,
                    self.btn_home, self.filter_combo, self.btn_laser,
                    self.btn_af_diag, self.offset_spin, self.btn_add_focus,
                    self.btn_focus_now, self.btn_goto_saved, self.btn_square,
                    # Geometry controls lock during a run: changing the
                    # rotation or a flip mid-scan rebuilds the whole layout
                    # while fields are still arriving, and every registration
                    # in flight is dropped against the new layout - some
                    # neighbors end up corrected and some not, which is
                    # exactly the ghosted seams of 2026-08-21 (the log shows
                    # the Rotate box toggled five times inside one scan).
                    self.rot_spin, self.chk_flip_x, self.chk_flip_y,
                    *self._live_buttons()):
            wdg.setEnabled(not busy)
        if not busy:
            self.btn_goto_saved.setEnabled(
                self.scope is not None and self.last_position is not None)
        if not busy:
            # Re-enabling everything would offer a preview with no camera, so
            # the live buttons get their camera-dependent state back.
            self._sync_live_buttons()
        self._set_test_buttons_enabled(not busy)
        self.btn_abort.setEnabled(busy)
        if hasattr(self, "cmb_objective"):
            self.cmb_objective.setEnabled(not busy)
            self.btn_lens_cap.setEnabled(not busy)
            self.btn_lens_reach.setEnabled(not busy)
            self.btn_auto_exposure.setEnabled(not busy)
            self.image_mode.setEnabled(not busy)

    def _run_async(self, fn: Callable, on_done: Callable[[str, object], None], *args) -> None:
        worker = TaskWorker(fn, *args)
        self._tasks.append(worker)

        def _finish(error: str, result: object) -> None:
            worker.wait(3000)          # never drop a live QThread - Qt aborts
            if worker in self._tasks:
                self._tasks.remove(worker)
            on_done(error, result)

        worker.done.connect(_finish)
        worker.start()

    # -------------------------------------------------------------- connection

    def _auto_connect_stage(self) -> None:
        """Connect the stage at startup. A failure is logged, never a dialog -
        the window must still come up if the instrument is off."""
        if self.scope is not None:
            return
        try:
            self._toggle_connect(quiet=True)
        except Exception as exc:  # noqa: BLE001
            log.warning("stage did not connect at startup: %s", exc)

    def _toggle_connect(self, quiet: bool = False) -> None:
        # BEFORE the disconnect branch: self.scope is assigned as soon as the
        # worker is launched, so while a connect is in flight this button
        # would otherwise read as "connected" and tear down a scope that is
        # still opening.
        if getattr(self, "_connecting", False):
            return
        if self.scope is not None:
            self._disconnect_scope()
            return
        self._offset_changed(self.offset_spin.value())   # carry the setting over
        # Homing a 130 mm axis takes tens of seconds, so say what is
        # happening - the window stays live throughout now, but a minute of
        # apparently nothing still needs explaining.
        self.lbl_devices.setText("Connecting"
                                 + (" - homing any unreferenced axis, which "
                                    "can take a minute after a power cycle..."
                                    if self.auto_home.isChecked() else "..."))
        QApplication.setOverrideCursor(Qt.WaitCursor)
        QApplication.processEvents()
        # connect() blocks for tens of seconds and used to do it on the
        # GUI thread - measured 2026-08-25: 16.6 s of network timeouts
        # hunting an HL04 that was not powered up yet, then 13.9 s homing
        # four axes, with the window frozen for all 35 s. The comment
        # above used to say so and settle for a wait cursor. It runs on a
        # worker now; every widget below is touched in _scope_connected,
        # which the worker's done signal delivers on the GUI thread.
        self._connecting = True
        try:
            self.scope = Scope(port=self.port_edit.currentText().strip(),
                               hl04_host=self.hl04_edit.currentText()
                               .strip().split()[0],
                               auto_home=self.auto_home.isChecked())
        except Exception as exc:  # noqa: BLE001
            self._connecting = False
            QApplication.restoreOverrideCursor()
            self.scope = None
            self.lbl_devices.setText(f'Not connected: {exc}')
            log.warning('stage did not connect: %s', exc)
            return
        use_af = self.use_af.isChecked()
        self._run_async(lambda: self.scope.connect(use_autofocus=use_af),
                        lambda err, info: self._scope_connected(err, info,
                                                                quiet))

    def _scope_connected(self, error: str, info, quiet: bool = False) -> None:
        """Finish connecting, back on the GUI thread."""
        self._connecting = False
        QApplication.restoreOverrideCursor()
        if error or info is None:
            self.scope = None
            self.lbl_devices.setText(f"Not connected: {error}")
            self.chip_stage.set_state(False, "unavailable", warn=True)
            if quiet:
                log.warning("stage did not connect: %s", error)
            else:
                self._warn_stage(str(error))
            return

        self.lbl_devices.setText("\n".join(info.devices))
        log.info("stage connected: %d devices", len(info.devices))
        self._apply_focus_cap()
        self._apply_reach()
        if info.homed:
            log.info("homed at connect: %s - a power cycle clears the "
                     "reference position, and positions reported before "
                     "homing are not real", ", ".join(info.homed))
        # connect() may have discovered the HL04 at a NEW address after the
        # configured one went stale (DHCP/link-local drift); keep the box and
        # the saved config in step with where it actually answered.
        healed = getattr(self.scope, "hl04_host", None)
        shown = self.hl04_edit.currentText().strip().split()[0]             if self.hl04_edit.currentText().strip() else ""
        if healed and shown and healed != shown:
            self.hl04_edit.setEditText(healed)
            log.info("HL04 address updated to %s (was %s)", healed, shown)
            self._save_soon()
        self.chip_af.set_state(info.autofocus, "ready" if info.autofocus else "unavailable",
                               warn=not info.autofocus)
        # Seed the Objective box from the HL04 only when the user has not
        # already told us otherwise: it reports objective 1's configured
        # magnification, which is a decent first guess and a bad override -
        # it cannot tell which of a 5x/10x/20x set is fitted.
        if info.magnification and not self._objective_edited:
            if abs(self.obj_mag.value() - info.magnification) > 0.01:
                log.info("objective magnification %.2fx read from the HL04",
                         info.magnification)
            changed = abs(self.obj_mag.value() - info.magnification) > 0.01
            self.obj_mag.blockSignals(True)
            try:
                self.obj_mag.setValue(float(info.magnification))
            finally:
                self.obj_mag.blockSignals(False)
            # Signals were blocked so this does not count as the user's
            # edit - but the calibrations, lamp profile, dark and the status
            # panel must still follow the objective now in force.
            if changed:
                self._objective_changed(self.obj_mag.value())
        elif self._objective_edited:
            # Set while disconnected (or restored from config): the device is
            # the one that is out of date, so push rather than pull.
            self._sync_objective_to_hl04(announce=False)

        current = self.scope.current_filter()
        # Position 0 is not a filter: it is what the turret reports before it
        # has homed, or when its position is unknown. Adopting it would send
        # every channel to a slot that does not exist and image through
        # whatever cube happens to be in the beam.
        if current is not None and current < 1:
            log.warning("turret reports position %d - it has not homed; using "
                        "filter %d and moving there on the first channel",
                        current, MULTIBAND_FILTER)
            current = None

        # The SAVED position wins over whatever the turret happens to report.
        #
        # _restore_settings() runs in the constructor and _startup_connect 250
        # ms later, so adopting `current` here quietly overwrote the position
        # the user had configured. On 2026-08-21 that cost an afternoon: the
        # cube lives in slot 5, the turret came up reading 1, every session
        # logged "turret at filter 1 - applied to every channel", and Auto
        # focus then swept ten heights through the wrong cube and reported
        # "nothing to focus on in this field" at every one. The user moved the
        # turret back to 5 by hand after each restart.
        #
        # Where the turret sits at connect is a starting state, not a
        # preference. If it disagrees with the configuration, move it.
        configured = self._configured_filter()
        chosen = configured or current or MULTIBAND_FILTER
        if info.leds:
            self._populate_channels(info.leds, chosen)
            log.info("channels read from hardware: %s",
                     "; ".join(led.describe() for led in info.leds))
            if configured and current is not None and current != configured:
                log.warning("turret is at position %d but the saved configuration "
                            "uses %d - moving it there", current, configured)
                self._run_async(self._change_filter, self._filter_done, int(configured))
            elif current is not None:
                log.info("turret at filter %d - applied to every channel", current)
            inactive = [led for led in info.leds if not led.active]
            if inactive:
                self._warn(
                    "Inactive LED channels",
                    "These channels will emit nothing:\n\n"
                    + "\n".join(f"  LED {led.channel} ({led.label} nm)" for led in inactive)
                    + "\n\nA lamp was changed and the controller has not accepted it "
                      "yet (fault FZ, Peripheral Inactive). Activate the channel in "
                      "Zaber Launcher, then reconnect here.",
                )
        elif current is not None:
            self._set_filter_column(current)

        self._set_connected(True)
        self._update_summary()

    def _disconnect_scope(self) -> None:
        self._all_leds_off()
        if self.scope is not None:
            try:
                self.scope.close()
            except Exception as exc:  # noqa: BLE001
                log.warning("closing stage failed: %s", exc)
        self.scope = None
        self.lbl_devices.setText("Not connected.")
        self._set_connected(False)

    def _disconnect(self) -> None:
        """Full teardown, used on close."""
        self._stop_live()
        self._disconnect_scope()
        self._close_camera()

    # ------------------------------------------------------------------ camera

    def _startup_connect(self, camera: bool = True, stage: bool = True) -> None:
        """Bring the instrument up at launch, reporting each step as it goes.

        The connections are synchronous (a Spinnaker open, a serial and a
        TCP connect), so the popup is repainted between steps; everything it
        says is also in the log.
        """
        steps = (2 if camera else 0) + (1 if stage else 0)
        dlg = QProgressDialog("Starting FathomScan...", "", 0, max(1, steps), self)
        dlg.setWindowTitle("FathomScan")
        dlg.setCancelButton(None)
        dlg.setWindowModality(Qt.NonModal)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.setMinimumWidth(460)
        dlg.setValue(0)
        dlg.show()
        self._startup_dialog = dlg
        self._startup_notes: list[str] = []
        # Detected here rather than on first use, so the log says what the
        # registration and the display processing will run on BEFORE a scan
        # starts, not in the middle of one.
        self._startup_notes.append(accel.describe())

        def say(text: str, value: Optional[int] = None) -> None:
            if value is not None:
                dlg.setValue(value)
            dlg.setLabelText(text)
            QApplication.processEvents()

        done = 0
        try:
            if camera:
                say("Looking for cameras...")
                self._rescan_cameras(background=True)
                if self.cam_combo.count() == 0 and not pyspin_setup.pyspin_installed():
                    self.lbl_camera.setText(NO_PYSPIN_TEXT)
                    self.chip_camera.set_state(False, "no PySpin", warn=True)
                    log.warning("PySpin is not installed: no camera can be used")
                    self._startup_notes.append("Camera: PySpin not installed")
                    done += 2
                    say("PySpin is not installed, so the camera cannot be used.", done)
                elif self.cam_combo.count() == 0:
                    self.lbl_camera.setText("No camera found. Check the USB connection, then Rescan.")
                    self.chip_camera.set_state(False, "none found", warn=True)
                    log.warning("no camera found at startup")
                    self._startup_notes.append("Camera: none found")
                    done += 2
                    say("No camera found.", done)
                else:
                    say(f"Opening {self.cam_combo.currentText()}...")
                    self._open_camera(announce=True)
                    done += 1
                    if self.camera is not None:
                        self._startup_notes.append(f"Camera: {self.camera.info.model}")
                        say("Starting the live preview...", done)
                        self._start_live(announce=False)
                    else:
                        self._startup_notes.append(f"Camera: {self.lbl_camera.text()}")
                    done += 1
                    say("Camera ready." if self.camera is not None else "Camera did not open.", done)
            if stage:
                say(f"Connecting the stage on {self.port_edit.currentText().strip()} "
                    f"and the HL04 autofocus at {self.hl04_edit.currentText().strip()}...")
                self._auto_connect_stage()
                done += 1
                if self.scope is not None:
                    n = len(self.scope.info.devices)
                    af = "autofocus ready" if self.scope.info.autofocus else "no autofocus"
                    self._startup_notes.append(f"Stage: {n} device(s), {af}")
                else:
                    self._startup_notes.append(f"Stage: {self.lbl_devices.text().splitlines()[0]}")
                say("Stage ready." if self.scope is not None else "Stage did not connect.", done)
            say("Ready.  " + "   ".join(self._startup_notes), max(1, steps))
        except Exception as exc:  # noqa: BLE001
            log.error("startup: %s", exc)
            say(f"Startup problem: {exc}", max(1, steps))
        # Leave the summary up long enough to read, then get out of the way.
        QTimer.singleShot(2500, self._close_startup_dialog)

    def _close_startup_dialog(self) -> None:
        dlg, self._startup_dialog = self._startup_dialog, None
        if dlg is not None:
            dlg.close()
            dlg.deleteLater()
        QTimer.singleShot(2000, self._idle_warm_up)

    # How long the idle warm-up waits for a scan (or anything holding the stage) to finish before trying again.
    WARM_RETRY_MS = 30_000

    def _idle_busy(self) -> bool:
        return (self.scan is not None or self.jog is not None or bool(self._tasks)
                or getattr(self, "_startup_dialog", None) is not None)

    def _idle_warm_up(self) -> None:
        """Once the window is up and nothing is scanning: what the first atlas registration and 3-D brain
        would otherwise load on the user's time, loaded now - the atlas's compiled loops, DEPTH and its
        network runtime, the atlas windows' code (a thread of their own), then the 3-D view's graphics engine
        (the window's thread, 0.2-0.5 s). Never during a scan: busy threads lengthen the focus sweeps' lamp
        pulses (see main())."""
        if getattr(self, "_warm_state", None) is not None:
            return
        if self._idle_busy():
            QTimer.singleShot(self.WARM_RETRY_MS, self._idle_warm_up)
            return
        self._warm_state = "loading"

        def work():
            t0 = time.monotonic()
            try:
                from . import atlas as A                             # noqa: PLC0415
                A.warm_kernels()
                from . import atlas3d, atlaswindow                   # noqa: F401,PLC0415
                # and what the first landmark warp and the first snap load (1.2 s, 2026-10-18)
                import scipy.interpolate                             # noqa: F401,PLC0415
                import scipy.signal                                  # noqa: F401,PLC0415
            except Exception as exc:  # noqa: BLE001
                log.debug("warm-up: atlas: %s", exc)
            try:
                import depth_registration                            # noqa: F401,PLC0415
                import onnxruntime                                   # noqa: F401,PLC0415
            except Exception:  # noqa: BLE001 - DEPTH is optional
                pass
            log.debug("warm-up: atlas code loaded in %.1f s", time.monotonic() - t0)
        self._warm_thread = threading.Thread(target=work, name="warm-atlas", daemon=True)
        self._warm_thread.start()
        QTimer.singleShot(500, self._warm_graphics)

    def _warm_graphics(self) -> None:
        if self._warm_thread.is_alive():
            QTimer.singleShot(500, self._warm_graphics)
            return
        if self._idle_busy():
            QTimer.singleShot(self.WARM_RETRY_MS, self._warm_graphics)
            return
        self._warm_3d_view()
        self._warm_state = "done"

    def _warm_3d_view(self) -> None:
        """One 3-D view, held hidden in a container of the window's to the end: Qt Graphs' engine started now,
        so the explorer's own opens in a fraction of the time. (A 3-D view of its own as a window, never shown,
        crashes Python when it goes - inside a widget, as the explorer holds it, it does not.) Once."""
        if getattr(self, "_warm_box", None) is not None:
            return
        try:
            from .atlas3d import Brain3DView                         # noqa: PLC0415
            box = QWidget(self)
            QVBoxLayout(box).addWidget(Brain3DView())
            box.hide()
            self._warm_box = box
        except Exception as exc:  # noqa: BLE001
            log.debug("warm-up: 3-D view: %s", exc)

    def _auto_connect_camera(self) -> None:
        self._rescan_cameras()
        if self.cam_combo.count() == 0 and not pyspin_setup.pyspin_installed():
            self.lbl_camera.setText(NO_PYSPIN_TEXT)
            self.chip_camera.set_state(False, "no PySpin", warn=True)
            log.warning("PySpin is not installed: no camera can be used")
            return
        if self.cam_combo.count() == 0:
            self.lbl_camera.setText("No camera found. Check the USB connection, then Rescan.")
            self.chip_camera.set_state(False, "none found", warn=True)
            log.warning("no camera found at startup")
            return
        self._open_camera(announce=True)
        # Straight into the preview, so the window is showing the specimen as
        # soon as an LED is switched on rather than waiting to be told.
        if self.camera is not None:
            self._start_live(announce=False)

    def _open_camera(self, announce: bool = False) -> None:
        if self.camera is not None:
            return
        try:
            self.camera = Camera(serial=self.cam_combo.currentData())
            info = self.camera.open()
        except Exception as exc:  # noqa: BLE001
            self.camera = None
            if not pyspin_setup.pyspin_installed():
                self.lbl_camera.setText(NO_PYSPIN_TEXT)
                self.chip_camera.set_state(False, "no PySpin", warn=True)
                if announce:
                    log.warning("camera did not open: %s", exc)
                else:
                    self._install_pyspin("PySpin is not installed, so the camera cannot be used.")
                return
            self.lbl_camera.setText(str(exc))
            self.chip_camera.set_state(False, "unavailable", warn=True)
            if announce:
                log.warning("camera did not open: %s", exc)
            else:
                self._warn("Camera", str(exc))
            return
        self.lbl_camera.setText(f"{info.model}  SN {info.serial}  -  {info.width} x {info.height}")
        self.chip_camera.set_state(True, f"{info.model.split()[-1]}")
        if info.sensor_px_um:
            self.sensor_px.setValue(info.sensor_px_um)
        self._set_camera_connected(True)
        self._refresh_fov_check()
        log.info("camera connected: %s SN %s (%dx%d)",
                 info.model, info.serial, info.width, info.height)
        self._apply_camera_reverse(opening=True)

    def _apply_camera_reverse(self, opening: bool = False) -> None:
        """Push the orientation boxes to the camera, and say what changed.

        At open this is what restores an orientation a power cycle dropped;
        on a toggle it is the user changing it deliberately - which moves the
        image under a stitch layout calibrated for the old one, so say so.
        """
        if self.camera is None:
            return
        want = (self.chk_rev_x.isChecked(), self.chk_rev_y.isChecked())
        try:
            before = self.camera.reverse()
            got = self.camera.set_reverse(*want)
        except Exception as exc:  # noqa: BLE001
            log.warning("could not set the camera orientation: %s", exc)
            return
        if got != want:
            log.warning("the camera would not take the orientation "
                        "(asked reverse X %s / Y %s, it reports %s / %s)",
                        *want, *got)
        elif before != got:
            log.info("camera orientation: reverse X %s, reverse Y %s%s",
                     got[0], got[1],
                     " - restored from the settings; the camera itself had "
                     "come up as X %s / Y %s" % before if opening else "")
            if not opening:
                log.warning("the image has moved under the stitch layout - "
                            "re-run Check geometry before the next scan")
        self._save_soon()

    def _close_camera(self) -> None:
        self._stop_live()
        if self.camera is not None:
            try:
                self.camera.close()
            except Exception as exc:  # noqa: BLE001
                log.warning("closing camera failed: %s", exc)
        self.camera = None
        self.lbl_camera.setText("Camera disconnected.")
        self._set_camera_connected(False)

    def _toggle_camera(self) -> None:
        if self.camera is None:
            self._open_camera()
        else:
            self._close_camera()

    def _rescan_cameras(self, background: bool = False) -> None:
        """List the cameras into the box. `background`: the search (3 s on the microscope PC, the USB bus
        enumerated) on a thread of its own while the window keeps drawing - at startup, under its progress
        window, before anything else touches the camera."""
        self.cam_combo.clear()
        try:
            if background:
                got: dict = {}

                def find():
                    try:
                        got["cams"] = list_cameras()
                    except Exception as exc:  # noqa: BLE001
                        got["error"] = exc
                t = threading.Thread(target=find, name="camera-search", daemon=True)
                t.start()
                while t.is_alive():
                    QApplication.processEvents()
                    t.join(0.02)
                if "error" in got:
                    raise got["error"]
                cams = got.get("cams", [])
            else:
                cams = list_cameras()
            for model, serial in cams:
                self.cam_combo.addItem(f"{model} ({serial})", serial)
        except Exception as exc:  # noqa: BLE001
            log.warning("camera scan failed: %s", exc)

    def _live_buttons(self) -> list:
        """Both preview toggles: the one in the Camera box and the one above the
        image. The second is rebuilt with the illumination bar, so it is looked
        up rather than held."""
        return [b for b in (getattr(self, "btn_live", None),
                            getattr(self, "btn_live_top", None)) if b is not None]

    def _sync_live_buttons(self, running: Optional[bool] = None) -> None:
        """Show one state on both buttons, without re-emitting clicked."""
        if running is None:
            running = self.live is not None
        for btn in self._live_buttons():
            btn.blockSignals(True)
            btn.setChecked(running)
            btn.setText("Stop live" if running else "Start live")
            btn.blockSignals(False)
            btn.setEnabled(self.camera is not None)
        # Capture follows the preview: there is only a frame to keep while
        # the worker is running, so an enabled button that can only warn
        # would be a button that lies about what it does.
        capture = getattr(self, "btn_capture", None)
        if capture is not None:
            capture.setEnabled(self.camera is not None and bool(running))

    def _capture_dir(self) -> Path:
        return Path(self.out_dir.text()) / "captures"

    def _capture_frame(self) -> None:
        """Keep the frame the preview is showing.

        Saves the FULL-resolution 16-bit frame the live worker last grabbed,
        not the 8-bit preview on screen - the preview is downscaled for the
        display and would be useless as data. Written the same way a scan
        writes a tile (tifffile, the record as the description, the pixel
        size as the TIFF resolution) so a capture opens in Fiji with a scale
        bar like every other image this app produces.

        No camera grab of its own: it takes what the preview already has, so
        pressing it can never collide with the live thread or a scan for
        access to the camera - two threads in PySpin at once crashes the
        process natively (see LiveWorker).
        """
        worker = self.live
        frame = getattr(worker, "last_full", None) if worker is not None else None
        if frame is None:
            self._warn("Capture",
                       "There is no frame to save yet.\n\n"
                       "Start the live preview and wait for an image to "
                       "appear, then press Capture.")
            return
        # The quiet reader: a half-filled channel table is a reason to record
        # the lamp as unknown, not to refuse to save the picture.
        lit = [spec for spec, btn in zip(self._read_channels_quiet(),
                                         getattr(self, "_led_buttons", []))
               if btn.isChecked()]
        channel = lit[0].name if lit else "none"
        stamp = time.strftime("%Y%m%d_%H%M%S")
        folder = self._capture_dir()
        path = folder / f"capture_{stamp}_ch{channel}.tif"
        record = {
            "captured_at": stamp,
            "channel": channel,
            "objective": self._objective_tag(),
            "binning": self.image_binning(),
            "exposure_us": (lit[0].exposure_us if lit else None),
            "intensity": (lit[0].intensity if lit else None),
            "filter_position": self.filter_combo.currentData(),
            "shape": [int(frame.shape[1]), int(frame.shape[0])],
        }
        try:
            x, y, z = self.last_position or (None, None, None)
            record["stage_um"] = [x, y, z]
        except Exception:  # noqa: BLE001
            pass
        try:
            import tifffile                            # noqa: PLC0415

            folder.mkdir(parents=True, exist_ok=True)
            um_px = self._preview_um_per_px(frame.shape[1])
            tifffile.imwrite(
                str(path), frame,
                description=json.dumps(record),
                resolution=(1.0 / um_px, 1.0 / um_px),
                metadata={"unit": "um", "axes": "YX"},
            )
        except Exception as exc:  # noqa: BLE001
            log.exception("could not save the capture")
            self._warn("Capture", f"Could not save the image:\n\n{exc}")
            return
        log.info("captured %d x %d frame to %s (%s nm, %.4f um/px)",
                 frame.shape[1], frame.shape[0], path, channel, um_px)
        self.statusBar().showMessage(f"Saved {path}")

    def _toggle_live(self, checked: bool) -> None:
        """Either button; `clicked` carries the state it was toggled into."""
        self._start_live() if checked else self._stop_live()

    def _start_live(self, announce: bool = True) -> None:
        """Start the preview. `announce` off reports failures to the log only,
        so the automatic start at launch cannot open a dialog over the window."""
        if self.camera is None:
            if announce:
                self._warn("Camera", "No camera is connected.")
            self._sync_live_buttons(False)
            return
        def bring_up():
            # The preview opens at the first enabled channel's exposure,
            # which is what pressing its lamp would give anyway. There used to
            # be a separate box here, but nothing set in it survived: a lamp
            # press loads that channel's row into the camera, and a scan
            # applies spec.exposure_us per field regardless.
            lit = [c for c in self._read_channels() if c.enabled]
            self.camera.configure(
                exposure_us=lit[0].exposure_us if lit else 300_000.0,
                gain_db=lit[0].gain_db if lit else 0.0,
                pixel_format=self.fmt_combo.currentText(),
                trigger="free",
            )
            # Binned as the scan's images will be (the Binning choice), so that the preview shows what a scan
            # records: unbinned, a channel's frame held a quarter of the binned one's light - 473 at 500 ms looked
            # fine live and clipped half the scan (2026-10-21). configure() has just put the sensor back to full.
            binning = self.image_binning()
            if binning > 1 and hasattr(self.camera, "set_binning"):
                self.camera.set_binning(binning)
            self.camera.start()

        try:
            bring_up()
        except CameraError as exc:
            # One self-heal before surrendering: an aborted scan can leave
            # the sensor binned / the stream half-torn-down, and the user's
            # next act is exactly this button (2026-08-21 23:38, "cannot use
            # live view after abort"). Force a known state and retry once.
            log.warning("live preview did not start (%s) - resetting the "
                        "camera state and retrying once", exc)
            try:
                self.camera.stop()
            except Exception:  # noqa: BLE001
                pass
            try:
                self.camera.set_binning(1)
            except Exception as exc2:  # noqa: BLE001
                log.warning("binning reset failed: %s", exc2)
            try:
                bring_up()
            except CameraError as exc3:
                if announce:
                    self._warn("Camera", str(exc3))
                else:
                    log.warning("live preview did not start: %s", exc3)
                self._sync_live_buttons(False)
                return
        self.live = LiveWorker(self.camera)
        self.live.frame_ready.connect(self._show_frame)
        self.live.failed.connect(lambda m: log.warning("live: %s", m))
        self.live.start()
        self._sync_live_buttons(True)
        # Asking for the preview means wanting to see it, not the last mosaic.
        self._set_view_mode("live")

    def _stop_live(self) -> bool:
        """Stop the preview. Returns False if the worker refused to finish.

        The reference is only released once the thread has actually ended -
        dropping a live QThread makes Qt abort the process, and a preview still
        grabbing while the scan reconfigures the camera crashes PySpin.
        """
        stopped = True
        if self.live is not None:
            self.live.stop()
            if not self.live.wait(5000):
                log.error("live preview thread did not stop - leaving it alone")
                stopped = False
            else:
                self.live = None
        if self.camera is not None:
            try:
                self.camera.stop()
            except Exception as exc:  # noqa: BLE001
                log.warning("camera stop: %s", exc)
        self._sync_live_buttons(False)
        return stopped

    def _preview_um_per_px(self, width_px: int) -> Optional[float]:
        """Micrometers per pixel of a camera preview `width_px` across.

        The preview is a decimated copy of the frame, so the field of view
        divided by the width of what is actually drawn is the honest scale.
        """
        fov = self.fov_x.value()
        if fov <= 0 or width_px <= 0:
            return None
        return (fov * self._fov_scale) / float(width_px)

    def _show_frame(self, small: np.ndarray, stats: str) -> None:
        """Draw an already-prepared preview. Deliberately cheap - the heavy
        conversion happens on the acquisition thread."""
        # Kept so switching to the Live view mid-scan has something to show:
        # the camera is busy acquiring, so no new preview would arrive until
        # the next field.
        self._last_frame = (small, stats)
        self._update_live_fov()                                 # (the objective or binning may have changed)
        # The statistics stay useful whichever view is showing, but the mosaic
        # must not be overpainted by a stray preview frame.
        if self._view_mode == "live":
            h, w = small.shape[:2]
            if small.ndim == 3:                                 # saturated pixels marked (prepare_preview)
                image = QImage(small.data, w, h, 3 * w, QImage.Format_RGB888)
            else:
                image = QImage(small.data, w, h, w, QImage.Format_Grayscale8)
            # The view scales it, so no pre-scaling here - that would throw away
            # the resolution the zoom exists to show.
            self.view.set_um_per_px(self._preview_um_per_px(w))
            self.view.setPixmap(QPixmap.fromImage(image))
        self.lbl_stats.setText(stats)
        if self.live is not None:
            self.live.frame_consumed()

    # ------------------------------------------------------------------- stage

    def _refresh_position(self) -> None:
        # Skip while a worker owns the connection, so the readout never competes
        # with motion for the serial link.
        if self.scope is None or self.scan is not None or self.jog is not None or self._tasks:
            return
        # Reading all three axes costs ~48 ms of blocking serial I/O, so do not
        # pay it when nobody can see the result.
        stage = self.sections.get("stage")
        if stage is not None and not stage.is_expanded():
            return
        try:
            x, y, z = self.scope.position_um()
            self.lbl_pos.setText(f"X {x:10.2f}    Y {y:10.2f}    Z {z:9.2f}   um")
        except Exception:  # noqa: BLE001
            return
        # Remembered so a new session can return to where the last one was
        # working. Saved lazily; nothing moves on its own.
        moved = (self.last_position is None
                 or max(abs(a - b) for a, b in zip(self.last_position, (x, y, z))) > 5.0)
        self.last_position = (x, y, z)
        if moved:
            self.btn_goto_saved.setEnabled(True)
            self._save_soon()


    def _jog(self, sx: int, sy: int, sz: int) -> None:
        """Queue a jog. Clicks made while the stage is still settling accumulate
        into the next move rather than being dropped or rejected as BUSY."""
        if self.scope is None:
            return
        step_xy = self.step_spin.value()
        step_z = self.step_z_spin.value()
        self._pending_jog[0] += sx * step_xy
        self._pending_jog[1] += sy * step_xy
        self._pending_jog[2] += sz * step_z
        self._start_pending_jog()

    def _start_pending_jog(self) -> None:
        if self.jog is not None or self.scope is None or self.scan is not None:
            return
        dx, dy, dz = self._pending_jog
        if not (dx or dy or dz):
            return
        self._pending_jog = [0.0, 0.0, 0.0]
        self.jog = JogWorker(self.scope, dx, dy, dz)
        self.jog.done.connect(self._jog_done)
        self.jog.start()

    def _jog_done(self, error: str) -> None:
        # done is emitted from inside run(), so the thread may not have exited.
        # Dropping the last reference to a running QThread aborts the process.
        worker, self.jog = self.jog, None
        if worker is not None:
            worker.wait(2000)
        if error:
            log.warning("jog: %s", error)
        self._refresh_position()
        self._start_pending_jog()

    def _emergency_stop(self) -> None:
        if self.scan is not None:
            self.scan.abort()
        self._pending_jog = [0.0, 0.0, 0.0]
        if self.scope is not None:
            self.scope.stop()
            self.scope.all_leds_off()
        self._release_led_buttons()
        log.warning("STOP pressed")

    def _refresh_af_label(self) -> None:
        limits = self.scope.autofocus_limits() if self.scope is not None else None
        if limits is None:
            self.lbl_af.setText("Autofocus band: unknown")
            return
        try:
            here = self.scope.position_um()[2]
        except Exception:  # noqa: BLE001
            here = float("nan")
        inside = limits[0] <= here <= limits[1]
        centre = (limits[0] + limits[1]) / 2.0
        lo, hi = self.scope.info.focus_limits_um
        text = (f"AF reference ~{centre:.0f} um, band {limits[0]:.0f} - {limits[1]:.0f} um. "
                f"Focus now {here:.0f} um")
        text += "." if inside else " - OUTSIDE the band, set the reference."

        # A band pressed against the end of travel has nowhere to track, which
        # is how earlier scans jammed.
        cramped = False
        if hi > lo:
            headroom = min(limits[0] - lo, hi - limits[1])
            text += f"  Headroom to the ends of travel: {headroom:.0f} um."
            if headroom < 50.0:
                cramped = True
                text += "  The band is against the end of travel - move focus " \
                        "away from the limit and set the reference again."
        self.lbl_af.setText(text)
        self.lbl_af.setStyleSheet(
            "" if (inside and not cramped) else f"color:{WARN_COLOR}; font-weight:600;")

    def _offset_changed(self, value: float) -> None:
        if self.scope is not None:
            self.scope.autofocus_offset_um = value
            log.info("focus offset set to %+.1f um", value)
        self._refresh_offset_label()

    def _refresh_offset_label(self) -> None:
        offset = self.offset_spin.value()   # the control is the source of truth
        if offset:
            self.lbl_af_offset.setText(
                f"Autofocus targets the reference plane {offset:+.1f} um.")
        else:
            self.lbl_af_offset.setText(
                "Autofocus targets the reference plane exactly.")
        self.lbl_af_offset.setStyleSheet("")

    def _scan_sensor_range(self) -> None:
        if not self._lens_ready("Scan the sensor's range"):
            return
        if self.scope is None:
            return
        if QMessageBox.question(
            self, "Where does the sensor see glass?",
            "Focus will step through a +/-150 um window around its present "
            "height, checking at each step whether the HL04 detects a surface.\n\n"
            "It takes about half a minute and focus is returned to where it "
            "started.\n\nProceed?",
        ) != QMessageBox.Yes:
            return
        log.info("--- sensor range scan ---")
        self._busy(True)
        self._run_async(self.scope.sensor_range_scan, self._diag_done)

    def _diagnose_autofocus(self) -> None:
        if not self._lens_ready('Autofocus diagnosis'):
            return
        if self.scope is None:
            return
        if QMessageBox.question(
            self, "Diagnose autofocus",
            "This runs autofocus about a dozen times and moves the stage a "
            "little sideways and back, to find out why it misbehaves.\n\n"
            "It takes roughly a minute and returns the stage to where it "
            "started. Focus on your specimen first.\n\nProceed?",
        ) != QMessageBox.Yes:
            return
        log.info("--- autofocus diagnostic ---")
        self._busy(True)
        self._run_async(self.scope.autofocus_diagnose, self._diag_done)

    def _diag_done(self, error: str, result: object) -> None:
        self._busy(False)
        if error:
            log.error("diagnostic failed: %s", error)
            self._warn("Diagnose autofocus", error)
        elif isinstance(result, list):
            for line in result:
                log.info("%s", line)
            log.info("--- end of diagnostic ---")
        self._refresh_position()
        self._refresh_af_label()

    def _add_focus_point(self) -> None:
        if self.scope is None:
            return
        x, y, z = self.scope.position_um()
        self._focus_points.append((x, y, z))
        log.info("focus point %d added at (%.1f, %.1f, %.1f) um",
                 len(self._focus_points), x, y, z)
        self._refit_focus_plane()

    def _clear_focus_points(self) -> None:
        self._focus_points = []
        self._focus_plane = None
        self.chk_use_plane.setChecked(False)
        self._refit_focus_plane()

    def _refit_focus_plane(self) -> None:
        n = len(self._focus_points)
        if n < 3:
            self._focus_plane = None
            self.lbl_focus_map.setText(
                f"Focus map: {n} point(s) - need 3, spread across the region."
            )
            self.lbl_focus_map.setStyleSheet("")
            return
        try:
            plane = fit_plane(self._focus_points)
        except ValueError as exc:
            self._focus_plane = None
            self.lbl_focus_map.setText(f"Focus map: {exc}")
            self.lbl_focus_map.setStyleSheet(f"color:{WARN_COLOR}; font-weight:600;")
            return
        self._focus_plane = plane
        # A slide should be flat to a few micrometers; a big residual means a
        # point was focused on something else.
        suspect = plane.residual_um > 25.0
        self.lbl_focus_map.setText(f"Focus map: {plane.describe()}"
                                   + ("  - check your points" if suspect else ""))
        self.lbl_focus_map.setStyleSheet(
            f"color:{WARN_COLOR}; font-weight:600;" if suspect else "")

    def _toggle_laser(self) -> None:
        if self.scope is None:
            self.btn_laser.setChecked(False)
            return
        wanted = self.btn_laser.isChecked()
        self.scope.enable_laser(wanted)
        actual = self.scope.laser_on()
        self.btn_laser.setChecked(actual)
        log.info("autofocus laser %s", "ON" if actual else "off")

    def _refresh_laser_button(self) -> None:
        if self.scope is None:
            return
        state = self.scope.laser_on()
        if state != self.btn_laser.isChecked():
            self.btn_laser.blockSignals(True)
            self.btn_laser.setChecked(state)
            self.btn_laser.blockSignals(False)

    def _hold_beam_for_glass(self, anchor_z: Optional[float] = None):
        """Find the glass with the beam held on for that phase ONLY.

        The laser has to be on to lock, and holding it across the several
        laser calls inside saves the on/settle/off cycle each would run for
        itself (the 09:22 log shows FIVE in one press). But it must be OFF
        again the moment the image sweeps begin: the HL04 beam shows in the
        camera as a bright ringed spot on the optical axis, and the spot is
        sharpest at the GLASS - so a sweep scoring it measures the laser's
        focus, not the specimen's.

        That is what an earlier whole-press hold did, and it is the best
        explanation for the run of "slightly out of focus" results:
        2026-08-23 17:46, the sweep peaked 105 um above tissue that the same
        instrument's own SCAN - which sweeps with the beam off - focused at
        21791-21804 minutes earlier, and by a decisive 2.1x. The scans were
        never affected because they turn the beam off after seeding.
        """
        held = False
        try:
            if not self.scope.laser_on():
                self.scope.enable_laser(True)
                time.sleep(0.25)
                held = True
        except Exception as exc:  # noqa: BLE001
            log.debug("could not hold the AF laser: %s", exc)
        try:
            return self._do_go_to_glass(anchor_z)
        finally:
            if held:
                try:
                    self.scope.enable_laser(False)
                except Exception as exc:  # noqa: BLE001
                    log.warning("could not release the AF laser: %s", exc)

    def _do_go_to_glass(self, anchor_z: Optional[float] = None):
        """Worker: lock the glass, starting the lock BELOW the surface wanted.

        The stack offers two reflections ~1.26 mm apart and the specimen sits
        just above the lower one, so which the servo grabs depends on where
        the lock starts. `anchor_z` - the verified plane when there is one -
        says which surface is meant; without it the last good lock does. The
        band ladder remains the fallback.
        """
        scope = self.scope
        start = scope.position_um()[2]
        approach = getattr(scope, "lock_from_below", None)
        if approach is not None:
            ok, detail = approach(anchor_z=anchor_z)
            if ok:
                return (ok, detail, start, scope.position_um()[2], False)
            log.info("approach-from-below did not lock (%s) - trying the band "
                     "ladder", detail)
        limits = scope.autofocus_limits()
        moved_into_band = False
        if limits and not (limits[0] <= start <= limits[1]):
            # Outside the band the loop cannot even be asked - it faults at
            # once. Step into the middle of it first; that is also the best
            # guess at where the glass is, since the band was placed around it.
            centre = 0.5 * (limits[0] + limits[1])
            scope.move_focus(centre)
            moved_into_band = True
        ok, detail = scope.autofocus_once(timeout_ms=20_000, scan=True)
        if not ok:
            # The last resort the per-field path also uses: walk the whole band
            # reading the sensor, then lock from wherever it saw glass.
            found = scope.find_surface()
            if found is not None:
                ok, detail = scope.autofocus_once(timeout_ms=20_000, scan=True)
        return (ok, detail, start, scope.position_um()[2], moved_into_band)

    def _set_reference_here(self) -> None:
        """Declare the current height in focus and center the band on it.

        Deliberately does NOT consult the laser first. That is the point: Auto
        focus anchors on the laser lock, so a reference taught at the wrong
        plane re-teaches itself on every press. The user's eye is the only
        input outside that loop.
        """
        if self.scope is None:
            self._warn("Not ready", "Connect the stage first.")
            return
        try:
            z = self.scope.position_um()[2]
        except Exception as exc:  # noqa: BLE001
            self._warn("Autofocus reference", str(exc))
            return
        if QMessageBox.question(
                self, "Set autofocus reference",
                f"Declare the current height, {z:.1f} um, to be in focus?\n\n"
                f"Check the live view is sharp on the SPECIMEN first - this "
                f"replaces the stored reference, and every later autofocus "
                f"drives to whatever plane it names.",
                QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
            return
        try:
            detail = self.scope.set_autofocus_reference(self.band_spin.value())
        except Exception as exc:  # noqa: BLE001
            log.error("could not set the autofocus reference: %s", exc)
            self._warn("Autofocus reference", str(exc))
            return
        log.info("autofocus reference set BY HAND at %.1f um: %s", z, detail)
        self._note_af_reference()
        self.statusBar().showMessage(f"Autofocus reference set at {z:.1f} um.")
        self._refresh_af_label()

    def _abandon_focus_restore(self) -> None:
        """Drop the armed restore when a focus never starts.

        Otherwise the note survives to the NEXT focus and switches on a lamp
        the user has since turned off.
        """
        self._af_ref_restore = None

    def _restore_after_focus(self) -> None:
        """Put the preview and the lamp back the way they were.

        Focusing borrows the camera and the lamps; leaving them off afterwards
        means the next thing anyone does is switch them on again by hand.
        """
        state, self._af_ref_restore = getattr(self, "_af_ref_restore", None), None
        if not state:
            return
        if state.get("live") and self.camera is not None and self.live is None:
            self._start_live(announce=False)
        led = state.get("led")
        if led is not None and led < len(self._led_buttons) and self.scope is not None:
            self._led_buttons[led].setChecked(True)
            self._hold_led(led, True)
            log.info("lamp restored - it was on when focusing started")
        elif state.get("live"):
            # Worth saying: focusing pulses a lamp and leaves everything dark,
            # so a live view that comes back unlit looks like a fault. It is
            # not - no lamp was being held when the button was pressed.
            log.info("no lamp was being held when focusing started, so none "
                     "was switched back on")

    def _fine_focus_params(self) -> dict:
        """Snapshot everything the sweep needs, on the GUI thread.

        The sweep runs on a worker, and reading widgets from another thread is
        undefined behavior - this application has already lost a scan to
        cross-thread Qt access. Plain values cross the boundary instead.
        """
        travel = self.scope.info.focus_limits_um if self.scope is not None else None
        focus_spec = self._focus_channel_spec()
        return {
            "exposure_us": self.fine_exp.value(),
            "gain_db": focus_spec.gain_db if focus_spec is not None else 0.0,
            "pixel_format": self.fmt_combo.currentText(),
            "span_um": self.fine_span.value(),
            "steps": self.fine_steps.value(),
            "min_contrast": 1.15,
            # the empty-field test averaged as a scan's is at this objective (2 at 10x, 4 at 20x)
            "specimen_bin": specimen_bin_for(self.obj_mag.value()),
            "settle_s": self.settle_spin.value() / 1000.0,
            "limits": travel if travel and travel[1] > travel[0] else None,
        }

    def _focus_channel_spec(self) -> Optional[ChannelSpec]:
        """The channel to focus on: the chosen one, else the first enabled."""
        enabled = [c for c in self._read_channels() if c.enabled]
        if not enabled:
            return None
        name = self.fine_channel.currentText()
        return next((c for c in enabled if c.name == name), enabled[0])

    def _auto_focus_now(self) -> None:
        """Find the glass, then the specimen under it, and store the reference.

        One press instead of three: the laser cannot see the specimen and the
        image sweep cannot find the glass, so each was a separate button and
        the reference had to be remembered by hand. The sequence is always the
        same, so the application can do it.
        """
        if not self._lens_ready('Auto focus'):
            return
        if self.scope is None:
            self._warn("Not ready", "Connect the stage first.")
            return
        spec = self._focus_channel_spec() if self.camera is not None else None
        self._af_ref_restore = {
            "live": self.live is not None,
            "led": next((i for i, b in enumerate(self._led_buttons) if b.isChecked()), None),
        }
        if spec is not None:
            if not self._stop_live():
                self._abandon_focus_restore()
                self._warn("Camera busy",
                           "The live preview did not stop, so focus cannot be "
                           "refined on the image. Disconnect and reconnect the "
                           "camera, then retry.")
                return
            self._all_leds_off()
        log.info("--- auto focus ---")
        self._busy(True)
        # GUI-thread values the worker must not read from widgets itself: the
        # glass zone (a sharp plane this close to the lock is probably the
        # coverslip) and the verified-focus history proposal.
        params = self._fine_focus_params()
        mag = max(self.obj_mag.value(), 0.1)
        params["glass_zone_um"] = 2.0 * 20.0 * (5.0 / mag) ** 2
        params["history"] = self._recent_verified_focus()
        params["lock_delta"] = self._recent_lock_delta()
        self._run_async(self._do_auto_focus, self._auto_focus_done,
                        spec, params, self.band_spin.value())

    # Windows step by this fraction of their span, so consecutive ones
    # OVERLAP. Stepping by a full span tiles the range edge to edge, and a
    # peak landing near a boundary then sits on the edge of BOTH neighbors -
    # at_edge in each, bracketed by neither, so the hunt can never accept it.
    # At 0.7 the interior of one window starts before the interior of the
    # previous one ends, so every height is comfortably inside some window.
    COARSE_STEP_FRACTION = 0.7

    @classmethod
    def _coarse_offsets(cls, span_um: float = COARSE_SPAN_UM,
                        reach_um: float = COARSE_SEARCH_UM,
                        first_um: float = TISSUE_BELOW_GLASS_UM) -> list[float]:
        """Window centers to try, as offsets from the coverslip lock.

        Nearest first, alternating below then above. The first entry is the
        historical `-first_um`, so a slide the old code handled is found on
        the very first window and costs exactly what it always did; only a
        slide that used to FAIL pays for the extra hunting.
        """
        offsets = [-first_um]
        step = span_um * cls.COARSE_STEP_FRACTION
        k = 1
        while step * k - span_um / 2.0 <= reach_um:
            for sign in (-1.0, 1.0):
                value = (-(first_um + step * k) if sign < 0
                         else step * k - first_um)
                if abs(value) <= reach_um and value not in offsets:
                    offsets.append(value)
            k += 1
        return offsets

    # ------------------------------------------------- verified focus history

    def _focus_log(self) -> deque:
        """Heights where the IMAGE has confirmed sharp focus: (t, x, y, z, objective tag).

        Per objective, as the calibrations are: the objectives on this rig are not parfocal - the tissue sits
        near 24,300 um with the 4x, 23,982 with the 10x and 23,941 with the 20x - so a height measured with one
        is a wrong proposal for another, and from a 4x to a 20x a wrong one is 300+ um nearer the slide."""
        if not hasattr(self, "_focus_history"):
            self._focus_history = deque(maxlen=2000)
        return self._focus_history

    def _note_verified_focus(self, z: float) -> None:
        if self.scope is None:
            return
        try:
            x, y, _ = self.scope.position_um()
        except Exception:  # noqa: BLE001
            return
        self._focus_log().append((time.time(), float(x), float(y), float(z), self._objective_tag()))

    def _auto_refine_flat(self, out_dir) -> None:
        """Refine the stored flat from the finished run's own frames.

        lampcal.refine_from_frames, verified end to end 2026-08-26: the
        solver flat was 30-45% wrong at the frame EDGES (measured tissue-
        free from seam ratio profiles - the same tissue seen by both tiles
        of every overlap), which repeated at every tile as the block
        lattice. One conditioned round (flatpost.refine_correction: smoothed
        1.5 cells, capped 0.62-1.35) fixed the tissue field; two raw rounds
        over-corrected the edges. Runs off-thread; needs MIN_FIELDS frames,
        and leaves alone (saying why) a channel whose specimen is too sparse
        to tell from the lamp - lampcal.MIN_COVERAGE.
        """
        import tifffile  # noqa: PLC0415
        from .lampcal import GRID, MIN_FIELDS, refine_from_frames  # noqa: PLC0415
        folder = Path(out_dir)
        tag = self._objective_tag()

        def work(_params):
            done = {}
            for ref_path in sorted(self._flat_ref_dir().glob(
                    f"flat_reference_{tag}_ch*.npy")):
                ch = ref_path.stem.rsplit("ch", 1)[-1]
                frames = sorted(folder.glob(f"r*_c*_ch{ch}.tif"))
                if len(frames) < MIN_FIELDS:
                    continue
                if self.flat_reference_source(ref_path).get("source") == self.UNIFORM_SLIDE:
                    log.info("flat not refined from this run: %s nm - its reference "
                             "was measured on a uniform slide, which a run through "
                             "a specimen cannot improve on", ch)
                    continue
                base = np.load(str(ref_path)).astype(np.float32)
                got = refine_from_frames(frames, base, label=f"{ch} nm")
                if got is None:
                    continue
                refined, span, worst = got
                # The correction is measured on GRID cells, so it is smoothed
                # over 1.5 of THOSE: counted in a full-resolution reference's
                # own cells, 1.5 would be 1.5 px and its noise would stay.
                sigma = flatpost.REFINE_SIGMA_CELLS * max(1.0, max(base.shape) / GRID)
                final = flatpost.refine_correction(refined, base, sigma_cells=sigma)
                keep = ref_path.with_name(ref_path.name + ".previous")
                if ref_path.exists():
                    try:
                        keep.unlink(missing_ok=True)
                    except OSError:
                        pass
                    ref_path.replace(keep)
                np.save(str(ref_path), final)
                done[ch] = (span, worst)
                log.info("flat refined from this run: %s nm, residual span "
                         "%.1f%%, worst cell %.3f (conditioned per flatpost)",
                         ch, 100 * span, worst)
            return done

        def finish(error: str, result) -> None:
            self._tiles_read()
            if error:
                log.error("flat refinement: %s", error)
                return
            if result:
                self._apply_flat_references()
                log.info("flat references refreshed from the run: %s",
                         ", ".join(sorted(result)))

        self._tiles_reading()
        self._run_async(work, finish, {})

    def _harvest_scan_focus(self, output_dir) -> None:
        """Pull image-verified heights out of a run's records.jsonl.

        Scan tiles are the best history there is: hundreds of fields whose
        sweeps found real peaks over actual tissue. Only [learn] and [verify]
        entries count - [trust] fields never swept, they inherited.
        """
        try:
            root = Path(output_dir)
            files = list(root.glob("records.jsonl")) \
                or list(root.glob("*/records.jsonl"))
            n = 0
            locks = set()
            for f in files[:4]:
                t = f.stat().st_mtime
                tag = self._run_objective_tag(f.parent)
                if tag is None:
                    continue                 # a run that does not say which objective: not evidence
                for line in f.read_text(encoding="utf-8").splitlines()[-2000:]:
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    if rec.get("fine_focus_mode") not in ("learn", "verify"):
                        continue
                    x, y, z = (rec.get("actual_x_um"), rec.get("actual_y_um"),
                               rec.get("actual_z_um"))
                    if None in (x, y, z):
                        continue
                    self._focus_log().append((t, float(x), float(y), float(z), tag))
                    n += 1
                    # A field that locked and then swept measured how far the
                    # tissue sits from the lock - once per field, not per channel.
                    lz = rec.get("laser_lock_z_um")
                    if lz is not None and (f, rec.get("tile")) not in locks:
                        locks.add((f, rec.get("tile")))
                        self._scan_lock_log().append(
                            (t, float(x), float(y), float(z) - float(lz), tag))
            if n:
                log.info("focus history: %d image-verified height(s) recorded "
                         "from %s", n, root.name)
        except Exception as exc:  # noqa: BLE001
            log.debug("could not harvest focus history: %s", exc)

    @staticmethod
    def _run_objective_tag(folder) -> Optional[str]:
        """The objective a run was taken with, as _objective_tag writes it, from its acquisition.json."""
        try:
            cfg = json.loads((Path(folder) / "acquisition.json").read_text(encoding="utf-8"))["config"]
            mag = float(cfg["objective_mag"])
        except Exception:  # noqa: BLE001
            return None
        return f"{mag:.6g}x".replace(".", "p")

    def _seed_focus_history(self) -> None:
        """Once per session, load history from the newest recent scans."""
        if getattr(self, "_history_seeded", False):
            return
        self._history_seeded = True
        try:
            root = Path(self.out_dir.text())
            runs = sorted((d for d in root.glob("scan_*") if d.is_dir()),
                          key=lambda d: d.stat().st_mtime, reverse=True)
            now = time.time()
            for run in runs[:3]:
                if now - run.stat().st_mtime > HISTORY_MAX_AGE_H * 3600.0:
                    break
                self._harvest_scan_focus(run)
        except Exception as exc:  # noqa: BLE001
            log.debug("could not seed focus history: %s", exc)

    def _recent_verified_focus(self, at: Optional[tuple] = None) -> Optional[dict]:
        """Median verified height near the current XY, or None.

        XY-gated: a different slide slot sits millimeters away in Z, so only
        measurements within HISTORY_RADIUS_UM of where the objective is now
        may vote. Age-gated for the same reason - yesterday's slide may be
        gone. The result is only ever a PROPOSAL; it wins nothing unless its
        plane out-measures the laser's in the same field. `at` asks about a
        place the stage has not moved to yet - a scan's first tile.
        """
        if at is not None:
            x, y = float(at[0]), float(at[1])
        else:
            if self.scope is None:
                return None
            try:
                x, y, _ = self.scope.position_um()
            except Exception:  # noqa: BLE001
                return None
        self._seed_focus_history()
        now = time.time()
        # ONE pool, a high vote floor, and the median. A nearest-first tier
        # was tried and burned on 2026-08-23 16:07: the 3 fields an aborted
        # scan had "learned" at the poisoned plane sat 2 mm from the press
        # and OUTVOTED 36 good fields 42 mm away, purely by proximity. A scan
        # run against a bad band learns glass with a straight face, so
        # history is only trusted in bulk - a handful of points from one bad
        # run cannot move the median of a real scan's worth.
        r2 = HISTORY_REACH_UM ** 2
        near2 = HISTORY_RADIUS_UM ** 2
        tag = self._objective_tag()
        pts = [(t, (hx - x) ** 2 + (hy - y) ** 2, z)
               for (t, hx, hy, z, obj) in self._focus_log()
               if obj == tag and now - t < HISTORY_MAX_AGE_H * 3600.0
               and (hx - x) ** 2 + (hy - y) ** 2 < r2]
        if len(pts) < HISTORY_MIN_VOTES:
            return None
        pts = pts[-400:]
        zs = sorted(z for _t, _d, z in pts)
        return {"z": zs[len(zs) // 2], "n": len(zs),
                "age_h": (now - max(t for t, _d, _z in pts)) / 3600.0,
                "far": min(d for _t, d, _z in pts) > near2}

    # With lock_from_below the lock always means the SAME surface, so the
    # specimen's offset from it is a property of the sample, not of the
    # press. Measured +195 and +300 um across two fields (tissue depth under
    # the coverslip varies); remembering the median lets the laser path jump
    # straight there and verify with ONE sweep instead of hunting +/-700 um
    # in seven windows. Only laser-locked, image-confirmed, non-glass-adjacent
    # presses may teach it.
    @staticmethod
    def _fallback_focus_centre(origin: float, delta, locked: bool,
                               nominal: float = TISSUE_BELOW_GLASS_UM) -> float:
        """Where to leave the focus when the hunt bracketed nothing.

        Prefer the offset this rig has MEASURED over the nominal constant.
        `delta` is the median of up to 50 real lock-to-specimen observations;
        `nominal` predates them. On 2026-08-25 a featureless phantom gave the
        hunt nothing to find and the nominal left the focus at lock - 65 um,
        while every specimen found that day sat near lock + 331 - 396 um
        away, and on the far side of the lock.

        With no lock there is no surface to offset FROM, so the nominal
        stands: `origin` is then just wherever the focus happened to be.
        """
        if locked and delta is not None:
            return origin + float(delta)
        return origin - nominal

    def _store_reference(self, band: float) -> str:
        """Center the laser's tracking band here, if there is a laser.

        A missing laser must not turn a good focus into a failure. On
        2026-08-25 the HL04 did not answer (its link-local address had moved
        and the SNMP sweep found only printers); the image confirmed the
        remembered plane at a 2.95x peak, the axis was moved there, and then
        this raised "no autofocus is connected" - so the press reported
        "auto focus failed" over a focus that had in fact succeeded, and
        threw the result away.

        The reference is an optimisation for the NEXT press. The focus is the
        result. Losing the first must not cost the second.
        """
        try:
            detail = self.scope.set_autofocus_reference(band)
        except Exception as exc:  # noqa: BLE001
            log.warning("focused, but the autofocus reference was not stored: "
                        "%s", exc)
            return f"no reference stored ({exc})"
        self._note_af_reference()
        return detail

    # --------------------------------------------- the two glass surfaces

    def _surface_gap_log(self) -> deque:
        if not hasattr(self, "_surface_gaps"):
            self._surface_gaps = deque(maxlen=20)
        return self._surface_gaps

    def _note_surface_gap(self, gap_um: float) -> None:
        """Record an observed separation between the two glass reflections."""
        gap = abs(float(gap_um))
        # Anything under 300 um is the same surface measured twice; anything
        # over 3 mm is not a microscope slide. Either way it is not a gap.
        if 300.0 <= gap <= 3000.0:
            self._surface_gap_log().append((time.time(), gap))
            self._save_soon()

    def _surface_gap(self) -> float:
        """How far apart the two glass reflections are, as best known.

        The median of what this instrument has actually seen, falling back to
        the seed until it has seen anything. Slide plus coverslip thickness
        varies with the consumables, so a constant would be wrong for the
        next box of slides; but a seed makes the recovery work on day one
        rather than after the first lucky observation.
        """
        gaps = [g for (_t, g) in self._surface_gap_log()]
        if not gaps:
            return SURFACE_GAP_SEED_UM
        return float(sorted(gaps)[len(gaps) // 2])

    def _relock_other_surface(self, origin: float):
        """Aim the laser at the OTHER glass reflection. Returns its z, or None.

        When the near windows find nothing, the likeliest single explanation
        is that the lock took the wrong one of the two surfaces - the stack
        offers two about a millimeter apart and the specimen sits just above
        the lower. Walking that millimeter with image windows costs ~22 s;
        re-locking costs about 4. Both directions are tried because which one
        is "other" depends on which was taken.
        """
        approach = getattr(self.scope, "lock_from_below", None)
        if approach is None:
            return None
        gap = self._surface_gap()
        for target in (origin - gap, origin + gap):
            lo, hi = self.scope.info.focus_limits_um
            if hi > lo and not (lo <= target <= hi):
                continue
            try:
                ok, detail = approach(anchor_z=target)
            except Exception as exc:  # noqa: BLE001
                log.warning("could not re-aim the lock at %.1f um: %s",
                            target, exc)
                continue
            if not ok:
                log.info("  no surface at %+.0f um from the first lock (%s)",
                         target - origin, detail)
                continue
            here = self.scope.position_um()[2]
            log.info("re-locked the OTHER glass surface at %.1f um, %+.0f um "
                     "from the first lock", here, here - origin)
            self._note_surface_gap(here - origin)
            return float(here)
        return None

    def _scan_lock_log(self) -> deque:
        """Scans' tissue-minus-lock distances: (t, x, y, um, objective tag) - per objective, as _focus_log."""
        if not hasattr(self, "_scan_locks"):
            self._scan_locks = deque(maxlen=500)
        return self._scan_locks

    def _recent_scan_lock_offset(self, at: Optional[tuple] = None) -> Optional[float]:
        """How far the tissue sat from the laser lock in recent scans here, or None.

        Gated like the focus history (age, reach, enough votes), and also on
        the HL04's reference: setting a reference - by hand or after an Auto
        focus press - moves where the lock lands, so distances measured
        before it no longer apply. A wrong figure costs little: the first
        locked field searches around it and then around the default.
        """
        if at is None:
            if self.scope is None:
                return None
            try:
                at = self.scope.position_um()[:2]
            except Exception:  # noqa: BLE001
                return None
        x, y = float(at[0]), float(at[1])
        self._seed_focus_history()
        now = time.time()
        since = float(getattr(self, "_af_reference_t", 0.0) or 0.0)
        r2 = HISTORY_REACH_UM ** 2
        tag = self._objective_tag()
        ds = sorted(d for (t, hx, hy, d, obj) in self._scan_lock_log()
                    if obj == tag and now - t < HISTORY_MAX_AGE_H * 3600.0 and t > since
                    and (hx - x) ** 2 + (hy - y) ** 2 < r2)
        if len(ds) < 3:
            return None
        # Only a distance the fields agreed on: referenced on the tissue the
        # lock wanders over ~200 um and its "distance" is noise.
        q1, q3 = ds[len(ds) // 4], ds[(3 * len(ds)) // 4]
        if q3 - q1 > 50.0:
            return None
        return ds[len(ds) // 2]

    def _note_af_reference(self) -> None:
        """The HL04's reference just changed: older lock distances are void."""
        self._af_reference_t = time.time()
        self._save_soon()

    def _lock_delta_log(self) -> deque:
        if not hasattr(self, "_lock_deltas"):
            self._lock_deltas = deque(maxlen=50)
        return self._lock_deltas

    def _note_lock_delta(self, delta_um: float) -> None:
        self._lock_delta_log().append((time.time(), float(delta_um), self._objective_tag()))
        self._save_soon()

    def _recent_lock_delta(self, tag: Optional[str] = None) -> Optional[float]:
        """The specimen's remembered distance from the lock, for this objective (per objective, as _focus_log)."""
        now = time.time()
        tag = tag or self._objective_tag()
        ds = sorted(d for (t, d, obj) in self._lock_delta_log()
                    if obj == tag and now - t < HISTORY_MAX_AGE_H * 3600.0)
        return ds[len(ds) // 2] if ds else None

    @staticmethod
    def _prior_override(first, hist, final) -> Optional[float]:
        """Keep a well-supported remembered plane against a marginal winner.

        Only where sharpness is genuinely ambiguous: the candidate must be
        more than a depth of field away (or there is nothing to argue about)
        and less than HISTORY_PRIOR_UM (or it is a different plane, not a
        bias), and a sample beside the remembered plane must score within
        HISTORY_PRIOR_RATIO of the candidate. Returns the height to use.
        """
        if first is None or final is None or not first.scores or not first.zs:
            return None
        if hist is None or hist.get("n", 0) < HISTORY_STRONG_VOTES:
            return None
        z0 = hist["z"]
        gap = abs(final.best_z - z0)
        if gap < HISTORY_PRIOR_MIN_GAP_UM or gap > HISTORY_PRIOR_UM:
            return None
        # The sample AT the remembered plane, not the best one near it: a
        # neighbor 25 um up the ramp scores higher and would hand back a
        # plane the memory never claimed.
        interior = [(z, s) for z, s in zip(first.zs, first.scores)
                    if z not in (first.zs[0], first.zs[-1])]
        if not interior:
            return None
        z_at, s_at = min(interior, key=lambda p: abs(p[0] - z0))
        if abs(z_at - z0) > 30.0:
            return None                   # the sweep never sampled near it
        # Judged INSIDE the sweep centered on the memory, never against a
        # later one. The flank-follow walks up a ramp - 2026-08-23 17:38:58
        # followed to 21897 and then peaked at 21910, 113 um above a memory
        # of 97 measurements - and scoring the memory against that climbed
        # sweep's maximum compares two different windows and lets the follow
        # defeat the prior it was supposed to be checked against.
        best = max(first.scores)
        ratio = s_at / best if best > 0 else 0.0
        log.info("prior check: memory %.1f um scores %.5g, this sweep's best "
                 "%.5g (%.0f%%), candidate %.1f um %.0f um away - %s",
                 z0, s_at, best, 100.0 * ratio, final.best_z, gap,
                 "keeping the memory" if ratio >= HISTORY_PRIOR_RATIO
                 else "the sweep wins")
        return z0 if ratio >= HISTORY_PRIOR_RATIO else None

    @staticmethod
    def _near_peak_override(first, proposal_z: float, final) -> Optional[float]:
        """The near-proposal twin of a chosen peak, if it barely lost.

        A sweep can crown a peak far from the proposal that beat the near one
        by less than the noise (16:47: 0.00481 vs 0.00474, 112 um apart, and
        consecutive presses flipped between them - one sharp, one visibly
        soft). When the FIRST sweep held an interior sample within
        NEAR_PEAK_UM of the proposal scoring at least NEAR_PEAK_MARGIN of the
        final winner's top, that near peak is preferred: sharpness is silent
        at 5%, the verified history is not. Scores compare across the sweeps
        of one press - same field, same lamp, same exposure.
        """
        if first is None or final is None or not first.scores \
                or not final.scores:
            return None
        if abs(final.best_z - proposal_z) <= NEAR_PEAK_UM:
            return None
        # A genuine near TWIN is a LOCAL MAXIMUM - higher than both its
        # neighbors. Without that test this picked the highest sample within
        # the window, which on a monotonically rising curve is just a point
        # further up the ramp: 2026-08-23 17:31 logged "taking the one at the
        # remembered plane... at 21846.9" when the remembered plane was
        # 21796.9, 50 um lower, and the image was soft again. A ramp has no
        # twin to prefer; it is the strong-prior rule's business, not this
        # one's.
        s = first.scores
        near = [(z, s[i]) for i, z in enumerate(first.zs)
                if 0 < i < len(s) - 1
                and abs(z - proposal_z) <= NEAR_PEAK_UM
                and s[i] >= s[i - 1] and s[i] >= s[i + 1]]
        if not near:
            return None
        z_near, s_near = max(near, key=lambda p: p[1])
        return z_near if s_near >= NEAR_PEAK_MARGIN * max(final.scores) \
            else None

    def _polish_focus(self, spec: ChannelSpec, params: dict, accepted):
        """One narrow pass over the accepted peak: 5 um grid, not 15.

        The reference is only as good as the last sweep's grid. A 200 um
        rival sweep places its parabola on 25 um samples and a +/-60 um fine
        pass on 15 um ones - a ~10 um error at a 5x depth of field of ~20 um
        reads as "roughly ok, slightly out of focus" (user, 2026-08-23).
        Costs ~2 s; reverted if it wanders off the peak it was given.
        """
        if accepted is None:
            return None
        pol_params = {**params, "span_um": 40.0, "steps": 9,
                      "min_contrast": POLISH_MIN_CONTRAST}
        pol = self._do_fine_focus(spec, pol_params)
        if pol is not None and pol.moved and pol.at_edge:
            # The coarser sweep's parabola can miss by more than the polish
            # half-span; recentre once on the edge rather than settling there.
            self.scope.move_focus(pol.best_z)
            again = self._do_fine_focus(spec, pol_params)
            if again is not None and again.moved:
                pol = again
        if pol is not None and pol.moved \
                and abs(pol.best_z - accepted.best_z) <= 60.0:
            return pol
        self.scope.move_focus(accepted.best_z)
        return accepted

    def _do_auto_focus(self, spec: Optional[ChannelSpec], params: dict, band: float):
        """Worker: glass, then the specimen under it, then the reference."""
        out = {"glass_ok": False, "coarse": None, "fine": None, "reference": None,
               "glass_z": float("nan"), "detail": ""}
        # The beam is held around the LASER PHASE only - see
        # _hold_beam_for_glass. Holding it across the whole press, which this
        # method used to do to save on/off cycles, put the spot in every
        # image the focus sweeps scored.
        held_cam = False
        try:
            if spec is not None:
                try:
                    held_cam = self._hold_focus_camera(params)
                except Exception as exc:  # noqa: BLE001
                    log.warning("could not hold the camera for the focus "
                                "run (%s) - sweeps will set up individually",
                                exc)
            return self._do_auto_focus_held(spec, params, band, out)
        finally:
            if held_cam:
                try:
                    self._release_focus_camera()
                except Exception as exc:  # noqa: BLE001
                    log.warning("could not release the focus camera: %s", exc)

    def _do_auto_focus_held(self, spec: Optional[ChannelSpec], params: dict,
                            band: float, out: dict):
        # HISTORY PLANE FIRST, laser as the fallback. Measured 16:19-16:23 on
        # 2026-08-23: this head's capture window is millimeters wide, so "the
        # lock" lands anywhere within hundreds of um of the glass - one press
        # locked 660 um ABOVE the sample plane, the next 300 um BELOW - and
        # the outward hunt then pays 5-8 windows (~2.7 s each) walking to the
        # tissue, 20-50 s per press. Meanwhile 64 image-verified fields at
        # this very XY already knew the answer. One sweep there settles it in
        # seconds; the laser ladder runs only when there is no history or its
        # plane shows nothing. The laser is not consulted on the fast path at
        # all - set_focus_zero declares the CURRENT height in focus, which is
        # exactly what the button's own "Set reference here" does.
        hist = params.get("history")
        if spec is not None and hist is not None:
            probe_params = {**params, "span_um": max(params["span_um"], 200.0),
                            "steps": COARSE_STEPS, "min_contrast": 1.15}
            self.scope.move_focus(hist["z"])
            probe = self._do_fine_focus(spec, probe_params)
            first_probe = probe
            follow = 0
            while (probe is not None and probe.moved and probe.at_edge
                   and follow < 3):
                self.scope.move_focus(probe.best_z)
                again = self._do_fine_focus(spec, probe_params)
                if again is None or not again.moved:
                    break
                probe = again
                follow += 1
            prior_won = False
            if probe is not None and probe.moved:
                z_near = self._near_peak_override(first_probe, hist["z"], probe)
                if z_near is None:
                    z_prior = self._prior_override(first_probe, hist, probe)
                    if z_prior is not None:
                        log.info("the sweep peaks %.0f um from the remembered "
                                 "plane and only %.2fx above it - not decisive "
                                 "against %d verified measurement(s), so "
                                 "keeping %.1f um",
                                 abs(probe.best_z - hist["z"]),
                                 max(probe.scores) / max(
                                     dict(zip(first_probe.zs,
                                              first_probe.scores))[z_prior],
                                     1e-12),
                                 hist["n"], z_prior)
                        probe = replace(probe, best_z=z_prior, at_edge=False)
                        prior_won = True
                elif z_near is not None:
                    log.info("two nearly-equal peaks %.0f um apart - taking "
                             "the one at the remembered plane (%d "
                             "measurement(s)), at %.1f um",
                             abs(probe.best_z - z_near), hist["n"], z_near)
                    probe = replace(probe, best_z=z_near, at_edge=False)
            # Accept on the SAME evidence the ladder itself accepts on
            # (min_contrast, 1.15): an interior peak within the proposal's
            # basin. A first cut demanded 1.35x here and cost 22 wasted
            # seconds on 2026-08-23 16:31 - the probe found the plane at
            # 1.18x / 1.8 um from the final answer, was rejected, and the
            # ladder then accepted the very same plane at 1.28x. Holding the
            # fast path to stricter proof than the path it defers to is not
            # caution, it is just the slow path with extra steps. Glass
            # cannot slip in this way: it sits far outside the basin (the
            # 16:07 escape is the basin check's own regression test), and an
            # empty field reads ~1.0-1.1x.
            good = (probe is not None and probe.moved and not probe.at_edge
                    and probe.contrast >= params["min_contrast"]
                    and abs(probe.best_z - hist["z"]) <= HISTORY_BASIN_UM)
            if good:
                log.info("the remembered plane (%.1f um, %d measurement(s), "
                         "%.1f h old) shows the specimen at %.1f um (%.2fx) - "
                         "focusing there; the laser is not needed",
                         hist["z"], hist["n"], hist["age_h"],
                         probe.best_z, probe.contrast)
                self.scope.move_focus(probe.best_z)
                # Straight to the polish: the probe's 25 um grid and the
                # polish's 5 um grid bracket the middle 15 um sweep out of
                # relevance, and the polish recentres once if the probe's
                # parabola missed by more than its half-span.
                #
                # NOT when the prior won: the polish scores with the same
                # metric that was just overruled, so on the ramp that caused
                # the override it would climb straight back up it. A median
                # of many verified measurements is finer than one sweep's
                # grid anyway.
                accepted = (probe if prior_won
                            else self._polish_focus(spec, params, probe))
                out.update(glass_ok=False, glass_z=float("nan"),
                           detail="laser not consulted - the remembered plane "
                                  "was confirmed on the image",
                           history_fast=True, origin=hist["z"],
                           coarse=probe, fine=accepted)
                self.scope.move_focus(accepted.best_z)
                out["reference"] = self._store_reference(band)
                return out
            log.info("the remembered plane at %.1f um showed no clear "
                     "specimen (%s) - falling back to the laser ladder",
                     hist["z"],
                     probe.detail if probe is not None else "no sweep")
            # Do not let the arbitration below re-sweep the plane that was
            # just found empty.
            params = {**params, "history": None}

        # The verified plane sits just above the surface the lock should
        # grab, so it is the best statement of WHICH surface is meant.
        ladder_anchor = None
        if hist is not None:
            ladder_anchor = hist["z"] - (params.get("lock_delta") or 200.0)
        ok, detail, _start, glass_z, _moved = self._hold_beam_for_glass(
            ladder_anchor)
        out["glass_ok"], out["detail"], out["glass_z"] = ok, detail, glass_z
        if spec is None:
            return out                       # no camera: the lock is all we can do

        if ok:
            origin = glass_z
        else:
            # The laser could not see the coverslip HERE, and that is
            # field-dependent rather than fatal: on 2026-08-21 the same run
            # failed at r000_c000 and locked cleanly at r011_c003. Refusing to
            # focus was the wrong response - the SCAN already handles this by
            # focusing from the image alone (its [no-lock] tier, peaks 1.7-1.9x
            # on that very run), so do the same here instead of sending the
            # user away. The reference is still worth setting: an image-derived
            # specimen plane beats no reference at all.
            origin = self.scope.position_um()[2]
            log.warning("no coverslip lock here (%s)", detail)
            log.info("hunting from the current height %.1f um on the image "
                     "alone, as a scan does when the laser misses", origin)
        out["origin"] = origin

        # With the lock now meaning the same surface every time
        # (lock_from_below), the specimen's remembered offset from it is
        # worth one direct look before any hunting: jump to lock + delta,
        # sweep once. Measured deltas on this slide were +195 and +300 um,
        # so the sweep is wide enough to absorb that spread, and a miss
        # just falls through to the full hunt unchanged.
        delta = params.get("lock_delta")
        if ok and delta is not None and abs(delta) <= COARSE_SEARCH_UM:
            log.info("specimen expected %+.0f um from the lock (remembered) "
                     "- checking there first", delta)
            self.scope.move_focus(origin + delta)
            direct = self._do_fine_focus(
                spec, {**params, "span_um": 240.0, "steps": 11})
            first_direct = direct
            if direct is not None and direct.moved and direct.at_edge:
                self.scope.move_focus(direct.best_z)
                again = self._do_fine_focus(
                    spec, {**params, "span_um": 240.0, "steps": 11})
                if again is not None and again.moved:
                    direct = again
            if direct is not None and direct.moved:
                z_near = self._near_peak_override(first_direct, origin + delta,
                                                  direct)
                if z_near is not None:
                    log.info("two nearly-equal peaks %.0f um apart - taking "
                             "the one at the remembered lock offset, at "
                             "%.1f um", abs(direct.best_z - z_near), z_near)
                    direct = replace(direct, best_z=z_near, at_edge=False)
            if direct is not None and direct.moved and not direct.at_edge:
                zone = params.get("glass_zone_um") or 0.0
                if not (zone and abs(direct.best_z - origin) < zone):
                    log.info("bracketed the specimen %+.1f um from the lock "
                             "(remembered offset, peak %.2fx)",
                             direct.best_z - origin, direct.contrast)
                    out["coarse"] = direct
                    accepted = self._polish_focus(spec, params, direct)
                    out["fine"] = accepted
                    self.scope.move_focus(accepted.best_z)
                    out["reference"] = self._store_reference(band)
                    return out

        # Bracket the specimen by hunting OUTWARD from the lock, nearest
        # windows first, alternating below and above it. A single fixed window
        # below the glass assumes both how far the specimen sits from the lock
        # and which way - and on this rig it was wrong about the direction,
        # leaving a strong 9.84x peak 312 um away unfound while the sweep
        # reported "nothing to focus on".
        #
        # Windows are contiguous (centers one span apart), so nothing between
        # the lock and the search limit goes unlooked-at, and the FIRST hit
        # wins - the specimen nearest the coverslip is the one meant, not
        # whatever else is in range.
        # The lock can move mid-hunt (see the phases below), and the
        # offset recorded afterwards must be measured from wherever it
        # ended up - so the hunt reads it from one mutable place.
        state = {"origin": origin}
        out["coarse"] = None
        centre = state["origin"] - TISSUE_BELOW_GLASS_UM
        # A window whose maximum sits on its own EDGE has caught the rising
        # flank of a peak, not the peak: sweep() gates on contrast alone and
        # returns moved=True with at_edge set, so accepting the first `moved`
        # stops the hunt on a flank and stores a reference tens of micrometers
        # off. Keep the strongest flank only as a last resort, and go on
        # looking - the windows are contiguous, so the peak it belongs to is
        # in the next one out.
        flank = None
        glassy = None
        # What the sharpest window managed, whether or not it was accepted.
        # Without this the failure reads "no specimen within 700 um", which
        # sounds like the search was too narrow when the truth may be that
        # nothing anywhere had any structure - a different problem with a
        # different fix.
        best_seen = None
        windows = 0
        glass_zone = params.get("glass_zone_um") or 0.0
        # Near windows first, then - only if none of them bracketed anything -
        # the ones a wider reach adds. Appending rather than re-running is what
        # makes this free on a slide that focuses: the loop breaks out at the
        # first bracketed peak, so it never reaches the wide part unless the
        # near part came up empty.
        near = self._coarse_offsets()
        wide = [o for o in self._coarse_offsets(reach_um=COARSE_SEARCH_WIDE_UM)
                if o not in near]
        reached_um = COARSE_SEARCH_UM

        def phases():
            """Near windows; then the OTHER glass surface; then wider.

            A generator so that the recovery happens only when the windows
            before it found nothing: the loop breaks out on the first
            bracketed peak and never asks for the next item, so a slide that
            focuses normally pays for none of this.

            The middle phase is the cheap one. When the near windows come up
            empty the likeliest single cause is that the lock took the wrong
            one of the two glass surfaces, and correcting the lock costs
            about 4 s where crossing that millimeter with image windows costs
            about 22. If it works, the wide sweep is skipped - it existed to
            cross exactly this gap.
            """
            nonlocal reached_um
            yield from near
            if ok:
                moved = self._relock_other_surface(state["origin"])
                if moved is not None:
                    state["origin"] = moved
                    # The offset recorded after this must be measured from
                    # the surface actually used, or the lock-delta memory
                    # learns a number relative to the wrong reflection.
                    out["origin"] = moved
                    yield from near
                    return
            if wide:
                log.info("nothing within %.0f um of the %s - widening the "
                         "search to %.0f um before giving up",
                         COARSE_SEARCH_UM, "lock" if ok else "starting height",
                         COARSE_SEARCH_WIDE_UM)
                reached_um = COARSE_SEARCH_WIDE_UM
            yield from wide

        for offset in phases():
            probe_z = state["origin"] + offset
            lo, hi = self.scope.info.focus_limits_um
            if not (lo <= probe_z <= hi):
                continue
            self.scope.move_focus(probe_z)
            found = self._do_fine_focus(
                spec, {**params, "span_um": COARSE_SPAN_UM, "steps": COARSE_STEPS})
            windows += 1
            seen = getattr(found, "contrast", None) if found is not None else None
            if seen is not None and (best_seen is None or seen > best_seen):
                best_seen = float(seen)
            if found is not None and found.moved and not found.at_edge:
                # A sharp plane sitting ON the lock is usually the coverslip
                # itself - dirt or the glass surface - and because this hunt
                # takes the first bracketed peak, it used to WIN by search
                # order while the tissue further out was never swept
                # (2026-08-23 15:36 and 15:42: +7.4 and +8.2 um, and the hunt
                # stopped both times). Remember it, keep hunting; it is used
                # only if nothing better exists anywhere.
                if ok and glass_zone and abs(found.best_z - state["origin"]) < glass_zone:
                    if glassy is None or (max(found.scores or [0.0])
                                          > max(glassy.scores or [0.0])):
                        glassy = found
                    log.info("  a plane %+.1f um from the lock (%.2fx) is "
                             "inside the coverslip's own depth of field - "
                             "remembering it but hunting on for the specimen",
                             found.best_z - state["origin"], found.contrast)
                    continue
                log.info("bracketed the specimen %+.1f um from the %s "
                         "(searched %+.0f um, peak %.2fx)",
                         found.best_z - state["origin"],
                         "lock" if ok else "starting height",
                         offset, found.contrast)
                out["coarse"] = found
                centre = found.best_z
                break
            if found is not None and found.moved:
                if flank is None or found.contrast > flank.contrast:
                    flank = found
                log.info("  peak on the EDGE of the %+.0f um window (%.2fx) - "
                         "the real peak is past it, keeping on", offset,
                         found.contrast)
                continue
            log.info("  nothing at %+.0f um from the %s%s", offset,
                     "lock" if ok else "start",
                     f": {found.detail}" if found is not None else "")
        else:
            if flank is not None:
                log.warning("no fully bracketed peak; falling back to the "
                            "strongest edge peak at %.1f um (%.2fx)",
                            flank.best_z, flank.contrast)
                out["coarse"] = flank
                centre = flank.best_z
            elif glassy is not None:
                log.warning("only a glass-adjacent plane was found (%+.1f um "
                            "from the lock, %.2fx) - using it, but it may be "
                            "the coverslip surface rather than the specimen",
                            glassy.best_z - state["origin"], glassy.contrast)
                out["coarse"] = glassy
                centre = glassy.best_z
            else:
                log.warning("no specimen within %.0f um either side of the "
                            "%s", reached_um,
                            "lock" if ok else "starting height")
                need = params.get("min_contrast") or 1.15
                if best_seen is not None:
                    log.warning("the sharpest of %d window(s) varied by only "
                                "%.2fx across its sweep (needs %.2fx) - that "
                                "is a field with nothing in it to focus on "
                                "(blank glass, or a uniform phantom), not a "
                                "focus the search failed to reach",
                                windows, best_seen, need)
                # Fall back to the offset this rig has actually MEASURED, not
                # to the nominal. On 2026-08-25 the hunt found nothing on a
                # featureless phantom and the nominal put the focus at
                # lock - 65 um, while every specimen that day had been found
                # near lock + 331: 396 um away, and on the wrong side of the
                # lock. The remembered delta is the median of up to 50 real
                # observations; the nominal is a constant that predates them.
                fallback = self._fallback_focus_centre(state["origin"], delta, ok)
                if fallback != centre:
                    centre = fallback
                    log.info("nothing was bracketed, so leaving the focus at "
                             "the remembered specimen plane %+.0f um from the "
                             "lock (%.1f um) instead of the nominal %+.0f um",
                             delta, centre, -TISSUE_BELOW_GLASS_UM)

        self.scope.move_focus(centre)
        # Once the coarse pass has BRACKETED a peak, the fine pass refines it -
        # it does not have to re-prove that a specimen exists. And it cannot
        # fairly be asked to: contrast is peak/median, and a +/-60 um sweep
        # centered on the peak puts half its samples near the top, so its ratio
        # is intrinsically smaller than a +/-200 um sweep's. Judging both by
        # 1.15x punishes the fine sweep exactly when the coarse pass did its
        # job. 2026-08-23 15:16: coarse bracketed at 22828.3 um (1.36x), the
        # fine sweep landed on the same height to 0.0 um and was rejected at
        # 1.1488x - "the reference was NOT changed" - and the identical press
        # a minute later succeeded at 1.15x. The lazy sweep already carries
        # this reasoning (finefocus.py: 1.06 "lower than the wide sweep's 1.15
        # on purpose").
        bracketed = (out.get("coarse") is not None and out["coarse"].moved
                     and not out["coarse"].at_edge)
        fine_params = ({**params, "min_contrast": REFINE_MIN_CONTRAST}
                       if bracketed else params)
        out["fine"] = self._do_fine_focus(spec, fine_params)

        fine = out["fine"]
        accepted = None
        if fine is not None and fine.moved:
            accepted = fine
        elif bracketed:
            # The refinement declined, but a bracketed coarse peak IS a peak,
            # and the focus is already sitting on it - fine_focus returns to
            # its center when it declines. Keep it rather than throwing a
            # good focus away over the last decimal place.
            log.info("the fine sweep added nothing (%s) - keeping the coarse "
                     "peak at %.1f um, which was properly bracketed",
                     fine.detail if fine is not None else "no result", centre)
            accepted = out["coarse"]
            out["fine"] = out["coarse"]

        # History cross-check: when this press's answer disagrees with where
        # recent image-verified work focused - or nothing was found at all -
        # sweep the historical plane too and let the sharper peak win. Same
        # field, same lamp, same exposure, so the scores are comparable. This
        # is what breaks the poisoned-reference loop: the laser drives to the
        # wrong plane and the hunt confirms it, but it cannot make the true
        # plane less sharp than glass.
        hist = params.get("history")
        if hist is not None and (accepted is None
                                 or abs(accepted.best_z - hist["z"])
                                 > HISTORY_DISAGREE_UM):
            log.info("recent verified focus was at %.1f um (%d measurement(s), "
                     "%.1f h old) - %s; sweeping there to compare",
                     hist["z"], hist["n"], hist["age_h"],
                     "nothing was found in this press" if accepted is None
                     else f"this press chose {accepted.best_z:.1f} um")
            rival_params = {**params, "span_um": max(params["span_um"], 200.0),
                            "steps": COARSE_STEPS, "min_contrast": 1.15}
            self.scope.move_focus(hist["z"])
            rival = self._do_fine_focus(spec, rival_params)
            # Tilt and drift move the plane between where the history was
            # measured and here - follow the flank a few windows before
            # judging, the way the coarse hunt does.
            follow = 0
            while (rival is not None and rival.moved and rival.at_edge
                   and follow < 3):
                self.scope.move_focus(rival.best_z)
                again = self._do_fine_focus(spec, rival_params)
                if again is None or not again.moved:
                    break
                rival = again
                follow += 1
            # A rival is only a rival while it tests the PROPOSED plane. On
            # 2026-08-23 16:07 the flank-follow climbed 282 um out of the
            # proposal and converged straight onto the glass plane the press
            # was doubting - then "won" as the historical plane. A rival that
            # ends in the glass zone, or clean out of the proposal's basin,
            # has measured something else and is discarded.
            if rival is not None and rival.moved:
                why = None
                if ok and glass_zone and abs(rival.best_z - origin) < glass_zone:
                    why = ("it converged onto the glass plane this press is "
                           "doubting")
                elif abs(rival.best_z - hist["z"]) > HISTORY_BASIN_UM:
                    why = (f"it wandered {rival.best_z - hist['z']:+.0f} um "
                           f"from the proposal")
                if why is not None:
                    log.info("discarding the historical-plane sweep - %s "
                             "(ended at %.1f um)", why, rival.best_z)
                    rival = None
            a_top = max((max(c.scores) for c in (out.get("coarse"), fine)
                         if c is not None and c.scores), default=0.0)
            r_top = max(rival.scores) if rival is not None and rival.scores \
                else 0.0
            if rival is not None and rival.moved and (
                    accepted is None or r_top > a_top * HISTORY_WIN_MARGIN):
                log.info("the historical plane wins: peak %.4g there vs %.4g "
                         "at the laser-derived plane, which was likely the "
                         "coverslip or debris", r_top, a_top)
                accepted = rival
                out["fine"] = rival
                out["history_won"] = True
            elif accepted is not None:
                log.info("the laser-derived plane stands: peak %.4g vs %.4g "
                         "at the historical plane", a_top, r_top)
            else:
                log.info("the historical plane showed nothing either "
                         "(peak %.4g)", r_top)

        # Only a plane that showed a real peak may move the reference: a
        # field with nothing in it would otherwise store the coverslip - or
        # wherever the objective happened to be - as "the specimen plane",
        # and every scan afterwards would focus there.
        if accepted is not None:
            self.scope.move_focus(accepted.best_z)
            accepted = self._polish_focus(spec, params, accepted)
            out["fine"] = accepted
            self.scope.move_focus(accepted.best_z)
            out["reference"] = self._store_reference(band)
        else:
            self.scope.move_focus(centre)
        return out

    def _auto_focus_done(self, error: str, result: object) -> None:
        self._busy(False)
        if error:
            log.error("auto focus failed: %s", error)
            self._warn("Auto focus", error)
            self._finish_auto_focus()
            return
        if not isinstance(result, dict):
            self._finish_auto_focus()
            return

        if result.get("history_fast"):
            log.info("focused from the remembered plane, confirmed on the "
                     "image - the laser was not consulted")
        elif not result["glass_ok"]:
            log.warning("no coverslip found: %s", result["detail"])
            if result.get("reference") is None and result.get("fine") is None:
                # Only a dead end when the image could not rescue it either.
                self._warn(
                    "No coverslip found",
                    f"{result['detail']}\n\nThe sensor saw no surface anywhere "
                    f"in its tracking band.\n\nEither there is no slide under "
                    f"the objective, or the band is in the wrong place - drive "
                    f"to the specimen by eye, then press Auto focus again.")
                self._finish_auto_focus()
                return
        else:
            log.info("coverslip at %.1f um", result["glass_z"])

        for name in ("coarse", "fine"):
            step = result[name]
            if step is None:
                continue
            for line in step.curve():
                log.info("%s", line)
            if step.moved:
                origin = result.get("origin", result["glass_z"])
                log.info("%s sweep: %.1f um (%+.1f um from the %s)",
                         name, step.best_z, step.best_z - origin,
                         "coverslip" if result["glass_ok"] else "starting height")
            else:
                log.warning("%s sweep found no peak: %s", name, step.detail)

        fine = result["fine"]
        if result["reference"] is not None:
            # Report the SIGNED offset in stage coordinates, not a "depth".
            # Calling it "329 um below the coverslip" when the value is -329
            # reads as a double negative, and worse, it asserts a direction:
            # which way the specimen lies from the lock depends on the mount,
            # and assuming it is exactly what hid a specimen at +330 um from
            # the bracket until 2026-08-21.
            origin = result.get("origin", result["glass_z"])
            offset = fine.best_z - origin
            whence = ("coverslip lock" if result["glass_ok"]
                      else "remembered plane" if result.get("history_fast")
                      else "starting height")
            log.info("autofocus reference set at %.1f um, %+.0f um from the "
                     "%s: %s", fine.best_z, offset, whence, result["reference"])
            # A "specimen" sitting on the coverslip is usually the coverslip.
            # Every press that landed on tissue today was +214, +217 or +349
            # um from the lock; 2026-08-23 15:36 accepted +5 um, at an XY
            # 700 um outside the scan region - an empty field, where the
            # sharpest thing in view is the glass, an edge or some dirt. The
            # hunt takes the FIRST window with an interior peak and its first
            # window straddles the glass, so this is the shape the mistake
            # takes. Not an error - the peak is real - so say it rather than
            # refuse it.
            dof = 20.0 * (5.0 / max(self.obj_mag.value(), 0.1)) ** 2
            if result["glass_ok"] and abs(offset) < 2.0 * dof:
                log.warning("the sharp plane is only %+.0f um from the "
                            "coverslip, inside the glass's own depth of field "
                            "(%.0f um at %.1fx) - this may be the coverslip "
                            "surface rather than the specimen. If the image "
                            "looks unfocused, move to a field with visible "
                            "specimen and press Auto focus again.",
                            offset, dof, self.obj_mag.value())
            else:
                # A plane clear of the glass, confirmed by the image: worth
                # remembering as history for later presses to cross-check
                # against. Glass-adjacent results are deliberately NOT
                # recorded - they are the mistake the history exists to catch.
                self._note_verified_focus(fine.best_z)
                if result["glass_ok"]:
                    # And the lock-to-specimen offset, now that the lock
                    # always names the same surface.
                    self._note_lock_delta(offset)
            self._mark_focused()
            self.statusBar().showMessage(
                f"Focused on the specimen {offset:+.0f} um from the {whence}"
                + ("" if result["glass_ok"] or result.get("history_fast") else
                   " (laser saw no coverslip here - focused on the image alone)")
                + "; autofocus reference stored.")
        elif fine is None:
            self.statusBar().showMessage(
                "Coverslip found. Connect the camera to focus on the specimen.")
        else:
            log.warning("the reference was NOT changed: %s", fine.detail)
            self._warn(
                "Nothing to focus on",
                f"The coverslip was found at {result['glass_z']:.1f} um, but no "
                f"sharp plane was found within {COARSE_SEARCH_UM:.0f} um either "
                f"side of it:\n\n{fine.detail}\n\n"
                f"The previous autofocus reference has been left alone. Move to "
                f"a field with visible specimen and press Auto focus again.")
        self._finish_auto_focus()

    def _finish_auto_focus(self) -> None:
        self._refresh_position()
        self._refresh_af_label()
        self._refresh_laser_button()
        self._restore_after_focus()
        if getattr(self, "_find_after_af", False):
            self._find_after_af = False
            if self._focused_this_session():
                log.info("find, scan and register: focused - going on")
                QTimer.singleShot(0, self._find_tissue)
            else:
                log.warning("find, scan and register stopped: auto focus did not find the specimen")
                self.statusBar().showMessage("Auto focus did not find the specimen: focus on tissue by hand, "
                                             "then click again.")

    def _focused_this_session(self) -> bool:
        """Whether focus has been found with this objective since the application started - by Auto focus or a
        scan (the focus history read from earlier runs at start-up does not count: the slide may be another)."""
        return self._objective_tag() in getattr(self, "_focused_tags", set())

    def _mark_focused(self) -> None:
        if not hasattr(self, "_focused_tags"):
            self._focused_tags = set()
        self._focused_tags.add(self._objective_tag())

    def _autofocus_then_find(self, boxes: list) -> None:
        """Auto focus, then Find the tissue again (_finish_auto_focus): where the stage is if that is over a
        searched area, else at the middle of the first."""
        try:
            x, y, _z = self.scope.position_um()
        except Exception:  # noqa: BLE001
            x = y = None

        def inside(b):
            return x is not None and min(b[0], b[2]) <= x <= max(b[0], b[2]) and min(b[1], b[3]) <= y <= max(b[1], b[3])
        self._find_after_af = True
        if any(inside(b) for b in boxes):
            log.info("find, scan and register: nothing focused yet with this objective - auto focus here first")
            self.statusBar().showMessage("Auto focus first (nothing focused yet with this objective)...")
            self._auto_focus_now()
            return
        b0 = boxes[0]
        cx, cy = (b0[0] + b0[2]) / 2.0, (b0[1] + b0[3]) / 2.0
        log.info("find, scan and register: nothing focused yet with this objective - auto focus at the middle of "
                 "the first slide (%.0f, %.0f) first", cx, cy)
        self.statusBar().showMessage("Moving to the first slide to auto focus first...")

        def moved(error, _r):
            self._busy(False)
            if error:
                self._find_after_af = False
                self._goto_done(error)
                self._warn("Find, scan and register", f"Could not move to the first slide: {error}")
                return
            self._refresh_position()
            self._auto_focus_now()
        self._busy(True)
        self._run_async(self.scope.move_xy, moved, cx, cy)

    def _test_fine_focus(self) -> None:
        """One sweep at the current position, with the curve printed.

        Runs on a worker thread and drives the camera directly, so the live
        preview has to be stopped first - two threads inside PySpin on one
        camera takes the process down.
        """
        if not self._lens_ready('Test focus'):
            return
        if self.scope is None or self.camera is None:
            self._warn("Not ready", "Connect the stage and the camera first.")
            return
        spec = self._focus_channel_spec()
        if spec is None:
            self._warn("No channel", "Enable a channel to focus on first.")
            return
        if not self._stop_live():
            self._warn("Camera busy", "The live preview did not stop. Disconnect "
                                      "and reconnect the camera, then retry.")
            return
        self._all_leds_off()
        log.info("--- fine focus test on %s nm ---", spec.name)
        self._busy(True)
        self._run_async(self._do_fine_focus, self._fine_focus_done,
                        spec, self._fine_focus_params())

    def _hold_focus_camera(self, params: dict) -> bool:
        """Configure/bin/start ONCE for a run of consecutive focus sweeps.

        Every `_do_fine_focus` used to pay its own configure + bin-down +
        start + stop + bin-up: ~0.5-0.7 s of pure camera plumbing per sweep,
        and an Auto focus press runs two to four sweeps back to back with
        identical settings. Held between them, the plumbing is paid once.
        Returns whether the hold is active; `_release_focus_camera` undoes it
        and must sit in the caller's finally.
        """
        if self.camera is None:
            return False
        self.camera.configure(
            exposure_us=params["exposure_us"],
            gain_db=params["gain_db"],
            pixel_format=params["pixel_format"],
            trigger=SOFTWARE,
        )
        binned = False
        try:
            self.camera.set_binning(2)
            binned = True
        except Exception as exc:  # noqa: BLE001
            log.warning("focus binning unavailable (%s) - sweeping at full "
                        "resolution", exc)
        self.camera.start()
        self._focus_cam_held = True
        self._focus_cam_binned = binned
        return True

    def _release_focus_camera(self) -> None:
        self._focus_cam_held = False
        try:
            self.camera.stop()
        finally:
            if getattr(self, "_focus_cam_binned", False):
                try:
                    self.camera.set_binning(1)
                except Exception as exc:  # noqa: BLE001
                    log.warning("could not restore full resolution after "
                                "the sweeps: %s", exc)

    def _do_fine_focus(self, spec: ChannelSpec, params: dict):
        """Worker-thread body: configure, sweep, restore.

        Software trigger, not free-running: a free-running camera hands back
        whichever frame completes next, and at a 150 ms exposure that frame
        began integrating before the focus finished moving. The sweep then
        scores each height against the picture from the previous one, so the
        peak lands in the wrong place - which is why this focused during a
        scan (software triggered) but not from the button.

        Inside a `_hold_focus_camera` session the camera is already set up
        with these very parameters - the sweep just runs.
        """
        held = getattr(self, "_focus_cam_held", False)
        binned = False
        if not held:
            self.camera.configure(
                exposure_us=params["exposure_us"],
                gain_db=params["gain_db"],
                pixel_format=params["pixel_format"],
                trigger=SOFTWARE,
            )
            # Bin 2 around the sweep, exactly as a scan's sweeps do. This was
            # the last button-vs-scan asymmetry: at bin 1 a 50 ms focus frame
            # is noise-dominated and its contrast (~1.152, measured
            # 2026-08-20) sits ON the 1.15 min_contrast gate, so the button's
            # windows were rejected as "nothing to focus on" over tissue that
            # every scan focused happily - scans bin (focus_binning=2,
            # contrast 4.77), the button never did.
            try:
                self.camera.set_binning(2)
                binned = True
            except Exception as exc:  # noqa: BLE001
                log.warning("focus binning unavailable (%s) - sweeping at "
                            "full resolution", exc)
            self.camera.start()

        def grab():
            # Lamp on around the exposure only, as the scan does: the sweep is
            # most of the light the field ever sees, and its moves and settles
            # do not need to be lit. Measured 2026-08-23: on 9.5 ms, off
            # 9.8 ms of serial round trip per frame - ~0.4 s a press. Holding
            # the lamp on across the whole sweep would recover that but at
            # ~5x the dose on the specimen, which is the wrong trade on 385 nm
            # over tissue; the move-overlap above already removes more time
            # than the lamp toggling costs.
            waiter = getattr(self.camera, "wait_until_triggerable", None)
            if waiter is not None:
                waiter()          # in the dark - see Camera.wait_until_triggerable
            self.scope.select_channel(spec)
            try:
                return self.camera.grab(15_000)
            finally:
                self.scope.channel_off(spec)

        # Expose THROUGH the move instead of waiting for the axis to report
        # itself idle - the technique the scan has used since 2026-08-20 and
        # the button never got. Of the ~78 ms a settled step costs, only
        # ~10 ms is motion; the rest is the controller satisfying a settle
        # criterion this measurement does not need, because smearing a frame
        # over a few um of a ~60 um-wide curve is symmetric and leaves the
        # peak where it was (validated at three tissue positions x three
        # repeats: 0.4 um mean difference against a 1.0 um noise floor
        # between two settled sweeps). Worth 439 ms per swept field there,
        # and a press sweeps two to four times.
        def move_nowait(z: float) -> None:
            self.scope.move_focus(z, wait=False)

        try:
            supports = "wait" in inspect.signature(
                self.scope.move_focus).parameters
        except (TypeError, ValueError):
            supports = False

        try:
            return finefocus_sweep(
                move=self.scope.move_focus,
                grab=grab,
                move_nowait=move_nowait if supports else None,
                centre_z=self.scope.position_um()[2],
                span_um=params["span_um"],
                steps=params["steps"],
                settle_s=params["settle_s"],
                min_contrast=params["min_contrast"],
                limits=params["limits"],
                specimen_bin=int(params.get("specimen_bin", 1)),
            )
        finally:
            try:
                self.scope.channel_off(spec)
            finally:
                if not held:
                    self.camera.stop()
                    if binned:
                        try:
                            self.camera.set_binning(1)
                        except Exception as exc:  # noqa: BLE001
                            log.warning("could not restore full resolution "
                                        "after the sweep: %s", exc)

    def _fine_focus_done(self, error: str, result: object) -> None:
        self._busy(False)
        if error:
            log.error("fine focus failed: %s", error)
            self._warn("Fine focus", error)
        elif result is not None:
            for line in result.curve():
                log.info("%s", line)
            if result.moved:
                log.info("fine focus moved %+.1f um to %.1f um (%s)",
                         result.shift_um, result.best_z, result.detail)
            else:
                log.warning("fine focus did not move: %s", result.detail)
        self._refresh_position()

    def _focus_once(self) -> None:
        if not self._lens_ready('Laser focus'):
            return
        if self.scope is None:
            return
        log.info("autofocus...")
        self._run_async(self.scope.autofocus_once, self._focus_done)

    def _focus_done(self, error: str, result: object) -> None:
        if error:
            log.warning("autofocus failed: %s", error)
        elif isinstance(result, tuple):
            ok, detail = result
            log.info("autofocus %s (%s)", "succeeded" if ok else "did not lock", detail)
        self._refresh_position()
        self._refresh_af_label()
        self._refresh_laser_button()

    def _goto_fill_current(self) -> None:
        if self.scope is None:
            return
        try:
            x, y, z = self.scope.position_um()
        except Exception as exc:  # noqa: BLE001
            log.warning("could not read the position: %s", exc)
            return
        for spin, value in ((self.goto_x, x), (self.goto_y, y), (self.goto_z, z)):
            spin.setValue(value)

    def _goto_xyz(self) -> None:
        """Drive to the typed position, focus last."""
        if self.scope is None:
            self._warn("Go to position", "Connect the stage first.")
            return
        x, y, z = self.goto_x.value(), self.goto_y.value(), self.goto_z.value()
        try:
            here = self.scope.position_um()
        except Exception:  # noqa: BLE001
            here = None
        # A mistyped focus height drives the objective into the slide, and the
        # stage will not stop it. A large move is worth a second look; a small
        # one is the ordinary case and is not worth a dialog.
        if here is not None and abs(z - here[2]) > 500.0:
            if QMessageBox.question(
                self, "Go to position",
                f"Focus would move {z - here[2]:+.0f} um, from {here[2]:.1f} to "
                f"{z:.1f} um.\n\nCheck the objective cannot reach the slide.\n\n"
                f"Proceed?",
            ) != QMessageBox.Yes:
                return
        log.info("moving to (%.1f, %.1f, %.1f) um", x, y, z)

        def go():
            self.scope.move_xy(x, y)
            self.scope.move_focus(z)

        self._busy(True)
        self._run_async(go, lambda e, _r: (self._busy(False), self._goto_done(e)))

    def _goto_saved(self) -> None:
        """Drive back to the remembered position, focus last.

        Focus after XY, so the objective is never traveling towards the slide
        while the stage is still moving under it.
        """
        if self.scope is None or self.last_position is None:
            self._warn("Go to saved position", "No position has been saved yet.")
            return
        x, y, z = self.last_position
        log.info("returning to the saved position (%.1f, %.1f, %.1f) um", x, y, z)

        def go():
            self.scope.move_xy(x, y)
            self.scope.move_focus(z)

        self._busy(True)
        self._run_async(go, lambda e, _r: (self._busy(False), self._goto_done(e)))

    def _goto_corner(self, which: str) -> None:
        corner = self.corner_a if which == "a" else self.corner_b
        if self.scope is None or corner is None:
            self._warn("Go to corner", f"Corner {which.upper()} is not set.")
            return
        log.info("moving to corner %s (%.1f, %.1f)", which.upper(), *corner)
        self._run_async(self.scope.move_xy, lambda e, _r: self._goto_done(e), *corner)

    def _goto_done(self, error: str) -> None:
        if error:
            log.warning("move failed: %s", error)
        self._refresh_position()

    def _set_corner(self, which: str) -> None:
        if self.scope is None:
            return
        x, y, _ = self.scope.position_um()
        if which == "a":
            self.corner_a = (x, y)
        else:
            self.corner_b = (x, y)
        self._refresh_corner_label()
        self._update_summary()

    def _add_area(self) -> None:
        """Keep the marked corners as an area, and clear them for the next."""
        if self.corner_a is None or self.corner_b is None:
            self._warn("Add area", "Mark both corners of this area first.")
            return
        try:
            region = from_drag(self.corner_a[0], self.corner_a[1],
                               self.corner_b[0], self.corner_b[1],
                               next_name(self.regions))
        except ValueError as exc:
            self._warn("Add area", str(exc))
            return
        self.regions.append(region)
        self.corner_a = self.corner_b = None
        log.info("added %s: %s", region.name, self._describe_region(region))
        self._refresh_corner_label()
        self._refresh_areas()

    def _remove_last_area(self) -> None:
        if not self.regions:
            return
        gone = self.regions.pop()
        log.info("removed %s", gone.name)
        self._refresh_areas()

    def _clear_areas(self) -> None:
        if not self.regions:
            return
        log.info("cleared %d scan area(s)", len(self.regions))
        self.regions = []
        self._refresh_areas()

    # ------------------------------------------------------------ find the tissue

    def _save_holder(self) -> None:
        """Keep the areas listed as where 'the slide holder' searches."""
        if not self.regions:
            self._warn("Slide holder", "List the areas first: one per coverslip, each a little\n"
                       "larger than its coverslip (mark two corners, Add this area).")
            return
        self.holder = [Region(f"slide{i}", r.x0_um, r.y0_um, r.x1_um, r.y1_um)
                       for i, r in enumerate(self.regions, 1)]
        self.holder_slots = None
        log.info("slide holder saved: %s", "; ".join(
            f"{r.name} {r.x0_um:.0f},{r.y0_um:.0f} - {r.x1_um:.0f},{r.y1_um:.0f}" for r in self.holder))
        self._refresh_holder()
        self._save_soon()

    def _refresh_holder(self) -> None:
        lbl = getattr(self, "lbl_holder", None)
        if lbl is None:
            return
        self._rebuild_slot_buttons()
        chosen = self._chosen_slots()
        if self.holder:
            lbl.setText(f"slide holder: {len(self.holder)} coverslip(s); slot(s) "
                        f"{', '.join(str(i + 1) for i in chosen) or 'none'} chosen, "
                        f"{total_area_mm2([self.holder[i] for i in chosen]):.0f} mm2 to search")
        else:
            lbl.setText("no slide holder saved yet")

    def _chosen_slots(self) -> list:
        """The holder's slots to search, in order (all of them unless some were switched off)."""
        n = len(self.holder)
        if self.holder_slots is None:
            return list(range(n))
        return [i for i in range(n) if i in self.holder_slots]

    def _rebuild_slot_buttons(self) -> None:
        """One toggle per slot of the saved holder; shown when the holder is what is searched."""
        lay = getattr(self, "slot_lay", None)
        if lay is None:
            return
        if len(self.slot_buttons) != len(self.holder):
            for b in self.slot_buttons:
                lay.removeWidget(b)
                b.deleteLater()
            self.slot_buttons = []
            for i, r in enumerate(self.holder):
                b = QPushButton(f"Slot {i + 1}")
                b.setCheckable(True)
                b.setToolTip(f"Search slot {i + 1} - X {r.x0_um / 1000:.1f}-{r.x1_um / 1000:.1f} mm, "
                             f"Y {r.y0_um / 1000:.1f}-{r.y1_um / 1000:.1f} mm.\n"
                             f"Only the slots switched on are searched, and so scanned.")
                b.toggled.connect(lambda on, k=i: self._toggle_slot(k, on))
                lay.addWidget(b)
                self.slot_buttons.append(b)
        chosen = set(self._chosen_slots())
        for i, b in enumerate(self.slot_buttons):
            b.blockSignals(True)
            b.setChecked(i in chosen)
            b.blockSignals(False)
        self.slot_row.setVisible(bool(self.holder) and self.cmb_search.currentData() == "holder")

    def _toggle_slot(self, k: int, on: bool) -> None:
        chosen = set(self._chosen_slots())
        (chosen.add if on else chosen.discard)(k)
        self.holder_slots = None if chosen == set(range(len(self.holder))) else chosen
        self._refresh_holder()
        self._save_soon()

    def _search_boxes(self) -> tuple:
        """(boxes, what) for the search the Search box asks for, or ([], why not). The names the planned areas
        take (slot1, ...) are left in _search_names - None: area1, area2, ..."""
        how = self.cmb_search.currentData()
        self._search_names = None
        if how == "holder":
            if not self.holder:
                return [], ("No slide holder is saved. List one area per coverslip (a little larger\n"
                            "than the coverslip) and press 'Save areas as the slide holder' - once.")
            chosen = self._chosen_slots()
            if not chosen:
                return [], "Switch on at least one slot of the slide holder to search."
            self._search_names = [f"slot{i + 1}" for i in chosen]
            what = ("the slide holder" if len(chosen) == len(self.holder) else
                    f"slot{'s' if len(chosen) > 1 else ''} {', '.join(str(i + 1) for i in chosen)} of the slide holder")
            return [(self.holder[i].x0_um, self.holder[i].y0_um, self.holder[i].x1_um, self.holder[i].y1_um)
                    for i in chosen], what
        if how == "areas":
            if not self.regions:
                return [], "No areas are listed to search."
            return [(r.x0_um, r.y0_um, r.x1_um, r.y1_um) for r in self.regions], "the areas listed"
        if self.corner_a is None or self.corner_b is None:
            return [], "Mark both corners of the area to search first."
        return [(self.corner_a[0], self.corner_a[1], self.corner_b[0], self.corner_b[1])], "the marked corners"

    # A survey frame costs a move, the readout and the exposure: about this much
    # each on this rig, for the estimate in the question only.
    SURVEY_S_PER_FIELD = 0.35
    # Above this the depth of field is too thin for a survey that never focuses,
    # and the field too small for one to be quick.
    SURVEY_MAX_MAG = 5.0

    def _find_tissue(self) -> None:
        """Look over the search areas in the focus channel and propose scan areas (findtissue.py)."""
        if not self._lens_ready('Find the tissue'):
            return
        if self.camera is None or self.scope is None:
            self._warn("Find the tissue", "Connect the camera and the stage first.")
            return
        if self.scan is not None:
            return
        mag = float(self.obj_mag.value()) if hasattr(self, "obj_mag") else 4.0
        if mag > self.SURVEY_MAX_MAG:
            self._warn("Find the tissue",
                       f"Finding the tissue works on a low-magnification objective (up to "
                       f"{self.SURVEY_MAX_MAG:.0f}x): the survey never focuses, and at {mag:.0f}x\n"
                       f"the depth of field is too thin and the field too small for it.")
            return
        boxes, what = self._search_boxes()
        if not boxes:
            self._warn("Find the tissue", what)
            return
        if self.chk_find_then_scan.isChecked() and not self._focused_this_session():
            # One click with nothing focused yet (19 Oct 2026, user): the survey looks at whatever height the focus
            # was left at, so Auto focus runs first - over the slide the stage is on, or the first slide's middle -
            # and the one click goes on from there once it has found the specimen.
            self._autofocus_then_find(boxes)
            return
        channels = [c for c in self._read_channels_quiet() if c.enabled]
        if not channels:
            self._warn("Find the tissue", "Enable a channel first.")
            return
        want = self.fine_channel.currentText().strip() if hasattr(self, "fine_channel") else ""
        spec = next((c for c in channels if c.name == want), channels[0])
        every = int(self.cmb_survey_every.currentData() if self.cmb_survey_every.currentData()
                    is not None else 2)
        moving = every == 0
        try:
            survey = findtissue.Survey(
                boxes, self._field_um(), flip_x=self.chk_flip_x.isChecked(),
                flip_y=self.chk_flip_y.isChecked(), every=max(1, every),
                margin_um=self.spin_survey_margin.value(), split=self.chk_survey_split.isChecked(),
                names=getattr(self, "_search_names", None))
        except ValueError as exc:
            self._warn("Find the tissue", str(exc))
            return
        n_first, n_all = survey.n_planned, len(survey.cells)
        searched = sum(abs(b[2] - b[0]) * abs(b[3] - b[1]) for b in boxes) / 1e6
        if moving:
            strips = survey.strips()
            glide = sum(abs(s[3] - s[2]) for s in strips) / 1000.0 / self.SURVEY_SPEED_MM_S
            how = (f"The stage glides along {len(strips)} strips without stopping, the camera "
                   f"taking {spec.name} nm frames on the move (short exposures) - about "
                   f"{format_duration(glide + 0.4 * len(strips) + 3)}.")
        else:
            how = (f"The stage looks at {n_first} of {n_all} fields in {spec.name} nm "
                   f"({spec.exposure_us / 1000:.1f} ms), then at the fields where tissue runs on - "
                   f"about {format_duration(self.SURVEY_S_PER_FIELD * n_first)} to "
                   f"{format_duration(self.SURVEY_S_PER_FIELD * n_all)}.")
        text = (f"Find the tissue in {what}?\n\n"
                f"{len(boxes)} area(s), {searched:.0f} mm2. {how}\n\n"
                f"The focus stays where it is: focus on tissue on one of the slides first. "
                f"The laser is off during the look. The stage returns here afterwards, and "
                f"you see the proposal before anything changes.")
        if self.chk_find_then_scan.isChecked():
            # One click for the lot (Then scan the areas found, without asking): not asked here either
            log.info("find the tissue in %s, then the scan, without asking: %s", what, how)
        elif QMessageBox.question(self, "Find the tissue", text,
                                  QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
            return
        if not self._stop_live():
            self._warn("Camera busy", "The live preview did not stop.")
            return
        self._all_leds_off()
        self._busy(True)
        dlg = QProgressDialog("Looking for the tissue...", "Stop", 0, n_all, self)
        dlg.setWindowTitle("Find the tissue")
        dlg.setWindowModality(Qt.NonModal)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.setMinimumWidth(420)
        dlg.setValue(0)
        dlg.show()
        self._survey_progress = dlg
        self._survey_abort = False
        dlg.canceled.connect(lambda: setattr(self, "_survey_abort", True))
        reporter = CalibrationReporter()
        reporter.progressed.connect(self._on_survey_progress)
        reporter.framed.connect(self._show_frame)
        self._survey_reporter = reporter
        self._set_view_mode("live")
        log.info("find the tissue: %s, %d area(s), %d of %d fields first, %s nm at %.0f us",
                 what, len(boxes), n_first, n_all, spec.name, spec.exposure_us)
        self._survey_grid_fields = n_all
        stream = moving and self.SURVEY_STREAM and hasattr(self.camera, "grab_stamped")
        if not moving:
            worker = self._do_find_tissue
        else:
            worker = self._do_find_tissue_stream if stream else self._do_find_tissue_moving
        self._run_async(worker,
                        self._find_tissue_done,
                        {"survey": survey, "spec": spec, "what": what,
                         # one click: the scan drives off from wherever the look ends
                         "stay": self.chk_find_then_scan.isChecked(),
                         "pixel_format": self.fmt_combo.currentText(),
                         "binning": self.image_binning(), "reporter": reporter})

    # The survey without stopping (findtissue.Survey.strips): the stage glides along
    # each column of fields while the camera takes frames as fast as it can.
    # Finding tissue needs a map at 40 um, not a sharp picture, so the exposure is
    # cut to keep the smear within SURVEY_BLUR_UM, and each frame is placed where
    # the stage was at the middle of its exposure - Y polled all along the strip,
    # interpolated at the moment the trigger went out plus half the exposure
    # (Camera.last_trigger_s; a callback after the exposure can run late, when
    # another thread holds the interpreter).
    # At 4 x 4 binning the camera gives a frame every 29 ms however small the frame
    # (the sensor's readout), so the speed is the camera's: 0.9 field per frame,
    # some 80 mm/s - asked for, and brought down after the first strip if need be.
    SURVEY_SPEED_MM_S = 80.0
    SURVEY_BLUR_UM = 40.0
    # Frames along a strip overlap by at least this much of a field: the speed of
    # the next strip comes down if the camera cannot keep up.
    SURVEY_FRAME_OVERLAP = 0.1
    # Frames on the move are binned 4 x 4: the map needs 40 um pixels (7 um at
    # bin 4), binning sums the light - 4 x the signal of the scan's bin 2 at the
    # same exposure - and a quarter of the bytes reads out sooner. The stored dark
    # reference is for the scan's binning, so the survey takes its own dark frame.
    SURVEY_BINNING = 4
    # Strip ends: close enough to start (or to have stopped), with no settling -
    # a frame that is placed where it was taken needs no 1 um arrival.
    SURVEY_NEAR_UM = 30.0

    def _do_find_tissue_moving(self, params: dict) -> dict:
        """Worker: the survey without stopping - glide each strip, frames on the fly, then the plan."""
        import threading as _threading                              # noqa: PLC0415
        survey: findtissue.Survey = params["survey"]
        spec = params["spec"]
        reporter = params.get("reporter")
        x0, y0, _z0 = (float(v) for v in self.scope.position_um())
        laser_was = bool(self.scope.laser_on())
        flat_path = self.flat_reference_path(spec.name)
        if flat_path.exists():
            try:
                survey.flat_src = np.load(str(flat_path))
            except Exception as exc:  # noqa: BLE001
                log.warning("find the tissue: could not read %s: %s", flat_path.name, exc)
        speed = float(params.get("speed_mm_s") or self.SURVEY_SPEED_MM_S)
        top = self.scope.y_max_speed_mm_s()
        if top:
            speed = min(speed, top)
        exposure = float(min(spec.exposure_us, 1000.0 * self.SURVEY_BLUR_UM / speed))
        fov_y = survey.fov[1]
        strips = survey.strips()
        stats = {"strips": len(strips), "frames": 0, "speed_mm_s": [], "frame_s": [], "poll_s": [],
                 "gaps_filled": 0, "exposure_us": exposure}
        gaps = []
        t0 = time.monotonic()
        aborted = False
        try:
            if laser_was:
                self.scope.enable_laser(False)
            self.camera.configure(exposure_us=exposure, gain_db=float(getattr(spec, "gain_db", 0.0)),
                                  pixel_format=str(params["pixel_format"]), trigger=SOFTWARE)
            binning = int(params.get("survey_binning") or self.SURVEY_BINNING)
            try:
                self.camera.set_binning(binning)
            except Exception as exc:  # noqa: BLE001
                log.warning("find the tissue: could not set binning %s: %s", binning, exc)
            self.camera.start()
            # the dark at exactly these settings, lamps off (all off since _find_tissue)
            survey.dark_src = np.asarray(self.camera.grab(timeout_ms=self.GRAB_TIMEOUT_MS), np.float32)
            self.scope.select_channel(spec, settle=True)

            def near(x_t, y_t):
                if hasattr(self.scope, "wait_xy_near"):
                    self.scope.wait_xy_near(x_t, y_t, self.SURVEY_NEAR_UM)
                elif hasattr(self.scope, "wait_xy_arrived"):
                    self.scope.wait_xy_arrived(x_t, y_t)
                else:
                    self.scope.wait_xy_idle()

            for k, (area, x, y_from, y_to) in enumerate(strips):
                if getattr(self, "_survey_abort", False):
                    aborted = True
                    break
                self.scope.move_xy(x, y_from, wait=False)
                near(x, y_from)
                samples: list = []
                stop = _threading.Event()

                def poll():
                    # stamped when the answer is back: the position read is the one the controller had
                    # as it answered (measured 12 Oct 2026: stamped mid-way through the ~12 ms round
                    # trip, frames on up and down strips sat 6 ms - 250 um at 40 mm/s - apart, and the
                    # boxes came out that much long in Y; re-placed 6 ms on, they met run C's)
                    while not stop.is_set():
                        a = time.perf_counter()
                        y = self.scope.y_um()
                        b = time.perf_counter()
                        samples.append((b, y, b - a))
                poller = _threading.Thread(target=poll, name="survey-y", daemon=True)
                poller.start()
                frames = []

                def take(after=None):
                    before = getattr(self.camera, "last_trigger_s", None)
                    t_call = time.perf_counter()
                    frame = self.camera.grab(timeout_ms=self.GRAB_TIMEOUT_MS, after_exposure=after) \
                        if after is not None else self.camera.grab(timeout_ms=self.GRAB_TIMEOUT_MS)
                    t_trig = getattr(self.camera, "last_trigger_s", None)
                    if t_trig is None or t_trig == before:
                        t_trig = t_call                      # a camera that does not say: about when asked
                    frames.append((t_trig + exposure / 2e6, survey._thumb(frame)))
                    if reporter is not None and len(frames) % 6 == 1:
                        small, st = prepare_preview(frame)
                        reporter.framed.emit(small, st)

                try:
                    while not samples:
                        time.sleep(0.001)
                    take()                                   # the strip's first frame, standing still
                    self.scope.glide_y(y_to, speed)
                    deadline = time.perf_counter() + abs(y_to - y_from) / 1000.0 / speed + 5.0
                    while True:
                        take()
                        if abs(samples[-1][1] - y_to) < self.SURVEY_NEAR_UM or time.perf_counter() > deadline:
                            break
                        if getattr(self, "_survey_abort", False):
                            self.scope.stop()
                            aborted = True
                            break
                    if not aborted:
                        # and its last, as the stage stops: the strip's ends are where a frame on the
                        # move most often falls just short. The stage is sent on to the next strip as
                        # soon as that frame's exposure is over, while it reads out.
                        nxt = strips[k + 1] if k + 1 < len(strips) else None
                        take(after=(lambda n=nxt: self.scope.move_xy(n[1], n[2], wait=False)) if nxt else None)
                finally:
                    stop.set()
                    poller.join(2.0)
                snap = list(samples)                     # one copy, should the poller outlive its join
                ts = np.array([s[0] for s in snap])
                ys = np.array([s[1] for s in snap])
                placed = []
                for t_mid, thumb in frames:
                    y = float(np.interp(t_mid, ts, ys))
                    survey.add_at(None, x, y, area, thumb=thumb).strip = k
                    placed.append(y)
                # kept for a look later: where the stage was when, and when each frame was taken
                survey.glide_log.append({"strip": k, "area": area, "x": x, "y_from": y_from, "y_to": y_to,
                                         "t": ts, "y": ys, "frames_t": np.array([f[0] for f in frames])})
                stats["frames"] += len(frames)
                if len(frames) > 1:
                    period = float(np.median(np.diff([f[0] for f in frames])))
                    stats["frame_s"].append(period)
                stats["poll_s"].append(float(np.median([s[2] for s in samples])) if samples else 0.0)
                stats["speed_mm_s"].append(speed)
                # coverage along the strip: any stretch no frame saw is looked at, stopped, at the end
                lo, hi = min(y_from, y_to), max(y_from, y_to)
                edges = sorted(placed)
                for a_, b_ in zip([lo - fov_y / 2.0] + [e + fov_y / 2.0 for e in edges],
                                  [e - fov_y / 2.0 for e in edges] + [hi + fov_y / 2.0]):
                    if b_ - a_ > findtissue.SURVEY_OVERLAP * fov_y:
                        gaps.append((area, x, min(hi, max(lo, (a_ + b_) / 2.0))))
                # the next strip: no faster than keeps frames overlapping
                if len(frames) > 1:
                    keep = (1.0 - self.SURVEY_FRAME_OVERLAP) * fov_y / 1000.0 / max(period, 1e-3)
                    if keep < 0.99 * speed:
                        speed = keep
                        log.info("find the tissue: the camera takes a frame every %.0f ms - next strips at "
                                 "%.0f mm/s", 1000 * period, speed)
                if reporter is not None:
                    reporter.progressed.emit(k + 1, len(strips), f"strip {k + 1} of {len(strips)}: "
                                                                 f"{stats['frames']} frames on the move")
            for area, x, y in ([] if aborted else gaps):
                self.scope.move_xy(x, y, wait=False)
                near(x, y)
                survey.add_at(self.camera.grab(timeout_ms=self.GRAB_TIMEOUT_MS), x, y, area)
                stats["gaps_filled"] += 1
        finally:
            try:
                self.scope.channel_off(spec, wait=True)
            finally:
                try:
                    self.camera.stop()
                finally:
                    self.scope.move_xy(x0, y0)
                    if laser_was:
                        self.scope.enable_laser(True)
        seconds = time.monotonic() - t0
        boxes = []
        if not aborted:
            survey.finish()
            boxes = survey.plan()
        log.info("find the tissue without stopping: %d strips, %d frames, %d gap(s) filled, %.0f us exposure, "
                 "speed %s mm/s, a frame every %s ms, Y read in %s ms, %.1f s",
                 stats["strips"], stats["frames"], stats["gaps_filled"], stats["exposure_us"],
                 "/".join(f"{v:.0f}" for v in sorted(set(round(s) for s in stats["speed_mm_s"]))),
                 f"{1000 * np.median(stats['frame_s']):.0f}" if stats["frame_s"] else "-",
                 f"{1000 * np.median(stats['poll_s']):.1f}" if stats["poll_s"] else "-", seconds)
        return {"survey": survey, "boxes": boxes, "seconds": seconds, "aborted": aborted,
                "what": params["what"], "moving": stats}

    # The survey on a free-running camera: it streams at the sensor's own rate
    # (57 frames/s at bin 4, against ~34 triggered one by one), each frame stamped on the camera's clock, which is mapped onto the
    # host's - where the stage's Y is read - by latching both. Frames between
    # strips, while the stage turns, fall outside every strip's time and are
    # dropped. Used when the camera can stamp its frames (Camera.grab_stamped).
    SURVEY_STREAM = True
    SURVEY_SPEED_MAX_MM_S = 150.0
    # The ADC stays at the scan's 12 bits: at 10 the camera ran 10% faster, but its
    # dark level drifted after the switch (12 Oct 2026: the first slides' glass came
    # out as bright as faint tissue, in stripes) - and the stage, at 100 mm/s, is
    # the limit before the frame rate is. None: leave the ADC as configured.
    SURVEY_ADC = None
    # The camera's frame timestamp to the middle of the exposure, s, on the
    # host's clock (measured on the rig, 12 Oct 2026 - see _place_stream).
    SURVEY_STAMP_TO_MID_S = 0.0

    def _do_find_tissue_stream(self, params: dict) -> dict:
        """Worker: the survey without stopping, on a free-running camera - then the plan."""
        import threading as _threading                              # noqa: PLC0415
        survey: findtissue.Survey = params["survey"]
        spec = params["spec"]
        reporter = params.get("reporter")
        x0, y0, _z0 = (float(v) for v in self.scope.position_um())
        laser_was = bool(self.scope.laser_on())
        flat_path = self.flat_reference_path(spec.name)
        if flat_path.exists():
            try:
                survey.flat_src = np.load(str(flat_path))
            except Exception as exc:  # noqa: BLE001
                log.warning("find the tissue: could not read %s: %s", flat_path.name, exc)
        fov_y = survey.fov[1]
        strips = survey.strips()
        # From whichever end costs less travel, snaking back from the far one (23 Oct 2026: left on the last slide by
        # the scan before, the stage took 1.75 s to reach the first slide's first strip). In the one click the
        # scan then starts at the first slide, so the look ends there if it can: the travel counted is to the
        # first strip and, from the last, back to the first slide.
        if len(strips) > 1:
            first_x, last_x = strips[0][1], strips[-1][1]
            onward = abs(first_x - x0) + (abs(last_x - first_x) if params.get("stay") else 0.0)
            back = abs(last_x - x0)
            if back < onward:
                strips = [(a, x, y_to, y_from) for a, x, y_from, y_to in reversed(strips)]
        # not the Y axis' maxspeed setting (100 mm/s here): that is the speed of moves that ask for none, and a
        # glide asks for its own - 136 mm/s on the rig, 12 Oct 2026, with the device's settings untouched
        top = self.SURVEY_SPEED_MAX_MM_S
        gain = float(getattr(spec, "gain_db", 0.0))
        stats = {"strips": len(strips), "frames": 0, "frames_dropped": 0, "gaps_filled": 0, "stream": True}
        t0 = time.monotonic()
        aborted = False
        samples: list = []                                   # (host s, Y um), all survey long
        grabbed: list = []                                   # (camera ns, thumbnail)
        stop = _threading.Event()
        poller = grabber = None
        early: list = []
        try:
            if laser_was:
                self.scope.enable_laser(False)
            # the speed the stream allows: frames 1 - SURVEY_FRAME_OVERLAP of a field apart, no faster than the
            # stage, and the exposure that keeps the smear within SURVEY_BLUR_UM at it
            exposure = 300.0
            self.camera.configure(exposure_us=exposure, gain_db=gain, pixel_format=str(params["pixel_format"]),
                                  trigger="free")
            self.camera.set_binning(int(params.get("survey_binning") or self.SURVEY_BINNING))
            if self.SURVEY_ADC:
                self.camera.set_adc_bit_depth(self.SURVEY_ADC)
            for _ in range(2):
                fps = self.camera.frame_rate() or 30.0
                speed = min(self.SURVEY_SPEED_MAX_MM_S, top,
                            (1.0 - self.SURVEY_FRAME_OVERLAP) * fov_y / 1000.0 * fps)
                exposure = float(min(spec.exposure_us, 1000.0 * self.SURVEY_BLUR_UM / speed))
                self.camera.set_exposure(exposure)
            stats.update(exposure_us=exposure, speed_mm_s=speed, fps=fps)
            self.camera.start()
            # the dark at exactly these settings, lamps off (all off since _find_tissue)
            for _ in range(2):
                self.camera.grab_stamped()
            survey.dark_src = np.mean([np.asarray(self.camera.grab_stamped()[0], np.float32)
                                       for _ in range(3)], axis=0)
            clock0 = self.camera.clock_pair()
            self.scope.select_channel(spec, settle=True)

            polling = _threading.Event()                 # cleared while the stage turns: the line is its

            fastest = [float("inf")]

            def poll():
                # stamped when the answer is back (the position the controller had as it answered) - as the
                # question went out plus the quickest round trip seen, not as this thread next runs: with the
                # finished slide planned beside it, the reply was read up to ~40 ms late and an old Y came out
                # with a late time, bunching the next strip's first frames and leaving a 5-mm hole after them
                # (23 Oct 2026: one at the start of every slide's first strip, each a stop to fill, 1.7 s)
                while not stop.is_set():
                    if not polling.wait(0.05):
                        continue
                    t_ask = time.perf_counter()
                    y = self.scope.y_um()
                    fastest[0] = min(fastest[0], time.perf_counter() - t_ask)
                    samples.append((t_ask + fastest[0], y))

            def grab():
                n = 0
                while not stop.is_set():
                    try:
                        frame, ns = self.camera.grab_stamped(timeout_ms=1000)
                    except Exception as exc:  # noqa: BLE001
                        if not stop.is_set():
                            log.warning("find the tissue: a frame was lost: %s", exc)
                        continue
                    grabbed.append((ns, survey._thumb(frame)))
                    n += 1
                    if reporter is not None and n % 15 == 1:
                        small, st = prepare_preview(frame)
                        reporter.framed.emit(small, st)

            poller = _threading.Thread(target=poll, name="survey-y", daemon=True)
            grabber = _threading.Thread(target=grab, name="survey-frames", daemon=True)
            polling.set()
            poller.start()
            grabber.start()
            while not samples:
                time.sleep(0.001)

            def near(x_t, y_t, x_only=False):
                # the turn: the poller paused, so this has the serial line to itself; within a slide Y is
                # already where the last strip left it, so only X is waited for
                polling.clear()
                try:
                    if x_only and hasattr(self.scope, "wait_x_near"):
                        self.scope.wait_x_near(x_t, self.SURVEY_NEAR_UM)
                    elif hasattr(self.scope, "wait_xy_near"):
                        self.scope.wait_xy_near(x_t, y_t, self.SURVEY_NEAR_UM)
                    else:
                        self.scope.wait_xy_arrived(x_t, y_t)
                finally:
                    polling.set()

            windows: list = []                               # (area, x, host start, host end, Y or None)
            placed_upto = [0]                                # windows already placed

            def place(area_done=None):
                """Frames into the survey for the windows closed so far, on this thread (on a thread of its
                own it took the interpreter from the camera's and the stage's: 12 Oct 2026, 9 gaps instead of
                1 and 2.5 s slower), then the slide just finished planned on a thread while the stage goes on."""
                stats["frames"] += self._place_stream(survey, grabbed, samples, windows[placed_upto[0]:], clock0,
                                                      self.camera.clock_pair(), exposure)
                placed_upto[0] = len(windows)
                if area_done is not None:
                    th = _threading.Thread(target=survey.plan_early, args=(area_done,), name="survey-plan",
                                           daemon=True)
                    th.start()
                    early.append(th)

            for k, (area, x, y_from, y_to) in enumerate(strips):
                if getattr(self, "_survey_abort", False):
                    aborted = True
                    break
                same_slide = k > 0 and strips[k - 1][0] == area
                self.scope.move_xy(x, y_from, wait=False)
                near(x, y_from, x_only=same_slide)
                t_s = time.perf_counter()
                time.sleep(1.0 / max(fps, 1.0))          # a frame at the strip's start, standing still
                self.scope.glide_y(y_to, speed)
                deadline = time.perf_counter() + abs(y_to - y_from) / 1000.0 / speed + 5.0
                while abs(samples[-1][1] - y_to) >= self.SURVEY_NEAR_UM and time.perf_counter() < deadline:
                    if getattr(self, "_survey_abort", False):
                        self.scope.stop()
                        aborted = True
                        break
                    time.sleep(0.002)
                # the stage at the strip's end: frames for one more frame time, then on
                time.sleep(1.0 / max(fps, 1.0))
                windows.append((area, x, t_s, time.perf_counter(), None))
                if aborted:
                    break
                last_of_area = k + 1 == len(strips) or strips[k + 1][0] != area
                if last_of_area:
                    place(area)
                if reporter is not None:
                    reporter.progressed.emit(k + 1, len(strips), f"strip {k + 1} of {len(strips)} on the move")
            # any stretch of a strip no frame saw: looked at, stopped, at the end
            if not aborted:
                for th in early:
                    th.join(30.0)                        # the last slide's frames in, before looking for gaps
                for area, x, y in self._stream_gaps(survey, strips, fov_y):
                    self.scope.move_xy(x, y, wait=False)
                    near(x, y)
                    t_s = time.perf_counter()
                    time.sleep(2.5 / max(fps, 1.0))
                    windows.append((area, x, t_s, time.perf_counter(), y))
                    stats["gaps_filled"] += 1
                time.sleep(0.05)
                place()
        finally:
            stop.set()
            for t in (poller, grabber):
                if t is not None:
                    t.join(3.0)
            try:
                self.scope.channel_off(spec, wait=True)
            finally:
                try:
                    self.camera.stop()
                    # back to how the scan and the preview expect it: full sensor, 12-bit, triggered
                    self.camera.configure(exposure_us=float(spec.exposure_us), gain_db=gain,
                                          pixel_format=str(params["pixel_format"]), trigger=SOFTWARE)
                except Exception as exc:  # noqa: BLE001
                    log.warning("find the tissue: could not restore the camera: %s", exc)
                finally:
                    if not params.get("stay") or aborted:
                        self.scope.move_xy(x0, y0)
                    if laser_was:
                        self.scope.enable_laser(True)
        for th in early:
            th.join(30.0)
        seconds = time.monotonic() - t0
        stats["frames_dropped"] = len(grabbed) - stats["frames"]
        boxes = []
        if not aborted:
            survey.finish()
            boxes = survey.plan()
            stats["planned_early"] = list(getattr(survey, "reused", []))
        log.info("find the tissue on a free-running camera: %d strips, %d frames placed (%d between strips "
                 "dropped), %d gap(s) filled, %.0f us exposure, %.1f frames/s, %.0f mm/s, %d area(s) planned "
                 "during the look, %.1f s", stats["strips"], stats["frames"], stats["frames_dropped"],
                 stats["gaps_filled"], stats.get("exposure_us", 0), stats.get("fps", 0),
                 stats.get("speed_mm_s", 0), len(stats.get("planned_early", [])), seconds)
        return {"survey": survey, "boxes": boxes, "seconds": seconds, "aborted": aborted,
                "what": params["what"], "moving": stats}

    def _place_stream(self, survey, grabbed, samples, windows, clock0, clock1, exposure_us) -> int:
        """Put the streamed frames of these windows into the survey: each frame's camera time mapped onto the
        host clock by the two latched pairs, moved to the middle of its exposure, and given the Y the stage had
        then (interpolated from the polled positions; a stopped window's own Y). Returns how many."""
        (h0, c0), (h1, c1) = clock0, clock1
        rate = (h1 - h0) / max((c1 - c0) * 1e-9, 1e-9) if c1 != c0 else 1.0
        # one copy of the positions: the poller is still adding to them (at the application's 0.5 ms switch
        # interval it added one between reading their times and their Ys - "fp and xp are not of the same
        # length", the look lost; 2026-10-16)
        snap = list(samples)
        ts = np.array([s[0] for s in snap])
        ys = np.array([s[1] for s in snap])
        n = 0
        frames = list(grabbed)
        hosts = np.array([h0 + (ns - c0) * 1e-9 * rate for ns, _ in frames]) \
            + self.SURVEY_STAMP_TO_MID_S + exposure_us / 2e6
        for area, x, t_s, t_e, y_fixed in windows:
            idx = np.nonzero((hosts >= t_s) & (hosts <= t_e))[0]
            placed = []
            for i in idx:
                y = float(y_fixed) if y_fixed is not None else float(np.interp(hosts[i], ts, ys))
                cell = survey.add_at(None, x, y, area, thumb=frames[i][1])
                cell.strip = len(survey.glide_log)
                placed.append(y)
                n += 1
            sel = (ts >= t_s - 0.05) & (ts <= t_e + 0.05)
            survey.glide_log.append({"strip": len(survey.glide_log), "area": area, "x": x,
                                     "y_from": placed[0] if placed else 0.0,
                                     "y_to": placed[-1] if placed else 0.0, "t": ts[sel], "y": ys[sel],
                                     "frames_t": hosts[idx]})
        return n

    def _stream_gaps(self, survey, strips, fov_y) -> list:
        """(area, x, y) of each stretch of a strip that no placed frame saw."""
        out = []
        for area, x, y_from, y_to in strips:
            lo, hi = min(y_from, y_to), max(y_from, y_to)
            ys = sorted(c.y_um for c in survey.cells if c.row == -1 and c.area == area and abs(c.x_um - x) < 1.0)
            for a_, b_ in zip([lo - fov_y / 2.0] + [e + fov_y / 2.0 for e in ys],
                              [e - fov_y / 2.0 for e in ys] + [hi + fov_y / 2.0]):
                if b_ - a_ > findtissue.SURVEY_OVERLAP * fov_y:
                    out.append((area, x, min(hi, max(lo, (a_ + b_) / 2.0))))
        return out

    def _on_survey_progress(self, done: int, total: int, what: str) -> None:
        dlg = getattr(self, "_survey_progress", None)
        if dlg is not None:
            dlg.setMaximum(max(1, total))
            dlg.setValue(min(done, total))
            dlg.setLabelText(what)
        self.statusBar().showMessage(what)

    def _do_find_tissue(self, params: dict) -> dict:
        """Worker: the look itself - move, take a frame, hand it to the survey - then the plan."""
        survey: findtissue.Survey = params["survey"]
        spec = params["spec"]
        reporter = params.get("reporter")
        x0, y0, _z0 = (float(v) for v in self.scope.position_um())
        laser_was = bool(self.scope.laser_on())
        flat_path = self.flat_reference_path(spec.name)
        if flat_path.exists():
            try:
                survey.flat_src = np.load(str(flat_path))
            except Exception as exc:  # noqa: BLE001
                log.warning("find the tissue: could not read %s: %s", flat_path.name, exc)
        dark = DarkReference.load(self.dark_reference_path(getattr(spec, "gain_db", 0.0)))
        t0 = time.monotonic()
        aborted = False
        n_all = len(survey.cells)
        try:
            if laser_was:
                self.scope.enable_laser(False)
            self.camera.configure(exposure_us=float(spec.exposure_us),
                                  gain_db=float(getattr(spec, "gain_db", 0.0)),
                                  pixel_format=str(params["pixel_format"]), trigger=SOFTWARE)
            try:
                self.camera.set_binning(int(params["binning"]))
            except Exception as exc:  # noqa: BLE001
                log.warning("find the tissue: could not set binning %s: %s", params["binning"], exc)
            self.camera.start()
            self.scope.select_channel(spec, settle=True)
            at = (x0, y0)
            while True:
                if getattr(self, "_survey_abort", False):
                    aborted = True
                    break
                pos = survey.next_position(at)
                if pos is None:
                    break
                if hasattr(self.scope, "wait_xy_arrived"):
                    # on target and still, not the controller's idle - 120-230 ms sooner a field
                    # (Scope.wait_xy_arrived), as the scan moves
                    self.scope.move_xy(pos[0], pos[1], wait=False)
                    self.scope.wait_xy_arrived(pos[0], pos[1])
                else:
                    self.scope.move_xy(pos[0], pos[1])
                frame = self.camera.grab(timeout_ms=self.GRAB_TIMEOUT_MS)
                if survey.dark_src is None and dark is not None:
                    survey.dark_src = dark.at(spec.exposure_us, frame.shape)
                survey.add(frame)
                at = pos
                n = survey.n_visited
                if reporter is not None:
                    if n % 3 == 1:
                        small, stats = prepare_preview(frame)
                        reporter.framed.emit(small, stats)
                    reporter.progressed.emit(
                        n, max(n_all, n), f"{survey.phase}: field {n} looked at "
                                          f"({survey.n_planned} first, then where tissue runs on)")
        finally:
            try:
                self.scope.channel_off(spec, wait=True)
            finally:
                try:
                    self.camera.stop()
                finally:
                    self.scope.move_xy(x0, y0)
                    if laser_was:
                        self.scope.enable_laser(True)
        seconds = time.monotonic() - t0
        boxes = [] if aborted else survey.plan()
        return {"survey": survey, "boxes": boxes, "seconds": seconds, "aborted": aborted,
                "what": params["what"]}

    def _find_tissue_done(self, error: str, result) -> None:
        dlg = getattr(self, "_survey_progress", None)
        if dlg is not None:
            dlg.close()
            self._survey_progress = None
        self._busy(False)
        if error:
            log.error("find the tissue failed: %s", error)
            self._warn("Find the tissue", f"The look failed:\n{error}")
            return
        survey, boxes = result["survey"], result["boxes"]
        log.info("find the tissue: %d field(s) looked at in %.1f s (%.2f s each), threshold %s, "
                 "contrast %.2f, %d area(s) proposed%s", survey.n_visited, result["seconds"],
                 result["seconds"] / max(1, survey.n_visited),
                 "-" if survey.threshold is None else f"{survey.threshold:.0f}", survey.contrast,
                 len(boxes), " (stopped)" if result["aborted"] else "")
        if result["aborted"]:
            self.statusBar().showMessage("Find the tissue: stopped - nothing changed")
            return
        saved = self._save_tissue_survey_soon(survey, boxes, result)
        if not boxes:
            self._warn("Find the tissue",
                       "No tissue was found: the frames show no level that splits tissue from "
                       "glass. Is the focus on the specimen, and the channel the brightest?")
            return
        auto = self.chk_find_then_scan.isChecked()
        if auto or self._confirm_tissue_plan(survey, boxes, result, saved):
            self.regions = [Region(b.name, b.x0_um, b.y0_um, b.x1_um, b.y1_um) for b in boxes]
            self.corner_a = self.corner_b = None
            log.info("find the tissue: areas set - %s", "; ".join(
                f"{b.name} {b.x0_um:.0f},{b.y0_um:.0f} - {b.x1_um:.0f},{b.y1_um:.0f}" for b in boxes))
            self._refresh_corner_label()
            self._refresh_areas()
            if auto:
                edge = [b.name for b in boxes if b.at_edge]
                if edge:
                    log.warning("find the tissue: the tissue reaches the edge of the search in %s - "
                                "scanning the areas found anyway (the saved overviews show where)",
                                ", ".join(edge))
                self.statusBar().showMessage(f"Find the tissue: {len(boxes)} area(s) found - scanning them",
                                             10000)
                log.info("find the tissue: scanning the areas found, as asked")
                QTimer.singleShot(0, lambda: self._start_scan(ask=False))

    def _save_tissue_survey_soon(self, survey, boxes, result) -> Optional[Path]:
        """Where the survey will be saved - written on a thread, so the proposal does not wait for it (some
        seconds after a survey without stopping)."""
        out = self._flat_ref_dir() / "tissue_surveys" / time.strftime("%Y%m%d_%H%M%S")
        threading.Thread(target=self._save_tissue_survey, args=(survey, boxes, result, out),
                         name="survey-save", daemon=True).start()
        return out

    def _save_tissue_survey(self, survey, boxes, result, out: Optional[Path] = None) -> Optional[Path]:
        """The overviews and the plan, beside the window's other data, for a look later."""
        try:
            out = out or self._flat_ref_dir() / "tissue_surveys" / time.strftime("%Y%m%d_%H%M%S")
            out.mkdir(parents=True, exist_ok=True)
            for a in range(len(survey.search)):
                rgb = np.ascontiguousarray(findtissue.overview_rgb(survey, a, boxes))
                QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.shape[1] * 3,
                       QImage.Format_RGB888).save(str(out / f"search{a + 1}.png"))
            # every frame, where it was placed, and each strip's timing (a survey without stopping) -
            # some tens of MB and seconds to write, so only when asked (SAVE_SURVEY_FRAMES)
            if getattr(self, "SAVE_SURVEY_FRAMES", False):
                free = [c for c in survey.cells if c.visited and c.thumb is not None]
                np.savez_compressed(
                    str(out / "frames.npz"), x=np.array([c.x_um for c in free]),
                    y=np.array([c.y_um for c in free]), area=np.array([c.area for c in free]),
                    strip=np.array([getattr(c, "strip", -1) for c in free]),
                    thumbs=np.array([c.thumb for c in free], np.float16),
                    **{f"glide{g['strip']}_{k}": np.asarray(v) for g in survey.glide_log
                       for k, v in g.items() if k in ("t", "y", "frames_t")},
                    glides=np.array([[g["strip"], g["area"], g["x"], g["y_from"], g["y_to"]]
                                     for g in survey.glide_log] or np.zeros((0, 5))))
            # the maps themselves, for a look (or a re-plan) later
            np.savez_compressed(str(out / "maps.npz"), **{
                f"search{a + 1}_{k}": v for a in range(len(survey.search))
                for k, v in zip(("img", "seen", "origin"), (lambda m: (m[0], m[1], np.array(m[2])))(
                    survey.tissue_map(a)))})
            (out / "plan.json").write_text(json.dumps({
                "search_um": survey.search, "field_um": survey.fov, "every": survey.every,
                "flip_x": survey.flip_x, "flip_y": survey.flip_y, "threshold": survey.threshold,
                "contrast": survey.contrast, "fields_looked_at": survey.n_visited,
                "fields_in_search": len(survey.cells), "seconds": round(result["seconds"], 1),
                "looked_at_um": [(round(c.x_um, 1), round(c.y_um, 1)) for c in survey.order],
                "boxes": [{"name": b.name, "search": b.area + 1, "x0_um": b.x0_um, "y0_um": b.y0_um,
                           "x1_um": b.x1_um, "y1_um": b.y1_um, "tissue_mm2": round(b.tissue_mm2, 2),
                           "pieces": b.pieces, "at_edge": list(b.at_edge)} for b in boxes],
                "specks": {str(a + 1): len(v) for a, v in survey.specks.items()},
                "not_tissue": {str(a + 1): len(v) for a, v in survey.not_tissue.items()},
            }, indent=1), encoding="utf-8")
            return out
        except Exception as exc:  # noqa: BLE001
            log.warning("find the tissue: could not save the survey: %s", exc)
            return None

    def _confirm_tissue_plan(self, survey, boxes, result, saved) -> bool:
        """Show the overviews with the proposed areas; True to use them."""
        dlg = QDialog(self)
        dlg.setWindowTitle("Find the tissue - proposed areas")
        lay = QVBoxLayout(dlg)
        pics = QHBoxLayout()
        screen = self.screen().availableGeometry() if self.screen() else None
        tall = int(0.62 * screen.height()) if screen else 600
        wide = int(0.9 * screen.width() / max(1, len(survey.search))) if screen else 300
        for a in range(len(survey.search)):
            rgb = np.ascontiguousarray(findtissue.overview_rgb(survey, a, boxes))
            img = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.shape[1] * 3,
                         QImage.Format_RGB888).copy()
            lbl = QLabel()
            lbl.setPixmap(QPixmap.fromImage(img).scaled(wide, tall, Qt.KeepAspectRatio,
                                                         Qt.SmoothTransformation))
            lbl.setToolTip(survey.label(a))
            pics.addWidget(lbl)
        lay.addLayout(pics)
        fov, overlap = self._field_um(), self.overlap_spin.value() / 100.0
        usable = self.usable_spin.value() / 100.0
        mv = result.get("moving")
        seen_how = (f"Looked at the whole search without stopping - {mv['strips']} strips, {mv['frames']} "
                    f"frames - in {format_duration(result['seconds'])}." if mv else
                    f"Looked at {survey.n_visited} of {len(survey.cells)} fields in "
                    f"{format_duration(result['seconds'])}.")
        lines = [f"{seen_how} Green: tissue found; orange: the proposed "
                 f"areas; magenta: left out - specks far from any section, coverslip rims, the label end; dark blue: "
                 f"fields not looked at (inside an area, so scanned anyway)."]
        searched = sum(abs(b[2] - b[0]) * abs(b[3] - b[1]) for b in survey.search) / 1e6
        total = sum(b.area_mm2 for b in boxes)
        lines.append(f"{len(boxes)} area(s), {total:.0f} mm2 - {100 * total / max(searched, 1e-9):.0f}% "
                     f"of the {searched:.0f} mm2 searched:")
        for b in boxes:
            reg = Region(b.name, b.x0_um, b.y0_um, b.x1_um, b.y1_um)
            lines.append(f"   {reg.describe(fov, overlap, usable)}  ({survey.label(b.area)}, "
                         f"{b.pieces} piece(s), {b.tissue_mm2:.0f} mm2 of tissue)")
            if b.at_edge:
                lines.append(f"      the tissue reaches the {', '.join(b.at_edge)} edge of the search - "
                             f"it may go on beyond: search a larger area")
        for a, lone in sorted(getattr(survey, "lone", {}).items()):
            if lone:
                lines.append(f"   {survey.label(a)}: {len(lone)} piece(s) lying alone at its edge were left "
                             f"out (magenta) - if one is a section, add an area for it by hand")
        if saved is not None:
            lines.append(f"Saved: {saved}")
        text = QLabel("\n".join(lines))
        text.setWordWrap(True)
        text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(text)
        buttons = QDialogButtonBox()
        use = buttons.addButton("Use these areas", QDialogButtonBox.AcceptRole)
        buttons.addButton("Cancel", QDialogButtonBox.RejectRole)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        use.setDefault(True)
        lay.addWidget(buttons)
        return dlg.exec() == QDialog.Accepted

    def _fov_um(self) -> tuple[float, float]:
        return (self.fov_x.value(), self.fov_y.value())

    def _field_um(self) -> tuple[float, float]:
        """What one frame really covers: the boxes times the measured scale.

        Everything that lays tiles out uses this, as the scan itself does
        (ScanConfig.field_um), so the overlap asked for is the overlap the
        frames actually get rather than one smaller by the scale error.
        """
        return (self.fov_x.value() * self._fov_scale,
                self.fov_y.value() * self._fov_scale * self._fov_scale_y_ratio)

    def _describe_region(self, region) -> str:
        """An area's line, sized with the scan's own overlap and field."""
        return region.describe(self._field_um(), self.overlap_spin.value() / 100.0,
                               self.usable_spin.value() / 100.0)

    def _refresh_areas(self) -> None:
        """Redraw the area list and everything that depends on it."""
        has = bool(self.regions)
        for btn in (self.btn_del_area, self.btn_clear_areas):
            btn.setEnabled(has)
        if has:
            lines = [f"   {self._describe_region(r)}" for r in self.regions]
            self.lbl_areas.setText(
                f"{len(self.regions)} area(s), {total_area_mm2(self.regions):.1f} mm2 "
                f"total - each saved in its own folder\n" + "\n".join(lines))
        else:
            self.lbl_areas.setText(
                "no separate areas - the scan covers the marked corners")
        self._update_summary()
        self._save_soon()

    def _refresh_corner_label(self) -> None:
        def fmt(c):
            return "not set" if c is None else f"X {c[0]:9.1f}   Y {c[1]:9.1f}  um"
        self.lbl_corners.setText(f"A: {fmt(self.corner_a)}\nB: {fmt(self.corner_b)}")
        self._save_soon()          # corners are slow to set; do not risk them

    def _fov_mark_1(self) -> None:
        if self.scope is None:
            return
        x, y, _ = self.scope.position_um()
        self._fov_p1 = (x, y)
        log.info("field of view step 1 at (%.1f, %.1f) um - now move the stage until "
                 "the SAME feature sits in the bottom-right of the image, then press "
                 "step 2", x, y)

    def _fov_mark_2(self) -> None:
        if self.scope is None or self._fov_p1 is None:
            self._warn("Field of view",
                       "Press step 1 first, with your chosen feature at the "
                       "top-left of the image.")
            return
        x, y, _ = self.scope.position_um()
        dx, dy = abs(x - self._fov_p1[0]), abs(y - self._fov_p1[1])
        if dx < 1 or dy < 1:
            self._warn("Field of view",
                       "The two marks are at the same place. Move the stage between "
                       "step 1 and step 2 so the feature crosses the whole image.")
            return
        self._set_fov_boxes(dx, dy)

        # The implied pixel size is the sanity check: marking specimen corners
        # by mistake gives a wildly wrong number here.
        note = ""
        if self.camera is not None and self.camera.info.width:
            px = dx / self.camera.info.width
            note = f"  ->  {px:.3f} um per pixel across {self.camera.info.width} px"
        log.info("field of view measured: %.1f x %.1f um%s", dx, dy, note)
        self._update_summary()

    # ---------------------------------------------------------------- channels

    def _fill_rows(self, specs) -> None:
        """Rebuild every channel row.

        The On column is a real QCheckBox widget rather than a checkable
        QTableWidgetItem: an item's checkbox only toggles when the click lands
        on the small indicator square, so clicks elsewhere in the cell silently
        change the selected row instead. Each row also carries its own Test
        button, which removes any ambiguity about which channel gets fired.
        """
        self.tbl.blockSignals(True)
        try:
            self.tbl.setRowCount(len(specs))
            for r, spec in enumerate(specs):
                box = QCheckBox()
                box.setChecked(getattr(spec, "enabled", True))
                box.setToolTip("Include this channel in the scan")
                box.stateChanged.connect(lambda _=0: self._update_summary())
                holder = QWidget()
                lay = QHBoxLayout(holder)
                lay.setContentsMargins(0, 0, 0, 0)
                lay.setAlignment(Qt.AlignCenter)
                lay.addWidget(box)
                self.tbl.setCellWidget(r, CH_ON, holder)

                for col, val in (
                    (CH_NAME, spec.name),
                    (CH_LED, str(spec.led_channel)),
                    (CH_FILTER, str(spec.filter_position)),
                ):
                    self.tbl.setItem(r, col, QTableWidgetItem(val))
                for col, val in (
                    (CH_INTENSITY, spec.intensity),
                    (CH_EXPOSURE, spec.exposure_us),
                    (CH_GAIN, getattr(spec, "gain_db", 0.0)),
                ):
                    self.tbl.setCellWidget(r, col, self._cell_spin(r, col, val))

        finally:
            self.tbl.blockSignals(False)
        self.tbl.resizeRowsToContents()
        self._size_table_columns()

    def _size_table_columns(self) -> None:
        """Give every column the width its contents genuinely need.

        Then claim that total as the table's minimum, so the panel-width
        calculation sees it: a QTableWidget's own size hint is a fixed default
        that knows nothing about the widgets sitting in its cells, so without
        this the panel settles a little too narrow and clips the last digit of
        the exposure no matter how the columns are apportioned.
        """
        header = self.tbl.horizontalHeader()
        total = 0
        for col in range(self.tbl.columnCount()):
            need = header.sectionSizeHint(col)
            for row in range(self.tbl.rowCount()):
                widget = self.tbl.cellWidget(row, col)
                if widget is not None:
                    # An explicit minimum is a width the widget genuinely
                    # needs, and it does not reach sizeHint on its own.
                    need = max(need,
                               widget.sizeHint().width() + 2,
                               widget.minimumSizeHint().width() + 2,
                               widget.minimumWidth())
            if col in (CH_INTENSITY, CH_EXPOSURE, CH_GAIN):
                self.tbl.setColumnWidth(col, need)
            total += need
        frame = 2 * self.tbl.frameWidth()
        self.tbl.setMinimumWidth(total + frame)

    def _cell_spin(self, rowidx: int, col: int, value: float) -> QDoubleSpinBox:
        """A spin box for a numeric table cell: typed, stepped or scrolled."""
        opts = CH_SPINS[col]
        spin = MsSpinBox() if col == CH_EXPOSURE else QDoubleSpinBox()
        spin.setRange(opts["lo"], opts["hi"])
        spin.setDecimals(opts["decimals"])
        spin.setSingleStep(opts["step"])
        spin.setValue(float(value))
        spin.setToolTip(opts["tip"])
        spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        spin.setFrame(False)
        # Centered, not flush right: right-aligned text sat against the frame
        # and the last digit was clipped. Sized for the widest value it can
        # hold, since a spin box still reserves room for steppers it does not
        # draw - "300000" was showing as "300(".
        spin.setAlignment(Qt.AlignCenter)
        spin.setMinimumWidth(opts["width"])
        spin.setContentsMargins(0, 0, 0, 0)
        spin.valueChanged.connect(lambda v, rr=rowidx, cc=col: self._on_table_spin(rr, cc, v))
        return spin

    def _table_spin(self, rowidx: int, col: int) -> Optional[QDoubleSpinBox]:
        w = self.tbl.cellWidget(rowidx, col)
        return w if isinstance(w, QDoubleSpinBox) else None

    def _table_value(self, rowidx: int, col: int) -> float:
        spin = self._table_spin(rowidx, col)
        if spin is not None:
            return float(spin.value())
        item = self.tbl.item(rowidx, col)
        if item is None:
            raise ValueError("empty cell")
        return float(item.text())

    @staticmethod
    def _scrollable_strip(bar: QWidget) -> QWidget:
        """A control strip that can be narrower than its contents.

        The illumination strip alone asks for 1437 px and the image controls
        for 1032, so the window could not be narrower than 1877 - wider than
        a 1280 px Remote Desktop screen, which is why maximising left the
        right-hand side off the edge (2026-08-24). Inside a scroll area the
        strip keeps every control and simply scrolls when there is no room.
        """
        area = QScrollArea()
        area.setWidget(bar)
        area.setWidgetResizable(True)
        area.setFrameShape(QScrollArea.NoFrame)
        # AS NEEDED, not always-off: a strip whose contents GROW after it is
        # wrapped would otherwise clip them with no way to reach them. The
        # image-controls strip gains a row per channel, and on 2026-08-25 a
        # three-channel scan lost its 568 nm row entirely - the height below
        # was measured while the channel list was still empty.
        area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        area.setMinimumWidth(0)
        # Tall enough for the strip, plus room for the scrollbar when the
        # window is too narrow to show it all. Re-measured whenever the
        # contents change - see the refresh helper below.
        bar._strip_area = area
        area.setMaximumHeight(bar.sizeHint().height() + 18)
        area.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        return area

    def _build_illumination_bar(self) -> QWidget:
        """Live illumination strip that sits directly above the image."""
        self.illum_bar = QWidget()
        self.illum_bar.setObjectName("illumBar")
        self.illum_bar.setStyleSheet(
            f"QWidget#illumBar {{ background:{SURFACE}; border:1px solid {BORDER}; "
            f"border-radius:6px; }}"
        )
        # Two rows, the second used only when one row does not fit: the
        # lamps stay on the first, and the filter and the framing actions
        # drop below them (_fit_led_rows). One row scrolled instead, and at a
        # 1560 px window Home XY, Start live and Capture sat off its right
        # edge - 212-429 px of the strip hidden depending on which section of
        # the panel was open (2026-09-30).
        self._led_rows = QVBoxLayout(self.illum_bar)
        self._led_rows.setContentsMargins(10, 7, 10, 7)
        self._led_rows.setSpacing(6)
        self._led_row_layouts: list = []    # one QHBoxLayout per row in use
        self.led_bar = self._led_row(0)     # the first row
        self._led_items: list = []          # the lamps, then the tail block
        self._led_packing: tuple = ()       # how many items each row holds
        self._rebuild_led_bar(DEFAULT_CHANNELS)
        return self.illum_bar

    def _led_row(self, r: int) -> QHBoxLayout:
        """Row `r` of the strip, made on first use."""
        while len(self._led_row_layouts) <= r:
            row = QHBoxLayout()
            row.setSpacing(8)
            self._led_rows.addLayout(row)
            self._led_row_layouts.append(row)
        return self._led_row_layouts[r]

    def _place_led_items(self, packing) -> None:
        """Lay the items out row by row, `packing` of them to each row."""
        for lay in self._led_row_layouts:
            while lay.count():
                lay.takeAt(0)                   # the items only; widgets stay
        i = 0
        for r, n in enumerate(packing):
            for wd in self._led_items[i:i + n]:
                self._led_row(r).addWidget(
                    wd, 1 if wd is getattr(self, "led_tail", None) else 0)
            i += n
        self._led_packing = tuple(packing)

    def _fit_led_rows(self) -> None:
        """As many items on each row as fit, the rest wrapping to the next.

        Lamps first, then the filter-and-actions block, so the actions are
        the first to drop below and the lamps the last - and nothing is ever
        pushed off the edge. The packing depends only on the width, so it
        cannot flicker.
        """
        items = getattr(self, "_led_items", None)
        area = getattr(getattr(self, "illum_bar", None), "_strip_area", None)
        if not items or area is None:
            return
        m = self._led_rows.contentsMargins()
        room = area.viewport().width() - m.left() - m.right()
        gap = self.led_bar.spacing()
        packing, used, n = [], 0, 0
        for wd in items:
            width = wd.sizeHint().width()
            if n and used + gap + width > room:
                packing.append(n)
                used, n = width, 1
            else:
                used, n = (used + gap + width) if n else width, n + 1
        packing.append(n)
        if tuple(packing) == self._led_packing:
            return
        self._place_led_items(packing)
        self._refresh_strip_height(self.illum_bar)

    def _refill_fine_channel(self, specs) -> None:
        """Keep the fine-focus channel list in step with the channel table."""
        if not hasattr(self, "fine_channel"):
            return
        previous = self.fine_channel.currentText()
        self.fine_channel.blockSignals(True)
        self.fine_channel.clear()
        for spec in specs:
            if spec.enabled:
                self.fine_channel.addItem(spec.name)
        if previous:
            i = self.fine_channel.findText(previous)
            if i >= 0:
                self.fine_channel.setCurrentIndex(i)
        self.fine_channel.blockSignals(False)

    def _rebuild_led_bar(self, specs) -> None:
        """One latching button per channel, each with its own intensity and
        exposure, plus the filter selector - everything needed while framing."""
        self._refill_fine_channel(specs)
        for lay in self._led_row_layouts:
            while lay.count():
                item = lay.takeAt(0)
                if item.widget():
                    item.widget().deleteLater()
        self._led_buttons = []
        self._led_intensity = []
        self._led_exposure = []
        groups: list = []

        for r, spec in enumerate(specs):
            group = QWidget()
            gl = QHBoxLayout(group)
            gl.setContentsMargins(6, 2, 6, 2)
            gl.setSpacing(4)
            group.setStyleSheet(f"QWidget {{ background:{INPUT_BG}; border-radius:5px; }}")

            try:
                peak = float(spec.name)
            except ValueError:
                peak = None

            btn = QPushButton(f"{spec.name} nm")
            btn.setCheckable(True)
            btn.setMinimumWidth(66)
            btn.setStyleSheet(led_button_qss(peak))   # lights up in its own color
            btn.setToolTip(f"Hold LED channel {spec.led_channel} on")
            btn.clicked.connect(lambda checked=False, rr=r: self._hold_led(rr, checked))

            intensity = QDoubleSpinBox()
            intensity.setRange(0.0, 1.0)
            # Two decimals, matching the table: at three the two controls could
            # hold different values for the same lamp and only one of them is
            # what a scan reads.
            intensity.setDecimals(2)
            intensity.setSingleStep(0.05)
            intensity.setValue(spec.intensity)
            intensity.setFixedWidth(66)
            intensity.setToolTip("Intensity, as a fraction of this lamp's maximum flux")
            intensity.valueChanged.connect(lambda v, rr=r: self._on_led_intensity(rr, v))

            exposure = MsSpinBox()               # microseconds, shown as ms
            exposure.setRange(10, 5_000_000)
            exposure.setSingleStep(5_000)
            exposure.setValue(spec.exposure_us)
            exposure.setFixedWidth(88)
            exposure.setToolTip("Exposure used for this channel during a scan")
            exposure.valueChanged.connect(lambda v, rr=r: self._on_led_exposure(rr, v))

            for wdg in (btn, intensity, exposure):
                gl.addWidget(wdg)
            groups.append(group)
            self._led_buttons.append(btn)
            self._led_intensity.append(intensity)
            self._led_exposure.append(exposure)

        # Everything after the lamps travels as one block, so it can drop to
        # a second row whole when the strip is short of room.
        self.led_tail = QWidget()
        tail = QHBoxLayout(self.led_tail)
        tail.setContentsMargins(6, 0, 0, 0)
        tail.setSpacing(8)
        self.filter_combo = QComboBox()
        self.filter_combo.setToolTip("Filter turret position")
        self.filter_combo.setFixedWidth(104)
        self._refill_filter_combo(specs[0].filter_position if specs else MULTIBAND_FILTER)
        self.filter_combo.currentIndexChanged.connect(self._on_filter_selected)
        tail.addWidget(QLabel("Filter"))
        tail.addWidget(self.filter_combo)

        tail.addStretch(1)

        # The actions that go with framing, at the right-hand end in the order
        # they are used: put the reference on the sample, focus, home, look,
        # keep. They live here rather than in the Stage box because they need
        # a lamp and the image, and that box is folded by default.
        self.btn_focus_now = QPushButton("Auto focus")
        self.btn_focus_now.setToolTip(
            "Everything focusing needs, in one press:\n\n"
            "1. the laser finds the coverslip, from wherever focus is now -\n"
            "   moving into the tracking band and hunting across it if the\n"
            "   sensor cannot see the glass from here;\n"
            "2. a wide sweep brackets the specimen underneath it, which on this\n"
            "   slide sits 40-90 um below the glass;\n"
            "3. a short sweep settles on the sharpest plane;\n"
            "4. that plane becomes the autofocus reference, so every later\n"
            "   field lands on the specimen rather than on the glass.\n\n"
            "The reference is only stored when step 3 genuinely found a peak -\n"
            "an empty field leaves the old one alone rather than poisoning it.")
        self.btn_focus_now.clicked.connect(self._auto_focus_now)

        self.btn_home = QPushButton("Home XY")
        self.btn_home.setToolTip("Drive X and Y to their home sensors (asks first).")
        self.btn_home.clicked.connect(self._home_axes)

        # The preview toggle belongs next to the LEDs as well as in the Camera
        # box: switching a lamp on and seeing the image are one action, and the
        # Camera box is folded by default.
        self.btn_live_top = QPushButton("Start live")
        self.btn_live_top.setCheckable(True)
        self.btn_live_top.setProperty("accent", True)
        self.btn_live_top.setToolTip("Start or stop the camera preview")
        self.btn_live_top.clicked.connect(self._toggle_live)

        # Next to the preview toggle because it acts on what the preview is
        # showing, and above the image because that is what you are looking
        # at when you decide to keep a frame.
        self.btn_capture = QPushButton("Capture")
        self.btn_capture.setToolTip(
            "Save the frame the preview is showing, at full resolution and\n"
            "16 bits - not the 8-bit image on screen.\n\n"
            "Goes to a 'captures' folder beside the scan output, named for\n"
            "the time and the lamp that was on.")
        self.btn_capture.clicked.connect(self._capture_frame)

        # This bar is rebuilt whenever the channel list changes, so these are
        # new objects each time and have to be told the current state.
        for btn in (self.btn_focus_now, self.btn_home):
            btn.setEnabled(self.scope is not None)
            tail.addWidget(btn)
        tail.addWidget(self.btn_live_top)
        tail.addWidget(self.btn_capture)
        self._led_items = groups + [self.led_tail]
        # One row to begin with; _fit_led_rows wraps it to the width there
        # is as soon as the strip has one.
        self._place_led_items((len(self._led_items),))
        if getattr(self.illum_bar, "_strip_area", None) is not None:
            QTimer.singleShot(0, self._fit_led_rows)
        self._refresh_af_label()
        # This bar is rebuilt whenever the channel list changes, so the button
        # is new each time and has to be told the current state.
        self._sync_live_buttons()

    def _refill_filter_combo(self, current: int) -> None:
        n = self.scope.info.n_filters if self.scope is not None else 0
        n = n or 6
        self.filter_combo.blockSignals(True)
        try:
            self.filter_combo.clear()
            for pos in range(1, n + 1):
                self.filter_combo.addItem(f"Position {pos}", pos)
            idx = self.filter_combo.findData(current)
            if idx >= 0:
                self.filter_combo.setCurrentIndex(idx)
        finally:
            self.filter_combo.blockSignals(False)

    def _on_filter_selected(self, _index: int) -> None:
        position = self.filter_combo.currentData()
        if position is None:
            return
        self._set_filter_column(int(position))
        if self.scope is None:
            return
        log.info("moving filter turret to position %d", position)
        self._run_async(self._change_filter, self._filter_done, int(position))

    def _change_filter(self, position: int) -> int:
        self.scope.scope.filter_changer.change(position)
        self.scope._filter_pos = position
        return position

    def _filter_done(self, error: str, result: object) -> None:
        if error:
            log.warning("filter change failed: %s", error)
        else:
            log.info("filter turret now at position %s", result)

    def _refresh_filter(self) -> None:
        """Adopt a turret move this app did not make - e.g. from the X-JOY3.

        select_channel caches the turret position and skips the move when it
        already matches, so a cube changed on the joystick does not merely
        leave the combo stale: it leaves the CACHE stale, and the next scan
        then believes it is at a position it left and images through
        whichever cube the joystick selected. Re-reading closes both.

        Deliberately not folded into _refresh_position: that one returns
        early when the Stage section is collapsed, and the filter combo sits
        in the LED bar, which is visible either way.
        """
        if self.scope is None or self.scan is not None or self.jog is not None or self._tasks:
            return
        try:
            current = self.scope.current_filter()
        except Exception:  # noqa: BLE001
            return
        # None is "unknown" (unhomed, or a read that failed): not a position
        # to adopt, and overwriting the channel column with it would send the
        # next scan somewhere that does not exist.
        if current is None or current < 1:
            return
        if current == self.filter_combo.currentData():
            return
        log.info("filter turret moved externally to position %d - adopting", current)
        self.scope._filter_pos = current
        self.filter_combo.blockSignals(True)
        try:
            idx = self.filter_combo.findData(current)
            if idx >= 0:
                self.filter_combo.setCurrentIndex(idx)
        finally:
            self.filter_combo.blockSignals(False)
        self._set_filter_column(current)

    def _sync_row_value(self, rowidx: int, column: int, value: float) -> None:
        """Strip -> table, without the table echoing it back."""
        spin = self._table_spin(rowidx, column)
        if spin is None:
            return
        self._syncing = True
        spin.blockSignals(True)
        try:
            spin.setValue(float(value))
        finally:
            spin.blockSignals(False)
            self._syncing = False
        self._update_summary()

    def _on_table_spin(self, rowidx: int, col: int, value: float) -> None:
        """Table -> strip, and straight to the instrument where that applies."""
        self._update_summary()
        if getattr(self, "_syncing", False):
            return
        if col == CH_INTENSITY and rowidx < len(self._led_intensity):
            # The strip's handler applies it to a held lamp.
            self._led_intensity[rowidx].setValue(float(value))
        elif col == CH_EXPOSURE and rowidx < len(self._led_exposure):
            self._led_exposure[rowidx].setValue(float(value))
        elif col == CH_GAIN:
            held = (rowidx < len(self._led_buttons)
                    and self._led_buttons[rowidx].isChecked())
            if held and self.camera is not None and self.live is not None:
                try:
                    self.camera.set_gain(float(value))
                except CameraError as exc:
                    log.warning("gain: %s", exc)

    def _on_led_intensity(self, rowidx: int, value: float) -> None:
        if not getattr(self, "_syncing", False):
            self._sync_row_value(rowidx, CH_INTENSITY, value)
        # If that LED is currently held on, take effect straight away.
        if (self.scope is not None and rowidx < len(self._led_buttons)
                and self._led_buttons[rowidx].isChecked()):
            try:
                spec = self._read_channels()[rowidx]
                self.scope.set_channel_intensity(spec.led_channel, value)
            except Exception as exc:  # noqa: BLE001
                log.warning("intensity: %s", exc)

    def _on_led_exposure(self, rowidx: int, value: float) -> None:
        if not getattr(self, "_syncing", False):
            self._sync_row_value(rowidx, CH_EXPOSURE, value)
        # Only when THIS row's lamp is the one lit - the same guard the
        # intensity box has always had. Without it, editing a dark channel's
        # exposure retimed the preview of whichever channel was actually on,
        # so the picture on screen belonged to one channel and its exposure
        # to another.
        if (self.camera is not None and self.live is not None
                and rowidx < len(self._led_buttons)
                and self._led_buttons[rowidx].isChecked()):
            try:
                self.camera.set_exposure(value)
            except CameraError as exc:
                log.warning("exposure: %s", exc)

    def _on_table_edited(self, item) -> None:
        """Name, LED and filter are plain items; the numbers are spin boxes
        (see _on_table_spin). Either way the summary follows."""
        self._update_summary()

    def _hold_led(self, rowidx: int, checked: bool) -> None:
        if self.scope is None:
            return
        try:
            spec = self._read_channels()[rowidx]
        except (IndexError, ValueError) as exc:
            self._warn("LED", str(exc))
            return
        try:
            if checked:
                # Only one at a time: two LEDs through one multiband cube would
                # mix wavelengths in a single exposure.
                for i, btn in enumerate(self._led_buttons):
                    if i != rowidx and btn.isChecked():
                        btn.setChecked(False)
                        try:
                            self.scope.channel_off(self._read_channels()[i])
                        except Exception:  # noqa: BLE001
                            pass
                self.scope.select_channel(spec)
                log.info("LED %s nm held on (channel %d)", spec.name, spec.led_channel)
                # The preview shows what the scan will capture on this channel.
                if self.camera is not None and self.live is not None:
                    try:
                        self.camera.set_exposure(spec.exposure_us)
                        self.camera.set_gain(spec.gain_db)
                    except CameraError as exc:
                        log.warning("camera: %s", exc)
            else:
                self.scope.channel_off(spec)
                log.info("LED %s nm off", spec.name)
        except Exception as exc:  # noqa: BLE001
            self._warn("LED", str(exc))
            self._led_buttons[rowidx].setChecked(False)

    def _release_led_buttons(self) -> None:
        # Every entry is a lamp now; there is no trailing "All off" to skip.
        for btn in self._led_buttons:
            btn.setChecked(False)

    def _all_leds_off(self) -> None:
        self._release_led_buttons()
        if self.scope is not None:
            self.scope.all_leds_off()

    def _populate_channels(self, leds, filter_position: int) -> None:
        """Rebuild the channel table from the illuminator's own report.

        Names come from each channel's measured peak wavelength, so a row can
        never be labeled with a wavelength it does not actually emit.

        What the LAMP knows is its wavelength; what the USER knows is how long
        to expose it for. So the hardware supplies names and which channels
        exist, and any exposure/intensity already set for that channel - just
        restored from the settings, or typed a moment ago - is carried over.
        Overwriting them with defaults here is what made a restart come back
        in FAST mode showing Full detail's exposures: the config restored the
        binned values, then connecting the stage replaced them with the
        unbinned defaults (user, 2026-08-23).
        """
        known = {c.led_channel: c for c in self._read_channels_quiet()}
        specs = [
            ChannelSpec(
                name=led.label,
                led_channel=led.channel,
                filter_position=filter_position,
                intensity=(known[led.channel].intensity
                           if led.channel in known else 1.0),
                exposure_us=(known[led.channel].exposure_us
                             if led.channel in known
                             else default_exposure_us(led.peak_nm)),
                # Carried over like the exposure: this table is the only
                # place a gain is set, and a connect used to reset every
                # channel to 0 dB.
                gain_db=(known[led.channel].gain_db
                         if led.channel in known else 0.0),
                enabled=(known[led.channel].enabled and led.active
                         if led.channel in known else led.active),
            )
            for led in leds
        ]
        self._fill_rows(specs)
        self._rebuild_led_bar(specs)
        self._refill_filter_combo(filter_position)
        self._set_test_buttons_enabled(self.scope is not None)
        self.filter_combo.setEnabled(self.scope is not None)

        for r, led in enumerate(leds):
            if led.peak_nm is None:
                continue
            tip = f"LED channel {led.channel}: peak {led.peak_nm:.0f} nm"
            if led.fwhm_nm:
                tip += f", FWHM {led.fwhm_nm:.0f} nm"
            if not led.active:
                tip += "  -- INACTIVE, will emit nothing"
            self.tbl.item(r, CH_NAME).setToolTip(tip)
        self._update_summary()

    def _configured_filter(self) -> Optional[int]:
        """The filter position the channel table is currently set to.

        Read before _populate_channels rebuilds the table, so a connect can
        prefer what the user configured over where the turret happens to sit.
        None when the rows disagree or hold nothing usable - there is then no
        single configured position to defend.
        """
        seen = set()
        for r in range(self.tbl.rowCount()):
            item = self.tbl.item(r, CH_FILTER)
            if item is None:
                return None
            try:
                seen.add(int(item.text()))
            except (TypeError, ValueError):
                return None
        if len(seen) != 1:
            return None
        only = seen.pop()
        return only if only >= 1 else None

    @staticmethod
    def _flat_ref_dir() -> Path:
        """Where calibration and lamp references live.

        Env-overridable for the same reason the settings are: a test suite
        that builds windows must never touch the real instrument's
        calibration.json or flat references (the settings equivalent of
        this once erased the user's corners; see tests/_isolate.py).
        """
        override = os.environ.get("FATHOMSCAN_DATA_DIR")
        if override:
            return Path(override)
        return Path.home() / "Documents" / "FathomScan"

    # "Here + ...": how far past the focus found by hand the closest focus is set -
    # room for the sweeps (+-60 um) and a slide's tilt, against a 20x's ~1 mm of
    # working distance.
    FOCUS_CAP_MARGIN_UM = 300.0

    def _focus_cap_edited(self) -> None:
        v = self.spin_focus_cap.value()
        tag = self._objective_tag()
        if v > 0:
            self._focus_caps[tag] = float(v)
        else:
            self._focus_caps.pop(tag, None)
        self._apply_focus_cap()
        self._refresh_objective_bar()
        self._save_soon()

    def _focus_cap_here(self) -> None:
        if self.scope is None:
            self._warn("Closest focus", "Connect the stage first.")
            return
        try:
            z = float(self.scope.focus_um())
        except Exception as exc:  # noqa: BLE001
            self._warn("Closest focus", f"Could not read the focus: {exc}")
            return
        self.spin_focus_cap.setValue(z - FOCUS_UP_SIGN * self.FOCUS_CAP_MARGIN_UM)
        self._focus_cap_edited()

    def _apply_focus_cap(self) -> None:
        """Show and apply the closest focus kept for the objective in force."""
        cap = self._focus_caps.get(self._objective_tag())
        if hasattr(self, "spin_focus_cap"):
            self.spin_focus_cap.blockSignals(True)
            self.spin_focus_cap.setValue(cap or 0.0)
            self.spin_focus_cap.blockSignals(False)
        if self.scope is not None and hasattr(self.scope, "set_focus_cap"):
            try:
                limits = self.scope.set_focus_cap(cap, toward_slide=-FOCUS_UP_SIGN)
                log.info("closest focus for %s: %s - focus limits now %.1f - %.1f um",
                         self._objective_tag(), "none" if cap is None else f"{cap:.1f} um", *limits)
            except Exception as exc:  # noqa: BLE001
                log.warning("could not apply the closest focus: %s", exc)

    # ------------------------------------------------------------ the objective bar

    def _build_objective_bar(self) -> None:
        """The objective in force, chosen at the top of the window once a lens is swapped (user, 20 Oct 2026).

        The Objective box sat in the calibration panel, and the rest of an objective's set had to be redone by hand
        after it: on 20 Oct 2026 a 10x ran with the 4x's field of view (fields stepped 2.98 mm apart, 1.39 mm wide)
        and no closest focus. Choosing here brings the whole set: magnification (and the HL04's), field of view,
        geometry, illumination, focus history and closest focus, the reach limits, and the channels' exposures as
        last used with it. The line beside it says what the objective still needs."""
        from PySide6.QtWidgets import QToolBar                 # noqa: PLC0415
        bar = QToolBar("Objective", self)
        bar.setObjectName("objectiveBar")
        bar.setMovable(False)
        bar.setFloatable(False)
        lbl = QLabel("  Objective  ")
        lbl.setObjectName("objectiveLabel")
        bar.addWidget(lbl)
        self.cmb_objective = QComboBox()
        self.cmb_objective.setObjectName("objectiveCombo")
        self.cmb_objective.setToolTip(
            "The objective on the microscope. After swapping the lens, choose it here: its field of view,\n"
            "calibrations, illumination, focus history, closest focus, reach limits and channel exposures\n"
            "come with it. 'Other...' for a magnification not listed.")
        self.cmb_objective.activated.connect(self._objective_picked)
        bar.addWidget(self.cmb_objective)
        self.lbl_lens = QLabel()
        self.lbl_lens.setObjectName("lensStatus")
        self.lbl_lens.setContentsMargins(10, 0, 10, 0)
        bar.addWidget(self.lbl_lens)
        self.btn_lens_cap = QPushButton()
        self.btn_lens_cap.setObjectName("lensCapButton")
        self.btn_lens_cap.setToolTip(
            "Focus on the specimen by hand with this objective first. The closest focus becomes 300 um nearer\n"
            "the slide than the focus now: nothing will take the focus past it with this objective.")
        self.btn_lens_cap.clicked.connect(self._focus_cap_from_bar)
        bar.addWidget(self.btn_lens_cap)
        self.btn_lens_reach = QPushButton()
        self.btn_lens_reach.setText("Reach limits...")
        self.btn_lens_reach.setToolTip(
            "Where the stage may go with this objective: a short lens hits the slide holder's raised edges\n"
            "near the ends of travel. Moves, scans and jogs keep inside; homing X/Y is refused while set.")
        self.btn_lens_reach.clicked.connect(self._edit_reach)
        bar.addWidget(self.btn_lens_reach)
        # The binning the scan's images - and the live view - are taken at (Image mode): at the top, as the
        # objective is, since it decides what an exposure records (user, 21 Oct 2026)
        bar.addSeparator()
        lbl_bin = QLabel("  Binning  ")
        lbl_bin.setObjectName("binningLabel")
        bar.addWidget(lbl_bin)
        self.image_mode.setObjectName("binningCombo")
        bar.addWidget(self.image_mode)
        self.btn_auto_exposure = QPushButton("Auto exposure")
        self.btn_auto_exposure.setObjectName("autoExposureButton")
        self.btn_auto_exposure.setToolTip(
            "Set each ticked channel's exposure from the field in view: its brightest structures at about half\n"
            "the camera's range, the brightest 0.1 % of the picture left out (dust, a hot pixel). Taken as the\n"
            "scan takes them - at the binning beside, and each channel's power and gain. Put a typical or bright\n"
            "part of the specimen in view and in focus first. Nothing moves; each lamp is lit in turn.")
        self.btn_auto_exposure.clicked.connect(self._auto_exposure)
        bar.addWidget(self.btn_auto_exposure)
        self.btn_show_saturated = QPushButton("Saturation in red")
        self.btn_show_saturated.setObjectName("showSaturatedButton")
        self.btn_show_saturated.setCheckable(True)
        self.btn_show_saturated.setChecked(SHOW_SATURATED)
        self.btn_show_saturated.setToolTip(
            "Draw the live view's saturated pixels (at the top of the camera's range) in red. Off, the live view\n"
            "is plain gray; the saturated share is still given under the picture.")
        self.btn_show_saturated.toggled.connect(self._set_show_saturated)
        bar.addWidget(self.btn_show_saturated)
        # how the live picture is stretched (LIVE_DISPLAY): the picture only
        bar.addWidget(QLabel("  Display "))
        self.cmb_live_display = QComboBox()
        self.cmb_live_display.setObjectName("liveDisplayCombo")
        self.cmb_live_display.setMaximumWidth(160)
        for key, text in LIVE_DISPLAY_MODES:
            self.cmb_live_display.addItem(text, key)
        self.cmb_live_display.setToolTip(
            "How the live picture is stretched - the picture only; nothing saved or measured changes.\n"
            "Full range: darkest pixel black, brightest white.\n"
            "Percentiles: black and white at the percentiles beside, so a few bright pixels don't gray out the rest.\n"
            "Background removed: a blur about three cells wide is taken off first - the section's out-of-focus glow\n"
            "and neuropil go dark and cell bodies stand out; white at the upper percentile of what is left.")
        bar.addWidget(self.cmb_live_display)
        self.sp_live_black = QDoubleSpinBox()
        self.sp_live_black.setObjectName("liveBlackPct")
        self.sp_live_black.setRange(0.0, 50.0)
        self.sp_live_black.setDecimals(1)
        self.sp_live_black.setSingleStep(0.5)
        self.sp_live_black.setMaximumWidth(70)
        self.sp_live_black.setSuffix("%")
        self.sp_live_black.setValue(LIVE_DISPLAY["black_pct"])
        self.sp_live_black.setToolTip("Percentiles: the share of pixels drawn black.")
        bar.addWidget(self.sp_live_black)
        bar.addWidget(QLabel("-"))
        self.sp_live_white = QDoubleSpinBox()
        self.sp_live_white.setObjectName("liveWhitePct")
        self.sp_live_white.setRange(50.0, 100.0)
        self.sp_live_white.setDecimals(2)
        self.sp_live_white.setSingleStep(0.1)
        self.sp_live_white.setMaximumWidth(80)
        self.sp_live_white.setSuffix("%")
        self.sp_live_white.setValue(LIVE_DISPLAY["white_pct"])
        self.sp_live_white.setToolTip("Percentiles and Background removed: pixels above this percentile are drawn\n"
                                      "white. Lower it to brighten dim cells.")
        # the bar's other controls' height: a spin box is a few pixels taller and made the whole bar (and the window's
        # least height) taller - it no longer fitted a 1024 x 640 screen (test_gui_fit)
        for sp_ in (self.sp_live_black, self.sp_live_white):
            sp_.setMaximumHeight(self.btn_auto_exposure.sizeHint().height())
        bar.addWidget(self.sp_live_white)
        self.cmb_live_display.currentIndexChanged.connect(lambda _i: self._set_live_display())
        self.sp_live_black.valueChanged.connect(lambda _v: self._set_live_display())
        self.sp_live_white.valueChanged.connect(lambda _v: self._set_live_display())
        self._set_live_display()
        self.addToolBar(Qt.TopToolBarArea, bar)
        self.objective_bar = bar
        self._lens_profiles: dict = {}
        self._refresh_objective_bar()

    def _set_live_display(self) -> None:
        """The bar's Display: prepare_preview draws the next live frames that way (LIVE_DISPLAY)."""
        mode = self.cmb_live_display.currentData() or "full"
        LIVE_DISPLAY.update(mode=mode, black_pct=float(self.sp_live_black.value()),
                            white_pct=float(self.sp_live_white.value()))
        self.sp_live_black.setEnabled(mode == "percentile")
        self.sp_live_white.setEnabled(mode != "full")
        self._update_live_fov()
        if getattr(self, "_last_frame", None) is not None and getattr(self, "live", None) is None:
            pass                                                # (a stopped preview keeps its last picture)

    def _update_live_fov(self) -> None:
        try:
            LIVE_DISPLAY["fov_um"] = float(self.fov_x.value()) * float(getattr(self, "_fov_scale", 1.0) or 1.0)
        except Exception:                                       # noqa: BLE001 - built before the field's widgets
            LIVE_DISPLAY["fov_um"] = None

    def _set_show_saturated(self, on: bool):
        """'Saturation in red': prepare_preview draws the next live frames with or without it."""
        global SHOW_SATURATED
        SHOW_SATURATED = bool(on)

    def _lens_known(self) -> list:
        """The magnifications the bar offers: the lab's three, every objective calibrated or remembered, and the
        one in force."""
        mags = set(LENS_DEFAULTS)
        tags = list(self.calibration.objectives()) + list(getattr(self, "_lens_profiles", {}))
        tags += list(getattr(self, "_focus_caps", {}))
        for tag in tags:
            m = _mag_of_tag(tag)
            if m:
                mags.add(round(m, 4))
        if self.obj_mag.value() > 0:
            mags.add(round(float(self.obj_mag.value()), 4))
        return sorted(mags)

    def _lens_needs(self) -> list:
        """What the objective in force still needs before it is ready to scan."""
        needs = []
        if self.obj_mag.value() > LENS_CAP_ABOVE_MAG and self._objective_tag() not in getattr(self, "_focus_caps", {}):
            needs.append("closest focus")
        return needs + self._missing_calibrations()

    def _reach_text(self, reach: Optional[dict]) -> str:
        bits = []
        for axis in ("x", "y"):
            lo, hi = (reach or {}).get(axis) or (None, None)
            if lo is not None and hi is not None:
                bits.append(f"{axis.upper()} {lo / 1000:.1f}-{hi / 1000:.1f} mm")
            elif lo is not None:
                bits.append(f"{axis.upper()} >= {lo / 1000:.1f} mm")
            elif hi is not None:
                bits.append(f"{axis.upper()} <= {hi / 1000:.1f} mm")
        return ", ".join(bits)

    def _refresh_objective_bar(self) -> None:
        if not hasattr(self, "cmb_objective"):
            return
        mags = self._lens_known()
        cur = round(float(self.obj_mag.value()), 4)
        self.cmb_objective.blockSignals(True)
        try:
            self.cmb_objective.clear()
            for m in mags:
                self.cmb_objective.addItem(f"{m:g}x", m)
            self.cmb_objective.addItem("Other...", None)
            i = self.cmb_objective.findData(cur)
            self.cmb_objective.setCurrentIndex(max(0, i))
        finally:
            self.cmb_objective.blockSignals(False)
        tag = self._objective_tag()
        needs = self._lens_needs()
        cap = getattr(self, "_focus_caps", {}).get(tag)
        reach = self._reach_text((self._lens_profiles.get(tag) or {}).get("reach"))
        parts = []
        if needs:
            parts.append("needs: " + ", ".join(needs))
        else:
            parts.append("ready")
        if cap is not None:
            parts.append(f"closest focus {cap:.0f} um")
        if reach:
            parts.append(f"reach {reach}")
        self.lbl_lens.setText(("\u26a0 " if needs else "\u2713 ") + "  \u00b7  ".join(parts))
        self.lbl_lens.setProperty("warn", bool(needs))
        self.lbl_lens.setStyleSheet("color: #e0a030;" if needs else "color: #6fcf7f;")
        self.btn_lens_cap.setText("Set closest focus here" if cap is None else "Closest focus: here...")
        self.btn_lens_reach.setText("Reach limits..." if not reach else "Reach limits (set)...")

    def _objective_picked(self, index: int) -> None:
        mag = self.cmb_objective.itemData(index)
        if mag is None:                                      # Other...
            from PySide6.QtWidgets import QInputDialog         # noqa: PLC0415
            value, ok = QInputDialog.getDouble(self, "Objective", "Magnification of the objective now fitted:",
                                               float(self.obj_mag.value() or 10.0), 0.5, 200.0, 2)
            if not ok:
                self._refresh_objective_bar()
                return
            mag = value
        self._select_objective(float(mag))

    def _select_objective(self, mag: float) -> None:
        """The objective `mag` is now on the microscope: bring its whole set."""
        if self.scan is not None or self._tasks:
            self._warn("Objective", "Wait for the scan or the task in progress to finish before changing objective.")
            self._refresh_objective_bar()
            return
        old_mag = float(self.obj_mag.value() or mag)
        if abs(old_mag - mag) < 1e-6:
            self._refresh_objective_bar()
            return
        old_tag = self._objective_tag()
        self._capture_lens_profile(old_tag)
        # -> _objective_changed: geometry, rotation, frame tilt, illumination, dark reference, closest focus,
        # reach limits
        self.obj_mag.setValue(float(mag))
        self._objective_edited = True
        tag = self._objective_tag()
        fov_how = self._fov_for_objective(old_mag)
        loaded = self._apply_lens_profile(tag)
        self._sync_objective_to_hl04(announce=True)
        self._refresh_objective_bar()
        self._update_summary()
        self._save_soon()
        needs = self._lens_needs()
        w, h = self.fov_x.value(), self.fov_y.value()
        log.info("objective changed %s -> %s: field of view %.0f x %.0f um (%s)%s; %s", old_tag, tag, w, h, fov_how,
                 "; channels as last used with it" if loaded else "", "needs: " + ", ".join(needs) if needs else "ready")
        self.statusBar().showMessage(
            f"Objective {tag}: field of view {w:.0f} x {h:.0f} um"
            + ("; channels as last used with it" if loaded else "")
            + (f" - still needs {', '.join(needs)}" if needs else " - ready"), 15000)
        if "closest focus" in needs:
            note = ""
            try:
                cap_z = None if self.scope is None else self.scope.focus_um()
                if cap_z is not None:
                    note = f"\n\nThe focus is at {cap_z:.0f} um now."
            except Exception:  # noqa: BLE001
                pass
            QMessageBox.information(
                self, f"Objective {tag}",
                f"Before anything moves the focus by itself with the {tag}, it needs a closest focus: a lens this "
                f"strong has little working distance.\n\nFocus on the specimen by hand (PgUp / PgDn or the Z "
                f"buttons), then press 'Set closest focus here' in the bar at the top. Until then auto focus, "
                f"focus sweeps and scans are refused with it.{note}")

    def _fov_for_objective(self, old_mag: float) -> str:
        """The field of view of the objective now in force: its own as last used (measured or computed), else the
        camera's pixels through it, else the previous objective's scaled by the magnifications. Written as a
        restore, not a hand edit: the objective's calibrated scale is kept."""
        mag = float(self.obj_mag.value() or 1.0)
        prof = self._lens_profiles.get(self._objective_tag()) or {}
        stored = prof.get("fov_um")
        if stored and len(stored) == 2 and stored[0] > 0 and stored[1] > 0:
            w, h, how = float(stored[0]), float(stored[1]), "as last used with it"
        elif self.camera is not None and getattr(self.camera.info, "width", 0):
            pitch = self.sensor_px.value()
            w = self.camera.info.width * pitch / mag
            h = self.camera.info.height * pitch / mag
            how = "from the camera's pixels"
        else:
            f = old_mag / mag
            w, h, how = self.fov_x.value() * f, self.fov_y.value() * f, "scaled from the previous objective's"
        self._set_fov_boxes(w, h)
        return how

    def _capture_lens_profile(self, tag: str) -> None:
        """What is set for the objective `tag` now, kept for when it is chosen again: the channels (exposures,
        intensities, gains), the focus exposure, and its field of view if it passes the sanity check."""
        prof = self._lens_profiles.setdefault(tag, {})
        prof["channels"] = [
            {"name": c.name, "led_channel": c.led_channel, "filter_position": c.filter_position,
             "intensity": c.intensity, "exposure_us": c.exposure_us, "gain_db": c.gain_db, "enabled": c.enabled}
            for c in self._read_channels()]
        prof["image_exp_div"] = int(getattr(self, "_image_exp_div", 1))
        prof["fine_focus_exposure_us"] = float(self.fine_exp.value())
        if self._fov_sanity()[0]:
            prof["fov_um"] = [float(self.fov_x.value()), float(self.fov_y.value())]

    def _apply_lens_profile(self, tag: str) -> bool:
        """The channels and focus exposure kept for the objective `tag` (_capture_lens_profile), if any."""
        prof = self._lens_profiles.get(tag) or {}
        chans = prof.get("channels")
        if not chans:
            return False
        keep_focus = self.fine_channel.currentText()
        try:
            specs = [ChannelSpec(**c) for c in chans]
        except TypeError as exc:
            log.warning("ignoring the channels kept for %s: %s", tag, exc)
            return False
        self._fill_rows(specs)
        self._rebuild_led_bar(specs)
        self._set_test_buttons_enabled(self.scope is not None)
        saved_div = int(prof.get("image_exp_div", 0) or 0)
        now_div = int(getattr(self, "_image_exp_div", 1))
        if saved_div and saved_div != now_div:
            factor = saved_div / float(now_div)
            for r in range(self.tbl.rowCount()):
                spin = self._table_spin(r, CH_EXPOSURE)
                if spin is not None:
                    spin.setValue(max(spin.minimum(), min(spin.maximum(), spin.value() * factor)))
        if prof.get("fine_focus_exposure_us"):
            self.fine_exp.setValue(float(prof["fine_focus_exposure_us"]))
        i = self.fine_channel.findText(keep_focus)
        if i >= 0:
            self.fine_channel.setCurrentIndex(i)
        return True

    def _lens_profiles_for_save(self) -> dict:
        if not hasattr(self, "_lens_profiles"):
            return {}
        self._capture_lens_profile(self._objective_tag())
        return json.loads(json.dumps(self._lens_profiles))

    def _lens_reach(self, tag: Optional[str] = None) -> dict:
        return dict((self._lens_profiles.get(tag or self._objective_tag()) or {}).get("reach") or {})

    def _set_reach(self, reach: dict, tag: Optional[str] = None) -> None:
        """Keep `reach` ({"x": [low, high], "y": [...]}, either end None) for the objective `tag` and apply it."""
        tag = tag or self._objective_tag()
        prof = self._lens_profiles.setdefault(tag, {})
        clean = {}
        for axis in ("x", "y"):
            lo, hi = (reach or {}).get(axis) or (None, None)
            if lo is not None or hi is not None:
                clean[axis] = [None if lo is None else float(lo), None if hi is None else float(hi)]
        if clean:
            prof["reach"] = clean
        else:
            prof.pop("reach", None)
        if tag == self._objective_tag():
            self._apply_reach()
        self._refresh_objective_bar()
        self._save_soon()

    def _apply_reach(self) -> None:
        """Tell the stage the reach limits of the objective in force (none: the whole travel)."""
        if not hasattr(self, "_lens_profiles") or self.scope is None or not hasattr(self.scope, "set_reach"):
            return
        reach = self._lens_reach()
        try:
            xl, yl = self.scope.set_reach(reach.get("x"), reach.get("y"))
            log.info("reach for %s: %s - stage limits now X %.0f-%.0f, Y %.0f-%.0f um", self._objective_tag(),
                     self._reach_text(reach) or "none", xl[0], xl[1], yl[0], yl[1])
        except Exception as exc:  # noqa: BLE001
            log.warning("could not apply the reach limits: %s", exc)

    def _outside_reach(self, points) -> list:
        """The (x, y) stage points outside the reach limits of the objective in force."""
        reach = self._lens_reach()
        out = []
        for x, y in points:
            for axis, v in (("x", x), ("y", y)):
                lo, hi = reach.get(axis) or (None, None)
                if (lo is not None and v < lo - 1e-6) or (hi is not None and v > hi + 1e-6):
                    out.append((x, y))
                    break
        return out

    def _edit_reach(self) -> None:
        tag = self._objective_tag()
        cur = self._lens_reach(tag)
        dlg = QDialog(self)
        dlg.setWindowTitle(f"Reach limits - {tag}")
        lay = QVBoxLayout(dlg)
        hint = QLabel(
            f"Where the stage may go with the {tag}. A short lens hits the slide holder's raised edges near the ends "
            f"of travel. Moves, scans and jogs keep inside these limits, and homing X/Y is refused while any is set. "
            f"'Here' takes the stage's position now.")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        form = QFormLayout()
        spins = {}
        for axis in ("x", "y"):
            for end, name in ((0, "lowest"), (1, "highest")):
                sp = QDoubleSpinBox()
                sp.setRange(-1.0, 300000.0)
                sp.setDecimals(0)
                sp.setSingleStep(100.0)
                sp.setSuffix(" um")
                sp.setSpecialValueText("no limit")
                v = (cur.get(axis) or [None, None])[end]
                sp.setValue(-1.0 if v is None else float(v))
                btn = QPushButton("Here")
                btn.setEnabled(self.scope is not None)
                btn.clicked.connect(lambda _=False, sp=sp, axis=axis: self._reach_here(sp, axis))
                form.addRow(f"{axis.upper()} {name}", row(sp, btn))
                spins[(axis, end)] = sp
        lay.addLayout(form)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        lay.addWidget(bb)
        if dlg.exec() != QDialog.Accepted:
            return
        reach = {}
        for axis in ("x", "y"):
            lo, hi = spins[(axis, 0)].value(), spins[(axis, 1)].value()
            reach[axis] = [None if lo < 0 else lo, None if hi < 0 else hi]
        self._set_reach(reach, tag)

    def _reach_here(self, spin, axis: str) -> None:
        try:
            x, y, _z = self.scope.position_um()
        except Exception as exc:  # noqa: BLE001
            self._warn("Reach limits", f"Could not read the stage: {exc}")
            return
        spin.setValue(x if axis == "x" else y)

    def _focus_cap_from_bar(self) -> None:
        """The bar's button: the closest focus for the objective in force, 300 um past the focus now, asked
        first."""
        if self.scope is None:
            self._warn("Closest focus", "Connect the stage first.")
            return
        try:
            z = float(self.scope.focus_um())
        except Exception as exc:  # noqa: BLE001
            self._warn("Closest focus", f"Could not read the focus: {exc}")
            return
        tag = self._objective_tag()
        cap = z - FOCUS_UP_SIGN * self.FOCUS_CAP_MARGIN_UM
        if QMessageBox.question(
                self, f"Closest focus - {tag}",
                f"Is the {tag} in focus on the SPECIMEN now (focus {z:.0f} um)?\n\nThe closest focus becomes "
                f"{cap:.0f} um: nothing will take the focus nearer the slide than that with the {tag}.",
                QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
            return
        self._focus_cap_here()

    def _lens_ready(self, action: str) -> bool:
        """Whether `action`, which moves the focus by itself, may run with the objective in force: above
        LENS_CAP_ABOVE_MAG only once it has a closest focus."""
        tag = self._objective_tag()
        if self.obj_mag.value() > LENS_CAP_ABOVE_MAG and tag not in self._focus_caps:
            self._warn(action,
                       f"The {tag} objective has no closest focus yet, so nothing may move the focus by itself with "
                       f"it: a lens this strong has little working distance, and an autofocus search can travel "
                       f"millimeters.\n\nFocus on the specimen by hand (PgUp / PgDn or the Z buttons), then press "
                       f"'Set closest focus here' in the bar at the top.")
            return False
        return True

    def _objective_changed(self, mag: float) -> None:
        """Report what the sweep resolves, and re-point the lamp reference.

        An earlier version SHRANK the fine-focus span with magnification and
        that was backwards (user, 2026-08-22): the span must cover where the
        focus might BE - section thickness, tilt, the ~8-9 um rms surface
        roughness measured on this rig - and none of that gets smaller with a
        bigger objective. Only the SAMPLING must get finer, which trades
        against frames per field, so this states the number and leaves the
        choice alone.
        """
        self._refresh_focus_step_hint()
        # The closest focus is per objective too.
        self._apply_focus_cap()
        # Everything measured is per-objective: geometry, rotation and the
        # lamp profile all re-point when the objective changes.
        self._load_objective_calibration()
        self._apply_flat_references()
        self._apply_dark_reference()
        # And the panel that reports them. Left out, it went on describing
        # the objective the window OPENED with: 5x, with 5x's dates, while
        # the 4x restored from the settings was the one in use (2026-09-30).
        self._refresh_flat_ref_status()
        self._apply_reach()
        self._refresh_objective_bar()

    def _refresh_focus_step_hint(self) -> None:
        if not hasattr(self, "lbl_focus_step"):
            return
        span = self.fine_span.value()
        steps = max(int(self.fine_steps.value()), 1)
        step_um = span / steps
        mag = self.obj_mag.value() or 1.0
        # Rule of thumb only, and labeled as one: depth of field falls with
        # NA^2 and NA is not knowable from magnification alone. This rig's
        # 5x/0.15 measures ~15-25 um, which anchors the scale.
        rough_dof = 20.0 * (5.0 / mag) ** 2
        note = ""
        if step_um > rough_dof:
            note = (f"  - coarser than a ~{rough_dof:.0f} um depth of field; "
                    f"raise Steps to about {max(3, int(span / rough_dof))} "
                    f"to sample it")
        self.lbl_focus_step.setText(
            f"{steps} steps over {span:.0f} um = {step_um:.1f} um per step "
            f"at {mag:.6g}x{note}")

    def _sync_objective_to_hl04(self, announce: bool = True) -> None:
        """Push the Objective box to the HL04 when it has actually changed.

        Silent and automatic, on editingFinished rather than valueChanged:
        the device switches objectives while it writes, and valueChanged
        fires on every arrow click. Skipped while the hardware is busy and
        when the value already matches.

        `announce` is for a change the USER made: what the new objective
        still needs is then worth saying. At connect it is off - this puts
        back what the box and every calibration on disk already say, every
        session, and telling the user to redo three calibrations each time
        was noise.

        The HL04 has settings for 1, 2, 5, 10, 20, 50 and 100x only and keeps
        its value, silently, when sent anything else. That, not a lost
        setting, is why it "read 5x again" on 2026-09-30 with the 4x objective
        fitted: it never took 4x. The box stays right for everything
        FathomScan computes; the HL04 simply stays on its nearest setting.
        """
        if self.scope is None or self._tasks or self.scan is not None:
            return
        mag = self.obj_mag.value()
        if not mag:
            return
        current = self.scope.objective_magnification()
        if current is not None and abs(current - mag) < 0.01:
            return
        try:
            detail = self.scope.set_objective_magnification(mag)
        except Exception as exc:  # noqa: BLE001
            # Not a dialog: the box is still right for everything the app
            # computes, and only the HL04's own copy is out of step.
            log.warning("could not send the objective to the HL04: %s", exc)
            self.statusBar().showMessage("HL04 objective not updated - see log")
            return
        now = self.scope.objective_magnification()
        taken = now is None or abs(now - mag) < 0.01
        if not announce:
            if taken:
                log.info("HL04 objective set back to %.6gx, as the Objective box "
                         "says (it reported %s)", mag,
                         f"{current:.6g}x" if current else "nothing")
            return
        self.statusBar().showMessage(f"HL04: {detail}")
        todo = self._missing_calibrations()
        log.info("objective %.6gx%s - set the HL04's autofocus reference for "
                 "this objective%s", mag,
                 " sent to the HL04" if taken else
                 f" (the HL04 has no such setting and stays at {now:.6g}x)",
                 ("; still to do here: " + ", ".join(todo)) if todo else
                 "; geometry, rotation and illumination are already "
                 "calibrated for it")

    def _missing_calibrations(self) -> list:
        """What the objective in force has not been calibrated for yet."""
        tag = self._objective_tag()
        cal = self.calibration.get(tag)
        todo = []
        if not cal.geometry_calibrated:
            todo.append("Check geometry")
        if not cal.rotation_calibrated:
            todo.append("Square camera")
        if not any(self._flat_ref_dir().glob(f"flat_reference_{tag}_ch*.npy")):
            todo.append("Measure illumination")
        return todo

    def _migrate_legacy_calibration(self) -> None:
        """Seed calibration.json from the pre-calibration-file era, once.

        The development rig's measurements lived in code constants and the
        stored window config. A machine that HAS such a config (this one)
        keeps behaving identically - its numbers move into the file under
        the objective in force. A fresh install has neither, gets nothing,
        and runs uncalibrated until measured. Runs once: any objectives
        already in the file mean migration (or real measurement) happened.
        """
        if self.calibration.objectives():
            return
        raw = self.settings.value("config/last")
        if not (isinstance(raw, str) and raw):
            return
        try:
            cfg = json.loads(raw)
        except Exception:  # noqa: BLE001
            return
        tag = self._objective_tag()
        migrated = []
        scale = cfg.get("fov_scale")
        if scale and abs(float(scale) - 1.0) > 1e-9:
            self.calibration.set_value(tag, "fov_scale", float(scale))
            # The Y anisotropy only ever existed as a code constant; it
            # belongs to this rig's file now.
            self.calibration.set_value(tag, "fov_scale_y_ratio",
                                       FOV_SCALE_Y_RATIO)
            migrated.append(f"fov_scale {float(scale):.4f}")
        rot = cfg.get("tile_rotation_deg")
        if rot is not None and abs(float(rot)) > 1e-9:
            self.calibration.set_value(tag, "rotation_deg", float(rot))
            migrated.append(f"rotation {float(rot):+.2f}")
        if migrated:
            log.info("legacy calibration migrated into calibration.json for "
                     "%s: %s", tag, ", ".join(migrated))

    def _load_objective_calibration(self) -> None:
        """Point the live geometry at the objective in force, or at nominal.

        Absent calibration means scale 1.0 / rotation 0.0 and a visible
        UNCALIBRATED state - never a number borrowed from another objective
        or another machine.
        """
        tag = self._objective_tag()
        cal = self.calibration.get(tag)
        self._geometry_calibrated = cal.geometry_calibrated
        self._fov_scale = cal.fov_scale if cal.fov_scale is not None else 1.0
        self._fov_scale_y_ratio = (cal.fov_scale_y_ratio
                                   if cal.fov_scale_y_ratio is not None else 1.0)
        self._seam_tilt = {}
        if cal.seam_tilt_x:
            self._seam_tilt["x"] = float(cal.seam_tilt_x)
        if cal.seam_tilt_y:
            self._seam_tilt["y"] = float(cal.seam_tilt_y)
        rot = cal.rotation_deg if cal.rotation_deg is not None else 0.0
        if abs(self.rot_spin.value() - rot) > 1e-9:
            self.rot_spin.blockSignals(True)
            try:
                self.rot_spin.setValue(rot)
            finally:
                self.rot_spin.blockSignals(False)
        log.info("calibration for %s: %s", tag,
                 (f"fov_scale {self._fov_scale:.4f}, ratio "
                  f"{self._fov_scale_y_ratio:.5f}, rotation {rot:+.3f} deg")
                 if cal.geometry_calibrated or cal.rotation_calibrated
                 else "none - nominal geometry until Check geometry runs")

    def _store_rotation_calibration(self) -> None:
        """A deliberate Rotate edit is a calibration; record it as one."""
        self.calibration.set_value(self._objective_tag(), "rotation_deg",
                                   self.rot_spin.value())
        self._refresh_flat_ref_status()

    def _objective_tag(self) -> str:
        """Filename-safe tag for the objective in force, e.g. "5x", "20x".

        Lamp profiles are per-objective: the illuminated field, its falloff
        and its decentring all change with the objective, so one stored
        reference cannot serve a 5x and a 20x (user, 2026-08-22). Tagging
        the file means swapping objectives picks the right profile up
        automatically instead of silently applying the wrong one.
        """
        mag = self.obj_mag.value() if hasattr(self, "obj_mag") else 0.0
        return f"{mag:.6g}x".replace(".", "p")

    def flat_reference_path(self, channel: str,
                            tag: Optional[str] = None) -> Path:
        return (self._flat_ref_dir()
                / f"flat_reference_{tag or self._objective_tag()}_ch{channel}.npy")

    # Where a stored reference came from, in a .json beside it. It decides
    # whether a finished run may refine it: a tissue run measures the lamp
    # only through the specimen, so it can improve a reference that was itself
    # inferred from a specimen (the shift walk), but not one measured on a
    # uniform slide. Tried on 2026-10-02 against the uniform-slide 385 nm
    # reference: the run "found" a 14.7% residual, and the refined reference
    # took two later scans' row seams from 1.00 to 0.97 of the fields beside
    # them and unbalanced both tile pairs by ~1%.
    UNIFORM_SLIDE = "uniform slide"

    @staticmethod
    def flat_reference_source(path: Path) -> dict:
        try:
            return json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    @staticmethod
    def _note_flat_reference_source(path: Path, source: str, how: str) -> None:
        try:
            Path(path).with_suffix(".json").write_text(json.dumps(
                {"source": source, "how": how,
                 "stored": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1),
                encoding="utf-8")
        except OSError as exc:
            log.warning("could not note where %s came from: %s", Path(path).name, exc)

    def _apply_flat_references(self) -> None:
        """Install the stored lamp references for the objective in force."""
        if self.mosaic is None:
            return
        tag = self._objective_tag()
        found = []
        for f in sorted(self._flat_ref_dir().glob(
                f"flat_reference_{tag}_ch*.npy")):
            ch = f.stem.split("_ch")[-1]
            # A name like ...ch385.npy.pre_tilt.npy matches the glob and
            # would be loaded as a channel called "385.npy.pre_tilt" - which
            # is exactly what a backup of mine did on 2026-08-24. A channel
            # is digits.
            if not ch.isdigit():
                continue
            try:
                self.mosaic.set_reference_profile(ch, np.load(str(f)))
                found.append(ch)
            except Exception as exc:  # noqa: BLE001
                log.warning("could not load flat reference %s: %s", f.name, exc)
        if found:
            log.info("flat-field reference loaded for %s: ch %s", tag,
                     ", ".join(found))
        else:
            # Not an error - it just means this objective has not been
            # calibrated yet, and self-calibration carries the scan.
            log.info("no flat-field reference stored for %s - self-calibrating "
                     "from this scan's own tiles", tag)
        self._refresh_flat_ref_status()

    def dark_reference_path(self, gain_db: Optional[float] = None) -> Path:
        """One map per binning AND gain.

        The pedestal is the sensor's, not a channel's - but analog gain
        amplifies the sensor's dark signal along with the light, so a map
        taken at 0 dB is the wrong size at 23. Keyed by binning alone, a
        rig running one channel at 23 dB could hold a correct dark for that
        channel or for the others, never both (2026-08-25: 568 nm at 23 dB
        against 385 and 473 at 0).

        0 dB keeps the original file name, so every dark already on disk is
        still found - and is what no gain means.
        """
        g = 0.0 if gain_db is None else float(gain_db)
        tag = "" if abs(g) < 0.05 else f"_gain{g:.1f}".replace(".", "p")
        return (self._flat_ref_dir()
                / f"dark_reference_bin{self.image_binning()}{tag}.npz")

    def _take_dark_reference(self) -> None:
        """Measure what the camera reads with no lamp on.

        Nothing is moved and nothing is switched on: a dark frame is an
        ordinary grab with the lamps left off, which is why it can simply be
        taken rather than set up. Two exposures, so dark CURRENT is measured
        rather than assumed - it is usually negligible on a scan-length
        exposure, and the fit says so instead of hoping.

        One map per gain the channels use - the file each channel's frames
        are looked up in (dark_reference_path). Taken at a camera-wide gain
        instead, it filed a 3 dB map no 0 dB channel ever read, and the dark
        the scans subtracted was not the one just taken (2026-09-30).
        """
        if self.camera is None:
            self._warn("Dark reference", "Connect the camera first.")
            return
        was_live = self.live is not None
        channels = self._read_channels_quiet()
        chosen = [c for c in channels if c.enabled] or channels
        by_gain: dict = {}
        for c in chosen:
            by_gain.setdefault(float(getattr(c, "gain_db", 0.0)),
                               set()).add(float(c.exposure_us))
        jobs = []
        for gain, exposures in sorted((by_gain or {0.0: {50_000.0}}).items()):
            ordered = sorted(exposures)
            pair = [ordered[0], ordered[-1] if len(ordered) > 1
                    else ordered[0] * 4.0]      # a second point, for the slope
            jobs.append((gain, pair))
        plan = "; ".join(f"{', '.join(f'{t / 1000:.0f} ms' for t in pair)} "
                         f"at {gain:.1f} dB" for gain, pair in jobs)
        if QMessageBox.question(
                self, "Take dark reference",
                f"Grab {FRAMES} frames at each of {plan} with every lamp "
                f"off?\n\n"
                f"The stage does not move. Block stray light first - room\n"
                f"lights and the monitor reach the sensor through the eyepieces.",
                QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
            return
        # The preview owns the camera and it is a Qt thread, so it is stopped
        # HERE, on the window's own thread, exactly as the focus tests do -
        # a worker cannot safely stop it, and PySpin crashes outright if two
        # threads reconfigure the camera at once.
        if not self._stop_live():
            self._warn("Camera busy", "The live preview did not stop. "
                                      "Disconnect and reconnect the camera, "
                                      "then retry.")
            return
        self._all_leds_off()
        self._busy(True)
        self._dark_was_live = was_live
        # Widget values are read on this thread and handed over: a worker
        # touching Qt widgets is a data race that happens to work until it
        # does not.
        self._run_async(self._do_take_darks, self._dark_reference_done,
                        {"jobs": jobs,
                         "pixel_format": self.fmt_combo.currentText(),
                         "binning": self.image_binning()})

    def _do_take_darks(self, params: dict) -> dict:
        """Worker: one dark capture per gain. {gain_db: {exposure_us: frame}}."""
        return {float(gain): self._do_take_dark({
                    "exposures": pair, "gain_db": gain,
                    "pixel_format": params["pixel_format"],
                    "binning": params.get("binning", 1)})
                for gain, pair in params["jobs"]}

    def _do_take_dark(self, params: dict) -> dict:
        """Worker: grab in the dark and average. {exposure_us: frame}.

        The lamps are already off and the preview already stopped; this only
        talks to the camera.
        """
        out: dict = {}
        binning = int(params.get("binning", 1))
        set_binning = getattr(self.camera, "set_binning", None)
        for exposure in params["exposures"]:
            self.camera.configure(
                exposure_us=float(exposure),
                gain_db=float(params["gain_db"]),
                pixel_format=str(params["pixel_format"]),
                trigger=SOFTWARE)
            # configure() puts the sensor back to full frame, so without this
            # the dark was taken at bin 1 and filed under the scans' binning.
            # The camera's gamma hid it - it clamped both pedestals to 255 -
            # but a linear camera's bin-2 pedestal is four summed pixels, not
            # one (2026-09-30).
            if binning > 1 and set_binning is not None:
                set_binning(binning)
            self.camera.start()
            try:
                frames = [self.camera.grab().astype(np.float32)
                          for _ in range(FRAMES)]
            finally:
                self.camera.stop()
            # Median, not mean: one hot frame or cosmic ray should not end up
            # subtracted from every scan.
            out[float(exposure)] = np.median(np.stack(frames), axis=0)
        return out

    def _dark_reference_done(self, error: str, result) -> None:
        self._busy(False)
        if getattr(self, "_dark_was_live", False):
            self._dark_was_live = False
            try:
                self._start_live(announce=False)
            except Exception as exc:  # noqa: BLE001
                log.warning("could not restart the preview: %s", exc)
        if error:
            log.error("dark reference failed: %s", error)
            self._warn("Dark reference", error)
            return
        stored, refused = [], []
        for gain, captures in sorted((result or {}).items()):
            ref = dark_from_captures(captures or {}, binning=self.image_binning(),
                                     gain_db=gain)
            if ref is None:
                refused.append(gain)
                continue
            ref.save(self.dark_reference_path(gain))
            log.info("dark reference stored: %s", ref.describe())
            stored.append(ref)
        if refused:
            self._warn("Dark reference",
                       "The capture at " + ", ".join(f"{g:.1f} dB" for g in refused)
                       + " did not look dark - light reached the sensor, or the "
                       "frames disagreed. Nothing was stored for it.")
        if stored:
            self.statusBar().showMessage(
                "Dark reference stored - "
                + "; ".join(ref.describe() for ref in stored))
            self._apply_dark_reference()

    def _apply_dark_reference(self) -> None:
        """Install the stored pedestal for the binning and exposures in use."""
        if self.mosaic is None:
            return
        ref = DarkReference.load(self.dark_reference_path(0.0))
        by_gain: dict = {}
        if ref is None and not any(
                abs(float(getattr(sp, "gain_db", 0.0))) > 0.05
                for sp in self._read_channels_quiet()):
            for ch in list(self.mosaic.planes.keys()):
                self.mosaic.set_dark_frame(ch, None)
            return
        # The pedestal is per BINNING - hence one file per binning - and per
        # GAIN, which nothing checked. Analog gain amplifies the sensor's own
        # dark signal along with the light, so a reference taken at 0 dB is
        # far too small for a channel run at 23. On 2026-08-25 the 568 nm
        # channel ran at 23 dB (14.1x) against a 0 dB reference: the
        # subtraction removed about a fourteenth of what it should, and
        # nothing said so. Guessing the scaling law would be inventing
        # physics this camera has not been measured for, so a mismatched
        # channel gets NO dark rather than a wrong one.
        mismatched = []
        applied = None
        for spec in self._read_channels_quiet():
            if spec.name not in self.mosaic.planes:
                continue
            gain = float(getattr(spec, "gain_db", 0.0))
            if gain not in by_gain:
                by_gain[gain] = (ref if ref is not None and
                                 abs(gain - ref.gain_db) <= 0.1
                                 else DarkReference.load(
                                     self.dark_reference_path(gain)))
            mine = by_gain[gain]
            if mine is None or abs(gain - mine.gain_db) > 0.1:
                mismatched.append((spec.name, gain))
                self.mosaic.set_dark_frame(spec.name, None)
                continue
            # NOTE: stray-light subtraction was tried here on 2026-08-26
            # and REVERTED the same hour. The idea is sound - LED-on
            # background (filter leakage, glass and mounting-medium
            # autofluorescence) is additive, survives the flat division, and
            # is ~4500 counts at 385/75 ms on this rig, which is why the
            # lattice persists on DIM tissue. What failed is IDENTIFYING it:
            # on a section that fills the field there is no bare glass, so
            # the "dimmest" tiles still hold tissue, and subtracting them
            # punched dark bands along whole seam rows - visibly worse than
            # doing nothing. A real fix needs the background measured where
            # it is unambiguous (a blank region of the slide, or the LED on
            # with the objective looking at clean glass), not inferred from
            # a tissue scan. flatpost.measure_stray is kept for that.
            #
            # At the frame's own resolution: the stitch subtracts it pixel for
            # pixel, which takes the sensor's hot pixels off too (1,300-2,400
            # per channel above +30 counts; on scan_20261002_015104 they match
            # the reference with r 0.97-0.99), and the mosaic box-averages it
            # for its thumbnails. Shrunk here, one pixel per slot, it landed on
            # hot pixels instead (Mosaic._slot_dark).
            self.mosaic.set_dark_frame(spec.name, mine.at(spec.exposure_us))
            applied = mine
        if applied is not None:
            log.info("dark reference applied: %s", applied.describe())
        for name, gain in mismatched:
            log.warning("no dark reference for %s nm at %.1f dB - it is "
                        "running without one. Set the camera gain to %.1f dB "
                        "and press Take dark reference; it is stored per "
                        "gain, so the %.1f dB map you already have is kept.",
                        name, gain, gain, 0.0)

    def _calibrate_illumination(self) -> None:
        """Measure the lamp profile by photographing one place several ways.

        The honest way to get a flat-field off a specimen: the same tissue
        is imaged at a grid of positions within the frame, and whatever
        changes as it moves is the lamp, because the tissue does not change
        (shiftcal.py). Unlike storing a profile from a scan, nothing about
        the specimen can be mistaken for illumination.
        """
        if not self._lens_ready('Measure illumination'):
            return
        if self.camera is None or self.scope is None:
            self._warn("Illumination", "Connect the camera and the stage "
                                       "first.")
            return
        channels = self._read_channels_quiet()
        if not channels:
            self._warn("Illumination", "Enable a channel first.")
            return
        info = self.camera.info
        fov_px = (info.width // max(self.image_binning(), 1),
                  info.height // max(self.image_binning(), 1))
        offsets = shift_offsets(fov_px, steps=4)
        if QMessageBox.question(
                self, "Calibrate illumination",
                f"Photograph THIS field at {len(offsets)} positions for each "
                f"of {len(channels)} channel(s), moving the stage by up to "
                f"three quarters of a frame, and work out the lamp profile "
                f"from how the picture changes?" + "\n\n"
                f"Put something with structure in view first - tissue is "
                f"ideal, blank glass tells it nothing. The stage returns "
                f"here afterwards." + "\n\n"
                f"It replaces the stored reference for "
                f"{self._objective_tag()}.",
                QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
            return
        if not self._stop_live():
            self._warn("Camera busy", "The live preview did not stop.")
            return
        was_live = True
        self._all_leds_off()
        self._busy(True)
        self._shift_was_live = was_live
        total = len(offsets) * len(channels)
        dlg = QProgressDialog("Measuring illumination...", "Stop", 0, total,
                              self)
        dlg.setWindowTitle("Measuring illumination")
        dlg.setWindowModality(Qt.NonModal)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.setMinimumWidth(420)
        dlg.setValue(0)
        dlg.show()
        self._shift_progress = dlg
        self._shift_abort = False
        dlg.canceled.connect(self._stop_calibrate_illumination)

        reporter = CalibrationReporter()
        reporter.progressed.connect(self._on_calibrate_progress)
        # Every frame the capture takes goes straight to the viewer, so the
        # specimen can be seen walking across the frame while it happens.
        reporter.framed.connect(self._show_frame)
        self._shift_reporter = reporter
        # Switch to the camera view, or the frames would be drawn into a
        # mosaic nobody is looking at.
        self._set_view_mode("live")
        self._run_async(self._do_calibrate_illumination,
                        self._calibrate_illumination_done,
                        {"offsets": offsets, "channels": list(channels),
                         "fov_px": fov_px,
                         "pixel_format": self.fmt_combo.currentText(),
                         "binning": self.image_binning(),
                         "reporter": reporter})

    def _stop_calibrate_illumination(self) -> None:
        """The Stop button: finish the frame in hand and come back."""
        self._shift_abort = True

    def _on_calibrate_progress(self, done: int, total: int, what: str) -> None:
        dlg = getattr(self, "_shift_progress", None)
        if dlg is not None:
            dlg.setMaximum(max(1, total))
            dlg.setValue(done)
            dlg.setLabelText(what)
        self.statusBar().showMessage(what)

    # A grab that has not arrived in this long is stuck, and an exception
    # that says so beats a window that never comes back.
    GRAB_TIMEOUT_MS = 8_000

    def _do_calibrate_illumination(self, params: dict) -> dict:
        """Worker: for each channel, walk the offsets and grab."""
        offsets = params["offsets"]
        fov_px = params["fov_px"]
        # Frame pixels to stage micrometers, at the scale the geometry
        # calibration measured.
        fov_um = self._fov_um()
        um_x = fov_um[0] / max(fov_px[0], 1)
        um_y = fov_um[1] / max(fov_px[1], 1)
        scaled = False
        x0, y0 = self.scope.position_um()[:2]
        reporter = params.get("reporter")
        # Two ticks per position: one for taking the frame, one for the
        # arithmetic afterwards, which is heavy enough that leaving it out
        # made the bar sit full while the window looked hung.
        total = len(offsets) * len(params["channels"]) * 2
        done = 0
        out: dict = {}
        captured: list = []
        try:
            for spec in params["channels"]:
                self.scope.select_channel(spec)
                # At the channel's own gain - the one its frames are scanned
                # at, and the one its dark reference is looked up by below.
                self.camera.configure(
                    exposure_us=float(spec.exposure_us),
                    gain_db=float(getattr(spec, "gain_db", 0.0)),
                    pixel_format=str(params["pixel_format"]),
                    trigger=SOFTWARE)
                # Set the binning the offsets were computed for. Without
                # this the capture ran at whatever binning the camera
                # happened to be in, and on 2026-08-24 that made the image
                # move exactly 2.00x the commanded step - the measurement
                # spotted it and refused, which is the system working, but
                # the cause was here.
                try:
                    self.camera.set_binning(int(params["binning"]))
                except Exception as exc:  # noqa: BLE001
                    log.warning("illumination: could not set binning %s: %s",
                                params["binning"], exc)
                self.camera.start()
                log.info("illumination: %s nm, %d position(s), exposure "
                         "%.0f ms", spec.name, len(offsets),
                         spec.exposure_us / 1000.0)
                frames = []
                try:
                    for k, (dx, dy) in enumerate(offsets):
                        if getattr(self, "_shift_abort", False):
                            log.info("illumination: stopped after %d of %d",
                                     k, len(offsets))
                            break
                        # Logged either side of BOTH hardware calls: the
                        # first attempt on the instrument hung with nothing
                        # in the log, and the camera left armed, which
                        # narrowed it to the move or the grab and no further
                        # (2026-08-24). Now it says which.
                        log.info("illumination: %s nm %d/%d - moving to "
                                 "%+.0f, %+.0f um", spec.name, k + 1,
                                 len(offsets), dx * um_x, dy * um_y)
                        self.scope.move_xy(x0 + dx * um_x, y0 + dy * um_y)
                        log.info("illumination: %s nm %d/%d - grabbing",
                                 spec.name, k + 1, len(offsets))
                        frame = self.camera.grab(timeout_ms=self.GRAB_TIMEOUT_MS)
                        if not scaled:
                            # Believe the frame, not the assumption: the
                            # offsets are in the pixels of whatever size
                            # the camera actually returns.
                            scaled = True
                            fh, fw = frame.shape
                            if (fw, fh) != tuple(fov_px):
                                log.info("illumination: frames are %d x %d, "
                                         "not the %d x %d assumed - rescaling "
                                         "the walk", fw, fh, fov_px[0],
                                         fov_px[1])
                                um_x = fov_um[0] / max(fw, 1)
                                um_y = fov_um[1] / max(fh, 1)
                                fov_px = (fw, fh)
                        frames.append(frame.astype(np.float32))
                        done += 1
                        if reporter is not None:
                            small, stats = prepare_preview(frame)
                            reporter.framed.emit(small, stats)
                            reporter.progressed.emit(
                                done, total,
                                f"{spec.name} nm: position {len(frames)} of "
                                f"{len(offsets)}")
                finally:
                    self.camera.stop()
                    self.scope.channel_off(spec)
                if getattr(self, "_shift_abort", False):
                    break
                log.info("illumination: %s nm captured %d frame(s)",
                         spec.name, len(frames))
                out[spec.name] = (frames, float(spec.exposure_us),
                                  float(getattr(spec, 'gain_db', 0.0)))
                captured.append(spec.name)
        finally:
            log.info("illumination: returning the stage to %.0f, %.0f um",
                     x0, y0)
            try:
                self.scope.move_xy(x0, y0)
            except Exception as exc:  # noqa: BLE001
                log.warning("could not return the stage: %s", exc)
            try:
                self.scope.all_leds_off()
            except Exception:  # noqa: BLE001
                pass
        # The solve runs HERE, on the worker. It used to run in the
        # completion handler, which is the GUI thread: reading the offsets
        # alone took 95 seconds there and the window was frozen for all of
        # it (2026-08-24).
        dref_by_gain: dict = {}
        tag = self._objective_tag()
        self._flat_ref_dir().mkdir(parents=True, exist_ok=True)
        profiles, refused = {}, []
        # How the image moved on the walk is the stage and the camera's
        # geometry - two numbers, the same for every channel, because every
        # channel walks the same commanded offsets at the same binning. A
        # channel too sparse to read it takes it from one that could:
        # 568 nm on this slide, at a linear camera, could not (2026-09-30).
        walks = {name: measure_offsets(frames, offsets)
                 for name, (frames, _e, _g) in out.items()}
        shared = next(((n, w) for n, w in walks.items() if w is not None), None)
        for name, (frames, exposure, gain_db) in out.items():
            if getattr(self, "_shift_abort", False):
                break
            if reporter is not None:
                done += len(offsets)
                reporter.progressed.emit(done, total,
                                         f"{name} nm: working out the profile")
            if gain_db not in dref_by_gain:
                dref_by_gain[gain_db] = DarkReference.load(
                    self.dark_reference_path(gain_db))
            dref = dref_by_gain[gain_db]
            dark = (dref.at(exposure, frames[0].shape)
                    if dref is not None else None)
            # Same rule as _apply_dark_reference: a pedestal measured at one
            # gain is the wrong size at another, because analog gain
            # amplifies the sensor's dark signal too. On 2026-08-25 the
            # 568 nm channel solved its profile at 23 dB against a 0 dB
            # reference. No dark is better than a dark that is 14x too small.
            if dark is not None and abs(gain_db - dref.gain_db) > 0.1:
                log.warning("illumination: %s nm runs at %.1f dB and the dark "
                            "reference found is %.1f dB - solving without a "
                            "dark rather than subtracting the wrong one.",
                            name, gain_db, dref.gain_db)
                dark = None
            elif dark is None:
                log.info("illumination: %s nm has no dark reference at "
                         "%.1f dB - solving without one. Set the gain there "
                         "and press Take dark reference for a cleaner "
                         "profile.", name, gain_db)
            # A clipped frame carries no gradient where it is clipped, so a
            # profile solved from one reports the vignette of the UNCLIPPED
            # margin and calls it the whole field. On 2026-08-25 this ran on
            # a bright uniform target at exposures tuned for tissue - 385 at
            # 25% of pixels saturated, 473 at 49%, 568 at 100% - and stored
            # three profiles with "0 refused", including a 14x correction for
            # 385 where the honest measurement showed 2x. Nothing downstream
            # can detect it: the reference is applied to every stitch.
            clipped = _saturated_fraction(frames)
            if clipped > MAX_CALIBRATION_SATURATION:
                # %.0f on a 0.5% limit printed "limit 0%", which reads as
                # "no saturation is allowed at all" - it is not, and a dust
                # fleck would otherwise look like a refusal with no way out.
                log.error("illumination: %s nm - %.1f%% of the frames is at "
                          "full scale (limit %.1f%%). Try %.0f ms instead of "
                          "%.0f and measure again: a profile from clipped "
                          "frames is wrong in exactly the bright middle it "
                          "is meant to correct. Halve it again if it still "
                          "clips.", name, 100.0 * clipped,
                          100.0 * MAX_CALIBRATION_SATURATION,
                          max(1.0, exposure / 2000.0), exposure / 1000.0)
                refused.append(name)
                continue
            if clipped > 0:
                log.info("illumination: %s nm - %.2f%% of the frames is at "
                         "full scale", name, 100.0 * clipped)
            seen = walks.get(name)
            if seen is None and shared is not None:
                log.info("illumination: %s nm has too little texture to read "
                         "how the image moved - using the walk measured on "
                         "%s nm, the same stage moves", name, shared[0])
                seen = shared[1]
            if seen is None:
                refused.append(name)
                continue
            profile = solve_profile(
                frames, seen, dark=dark,
                should_abort=lambda: getattr(self, "_shift_abort", False))
            if profile is None:
                refused.append(name)
                continue
            # The solver's ripple (its calibration-walk period, ~51 stitched
            # px per cell) tiles across every mosaic as a fine lattice.
            # Remove it against the measured imaging profile - see flatpost.
            imaging = flatpost.load_imaging_profile(self._flat_ref_dir(), tag)
            if imaging is not None:
                before = flatpost.ripple_rms(profile)
                profile = flatpost.deripple(profile, imaging)
                log.info("illumination: %s nm ripple %.2f%% -> %.2f%% against "
                         "the imaging profile", name, before,
                         flatpost.ripple_rms(profile))
            else:
                log.info("illumination: no imaging profile stored - the "
                         "solver's ripple stays in the %s nm reference "
                         "(photograph a defocused diffuse source under the "
                         "objective to enable deripple)", name)
            # Written HERE, by the worker that measured it. Handing profiles
            # to the completion slot and saving them there put a Qt slot
            # between the measurement and the disk: on 2026-08-24 three good
            # profiles were solved and none reached a file, with nothing in
            # the log to say why. Writing where the data is removes that gap
            # entirely - and file I/O has no business on the GUI thread.
            path = self.flat_reference_path(name, tag)
            try:
                if path.exists():
                    keep = path.with_name(path.name + ".previous")
                    path.replace(keep)
                np.save(str(path), np.asarray(profile, np.float32))
                self._note_flat_reference_source(path, "shift walk",
                                                 "Measure illumination (move specimen)")
            except OSError as exc:
                log.error("illumination: could not store %s: %s", name, exc)
                refused.append(name)
                continue
            profiles[name] = (float(profile.min()), float(profile.max()))
            log.info("illumination: %s nm profile stored, %.3f..%.3f, from "
                     "%d frame(s)", name, float(profile.min()),
                     float(profile.max()), len(frames))
        log.info("illumination: %d profile(s) stored, %d refused",
                 len(profiles), len(refused))
        return {"profiles": profiles, "refused": refused,
                "captured": captured}

    def _calibrate_illumination_done(self, error: str, result) -> None:
        self._busy(False)
        dlg = getattr(self, "_shift_progress", None)
        if dlg is not None:
            self._shift_progress = None
            dlg.close()
        self._shift_reporter = None
        if getattr(self, "_shift_was_live", False):
            self._shift_was_live = False
            try:
                self._start_live(announce=False)
            except Exception as exc:  # noqa: BLE001
                log.warning("could not restart the preview: %s", exc)
        if error:
            log.error("illumination calibration failed: %s", error)
            self._warn("Illumination", error)
            return
        result = result or {}
        profiles = result.get("profiles") or {}
        refused = list(result.get("refused") or ())
        log.info("illumination: finished - %d stored, %d refused",
                 len(profiles), len(refused))
        try:
            if profiles:
                shown = ", ".join(f"{name} ({lo:.2f}-{hi:.2f})"
                                  for name, (lo, hi) in profiles.items())
                self.statusBar().showMessage(
                    f"Illumination measured for {self._objective_tag()}: {shown}")
                self._apply_flat_references()
            if refused:
                self._warn("Illumination",
                           "Could not measure " + ", ".join(refused)
                           + ".\n\nThe frames had nothing to track: the "
                             "specimen needs to be IN FOCUS and to fill the "
                             "field with structure. Blank glass, or a field "
                             "that is mostly background, tells the "
                             "measurement nothing.")
            elif not profiles:
                self._warn("Illumination", "Nothing was measured.")
        except Exception:  # noqa: BLE001
            # A slot that raises dies in the Qt event loop with nothing in
            # the log, which is how a whole calibration went missing.
            log.exception("illumination: reporting the result failed")

    # ------------------------------------------- lamp profile on a uniform slide
    # Each channel's exposure on the slide, as a share of full scale. A channel
    # that needs more than MAX_UNIFORM_EXPOSURE_US for it is too dim on the
    # slide to measure - 568 nm on the 2026-10-02 slide gave 2% of scale at
    # 200 ms and phosphoresced between frames - and keeps its reference.
    UNIFORM_TARGET = 0.35
    MAX_UNIFORM_EXPOSURE_US = 100_000.0
    UNIFORM_FULL_SCALE = 65535.0
    # Which way is away from the slide: on this rig the objective nears the
    # specimen as Z grows - the tissue focuses ~380 um ABOVE the coverslip
    # reflection the HL04 locks on (2026-10-02), and it is further from the
    # objective than that surface whichever side the objective is on.
    UNIFORM_AWAY_SIGN = -1.0

    def _measure_uniform_slide(self) -> None:
        """Measure the lamp profile on a uniform fluorescent slide (uniformcal.py)."""
        if not self._lens_ready('Measure on a uniform slide'):
            return
        if self.camera is None or self.scope is None:
            self._warn("Uniform slide", "Connect the camera and the stage first.")
            return
        channels = self._read_channels_quiet()
        if not channels:
            self._warn("Uniform slide", "Enable a channel first.")
            return
        tag = self._objective_tag()
        mag = float(self.obj_mag.value()) if hasattr(self, "obj_mag") else 4.0
        dz = uniformcal.defocus_um(mag)
        n_grid = len(uniformcal.grid_offsets())
        n_pair = len(uniformcal.pair_offsets())
        dark = DarkReference.load(self.dark_reference_path(0.0))
        reach = max(abs(v) for o in uniformcal.grid_offsets() for v in o) + 0.75
        text = (
            f"Measure the lamp profile for {tag} on a uniform fluorescent slide?" + "\n\n"
            f"Put an even, bright part of the slide under the objective and focus on it "
            f"first. The focus then moves {dz:.0f} um AWAY from the slide - its grain "
            f"blurs out, its light does not - and for each of {len(channels)} channel(s) "
            f"the stage visits {n_grid} positions around here and {n_pair} more for "
            f"half-frame pairs, all within {reach:.1f} fields of this spot: the slide "
            f"must be even and lit over that much. Each channel's exposure is set on "
            f"the slide itself, and the laser is off. Stage and focus return here "
            f"afterwards." + "\n\n"
            f"It replaces the stored reference for {tag}; the previous one is kept "
            f"as .previous."
            + ("" if dark is not None else "\n\nNo dark reference is stored - take one "
               "first for an exact profile."))
        if QMessageBox.question(self, "Measure on a uniform slide", text,
                                QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
            return
        if not self._stop_live():
            self._warn("Camera busy", "The live preview did not stop.")
            return
        self._all_leds_off()
        self._busy(True)
        info = self.camera.info
        total = len(channels) * (n_grid + n_pair + 4)
        dlg = QProgressDialog("Measuring the lamp on a uniform slide...", "Stop", 0, total, self)
        dlg.setWindowTitle("Uniform slide")
        dlg.setWindowModality(Qt.NonModal)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.setMinimumWidth(420)
        dlg.setValue(0)
        dlg.show()
        self._uniform_progress = dlg
        self._uniform_abort = False
        dlg.canceled.connect(lambda: setattr(self, "_uniform_abort", True))
        reporter = CalibrationReporter()
        reporter.progressed.connect(self._on_uniform_progress)
        reporter.framed.connect(self._show_frame)
        self._uniform_reporter = reporter
        self._set_view_mode("live")
        self._run_async(self._do_uniform_slide, self._uniform_slide_done,
                        {"channels": list(channels), "tag": tag, "defocus_um": dz,
                         "pixel_format": self.fmt_combo.currentText(),
                         "binning": self.image_binning(),
                         "fov_px": (info.width // max(self.image_binning(), 1),
                                    info.height // max(self.image_binning(), 1)),
                         "invert_x": self.chk_flip_x.isChecked(),
                         "invert_y": self.chk_flip_y.isChecked(),
                         "reporter": reporter})

    def _on_uniform_progress(self, done: int, total: int, what: str) -> None:
        dlg = getattr(self, "_uniform_progress", None)
        if dlg is not None:
            dlg.setMaximum(max(1, total))
            dlg.setValue(done)
            dlg.setLabelText(what)
        self.statusBar().showMessage(what)

    def _uniform_frame(self, spec, params) -> tuple:
        """One lamp frame minus the lamps-off frame right after it: the dark, and
        whatever the slide still emits once the lamp is off (it phosphoresces)."""
        self.scope.select_channel(spec, settle=True)
        lit = self.camera.grab(timeout_ms=self.GRAB_TIMEOUT_MS)
        self.scope.channel_off(spec, wait=True)
        after = self.camera.grab(timeout_ms=self.GRAB_TIMEOUT_MS)
        return lit, lit.astype(np.float32) - after.astype(np.float32)

    def _uniform_arm(self, spec, exposure_us: float, params) -> None:
        self.camera.configure(exposure_us=float(exposure_us), gain_db=0.0,
                              pixel_format=str(params["pixel_format"]), trigger=SOFTWARE)
        try:
            self.camera.set_binning(int(params["binning"]))
        except Exception as exc:  # noqa: BLE001
            log.warning("uniform slide: could not set binning %s: %s", params["binning"], exc)
        self.camera.start()

    def _uniform_exposure(self, spec, params) -> Optional[float]:
        """The exposure that puts the slide at UNIFORM_TARGET of full scale, or None."""
        full = self.UNIFORM_FULL_SCALE
        exp = float(min(max(spec.exposure_us, 100.0), self.MAX_UNIFORM_EXPOSURE_US))
        for _ in range(6):
            self._uniform_arm(spec, exp, params)
            try:
                lit, f = self._uniform_frame(spec, params)
            finally:
                self.camera.stop()
            sat = float(np.mean(lit >= full - 64))
            level = float(np.mean(f))
            if sat > 1e-4:
                exp = max(exp / 4.0, 20.0)
                continue
            if level <= 1.0:
                if exp >= self.MAX_UNIFORM_EXPOSURE_US:
                    return None
                exp = min(exp * 10.0, self.MAX_UNIFORM_EXPOSURE_US)
                continue
            want = exp * self.UNIFORM_TARGET * full / level
            if want > self.MAX_UNIFORM_EXPOSURE_US:
                return None
            if abs(want / exp - 1.0) < 0.15:
                return exp
            exp = want
        return exp

    def _do_uniform_slide(self, params: dict) -> dict:
        """Worker: per channel, set the exposure, take the grid and the pairs, solve."""
        channels = params["channels"]
        reporter = params.get("reporter")
        fov_um = self._fov_um()
        fov_px = params["fov_px"]
        upp = (fov_um[0] / max(fov_px[0], 1), fov_um[1] / max(fov_px[1], 1))
        inv_x, inv_y = bool(params["invert_x"]), bool(params["invert_y"])
        grid = uniformcal.grid_offsets()
        pairs = uniformcal.pair_offsets()
        x0, y0, z0 = (float(v) for v in self.scope.position_um())
        dz = float(params["defocus_um"])
        tag = params["tag"]
        laser_was = bool(self.scope.laser_on())
        steps = len(grid) + len(pairs) + 4
        total = len(channels) * steps
        done = 0
        results: dict = {}

        def tick(what):
            nonlocal done
            done += 1
            if reporter is not None:
                reporter.progressed.emit(done, total, what)

        try:
            if laser_was:
                self.scope.enable_laser(False)
            z_cal = z0 + self.UNIFORM_AWAY_SIGN * dz
            sent = self.scope.move_focus(z_cal)
            if abs(float(sent) - z_cal) > 1.0:
                raise ScopeError(f"the focus axis cannot go {dz:.0f} um away from the slide "
                                 f"(asked for {z_cal:.0f} um, it stops at {float(sent):.0f})")
            log.info("uniform slide: focus %.1f -> %.1f um (%.0f um away from the slide)",
                     z0, z_cal, dz)
            for spec in channels:
                if getattr(self, "_uniform_abort", False):
                    break
                self.scope.move_xy(x0, y0)
                exposure = self._uniform_exposure(spec, params)
                tick(f"{spec.name} nm: exposure")
                if exposure is None:
                    results[spec.name] = {"skipped": (
                        f"too dim on this slide: it needs more than "
                        f"{self.MAX_UNIFORM_EXPOSURE_US / 1000:.0f} ms for "
                        f"{100 * self.UNIFORM_TARGET:.0f}% of full scale - its reference "
                        f"is left as it was")}
                    log.info("uniform slide: %s nm skipped - %s", spec.name,
                             results[spec.name]["skipped"])
                    done += steps - 1
                    continue
                self._uniform_arm(spec, exposure, params)
                g_frames, g_offs, sums = [], [], {}
                try:
                    for k, off in enumerate(grid):
                        if getattr(self, "_uniform_abort", False):
                            break
                        self.scope.move_xy(x0 + off[0] * fov_um[0], y0 + off[1] * fov_um[1])
                        lit, f = self._uniform_frame(spec, params)
                        g_frames.append(f)
                        g_offs.append((off[0] * fov_um[0], off[1] * fov_um[1]))
                        if reporter is not None:
                            small, stats = prepare_preview(lit)
                            reporter.framed.emit(small, stats)
                        tick(f"{spec.name} nm: grid {k + 1} of {len(grid)}")
                    for k, (centre, axis, side) in enumerate(pairs):
                        if getattr(self, "_uniform_abort", False):
                            break
                        fx, fy = uniformcal.pair_offset_fields(centre, axis, side)
                        self.scope.move_xy(x0 + fx * fov_um[0], y0 + fy * fov_um[1])
                        _lit, f = self._uniform_frame(spec, params)
                        key = (centre, axis, side)
                        acc = sums.get(key)
                        sums[key] = (f, 1) if acc is None else (acc[0] + f, acc[1] + 1)
                        tick(f"{spec.name} nm: pair {k + 1} of {len(pairs)}")
                finally:
                    self.camera.stop()
                    self.scope.channel_off(spec)
                if getattr(self, "_uniform_abort", False):
                    break
                tick(f"{spec.name} nm: working out the profile")
                level = float(np.mean([f.mean() for f in g_frames]))
                # the scale of the frames that came, not of the ones assumed
                upp = (fov_um[0] / g_frames[0].shape[1], fov_um[1] / g_frames[0].shape[0])
                prof, coef = uniformcal.grid_profile(g_frames, g_offs, upp, inv_x, inv_y)
                halves = uniformcal.split_half(g_frames, g_offs, upp, inv_x, inv_y)
                half_x = uniformcal.content_shift_px((0.5 * fov_um[0], 0.0), upp, inv_x, inv_y)
                half_y = uniformcal.content_shift_px((0.0, 0.5 * fov_um[1]), upp, inv_x, inv_y)
                shift_px = {"x": (-half_x[1], -half_x[0]), "y": (-half_y[1], -half_y[0])}
                plist = []
                for (centre, axis, side), (s, n) in sums.items():
                    if side != "A" or (centre, axis, "B") not in sums:
                        continue
                    sb, nb = sums[(centre, axis, "B")]
                    plist.append((axis, s / n, sb / nb))
                tilts = uniformcal.pair_tilt(plist, prof, shift_px)
                final = uniformcal.apply_tilt(prof, tilts)
                path = self.flat_reference_path(spec.name, tag)
                previous = None
                if path.exists():
                    try:
                        old = np.load(str(path)).astype(np.float32)
                        if old.shape != final.shape:
                            from .lampcal import grow  # noqa: PLC0415
                            old = grow(old, final.shape)
                        r = final / np.maximum(old, 1e-6)
                        previous = float(np.std(r / r.mean()))
                        path.replace(path.with_name(path.name + ".previous"))
                    except Exception as exc:  # noqa: BLE001
                        log.warning("uniform slide: could not keep the previous %s: %s",
                                    path.name, exc)
                self._flat_ref_dir().mkdir(parents=True, exist_ok=True)
                np.save(str(path), final.astype(np.float32))
                said = []
                for ax in ("x", "y"):
                    t = tilts.get(ax)
                    if t is None:
                        continue
                    said.append(f"{ax.upper()} tilt {100 * t['tilt']:+.1f}% "
                                + ("applied" if t["apply"] else
                                   f"not applied ({'not a tilt: the ratio changes by ' if t['flatness'] > uniformcal.TILT_FLATNESS else 'within its error: '}"
                                   f"{100 * (t['flatness'] if t['flatness'] > uniformcal.TILT_FLATNESS else t['se']):.1f}%)"))
                how = (f"Measure on a uniform slide: {len(g_frames)} grid positions and "
                       f"{len(plist)} half-frame pairs, {dz:.0f} um away from the slide, "
                       f"{exposure / 1000:g} ms at {level:.0f} counts; {'; '.join(said)}; "
                       f"halves of the grid agree to {100 * halves:.1f}%")
                self._note_flat_reference_source(path, self.UNIFORM_SLIDE, how)
                results[spec.name] = {"exposure_us": exposure, "level": level,
                                      "split_half": halves, "tilts": tilts,
                                      "vs_previous": previous, "how": how}
                log.info("uniform slide: %s nm stored - %s", spec.name, how)
                del g_frames, sums
        finally:
            log.info("uniform slide: returning to %.0f, %.0f um, focus %.1f um", x0, y0, z0)
            try:
                self.scope.move_xy(x0, y0)            # XY first, then towards the slide
                self.scope.move_focus(z0)
            except Exception as exc:  # noqa: BLE001
                log.warning("could not return the stage: %s", exc)
            try:
                self.scope.all_leds_off()
            except Exception:  # noqa: BLE001
                pass
            if laser_was:
                try:
                    self.scope.enable_laser(True)
                except Exception:  # noqa: BLE001
                    pass
        return {"results": results, "defocus_um": dz, "tag": tag}

    def _uniform_slide_done(self, error: str, result) -> None:
        self._busy(False)
        dlg = getattr(self, "_uniform_progress", None)
        if dlg is not None:
            self._uniform_progress = None
            dlg.close()
        self._uniform_reporter = None
        if error:
            log.error("uniform slide calibration failed: %s", error)
            self._warn("Uniform slide", error)
            return
        result = result or {}
        res = result.get("results") or {}
        stored = [ch for ch, r in res.items() if "how" in r]
        if stored:
            self._apply_flat_references()
        self._refresh_flat_ref_status()
        lines = []
        for ch, r in res.items():
            if "skipped" in r:
                lines.append(f"{ch} nm: not measured - {r['skipped']}")
            else:
                prev = ("" if r.get("vs_previous") is None else
                        f"; {100 * r['vs_previous']:.1f}% rms from the previous reference")
                lines.append(f"{ch} nm: stored. {r['how']}{prev}")
        if getattr(self, "_uniform_abort", False):
            lines.append("Stopped before every channel was measured.")
        if lines:
            QMessageBox.information(self, "Uniform slide", "\n\n".join(lines))
        self.statusBar().showMessage(
            f"Lamp profile measured on a uniform slide for {result.get('tag', '')}: "
            f"{', '.join(stored) if stored else 'nothing stored'}")

    def _save_flat_reference(self) -> None:
        """Store this scan's self-calibrated profile for the objective in force."""
        if self.mosaic is None:
            self._warn("Flat reference", "Run a scan of the uniform slide "
                                         "first - there is nothing to store.")
            return
        tag = self._objective_tag()
        probe = next((self.mosaic._profile(c, ignore_reference=True)
                      for c in self.mosaic.planes), None)
        if probe is None:
            self._warn("Flat reference", "No profile is available yet - the "
                       "scan needs enough fields to estimate one.")
            return
        frame_w = self.camera.info.width if self.camera is not None else 0
        coarse = frame_w and probe.shape[1] < frame_w / 8
        detail = (
            f"This stores the lamp profile estimated from the scan on "
            f"screen, at {probe.shape[1]} x {probe.shape[0]} cells, and "
            f"every later scan at {tag} divides by it." + "\n\n")
        if coarse:
            detail += (
                f"That is much coarser than a {frame_w}-pixel frame, so "
                f"it can only describe broad shading." + "\n\n")
        detail += (
            "It is a LAMP profile only if the scan on screen is a "
            "uniform slide. Taken from a specimen, whatever the specimen "
            "does in the same part of every frame - a thickness "
            "gradient, tissue that sits off center - is stored as if it "
            "were illumination." + "\n\n" + "Store it?")
        if QMessageBox.question(self, "Store flat reference", detail,
                                QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
            return
        saved = []
        self._flat_ref_dir().mkdir(parents=True, exist_ok=True)
        for ch in list(self.mosaic.planes.keys()):
            prof = self.mosaic._profile(ch, ignore_reference=True)
            if prof is None:
                continue
            path = self.flat_reference_path(ch, tag)
            if path.exists():
                # Reversible: the last good one is one rename away. A press
                # of this button replaced a uniform-slide reference with a
                # tissue-derived one on 2026-08-24 and nothing was kept.
                try:
                    path.replace(path.with_suffix(".npy.previous"))
                except OSError as exc:
                    log.warning("could not keep the previous reference: %s", exc)
            np.save(str(path), prof.astype(np.float32))
            self._note_flat_reference_source(path, self.UNIFORM_SLIDE, "Store from this scan")
            self.mosaic.set_reference_profile(ch, prof)
            saved.append(ch)
        if saved:
            log.info("flat-field reference stored for %s: ch %s at %d x %d "
                     "cells - later scans at this objective divide by it; the "
                     "previous one is kept as .npy.previous", tag,
                     ", ".join(saved), probe.shape[1], probe.shape[0])
            self.statusBar().showMessage(
                f"Flat reference stored for {tag} ({', '.join(saved)})")
        else:
            self._warn("Flat reference", "No profile is available yet - the "
                       "scan needs enough fields to estimate one.")
        self._refresh_flat_ref_status()

    def _refine_flat_reference(self, summary) -> None:
        """Let a completed run correct the stored lamp reference.

        The illumination path belongs to the instrument, not to the slide, so
        a reference that leaves a residual is simply out of date - and a whole
        slide's worth of fields measures that residual far better than the
        start of the next scan ever could. Applied here, once per completed
        run, every later scan (and every band the streaming writer puts down
        while the scan is still going) starts from an already-correct profile.

        Convergent by construction: a reference that needs nothing measures a
        residual of 1.0 and is left alone. The previous file is kept as .bak,
        because this rewrites a calibration the user may have made
        deliberately.
        """
        if self.mosaic is None or getattr(summary, "aborted", False):
            return
        tag = self._objective_tag()
        for ch in list(self.mosaic.planes.keys()):
            try:
                got = self.mosaic.refined_reference(ch)
                if got is None:
                    continue
                refined, span, worst = got
                path = self.flat_reference_path(ch, tag)
                if path.exists():
                    backup = path.with_suffix(".npy.bak")
                    try:
                        backup.write_bytes(path.read_bytes())
                    except OSError as exc:
                        log.warning("could not back up %s: %s", path.name, exc)
                        continue
                np.save(str(path), refined.astype(np.float32))
                self.mosaic.set_reference_profile(ch, refined)
                log.info("flat-field reference for %s ch %s refined by this "
                         "run: it was leaving %.0f%% across the frame (worst "
                         "cell %.2f); later scans divide by the corrected one",
                         tag, ch, 100.0 * span, worst)
            except Exception as exc:  # noqa: BLE001
                log.warning("could not refine the flat reference for %s: %s",
                            ch, exc)
        self._refresh_flat_ref_status()

    def _clear_flat_reference(self, *_a) -> None:
        """Forget the stored reference for the objective in force."""
        tag = self._objective_tag()
        removed = 0
        for f in self._flat_ref_dir().glob(f"flat_reference_{tag}_ch*.npy"):
            try:
                f.unlink()
                f.with_suffix(".json").unlink(missing_ok=True)
                removed += 1
            except Exception as exc:  # noqa: BLE001
                log.warning("could not remove %s: %s", f.name, exc)
        if self.mosaic is not None:
            for ch in list(self.mosaic.reference_profiles.keys()):
                self.mosaic.set_reference_profile(ch, None)
        log.info("flat-field reference cleared for %s (%d file(s)) - scans "
                 "self-calibrate again", tag, removed)
        self.statusBar().showMessage(f"Flat reference cleared for {tag}")
        self._refresh_flat_ref_status()

    def _refresh_flat_ref_status(self) -> None:
        """The full calibration state of the objective in force, with dates.

        Three independent measurements, three lines - because "is this
        machine calibrated?" must never require reading the source code.
        """
        self._refresh_objective_bar()
        if not hasattr(self, "lbl_flat_ref"):
            return
        tag = self._objective_tag()
        here = tag.replace("p", ".")
        cal = self.calibration.get(tag)

        def day(stamp):
            return f" ({stamp[:10]})" if stamp else ""

        lines = [f"<b>Objective {here}</b>"]
        if cal.geometry_calibrated:
            lines.append(f"geometry: fov_scale {cal.fov_scale:.4f}"
                         f"{day(cal.when('fov_scale'))}")
        else:
            lines.append("geometry: NOT calibrated - tiles place at nominal "
                         "scale; run Check geometry")
        if cal.rotation_calibrated:
            lines.append(f"rotation: {cal.rotation_deg:+.2f} deg"
                         f"{day(cal.when('rotation_deg'))}")
        else:
            lines.append("rotation: NOT calibrated - use Square camera")
        refs = sorted(self._flat_ref_dir().glob(f"flat_reference_{tag}_ch*.npy"))
        chans = [f.stem.split("_ch")[-1] for f in refs]
        if chans:
            by = {}
            for ch, f in zip(chans, refs):
                src = self.flat_reference_source(f)
                key = (src.get("source") or "source not recorded") + day(src.get("stored"))
                by.setdefault(key, []).append(ch)
            lines.append("illumination: stored - " + "; ".join(
                f"{', '.join(c)} nm: {k}" for k, c in by.items()))
        else:
            lines.append("illumination: NOT stored - scans self-calibrate "
                         "from their own tiles")
        others = sorted({t.replace("p", ".") for t in self.calibration.objectives()
                         if t != tag}
                        | {f.stem[len("flat_reference_"):].split("_ch")[0]
                           .replace("p", ".")
                           for f in self._flat_ref_dir().glob(
                               "flat_reference_*_ch*.npy")} - {here})
        if others:
            lines.append(f"also stored: {', '.join(others)}")
        self.lbl_flat_ref.setText("<br>".join(lines))

    def _export_registered_positions(self, summary) -> None:
        """Deliberately does nothing: the on-disk lattice IS the truth.

        This used to push registration's offsets into the written
        TileConfigurations. It stopped on 2026-08-23, when the referee showed
        the offsets are what the archive needed protecting FROM: on this
        hardware the fractional stage lattice matches tile content to ~5 um
        (median 0), while registration - each field aligned to neighbors as
        previously placed - drifts off it by median 10 x 16 um, worst
        41 x 52 um over a whole slide. Fiji restarting "from uncorrected
        positions" (the 2026-08-21 complaint that created this) is exactly
        right: those positions are the correct ones, and Fiji's own global
        optimisation can still refine from there if asked. Kept as a hook so
        the end-of-scan path and its tests stay stable, and in case a future
        rig with a worse stage wants it back behind a switch.
        """

    def image_binning(self) -> int:
        """Sensor binning for the SAVED images, from the Image mode choice."""
        data = self.image_mode.currentData()
        return int(data[0]) if data else 1

    # The longest exposure Auto exposure sets: a dimmer channel is left at it and said so - beyond, a slide's scan
    # would take minutes per channel.
    AUTO_EXPOSURE_MAX_US = 2_000_000.0

    def _auto_exposure(self) -> None:
        """'Auto exposure': each ticked channel's exposure found from the field in view (fathomscan.autoexposure) -
        taken as the scan will take it (its binning, each channel's power and gain), the stage and focus left as
        they are, each lamp lit in turn (user, 21 Oct 2026: an exposure set by eye clipped half a scan's tissue)."""
        if self.camera is None or self.scope is None:
            self._warn("Auto exposure", "Connect the camera and the stage first: the exposures are measured "
                                        "with the lamps.")
            return
        try:
            rows = [(r, spec) for r, spec in enumerate(self._read_channels()) if spec.enabled]
        except ValueError as exc:
            self._warn("Auto exposure", str(exc))
            return
        if not rows:
            self._warn("Auto exposure", "Tick the channels to set first.")
            return
        lo = []
        for r, _spec in rows:
            spin = self._table_spin(r, CH_EXPOSURE)
            lo.append((float(spin.minimum()) if spin is not None else 10.0,
                       min(float(spin.maximum()) if spin is not None else self.AUTO_EXPOSURE_MAX_US,
                           self.AUTO_EXPOSURE_MAX_US)))
        was_live = self.live is not None
        if not self._stop_live():
            self._warn("Camera busy", "The live preview did not stop. Disconnect and reconnect the camera, "
                                      "then retry.")
            return
        self._all_leds_off()
        self._busy(True)
        self._autoexp_was_live = was_live
        names = ", ".join(spec.name for _r, spec in rows)
        self.statusBar().showMessage(f"Auto exposure: {names}...")
        log.info("auto exposure: %s at %dx%d binning, from the field in view", names, self.image_binning(),
                 self.image_binning())
        # Widget values read here and handed over: the worker touches only the camera and the lamps.
        self._run_async(self._do_auto_exposure, self._auto_exposure_done,
                        {"rows": [(r, spec, a, b_) for (r, spec), (a, b_) in zip(rows, lo)],
                         "pixel_format": self.fmt_combo.currentText(), "binning": self.image_binning()})

    def _do_auto_exposure(self, params: dict) -> list:
        """Worker: [(row, spec, ExposureResult)], each channel lit in turn and searched (autoexposure.find_exposure)."""
        out = []
        binning = int(params["binning"])
        set_binning = getattr(self.camera, "set_binning", None)
        for r, spec, lo_us, hi_us in params["rows"]:
            start = float(min(hi_us, max(lo_us, spec.exposure_us)))
            self.camera.configure(exposure_us=start, gain_db=float(spec.gain_db),
                                  pixel_format=str(params["pixel_format"]), trigger=SOFTWARE)
            if binning > 1 and set_binning is not None:      # configure() has put the sensor back to full
                set_binning(binning)
            self.camera.start()
            try:
                self.scope.select_channel(spec)

                def grab(exposure_us: float) -> np.ndarray:
                    self.camera.set_exposure(float(exposure_us))
                    return self.camera.grab(timeout_ms=int(exposure_us / 1000.0) + self.GRAB_TIMEOUT_MS)
                result = find_exposure(grab, start, lo_us, hi_us)
            finally:
                try:
                    self.scope.channel_off(spec)
                finally:
                    self.camera.stop()
            log.info("auto exposure %s: %s -> %.1f ms (level %.0f %% of full scale, %.3f %% clipped, %d frames%s)",
                     spec.name, ", ".join(f"{e / 1000:.1f} ms" for e, _l, _c in result.tries),
                     result.exposure_us / 1000.0, 100 * result.level, 100 * result.clipped, result.frames,
                     f", {result.limited}" if result.limited else "")
            out.append((r, spec, result))
        return out

    def _auto_exposure_done(self, error: str, result) -> None:
        self._busy(False)
        self._all_leds_off()
        if getattr(self, "_autoexp_was_live", False):
            self._autoexp_was_live = False
            try:
                self._start_live(announce=False)
            except Exception as exc:  # noqa: BLE001
                log.warning("could not restart the preview: %s", exc)
        if error:
            log.error("auto exposure failed: %s", error)
            self._warn("Auto exposure", error)
            return
        lines, notes = [], []
        for r, spec, res in result or []:
            spin = self._table_spin(r, CH_EXPOSURE)
            new = rounded_us(res.exposure_us)
            old = float(spin.value()) if spin is not None else spec.exposure_us
            if spin is not None:
                spin.setValue(max(spin.minimum(), min(spin.maximum(), new)))
            lines.append(f"{spec.name} nm:  {old / 1000:g} ms  ->  {new / 1000:g} ms")
            if res.limited == "longest":
                notes.append(f"{spec.name} nm is dim even at {new / 1000:g} ms, the longest set: raise its power, "
                             "or its gain.")
            elif res.limited == "shortest":
                notes.append(f"{spec.name} nm is too bright even at {new / 1000:g} ms: lower its power.")
            elif res.limited == "unsettled":
                notes.append(f"{spec.name} nm did not settle - check it in the live view.")
            elif res.contrast < AUTO_FLAT:
                notes.append(f"{spec.name} nm: little in view but background - move to tissue and run it again.")
        self._update_summary()
        self._save_soon()
        text = "\n".join(lines)
        self.statusBar().showMessage("Auto exposure: " + "; ".join(ln.replace("  ", " ") for ln in lines), 15000)
        QMessageBox.information(
            self, "Auto exposure",
            text + f"\n\nThe brightest structures in view at about {AUTO_TARGET:.0%} of the camera's range, at "
            f"{self.image_binning()}x{self.image_binning()} binning."
            + ("\n\n" + "\n".join(notes) if notes else ""))

    def _live_binning(self, binning: int) -> None:
        """The live preview, if it runs, binned as the scan's images now are (_start_live): the camera stops and
        starts its stream round it, the preview thread waiting for it."""
        if self.camera is None or self.live is None or not hasattr(self.camera, "set_binning"):
            return
        if int(getattr(getattr(self.camera, "info", None), "binning", 0) or 0) == int(binning):
            return
        try:
            self.camera.set_binning(int(binning))
        except CameraError as exc:
            log.warning("live view not rebinned: %s", exc)

    def _on_image_mode(self, _index: int) -> None:
        """Rescale the exposure column when the image mode changes.

        Scaled from the CURRENT values by the ratio of the old and new
        divisors, not from a stored baseline: that way switching back and
        forth is exactly reversible, and a hand-edited exposure is carried
        along rather than being overwritten by a remembered one.
        """
        data = self.image_mode.currentData()
        if not data:
            return
        binning, div = int(data[0]), int(data[1])
        self._live_binning(binning)
        old = getattr(self, "_image_exp_div", 1)
        self._image_exp_div = div
        if div == old:
            return
        factor = old / float(div)
        for r in range(self.tbl.rowCount()):
            spin = self._table_spin(r, CH_EXPOSURE)
            if spin is not None:
                spin.setValue(max(spin.minimum(),
                                  min(spin.maximum(), spin.value() * factor)))
        log.info("image mode: binning %dx%d, exposures x%.3g "
                 "(%s)", binning, binning, factor,
                 self.image_mode.currentText())
        self._update_summary()
        self._save_soon()

    def _set_filter_column(self, position: int) -> None:
        """Point every channel at one turret position (shared multiband cube)."""
        self.tbl.blockSignals(True)
        try:
            for r in range(self.tbl.rowCount()):
                self.tbl.setItem(r, CH_FILTER, QTableWidgetItem(str(position)))
        finally:
            self.tbl.blockSignals(False)
        self._update_summary()

    def _row_enabled(self, rowidx: int) -> bool:
        holder = self.tbl.cellWidget(rowidx, CH_ON)
        box = holder.findChild(QCheckBox) if holder is not None else None
        return bool(box.isChecked()) if box is not None else False

    def _read_channels_quiet(self) -> list[ChannelSpec]:
        """The channel rows, or nothing if the table is not readable yet.

        For callers that want to CARRY OVER what is already set - populating
        from the hardware, say - where a half-built table is a reason to fall
        back on defaults, not to fail.
        """
        try:
            return self._read_channels()
        except (ValueError, AttributeError):
            return []

    def _read_channels(self) -> list[ChannelSpec]:
        specs: list[ChannelSpec] = []
        for r in range(self.tbl.rowCount()):
            try:
                specs.append(ChannelSpec(
                    name=self.tbl.item(r, CH_NAME).text().strip(),
                    led_channel=int(self.tbl.item(r, CH_LED).text()),
                    filter_position=int(self.tbl.item(r, CH_FILTER).text()),
                    intensity=self._table_value(r, CH_INTENSITY),
                    exposure_us=self._table_value(r, CH_EXPOSURE),
                    enabled=self._row_enabled(r),
                    gain_db=self._table_value(r, CH_GAIN),
                ))
            except (AttributeError, ValueError) as exc:
                raise ValueError(f"channel row {r + 1} is invalid: {exc}") from exc
        return specs

    # -------------------------------------------------------------------- scan

    def _open_images(self) -> None:
        """Open saved images in a viewer of their own."""
        start = self._last_scan_dir or self.out_dir.text()
        paths, _ = QFileDialog.getOpenFileNames(
            self, "View images (pick several to merge them)", str(start),
            "Images (*.tif *.tiff *.png);;All files (*)")
        if paths:
            self._show_images(paths)

    def _open_last_scan(self) -> None:
        """Open what the last scan produced, merged.

        The stitched images if it wrote them, otherwise the first field's
        channels - either way, one window showing every channel together.
        """
        folder = Path(self._last_scan_dir) if self._last_scan_dir else None
        if folder is None or not folder.exists():
            self._warn("View the last scan",
                       "No scan has finished in this session. Use File > View images...")
            return
        paths = sorted(folder.glob("stitched_ch*.tif"))
        if not paths:
            tiles = sorted(folder.glob("*_ch*.tif"))
            if tiles:
                from .compose import group_by_field       # noqa: PLC0415
                groups = group_by_field(tiles)
                paths = next(iter(groups.values()))
        if not paths:
            # Regions each scan into their own folder.
            paths = sorted(folder.glob("*/stitched_ch*.tif"))[:3]
        if not paths:
            self._warn("View the last scan", f"No images found under\n{folder}")
            return
        self._show_images(paths)

    def _open_atlas(self) -> None:
        """Register a saved scan's brain sections to a brain atlas, and measure by region. The folder of one
        scanned area opens that slide (or the series it belongs to); the folder of a whole scan of several
        areas opens them all, as a series in the order they were scanned."""
        start = self._last_scan_dir or Path(self.out_dir.text())
        from . import _depth                                    # noqa: PLC0415
        if not _depth.available():
            self._warn("DEPTH: register scans or images", _depth.MISSING)
            return
        from .atlaswindow import open_atlas_window, pick_slides  # noqa: PLC0415 - only when asked for
        # the slides chosen at once - a whole scan's areas, scans of several days, or images - in cutting order
        chosen = pick_slides(self, "DEPTH: register scans or images", str(start),
                             paths=[start] if self._last_scan_dir else [])
        if not chosen:
            return
        if len(chosen) > 1 and not self._series_of(chosen):
            return
        window = open_atlas_window(self, chosen[0])
        if window is not None:
            self._image_windows.append(window)

    def _series_of(self, folders: list) -> bool:
        """A series file beside the first slide naming `folders` in order (the atlas window opens them all). One
        there already for other slides is replaced only if the user agrees. Returns whether there is one."""
        try:
            from . import atlas as A                            # noqa: PLC0415
            from .atlaswindow import _settings as atlas_settings  # noqa: PLC0415
            series = Path(folders[0]) / A.SERIES_FILE
            if series.exists():
                was, _cfg = A.load_series(series)
                if [Path(f).resolve() for f in was] == [Path(f).resolve() for f in folders]:
                    return True
                if QMessageBox.question(
                        self, "DEPTH: register scans or images",
                        f"{Path(folders[0]).name} already starts a series of {len(was)} slides.\n\nReplace it "
                        f"with these {len(folders)}? (Its slides' registrations are kept.)") != QMessageBox.Yes:
                    return False
            A.save_series(series, [str(f) for f in folders],
                          {"plane": "coronal",
                           "atlas": A.current_atlas(str(atlas_settings().value("atlas/name", A.DEFAULT_ATLAS)))})
            return True
        except Exception as exc:  # noqa: BLE001
            self._warn("DEPTH: register scans or images", f"Could not write the series: {exc}")
            return False

    def _scan_series(self, folder) -> list:
        """A whole scan's areas (folders holding stitched images, in scan order), with a series file written
        beside the first - or [] for a single area (opened as it is)."""
        root = Path(folder)
        if any(root.glob("stitched_ch*.tif")):
            return []
        areas = self._scan_area_folders(root)
        if len(areas) < 2:
            return areas
        try:
            from . import atlas as A                            # noqa: PLC0415
            from .atlaswindow import _settings as atlas_settings  # noqa: PLC0415
            series = Path(areas[0]) / A.SERIES_FILE
            if not series.exists():
                atlas_name = A.current_atlas(str(atlas_settings().value("atlas/name", A.DEFAULT_ATLAS)))
                A.save_series(series, areas, {"plane": "coronal", "atlas": atlas_name})
        except Exception as exc:  # noqa: BLE001
            log.warning("atlas: could not write the scan's series: %s", exc)
        return areas

    def _register_last_scan(self) -> None:
        """DEPTH > Register the last scan (automatic): what 'Then register the brain sections to an atlas' does
        after a scan, for a scan already made - every area opened as one series, placed automatically, the
        brain rebuilt in 3D. The last scan of this session, else the scan folder chosen."""
        if self.scan is not None:
            self._warn("Register the last scan", "Wait for the scan to finish.")
            return
        folder = self._last_scan_dir
        if folder is None or not Path(folder).is_dir():
            chosen = QFileDialog.getExistingDirectory(
                self, "The folder of the scan to register (its areas as a series)", str(Path(self.out_dir.text())))
            if not chosen:
                return
            folder = Path(chosen)
        self._atlas_prep_folders = []                           # this scan's areas only
        log.info("atlas: registering %s", folder)
        self._register_scan_atlas(folder)

    def _refresh_find_button(self) -> None:
        """The Find the tissue button says what one click does."""
        if not hasattr(self, "btn_find_tissue"):
            return
        scan = self.chk_find_then_scan.isChecked()
        atlas = scan and hasattr(self, "chk_atlas_after") and self.chk_atlas_after.isChecked()
        self.btn_find_tissue.setText("Find, scan and register" if atlas else
                                     "Find the tissue and scan" if scan else "Find the tissue")

    # ------------------------------------------------------------ atlas registration after the scan
    # How long the atlas step waits, once the scan's files are written, for the slides still being prepared
    # (the last one: ~3-9 s); past it the placement reads whatever is left itself.
    ATLAS_PREP_WAIT_S = 120.0

    def _atlas_prep_start(self) -> None:
        """'Then register the brain sections to an atlas': a process (fathomscan.atlasprep) that prepares each
        slide as soon as its stitched images are written - while the stage scans the next one."""
        self._atlas_prep_stop()
        self._atlas_prep_folders = []
        if not (self.chk_atlas_after.isChecked() and self.chk_save_stitched.isChecked()):
            return
        try:
            from . import atlas as A                            # noqa: PLC0415
            from .atlaswindow import _settings as atlas_settings  # noqa: PLC0415
            if A.depth_status() != "ready":
                log.warning("atlas after the scan: DEPTH is not ready (%s) - the sections will be placed "
                            "by the atlas window's search instead, after the scan", A.depth_status())
                self._atlas_prep = None
                self._atlas_prep_wanted = True
                return
            st = atlas_settings()
            channel = str(st.value("atlas/auto_channel", "") or "")
            pieces = st.value("atlas/pieces", True, type=bool)
            import subprocess                                   # noqa: PLC0415
            root = str(Path(__file__).resolve().parent.parent)
            env = dict(os.environ)
            env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            cmd = [sys.executable, "-m", "fathomscan.atlasprep", "--channel", channel]
            if not pieces:
                cmd.append("--no-pieces")
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, bufsize=1, cwd=root, env=env,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception as exc:  # noqa: BLE001
            log.warning("atlas after the scan: could not start the slide preparation: %s", exc)
            self._atlas_prep = None
            self._atlas_prep_wanted = True
            return

        self._atlas_prep_done = 0
        self._atlas_prep_found, self._atlas_prep_ready = {}, {}     # slide folder -> its turn, sections kept / done

        def read(p=proc):
            for line in p.stdout:
                line = line.strip()
                if line:
                    if line.startswith('{"prepared"') or line.startswith('{"failed"'):
                        self._atlas_prep_done = getattr(self, "_atlas_prep_done", 0) + 1
                    if line.startswith('{"found"') or line.startswith('{"prepared"'):
                        try:
                            kind, d = next(iter(json.loads(line).items()))
                            where = self._atlas_prep_found if kind == "found" else self._atlas_prep_ready
                            where[str(Path(d["folder"]).resolve())] = int(d["turn"])
                        except Exception:  # noqa: BLE001 - only how soon the window opens
                            pass
                    log.info("atlas preparation: %s", line[:300])
        threading.Thread(target=read, name="atlasprep-log", daemon=True).start()
        self._atlas_prep = proc
        self._atlas_prep_wanted = True
        log.info("atlas after the scan: each slide is prepared as its stitched images are written")

    def _atlas_prep_submit(self, folder) -> None:
        """A scanned area's stitched images are written: prepare it for the atlas, if asked to."""
        proc = getattr(self, "_atlas_prep", None)
        if folder is None or not getattr(self, "_atlas_prep_wanted", False):
            return
        key = str(Path(folder))
        if key not in self._atlas_prep_folders:
            self._atlas_prep_folders.append(key)
        if len(self._atlas_prep_folders) == 1:
            # the fit's processes started now, a slide into the scan (not at its start, with the stage's first
            # fields): ready long before the placement after it
            try:
                from . import atlas as A                        # noqa: PLC0415
                threading.Thread(target=A.warm_fit_pool, name="atlas-fit-warm-up", daemon=True).start()
            except Exception as exc:  # noqa: BLE001 - the placement starts them itself
                log.debug("atlas after the scan: the fit's processes not started ahead: %s", exc)
        if proc is None or proc.poll() is not None or proc.stdin is None or proc.stdin.closed:
            return
        try:
            proc.stdin.write(key + "\n")
            proc.stdin.flush()
        except OSError as exc:
            log.warning("atlas after the scan: could not hand %s on: %s", Path(folder).name, exc)

    def _atlas_prep_stop(self) -> None:
        proc, self._atlas_prep = getattr(self, "_atlas_prep", None), None
        self._atlas_prep_wanted = False
        if proc is None:
            return
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.close()
        except OSError:
            pass
        if proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass

    def _scan_area_folders(self, folder) -> list:
        """The scan's areas with stitched images, in the order they were scanned."""
        root = Path(folder) if folder else None
        got = [f for f in getattr(self, "_atlas_prep_folders", []) if any(Path(f).glob("stitched_ch*.tif"))
               and (root is None or Path(f).resolve().parent == root.resolve() or Path(f).resolve() == root.resolve())]
        if root is not None and root.is_dir():
            order = {r.name: i for i, r in enumerate(getattr(self, "regions", []) or [])}
            more = sorted((p for p in root.iterdir() if p.is_dir() and any(p.glob("stitched_ch*.tif"))),
                          key=lambda p: (order.get(p.name, len(order)), p.name))
            if not more and any(root.glob("stitched_ch*.tif")):
                more = [root]
            got += [str(p) for p in more if str(p) not in got]
        return got

    # How long the steps that wait for the atlas registration wait at most (placing + faces + the 3D rebuild).
    ATLAS_DEFER_MAX_S = 180.0

    def _after_atlas_done(self) -> None:
        """The atlas registration after the scan is done (or given up on): run what waited for it."""
        steps, self._after_atlas_steps = getattr(self, "_after_atlas_steps", []), []
        for name, step in steps:
            try:
                step()
            except Exception:  # noqa: BLE001
                log.exception("%s failed", name)

    # How long the progress window waits for the brain at most: past the steps' wait (ATLAS_DEFER_MAX_S) - with
    # more sections the placing takes longer, and the window closed while the 3-D view was still rebuilding.
    ATLAS_POPUP_MAX_S = 900.0

    def _watch_atlas(self, window, t0: float, released: bool = False) -> None:
        """Run _after_atlas_done once `window` has placed its sections and its 3D explorer has rebuilt the brain
        (or failed to, or ATLAS_DEFER_MAX_S passed - the progress window stays on until the brain is shown, or
        ATLAS_POPUP_MAX_S)."""
        busy = window._worker is not None and window._worker.isRunning()
        ex = window._explorers[-1] if getattr(window, "_explorers", None) else None
        building = ex is not None and getattr(ex, "volume", None) is None and ex.window().isVisible()
        waiting = busy or building or (ex is None and time.monotonic() - t0 < 20.0)
        if not window.isVisible():                              # closed meanwhile: nothing more to show
            waiting = False
        if waiting and time.monotonic() - t0 < self.ATLAS_POPUP_MAX_S:
            if building:                                        # the 3-D view's own bar, in the popup over it
                bar = getattr(ex, "progress", None)
                n = bar.maximum() if bar is not None else 0
                v = bar.value() if bar is not None else 0
                self._atlas_wait("Rebuilding the brain in 3D" + (f": {max(0, v)} of {n}..." if n > 0 else "..."),
                                 max(0, v) if n > 0 else None, n or None, over=ex.window())   # (its tab's window)
            if not released and time.monotonic() - t0 >= self.ATLAS_DEFER_MAX_S:
                released = True                                 # what waited for it goes ahead; the popup stays
                self._after_atlas_done()
            QTimer.singleShot(250, lambda: self._watch_atlas(window, t0, released))
            return
        self._atlas_wait_close()
        if ex is not None and getattr(ex, "volume", None) is not None:
            log.info("atlas after the scan: the brain rebuilt in 3D, %.1f s after placing began",
                     time.monotonic() - t0)
        if not released:
            self._after_atlas_done()

    def _atlas_wait(self, text: str, value: Optional[int] = None, maximum: Optional[int] = None,
                    over=None) -> None:
        """The popup from the scan's end to the brain shown in 3D (19-20 Oct 2026, user: with nothing on the screen
        for those minutes, one cannot tell whether anything is happening): `text`, and a bar - value of maximum,
        or moving when there is no count. `over`: the window it shows over (the atlas window, then the 3-D
        view, as each opens), else the main window."""
        dlg = getattr(self, "_atlas_wait_dlg", None)
        host = over if over is not None else self
        if dlg is not None and dlg.parentWidget() is not host:
            dlg.setParent(host, dlg.windowFlags())              # over the window that has just opened
            dlg._fs_centred = False
        if dlg is None:
            dlg = QProgressDialog(text, "", 0, 0, host)
            dlg.setWindowTitle("Atlas registration")
            dlg.setCancelButton(None)
            dlg.setWindowModality(Qt.NonModal)
            dlg.setAutoClose(False)
            dlg.setAutoReset(False)
            dlg.setMinimumDuration(0)
            dlg.setMinimumWidth(460)
            dlg._fs_centred = False
            self._atlas_wait_dlg = dlg
        if dlg.labelText() != text:
            dlg.setLabelText(text)
        if value is None or not maximum:
            if dlg.maximum() != 0:
                dlg.setRange(0, 0)
        else:
            if dlg.maximum() != maximum:
                dlg.setRange(0, maximum)
            dlg.setValue(min(value, maximum))
        if not dlg.isVisible():
            dlg.show()
        if not getattr(dlg, "_fs_centred", True):
            try:
                frame = host.frameGeometry()
                dlg.adjustSize()
                dlg.move(frame.center().x() - dlg.width() // 2, frame.center().y() - dlg.height() // 2)
            except Exception:  # noqa: BLE001 - only where it shows
                pass
            dlg._fs_centred = True
            dlg.raise_()

    def _atlas_wait_close(self) -> None:
        dlg, self._atlas_wait_dlg = getattr(self, "_atlas_wait_dlg", None), None
        if dlg is not None:
            dlg.close()
            dlg.deleteLater()

    def _register_scan_atlas(self, folder) -> None:
        """The scan's files are written: open the atlas window on all its slides, place them automatically as
        soon as the last one is prepared, and rebuild the brain in 3D."""
        proc = getattr(self, "_atlas_prep", None)
        folders = self._scan_area_folders(folder)
        self._atlas_prep_wanted = False
        if proc is not None and proc.stdin is not None and not proc.stdin.closed:
            try:
                proc.stdin.close()                              # nothing more to come: it ends after the last
            except OSError:
                pass
        if not folders:
            log.warning("atlas after the scan: no stitched images to register")
            self._atlas_wait_close()
            self._after_atlas_done()
            return
        # The atlas window opened once the last slide is prepared - placing waits for that anyway - and its
        # stitched files mapped on a thread of their own meanwhile: opened at once, the window's thread drew
        # that slide's overview itself (not yet kept by the preparation) and mapped its files written seconds
        # before, 4 s frozen (2026-10-16). The 3-D view's graphics engine started meanwhile too, if the idle
        # warm-up has not (a scan started straight away).
        files = [p for f in folders for p in Path(f).glob("stitched_ch*.tif")]

        def touch():
            import tifffile                                     # noqa: PLC0415
            try:
                from . import atlas3d                           # noqa: F401,PLC0415 - its code, for _warm_3d_view
            except Exception:  # noqa: BLE001
                pass
            for p in files:
                try:
                    m = tifffile.memmap(str(p), mode="r")       # mapped, and let go
                    del m
                except Exception:  # noqa: BLE001 - the window reports a file it cannot read
                    pass
        t_touch = threading.Thread(target=touch, name="atlas-open-files", daemon=True)
        t_touch.start()
        waited_from = time.monotonic()

        def opened():
            if not t_touch.is_alive():
                self._warm_3d_view()                            # once; the window's thread, its code loaded
            # the window opens once every slide's sections are kept - the last still being read by DEPTH, which
            # placing waits for (_open_scan_atlas) - not after the readings too (1.3 s sooner, 2026-10-21)
            preparing = proc is not None and proc.poll() is None and not (
                not t_touch.is_alive() and self._atlas_sections_kept(folders))
            busy = t_touch.is_alive() or preparing
            if busy and time.monotonic() - waited_from < self.ATLAS_PREP_WAIT_S:
                n = len(folders)
                if proc is not None and proc.poll() is None:
                    done = min(n, getattr(self, "_atlas_prep_done", 0))
                    self._atlas_wait(f"Reading the brain sections with DEPTH: {done} of {n} slide(s) ready...",
                                     done, n)
                else:
                    self._atlas_wait("Opening the slides' stitched images...")
                QTimer.singleShot(50, opened)
                return
            self._atlas_wait("Opening the atlas window...")
            self._open_scan_atlas(folders, proc, waited_from)
        opened()

    def _atlas_sections_kept(self, folders, kept: Optional[dict] = None) -> bool:
        """Whether the slide preparation has kept every slide's sections, all at one turn - none to be found again at
        another (a series stands by its slides' majority): the atlas window can open on them while DEPTH still reads
        the last. `kept`: the slides prepared whole instead (their readings too: placing can begin)."""
        if kept is None:
            kept = {**getattr(self, "_atlas_prep_found", {}), **getattr(self, "_atlas_prep_ready", {})}
        turns = [kept.get(str(Path(f).resolve())) for f in folders]
        return bool(turns) and all(t is not None for t in turns) and len(set(turns)) == 1

    def _open_scan_atlas(self, folders: list, proc, waited_from: float) -> None:
        try:
            from . import atlas as A                            # noqa: PLC0415
            from .atlaswindow import _settings as atlas_settings, open_atlas_window  # noqa: PLC0415
            series = Path(folders[0]) / A.SERIES_FILE
            if len(folders) > 1 and not series.exists():
                atlas_name = A.current_atlas(str(atlas_settings().value("atlas/name", A.DEFAULT_ATLAS)))
                A.save_series(series, folders, {"plane": "coronal", "atlas": atlas_name})
            t0 = time.monotonic()
            window = open_atlas_window(self, folders[0], explore=False)
        except Exception as exc:  # noqa: BLE001
            log.exception("atlas after the scan: could not open the atlas window")
            self._atlas_wait_close()
            self._after_atlas_done()
            self._warn("Atlas registration", f"Could not open the atlas window: {exc}")
            return
        if window is None:
            self._atlas_wait_close()
            self._after_atlas_done()
            return
        # the popup stays, over the atlas window now, until the brain is shown in 3D (_watch_atlas)
        self._atlas_wait("Placing the sections in the atlas...", over=window)
        self._image_windows.append(window)
        log.info("atlas after the scan: %d slide(s) opened in %.1f s", len(folders), time.monotonic() - t0)
        waited = waited_from

        def go():
            # placed once every slide is prepared at one turn - not when the preparation's process has also ended
            # (its teardown: 0.4 s)
            preparing = proc is not None and proc.poll() is None and not self._atlas_sections_kept(
                folders, getattr(self, "_atlas_prep_ready", {}))
            if preparing and time.monotonic() - waited < self.ATLAS_PREP_WAIT_S:
                n_ = len(folders)
                done_ = min(n_, getattr(self, "_atlas_prep_done", 0))
                self._atlas_wait(f"Reading the brain sections with DEPTH: {done_} of {n_} slide(s) ready...",
                                 done_, n_, over=window)
                ahead = getattr(window, "read_depth_ahead", None)
                if ahead is not None:                           # the slides read already: their readings loaded
                    ahead(list(getattr(self, "_atlas_prep_ready", {})))
                QTimer.singleShot(100, go)
                return
            if preparing:
                log.warning("atlas after the scan: the last slide is still being prepared - placing anyway")
            self._atlas_prep = None
            log.info("atlas after the scan: placing (slides prepared %.1f s after the files were written)",
                     time.monotonic() - waited)
            window.place_automatically(quiet=True, then_explore=True,
                                       report=lambda text, a, b: self._atlas_wait(
                                           text, a if b > 0 else None, b or None, over=window))
            self._watch_atlas(window, time.monotonic())
        go()

    def _show_images(self, paths) -> None:
        window = open_images(self, [str(p) for p in paths])
        if window is not None:
            # Held, or Python would collect the window the moment this returns.
            self._image_windows.append(window)

    def _choose_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Output folder", self.out_dir.text())
        if chosen:
            self.out_dir.setText(chosen)

    def _fov_from_objective(self) -> None:
        """Derive the field of view from the camera and the objective.

        The two-step measurement asks the user to track one feature across the
        frame; marking specimen corners instead gives a field of view many times
        too large, and the scan then steps millimeters between tiles. Both
        quantities needed here are already known, so this removes the guesswork.
        """
        if self.camera is None or not self.camera.info.width:
            self._warn("No camera", "Connect the camera first - the field of view "
                                    "depends on how many pixels it has.")
            return
        # The Objective box, not the HL04: its value is whatever objective 1
        # was configured with, cached at connect, and it cannot know which of
        # a 5x/10x/20x set is actually fitted.
        mag = self.obj_mag.value()
        if not mag:
            self._warn(
                "Objective",
                "Set the objective magnification above before computing the "
                "field of view.")
            return
        reported = (self.scope.objective_magnification()
                    if self.scope is not None else None)
        if reported and abs(reported - mag) > 0.01:
            log.info("computing from the Objective box (%.2fx); the HL04 "
                     "reports %.2fx for its objective 1", mag, reported)
        pitch = self.sensor_px.value()
        w = self.camera.info.width * pitch / mag
        h = self.camera.info.height * pitch / mag
        self._set_fov_boxes(w, h)
        log.info("field of view %.0f x %.0f um (%d x %d px, %.2f um pixel, %.0fx, "
                 "assuming a 1x camera adapter)",
                 w, h, self.camera.info.width, self.camera.info.height, pitch, mag)

    def _fov_sanity(self) -> tuple[bool, str]:
        """Cross-check the field of view against physics.

        Sample-space pixel size times objective magnification is the sensor's
        physical pixel pitch, which for any real camera is a few micrometers.
        A field of view measured from specimen corners instead of one feature
        crossing the frame comes out many times too large, and this catches it
        before a scan steps millimeters between tiles.
        """
        if self.camera is None or not self.camera.info.width:
            return (True, "")
        # The Objective box, like every other consumer: the HL04's cached
        # objective-1 value cannot tell which objective is fitted, and a
        # sanity check that trusts it would clear a 20x field computed at 5x.
        mag = self.obj_mag.value() or None
        um_per_px = self.fov_x.value() / self.camera.info.width
        if not mag:
            return (True, f"{um_per_px:.3f} um per pixel across "
                          f"{self.camera.info.width} px")
        pitch = um_per_px * mag
        text = (f"{um_per_px:.3f} um per pixel; at {mag:.0f}x that implies a "
                f"{pitch:.2f} um sensor pixel")

        # The camera's real pixel pitch is known, so the implied one can be
        # checked against it directly instead of against a wide plausibility
        # band. A field of view measured from specimen corners lands several
        # times out, which a generous band lets through.
        known = self.camera.info.sensor_px_um or self.sensor_px.value()
        if known:
            ratio = pitch / known
            if 0.8 <= ratio <= 1.25:
                return (True, text + f" - matches this camera's {known:.2f} um pixel")
            right = self.camera.info.width * known / mag
            return (False, text + f", but this camera's pixels are {known:.2f} um. "
                                  f"The field of view is {ratio:.1f}x too "
                                  f"{'large' if ratio > 1 else 'small'} - it should be "
                                  f"about {right:.0f} um wide. Press 'Compute from "
                                  f"objective'.")
        if 0.8 <= pitch <= 12.0:
            return (True, text + " - plausible")
        return (False, text + " - IMPLAUSIBLE. Real sensors are 1-10 um, so this "
                              "field of view is wrong. Measure it with ONE feature "
                              "crossing the image, not by marking specimen corners.")

    def _refresh_fov_check(self) -> None:
        ok, text = self._fov_sanity()
        self.lbl_fov_check.setText(text)
        self.lbl_fov_check.setStyleSheet(
            "" if ok else f"color:{BAD_COLOR}; font-weight:600;")

    def _laser_seconds_per_field(self) -> float:
        """What the laser adds to a field, averaged over a scan.

        Measured at 1.4 s per lock (scan_20260819_125408). In the sparing mode
        only the opening fields and the occasional recovery lock, which over a
        scan of any size rounds to nothing.
        """
        mode = self._laser_mode()
        if mode == "every":
            return 1.4
        return 0.1 if mode == "seed" else 0.0

    def _update_summary(self) -> None:
        self._refresh_fov_check()
        if not self.regions and (self.corner_a is None or self.corner_b is None):
            self.lbl_summary.setText("Set corner A and corner B to size the scan.")
            return
        try:
            channels = [c for c in self._read_channels() if c.enabled]
            fov = self._field_um()
            overlap = self.overlap_spin.value() / 100.0
            if self.regions:
                # Regions replace the marked corners: each is scanned on its own.
                grids = []
                for region in self.regions:
                    a, b = region.corners(
                        fov, self.usable_spin.value() / 100.0)
                    grids.append(compute_grid(a, b, fov, overlap,
                                              self.chk_snake.isChecked()))
                n_tiles = sum(len(g) for g in grids)
                n_img = n_tiles * len(channels)
                readout = 0.115 if self.image_binning() <= 1 else 0.042
                seconds = n_tiles * (0.75 + self._laser_seconds_per_field()
                                     + readout * len(channels)) \
                    + sum(c.exposure_us for c in channels) / 1e6 * n_tiles
                if self.chk_fine.isChecked():
                    seconds += n_tiles * self.fine_steps.value() * \
                        (self.fine_exp.value() / 1e6 + 0.07)
                # A measurement beats the model here exactly as in the
                # corners branch below - and this is the branch saved areas
                # take, which is how the model's stale number kept showing
                # after the last-run override was added only below
                # (user, 2026-08-23).
                how = "rough estimate"
                measured = self._measured_field_seconds(len(channels))
                if measured is not None:
                    seconds = n_tiles * measured
                    how = f"estimate from the last run ({measured:.1f} s/field)"
                # Saved areas REPLACE the marked corners, and that was silent:
                # after a scan, marking new corners appeared to do nothing
                # because area1 still won it ("the scan region is not updated
                # when I set another different scan region", 2026-08-22).
                # Say so wherever both exist.
                override = ""
                if self.corner_a is not None and self.corner_b is not None:
                    override = ("\nNOTE: the marked corners are IGNORED while "
                                "areas are saved - clear the areas to scan the "
                                "corners instead")
                uncal = ("" if self._geometry_calibrated else
                         f"\nUNCALIBRATED at {self._objective_tag()}: tiles "
                         f"will be placed at nominal scale - run Check "
                         f"geometry once")
                self.lbl_summary.setText(
                    f"{summarise(self.regions, fov, overlap)}\n"
                    f"{n_img} images over {len(channels)} channel(s), each region "
                    f"saved and stitched separately\n{how} "
                    f"{seconds / 60:.0f} min{override}{uncal}")
                return
            grid = compute_grid(self.corner_a, self.corner_b, fov, overlap,
                                self.chk_snake.isChecked())
            n_img = len(grid) * len(channels)
            uncal = ("" if self._geometry_calibrated else
                     f"\nUNCALIBRATED at {self._objective_tag()}: tiles will "
                     f"be placed at nominal scale - run Check geometry once")
            # 0.75 s is a per-field floor for everything that is not
            # exposure: the move, the settle, the LED switching and the
            # laser. NOT stage settle alone - settle_ms is 25 ms and the
            # controller's own criterion is already waited on. A real run
            # accounts it as move 0.24, settle 0.06, laser 0.05, leds 0.03
            # (2026-08-27, 243 fields), so this over-states it and only
            # stands in until a run of the same shape has been timed.
            # Camera readout is separate because BINNING changes it: 110-120
            # ms at bin 1 against 40-45 ms at bin 2 (measured 2026-08-21).
            # Without this term Fast mode looked like it only saved its
            # exposure, understating a measured 2.62 -> 1.36 s per field.
            readout = 0.115 if self.image_binning() <= 1 else 0.042
            per_tile = (0.75 + self._laser_seconds_per_field()
                        + readout * len(channels))
            fine = ""
            if self.chk_fine.isChecked():
                # Each step costs its exposure plus the move and readout.
                step_s = self.fine_exp.value() / 1e6 + 0.07
                sweep_s = self.fine_steps.value() * step_s
                per_tile += sweep_s
                fine = f"\nfine focus adds {sweep_s:.1f} s per field"
            seconds = len(grid) * per_tile + \
                sum(c.exposure_us for c in channels) / 1e6 * len(grid)
            how = "rough estimate"
            # A measurement beats the model. The model assumes every field
            # pays a full fine-focus sweep, but adaptive focus makes most
            # fields skip it (measured 2026-08-23: 36 trusted, 11 verified,
            # 1 learned out of 48), so the model over-states a real scan and
            # then disagreed with the ETA the run itself reported. The last
            # completed run at this channel count and image mode is the
            # better predictor - and it is only used for that pairing, since
            # channels and binning are what the per-field cost turns on.
            measured = self._measured_field_seconds(len(channels))
            if measured is not None:
                seconds = len(grid) * measured
                how = f"estimate from the last run ({measured:.1f} s/field)"
            self.lbl_summary.setText(
                f"{grid.summary()}\n{n_img} images over {len(channels)} channel(s)"
                f"{fine}\n{how} {seconds / 60:.0f} min{uncal}"
            )
        except Exception as exc:  # noqa: BLE001
            self.lbl_summary.setText(f"Cannot size the scan: {exc}")

    def _prescan_focus_ok(self) -> bool:
        """Refuse to start from a height where the sensor sees nothing.

        The tracking band is only a travel limit; the sensor's optical capture
        range is narrower, so sitting inside the band proves nothing. One scan
        began 455 um from its reference - inside the band - and its whole first
        row failed to focus. A field that fails to focus is still photographed,
        at whatever height the focus happens to be sitting at, which is how that
        run produced a row of images half a millimeter off the specimen.
        """
        if not (self._laser_mode() != "off" and self.scope is not None
                and self.scope.info.autofocus):
            return True
        try:
            sees = self.scope.sensor_sees_surface()
            z = self.scope.position_um()[2]
        except Exception as exc:  # noqa: BLE001
            log.warning("could not check the starting focus: %s", exc)
            return True
        if sees is None or sees:
            return True
        log.warning("the HL04 sees no surface at the starting height %.1f um", z)
        return QMessageBox.question(
            self, "Autofocus cannot see the specimen",
            f"At the current focus height ({z:.0f} um) the HL04 is not detecting "
            "any surface, so autofocus will fail at the first field.\n\n"
            "A field that fails to focus is still photographed - at whatever "
            "height the focus is sitting at - so the scan would start by saving "
            "out-of-focus images.\n\n"
            "Focus on the specimen first, or press 'Autofocus once' until it "
            "locks.\n\nStart anyway?",
        ) == QMessageBox.Yes

    def _acquisitions_for(self, config: ScanConfig) -> list[Acquisition]:
        """One Acquisition per scan area, or a single one over the corners.

        Every area of one run shares a single timestamped folder and takes a
        subfolder of it - scan_<timestamp>/area1, .../area2 - so a run is one
        thing on disk. Letting each area make its own scan_<timestamp> put the
        areas at the top level and gave them different timestamps, since they
        are scanned one after another.
        """
        if not self.regions:
            hint = self._recent_verified_focus(at=config.corner_a)
            config = replace(config,
                             start_focus_hint_um=hint["z"] if hint else None,
                             lock_to_tissue_um=self._recent_scan_lock_offset(
                                 at=config.corner_a))
            return [Acquisition(self.scope, self.camera, config)]
        # Which geometry actually ran is worth having in the log: the areas
        # silently outrank the marked corners, and a scan that "did not use
        # my new region" is otherwise indistinguishable from a stale grid.
        log.info("scanning %d saved area(s): %s%s", len(self.regions),
                 ", ".join(r.name for r in self.regions),
                 " (the marked corners are ignored)"
                 if self.corner_a is not None and self.corner_b is not None
                 else "")
        run_dir = new_run_dir(config.output_dir)
        out = []
        for region in self.regions:
            a, b = region.corners(config.field_um(),
                                  config.usable_fraction)
            hint = self._recent_verified_focus(at=a)
            sub = replace(config, corner_a=a, corner_b=b,
                          run_dir=run_dir / region.name,
                          start_focus_hint_um=hint["z"] if hint else None,
                          lock_to_tissue_um=self._recent_scan_lock_offset(at=a))
            sub.validate()
            out.append(Acquisition(self.scope, self.camera, sub))
        return out

    def _laser_mode(self) -> str:
        """The chosen laser-autofocus mode: "seed", "every" or "off"."""
        return self.laser_mode.currentData() or "seed"

    def _guard_save_choice(self, changed: QCheckBox, other: QCheckBox, on: bool) -> None:
        """Tiles, stitched images, or both - never neither."""
        if not on and not other.isChecked():
            other.blockSignals(True)
            other.setChecked(True)
            other.blockSignals(False)
            self.statusBar().showMessage(
                "Something has to be saved: keeping the other option on.", 4000)
        self._save_soon()

    def _arm_stream(self, acqs, mosaic, config) -> None:
        """Prepare to write the stitched images while the scan runs.

        One writer per region: regions are scanned one after another and each
        is its own file, so each gets its own gate over its own planned grid
        and finishes while the stage has moved on to the next region.

        Refused, with a reason in the log, unless the one thing a band cannot
        wait for is already settled: a stored lamp reference for every
        channel (or flat-field off). Without a reference a scan learns its
        illumination as it goes, and bands written early would carry a
        different profile from bands written late - the one way a streamed
        file could differ from an end-of-scan one. Such runs stitch at the
        end, as before.
        """
        self._streams = []
        if not self.chk_save_stitched.isChecked():
            return
        channels = [c.name for c in config.active_channels()]
        if mosaic.flatten and any(c not in mosaic.reference_profiles
                                  for c in channels):
            log.info("stitching after the scan: no stored illumination "
                     "reference for every channel yet, so the flat-field is "
                     "still being learned from this run")
            return
        planned = 0
        for acq in acqs:
            positions = [(t.x_um, t.y_um) for t in acq.grid]
            if len(positions) < 4:
                continue
            corners = planned_corners(mosaic, positions)
            self._streams.append({
                "gate": BandGate(corners, mosaic.tile_pxf(),
                                 n_channels=len(channels),
                                 store=self._seam_store,
                                 register=self._stream_registration(mosaic, tuple(channels))),
                "corners": corners, "channels": channels, "mosaic": mosaic,
                "worker": None, "folder": None})
            planned += len(positions)
        if not self._streams:
            return
        levelled = sorted({c for st in self._streams
                           for c in (st["gate"]._reg.gains if st["gate"]._reg is not None else ())})
        mosaic.seam_leveled = bool(levelled)
        if levelled:
            log.info("seam leveling: each field's brightness from its seams, channel(s) %s",
                     ", ".join(levelled))
        log.info("stitched image%s will be written DURING the scan: %d "
                 "region(s), %d planned field(s), %d channel(s)",
                 "" if len(self._streams) == 1 else "s", len(self._streams),
                 planned, len(channels))

    # Each field's brightness leveled per channel from its seams, while the
    # scan runs (seamwarp.solve_gains, stream.Registration.gains): 22 Oct 2026,
    # neighboring fields 3-4% apart (sd) on every channel, 0.6-1.3% after.
    SEAM_LEVELING = True

    def _stream_registration(self, mosaic, channels: tuple = ()) -> Optional[Registration]:
        """How a streamed write places fields by their seams; None: the lattice.

        Off with seam alignment, and without a seam scout to measure them.
        With SEAM_LEVELING and a scout measuring their brightness, `channels`
        are leveled too.
        """
        if not self.chk_align.isChecked():
            return None
        scout = getattr(self, "_seam_scout", None)
        um = float(mosaic.um_per_px)
        gains = tuple(c for c in channels
                      if scout is not None and c in scout.level_channels)
        return Registration(floor_px=self.REGISTER_FLOOR_UM / um,
                            max_px=self.REGISTER_MAX_UM / um,
                            measured=scout.processed if scout is not None else None,
                            gains=gains)

    @staticmethod
    def _folder_key(folder) -> str:
        """One canonical spelling of a run folder, for comparing.

        A Path never compares equal to a str, and on Windows the same folder
        arrives spelled several ways. Storing one form and testing another is
        what silently dropped every field after the first on 2026-08-24: the
        stitched file held one tile and 224 empty bands.
        """
        return os.path.normcase(os.path.abspath(str(folder)))

    def _stream_for(self, source: str, left: float, top: float):
        """Which region's writer owns this field.

        By folder once a region has produced one field, and by position
        before that - a region's planned corners are its own, so the first
        field of a region identifies it (and its output folder) without the
        scan having to announce anything.
        """
        folder = self._folder_key(Path(source).parent)
        for stream in self._streams:
            if stream["folder"] == folder:
                return stream
        for stream in self._streams:
            if stream["folder"] is None and \
                    stream["gate"].index_for(left, top) is not None:
                return stream
        return None

    def _stream_first_tile(self, stream: dict, source: str) -> None:
        """Start this region's writer, now that its run folder is known."""
        mosaic = stream["mosaic"]
        folder = Path(source).parent
        stream["folder"] = self._folder_key(folder)
        fh, fw = frame_shape(source)
        # Exact extent, as stitch_jobs uses: the streamed file and an
        # end-of-scan one must describe the same rectangle (Mosaic.tile_pxf).
        x0, y0, x1, y1, kx, ky, width, height = canvas_rect(
            stream["corners"], mosaic.tile_pxf(), (fh, fw))
        plan = plan_from_mosaic(mosaic, only_visible=False)
        plan.tiles = []
        plan.blend = True
        tilt = getattr(self, "_seam_tilt", None)
        if tilt:
            # The stored constant needs no seams, so it applies to a file
            # written DURING the scan exactly as to one written after.
            corners = stream["corners"]
            lefts = sorted({c[0] for c in corners})
            tops = sorted({c[1] for c in corners})
            steps = (float(np.median(np.diff(lefts))) if len(lefts) > 1 else 0.0,
                     float(np.median(np.diff(tops))) if len(tops) > 1 else 0.0)
            plan.profiles = tilted_profiles(plan.profiles, mosaic.tile_px(),
                                            steps, tilt)
        from .enhance import Enhancement                     # noqa: PLC0415
        plan.enhance = Enhancement()
        plan.unmix = {}             # the archive is as scanned (unmix.py)
        ax, ay = mosaic.stage_from_px(x0, y0)
        bx, by = mosaic.stage_from_px(x1, y1)
        job = StitchJob(
            folder=folder, plan=plan, channels=list(stream["channels"]),
            x0=x0, y0=y0, x1=x1, y1=y1, kx=kx, ky=ky,
            um_per_px=(mosaic.fov_um[0] / fw + mosaic.fov_um[1] / fh) / 2.0,
            stage_rect_um=(min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)),
            flatten=bool(mosaic.flatten
                         and any(v is not None for v in plan.profiles.values())),
        )
        worker = StitchWorker([job], delete_tiles=False,
                              wait_for=self._geometry_idle,
                              warp_store=self._seam_store)
        worker.gate = stream["gate"]
        worker.progressed.connect(self._on_stitch_progress)
        layout = mosaic.layout_version
        worker.done.connect(lambda err, res, w=worker, m=mosaic, v=layout:
                            self._on_stitch_done(err, res, w, m, v))
        stream["worker"] = worker
        self._stitcher = worker
        self._tasks.append(worker)
        self._streamed_folders.add(self._folder_key(folder))
        worker.start()
        log.info("stitching %s", job.describe())

    def _stream_tile(self, channel: str, x_um: float, y_um: float,
                     source: str) -> None:
        """Hand one placed field to its region's writer."""
        if not self._streams or not source:
            return
        mosaic = self._streams[0]["mosaic"]
        if mosaic is not self.mosaic:
            return
        left, top = mosaic._corner_pxf(x_um, y_um)
        stream = self._stream_for(source, left, top)
        if stream is None or stream["gate"].index_for(left, top) is None:
            # A field nobody claims is a bug, not a curiosity: it means the
            # streamed file will be short by exactly that field. Say so the
            # first time and once more at the end, rather than dropping it in
            # silence as the folder-key mismatch did on 2026-08-24.
            self._stream_unrouted += 1
            if self._stream_unrouted == 1:
                log.warning("streaming stitch: field %s matched no region - "
                            "it will be missing from the stitched image",
                            Path(source).name)
            return
        index = stream["gate"].index_for(left, top)
        entry = None
        for p in reversed(mosaic._placed):
            if p.get("source") == source:
                entry = p
                break
        tw, th = mosaic.tile_px()
        tile = TilePlacement(
            channel=channel, source=source, left=left, top=top,
            tile_w=tw, tile_h=th,
            sharp_scale=float(entry.get("sharp_scale", 1.0)) if entry else 1.0,
            gain=float(entry.get("gain", 1.0)) if entry else 1.0)
        if stream["worker"] is None:
            self._stream_first_tile(stream, source)
        stream["gate"].arrived(index, tile)

    def _start_stitching(self, delete_tiles: bool,
                         restitch_streamed: bool = False,
                         restitch_channels: Optional[list] = None) -> None:
        """Write stitched images for the mosaic just built, off-thread.

        `restitch_channels` limits a rewrite of streamed folders to the
        channels that went stale; None rewrites all of them.
        """
        if self.mosaic is None:
            return
        if self._stitcher is not None and self._stitcher.isRunning():
            log.warning("a stitch is still being written - not starting another")
            return
        try:
            jobs = stitch_jobs(self.mosaic, tilt=getattr(self, "_seam_tilt", None))
        except Exception as exc:  # noqa: BLE001
            log.error("could not plan the stitched images: %s", exc)
            return
        # Whatever a streaming writer already owns is not stitched twice -
        # UNLESS the scan-done flow found the streamed file stale: its bands
        # were written mid-scan, so they hold unlevelled tiles laid down
        # before level_gains ran, and holes where fields had not arrived yet
        # ("writing what the run captured"). Measured on scan_20260826_124533:
        # the leveled tiles step 0.48% at seams while the streamed FILE
        # showed the full drift - the picture the user keeps is the file.
        # Only the stale CHANNELS: a channel whose gains the leveling left
        # alone was streamed exactly as it would be written now.
        done = getattr(self, "_streamed_folders", set())
        kept = []
        for job in jobs:
            if self._folder_key(job.folder) in done:
                if not restitch_streamed:
                    continue
                if restitch_channels is not None:
                    job.channels = [c for c in job.channels
                                    if c in restitch_channels]
                    if not job.channels:
                        continue
            kept.append(job)
        jobs = kept
        if not jobs:
            return
        for job in jobs:
            log.info("stitching %s", job.describe())
        worker = StitchWorker(jobs, delete_tiles, wait_for=self._geometry_idle,
                              warp_store=getattr(self, "_seam_store", None))
        worker.progressed.connect(self._on_stitch_progress)
        layout = self.mosaic.layout_version
        worker.done.connect(lambda err, res, w=worker, m=self.mosaic, v=layout:
                            self._on_stitch_done(err, res, w, m, v))
        self._stitcher = worker
        self._tasks.append(worker)
        # The worker starts FIRST: the dialog is decoration, and decoration
        # failing must never cost the archive its stitched images.
        worker.start()
        # The progress window the user asked for (2026-08-23): stitching used
        # to live only in the status bar, where nobody saw it finish - or saw
        # that closing the app would cancel it. Modeless: the window can be
        # used meanwhile. "Stop stitching" (or closing this dialog) aborts
        # the write; the tiles always stay in that case.
        try:
            dlg = getattr(self, "_stitch_progress", None)
            if dlg is not None:
                dlg.close()
            dlg = QProgressDialog("Writing stitched images...",
                                  "Stop stitching", 0, 1000, self)
            dlg.setWindowTitle("Stitching")
            dlg.setWindowModality(Qt.NonModal)
            dlg.setMinimumDuration(0)
            dlg.setAutoClose(False)
            dlg.setAutoReset(False)
            dlg.setMinimumWidth(420)
            dlg.canceled.connect(worker.abort)
            # The dialog belongs to THIS worker. _on_stitch_done closes "the"
            # progress dialog - and when a finished STREAM worker's queued
            # done signal lands after a re-stitch has already started, "the"
            # dialog is the new worker's, and QProgressDialog.close() emits
            # canceled, which aborts it. Measured 2026-08-26 13:02:57: the
            # stale-stream rewrite died 0.7 s in with "stitching canceled".
            dlg._for_worker = worker
            dlg.setValue(0)
            dlg.show()
            self._stitch_progress = dlg
        except Exception:  # noqa: BLE001
            log.exception("no stitch progress window - the stitch runs anyway")

    def _note_seam_tilt(self, job) -> None:
        """Keep the stored frame tilt honest with what this run measured.

        Stored per objective beside the scale and the angle, because it is
        the same kind of thing: a property of the optics, steady across runs
        (1.0122 / 1.0114 / 1.0122 across X on three runs of one slide). The
        first run that measures it teaches it; later runs only correct it if
        they disagree by more than the run-to-run spread, so one odd slide
        cannot walk the calibration away.
        """
        measured = getattr(job, "measured_tilt", None)
        if not measured:
            return
        if not self._fov_sanity()[0]:
            # Seams laid out with a wrong field of view compare unrelated pixels: on 20 Oct 2026 a 10x run with the
            # 4x's field (no overlaps at all) stored a frame tilt of 0.988 for the 10x.
            log.info("frame tilt not kept: the field of view does not match the objective (%s)",
                     self._fov_sanity()[1])
            return
        stored = dict(getattr(self, "_seam_tilt", {}) or {})
        # A tilt measured on a file that ALREADY had the stored tilt applied
        # is the leftover, so the stored value is what it was times what is
        # left - not the leftover on its own.
        combined = {k: float(stored.get(k, 1.0)) * float(v)
                    for k, v in measured.items() if v and 0.9 < v < 1.1}
        if not combined:
            return
        drift = max(abs(combined[k] / max(stored.get(k, 1.0), 1e-6) - 1.0)
                    for k in combined)
        if stored and drift < 0.004:
            return                     # inside the run-to-run spread
        tag = self._objective_tag()
        for axis, value in combined.items():
            self.calibration.set_value(tag, f"seam_tilt_{axis}", round(value, 5))
        self._seam_tilt = combined
        log.info("frame tilt for %s measured from this run: %s - later scans "
                 "divide it out, so their seams start level", tag,
                 {k: round(v, 4) for k, v in combined.items()})


    def _on_stitch_progress(self, fraction: float, message: str) -> None:
        self.statusBar().showMessage(message)
        dlg = getattr(self, "_stitch_progress", None)
        if dlg is not None:
            dlg.setValue(int(max(0.0, min(1.0, fraction)) * 1000))
            dlg.setLabelText(message)

    def _on_stitch_done(self, error: str, result, worker, mosaic, layout: int = -1) -> None:
        worker.wait(3000)
        for job in getattr(worker, "jobs", ()):
            try:
                self._note_seam_tilt(job)
            except Exception:  # noqa: BLE001
                log.exception("could not record the frame tilt")
        if worker in self._tasks:
            self._tasks.remove(worker)
        if self._stitcher is worker:
            self._stitcher = None
        dlg = getattr(self, "_stitch_progress", None)
        if dlg is not None and getattr(dlg, "_for_worker", None) is worker:
            self._stitch_progress = None
            dlg.close()
        result = result or {}
        sources = result.get("sources", [])
        if error and getattr(worker, "superseded", False):
            log.info("streamed stitch stopped: the end-of-scan rewrite writes "
                     "its file instead")
            self._scan_clock_stitch_done(worker)
            return
        if error:
            self.statusBar().showMessage(f"Stitching failed: {error} (tiles kept)")
            self._scan_clock_stitch_done(worker, error)
            return
        # The zoomed view now reads these instead of the tiles - the tiles may
        # be gone - but only if the mosaic on screen is still the one they
        # were written from, laid out as it was then.
        if mosaic is self.mosaic and sources:
            if self.mosaic.layout_version == getattr(worker, "layout", layout):
                self.mosaic.stitched.extend(sources)
                self._mosaic_generation += 1
                self._on_view_changed()
            else:
                log.info("the layout changed while the stitch was being written; "
                         "the zoomed view keeps drawing from the tiles")
        removed = result.get("removed", 0)
        for job in getattr(worker, "jobs", ()):
            self._atlas_prep_submit(getattr(job, "folder", None))
        names = ", ".join(sorted({Path(s.path).name for s in sources}))
        msg = f"Stitched images written: {names}"
        if removed:
            msg += f"   ({removed} tile image(s) removed, as requested)"
        log.info("%s", msg)
        self.statusBar().showMessage(msg)
        self._scan_clock_stitch_done(worker)

    def _start_scan(self, *_signal, ask: bool = True) -> None:
        """Start a scan - asked first, unless `ask` is False (one click: Then scan the areas found)."""
        if not self._lens_ready('Start scan'):
            return
        if self.scope is None or self.camera is None:
            self._warn("Not ready", "Connect the stage and the camera first.")
            return
        if not self.regions and (self.corner_a is None or self.corner_b is None):
            self._warn("Not ready",
                       "Mark both corners of the scan region first - or add one "
                       "or more areas with 'Add this area'.")
            return
        fov_ok, fov_text = self._fov_sanity()
        if not fov_ok:
            if QMessageBox.question(
                self, "Field of view looks wrong",
                f"{fov_text}\n\n"
                f"With this field of view the scan will step "
                f"{self._field_um()[0] * (1 - self.overlap_spin.value() / 100):.0f} um "
                f"between tiles. If that is far larger than one camera image, the "
                f"stage will move off your specimen and autofocus will fail at "
                f"every field.\n\n"
                "Re-measure the field of view with one feature crossing the "
                "image.\n\nStart the scan anyway?",
            ) != QMessageBox.Yes:
                return

        if self.fmt_combo.currentText() == "Mono8":
            log.warning("scanning in Mono8: the sensor's 12-bit range is being "
                        "discarded. Set Pixel format to Mono16 unless you need "
                        "the smaller files.")

        if not self._prescan_focus_ok():
            return

        if not self._stop_live():
            self._warn(
                "Camera busy",
                "The live preview did not stop. Starting a scan now would have "
                "two threads driving the camera at once, which crashes the "
                "application.\n\nDisconnect and reconnect the camera, then retry.",
            )
            return
        self._all_leds_off()

        try:
            channels = self._read_channels()
            config = ScanConfig(
                corner_a=self.corner_a,
                corner_b=self.corner_b,
                fov_um=(self.fov_x.value(), self.fov_y.value()),
                channels=channels,
                output_dir=Path(self.out_dir.text()),
                min_overlap=self.overlap_spin.value() / 100.0,
                usable_fraction=self.usable_spin.value() / 100.0,
                serpentine=self.chk_snake.isChecked(),
                autofocus=(self._laser_mode() != "off") and self.scope.info.autofocus,
                laser_af_mode=self._laser_mode(),
                fine_focus=self.chk_fine.isChecked(),
                fine_focus_span_um=self.fine_span.value(),
                fine_focus_steps=self.fine_steps.value(),
                fine_focus_exposure_us=self.fine_exp.value(),
                fine_focus_channel=self.fine_channel.currentText() or None,
                adaptive_focus=self.chk_adaptive.isChecked(),
                adaptive_tol_um=self.adaptive_tol.value(),
                image_binning=self.image_binning(),
                settle_ms=float(self.settle_spin.value()),
                pixel_format=self.fmt_combo.currentText(),
                # Only what the camera opens at: every frame then runs at its
                # own channel's gain (Acquisition._apply_camera).
                gain_db=next((c.gain_db for c in channels if c.enabled), 0.0),
                focus_plane=(self._focus_plane.to_tuple()
                             if (self._focus_plane is not None
                                 and self.chk_use_plane.isChecked()) else None),
                # Same two switches the mosaic uses, so the stitch Fiji produces
                # matches the preview the layout was judged on.
                invert_stitch_x=self.chk_flip_x.isChecked(),
                invert_stitch_y=self.chk_flip_y.isChecked(),
                tissue_below_glass_um=TISSUE_BELOW_GLASS_UM,
                coarse_span_um=COARSE_SPAN_UM,
                # The measured optics, so TileConfiguration and the TIFF
                # resolution tags place tiles where the glass really is -
                # the live mosaic has used these since 2026-08-21, and the
                # stitcher ghosted every seam by the difference until they
                # reached it too (2026-08-23).
                pixel_scale_x=self._fov_scale,
                pixel_scale_y=self._fov_scale * self._fov_scale_y_ratio,
                save_tiles=self.chk_save_tiles.isChecked(),
                save_stitched=self.chk_save_stitched.isChecked(),
                # Focus sampling follows the objective above 5x
                # (ScanConfig.focus_profile).
                objective_mag=self.obj_mag.value(),
            )
            config.validate()
            # Each region is its own run, into its own folder, so it stitches
            # on its own. One grid with holes in it would not.
            acqs = self._acquisitions_for(config)
        except Exception as exc:  # noqa: BLE001
            self._warn("Configuration error", str(exc))
            return
        far = self._outside_reach([(t.x_um, t.y_um) for a in acqs for t in a.grid])
        if far:
            self._warn("Outside the objective's reach",
                       f"{len(far)} field(s) of this scan lie outside the reach limits of the "
                       f"{self._objective_tag()} ({self._reach_text(self._lens_reach())}), e.g. at "
                       f"{far[0][0]:.0f}, {far[0][1]:.0f} um. Shrink the area, or change the limits (Reach limits... "
                       f"in the bar at the top).")
            return

        n_img = sum(len(a.grid) for a in acqs) * len(config.active_channels())
        where = (f"{len(self.regions)} region(s), separate folders under\n"
                 f"{config.output_dir}" if self.regions else str(config.output_dir))
        if ask and QMessageBox.question(
            self, "Start scan",
            f"{acqs[0].grid.summary() if len(acqs) == 1 else summarise(self.regions, config.field_um(), config.min_overlap)}"
            f"\n\n{n_img} images will be captured.\n\n"
            f"Autofocus: {'on' if config.autofocus else 'OFF'}\n"
            f"Output: {where}\n\nThe stage will move. Proceed?",
        ) != QMessageBox.Yes:
            return

        self.progress.setValue(0)
        self._busy(True)
        self._mosaic_autoscaled = {}
        mosaic = self._start_mosaic(acqs, config.active_channels())
        # Seams are measured while the scan runs, so the stitch that follows
        # only fills in the tail (SeamScout / seamwarp.py).
        self._seam_store = SeamWarpStore()
        self._seam_scout = None
        self._streams = []
        self._streamed_folders = set()
        self._stream_unrouted = 0
        self._atlas_prep_start()
        if self.chk_save_stitched.isChecked() and self.camera is not None:
            try:
                tw, th = mosaic.tile_px()
                twf, thf = mosaic.tile_pxf()
                sw = max(1, self.camera.info.width // max(config.image_binning, 1))
                # Full resolution: half-scale rendering biased Y seams by a
                # systematic +1.7 px (sampling-phase artifact, seamwarp.py).
                scout = SeamScout(self._seam_store, (tw, th),
                                  mosaic.rotation_deg,
                                  mosaic.blend_ramps_px((th, tw)),
                                  scale=sw / twf,
                                  um_per_out_px=mosaic.fov_um[0] / sw,
                                  profiles={n: (mosaic._profile(n)
                                                if mosaic.flatten else None)
                                            for n in mosaic.views},
                                  tile_pxf=(twf, thf),
                                  darks=dict(mosaic.dark_frames) or None,
                                  level_channels=(tuple(c.name for c in config.active_channels())
                                                  if self.SEAM_LEVELING and self.chk_align.isChecked()
                                                  else ()))
                scout.start()
                self._seam_scout = scout
            except Exception as exc:  # noqa: BLE001
                log.warning("seam scout not started: %s", exc)
        try:
            self._arm_stream(acqs, mosaic, config)
        except Exception as exc:  # noqa: BLE001
            self._streams = []
            log.warning("writing the stitch during the scan is off: %s", exc)
        self.scan = ScanWorker(acqs, mosaic)
        self.scan.progressed.connect(self._on_progress)
        self.scan.finished_ok.connect(self._on_scan_done)
        self.scan.failed.connect(self._on_scan_failed)
        self.scan.tile_ready.connect(self._on_tile_ready)
        self.scan.frame_preview.connect(self._show_frame)
        self._scan_clock_start(len(acqs))
        self.scan.start()
        # The log's estimate should agree with the on-screen one: measured
        # seconds per field from the last comparable run, when there is one.
        measured = self._measured_field_seconds(len(config.active_channels()))
        for a in acqs:
            log.info("scan started: %s",
                     a.estimate(measured) if measured else a.estimate())

    def _abort_scan(self) -> None:
        if self.scan is not None:
            self.scan.abort()
            log.warning("abort requested - finishing the current field")

    def _measured_field_seconds(self, n_channels: int) -> Optional[float]:
        """Seconds per field the last comparable run actually took.

        Keyed on the channel count and image mode because those are what the
        per-field cost turns on; anything else (area, overlap) only changes
        how MANY fields there are.
        """
        key = f"{n_channels}ch/mode{self.image_mode.currentIndex()}"
        value = getattr(self, "_field_seconds", {}).get(key)
        return float(value) if value else None

    def _note_field_seconds(self, summary) -> None:
        """Remember what a completed run cost per field."""
        try:
            n_tiles = int(getattr(summary, "n_tiles", 0) or 0)
            elapsed = float(getattr(summary, "elapsed_s", 0.0) or 0.0)
            if n_tiles < 5 or elapsed <= 0 or getattr(summary, "aborted", False):
                return                      # too short, or not a real run
            if not hasattr(self, "_field_seconds"):
                self._field_seconds = {}
            # The channel count of the run that was MEASURED, from its own
            # summary - not len(_read_channels_quiet()), which counts the
            # LEDs the hardware has (always 3 here). A 1-channel Fast run
            # was stored under "3ch/mode1" that way, and the 3-channel
            # estimate confidently predicted the wrong number afterwards
            # ("the rough estimate for Fast mode is not accurate",
            # 2026-08-23).
            n_images = int(getattr(summary, "n_images", 0) or 0)
            n_ch = max(1, round(n_images / n_tiles)) if n_images else \
                len(self._read_channels_quiet())
            key = f"{n_ch}ch/mode{self.image_mode.currentIndex()}"
            self._field_seconds[key] = elapsed / n_tiles
            log.info("timing learned: %.1f s per field for %s - the next "
                     "estimate uses it", elapsed / n_tiles, key)
            # The on-screen estimate is for the NEXT scan, so it should show
            # this run's timing now, not after the next unrelated refresh.
            self._update_summary()
            self._save_soon()
        except Exception as exc:  # noqa: BLE001
            log.debug("could not record the field timing: %s", exc)

    @staticmethod
    def _clock(seconds: float) -> str:
        """m:ss, or h:mm:ss once a run is long enough to need the hours.

        Rounded, like format_duration: truncating here while the log rounded
        made the chip say 2:29 for the log's 2 min 30 s.
        """
        s = max(0, int(round(seconds)))
        h, rem = divmod(s, 3600)
        m, sec = divmod(rem, 60)
        return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"

    def _scan_clock_start(self, n_regions: int = 1) -> None:
        if self._after_scan_stitch:
            # Not run now: the flat refinement would swap this scan's lamp
            # reference mid-run, under a stitch that is being written with it.
            log.info("skipping the last scan's %s - a new scan started before "
                     "its stitch was written",
                     " and ".join(name for name, _ in self._after_scan_stitch))
            self._after_scan_stitch = []
        self._scan_t0 = time.monotonic()
        self._scan_took_s = None
        self._scan_eta = None
        self._scan_regions = max(1, int(n_regions))
        self._scan_stitch_pending = set()
        self._tick_scan_clock()
        self._scan_clock.start()

    def _scan_eta_left(self) -> Optional[float]:
        """Seconds left by the scan's last estimate, counted down since.

        Only for a single area: each area's run estimates itself alone, so
        with several the number would be this area's, not the scan's.
        """
        if self._scan_eta is None or self._scan_regions != 1:
            return None
        eta, at = self._scan_eta
        return max(0.0, eta - (time.monotonic() - at))

    def _tick_scan_clock(self) -> None:
        """The Scan chip: elapsed and left while scanning, then the stitch."""
        if self._scan_t0 is None:
            self._scan_clock.stop()
            return
        now = time.monotonic() - self._scan_t0
        if self._scan_took_s is None:
            text = f"{self._clock(now)} elapsed"
            left = self._scan_eta_left()
            if left is not None:
                text += f", ~{self._clock(left)} left"
        else:
            text = (f"scanned in {self._clock(self._scan_took_s)}, stitching "
                    f"{self._clock(now - self._scan_took_s)}")
        self.chip_scan.set_state(True, text)
        self.chip_scan.setVisible(True)

    def _scan_clock_scanned(self) -> None:
        """The last field is in: the scan's own time is fixed from here."""
        if self._scan_t0 is not None and self._scan_took_s is None:
            self._scan_took_s = time.monotonic() - self._scan_t0
            self._tick_scan_clock()

    def _scan_clock_await_stitch(self) -> None:
        """Start waiting for this scan's stitch writers - or finish now.

        Taken after the end-of-scan stitch has been started, and BEFORE the
        Scan-complete dialog: its event loop can deliver a writer's done
        signal, which must already find itself in the pending set.
        """
        self._scan_stitch_pending = {
            t for t in self._tasks
            if isinstance(t, StitchWorker) and t.isRunning()}
        if not self._scan_stitch_pending:
            self._scan_stitch_settled(stitched=False)

    def _scan_clock_stitch_done(self, worker, error: str = "") -> None:
        if worker not in self._scan_stitch_pending:
            return
        self._scan_stitch_pending.discard(worker)
        if error:
            self._scan_stitch_error = error
        if not self._scan_stitch_pending:
            self._scan_stitch_settled(stitched=True)

    def _scan_stitch_settled(self, stitched: bool) -> None:
        """The scan's stitched images are written (or there were none to
        write): stop the clock, then run what was waiting for the disk and
        the cores - see _on_scan_done."""
        self._scan_clock_finish(stitched)
        steps, self._after_scan_stitch = self._after_scan_stitch, []
        if steps and steps[0][0] == "atlas registration":
            # The atlas registration alone first: the user is waiting for it, and the rest (the flat
            # refinement and the camera angle read every frame off disk) slowed its faces and its 3D
            # rebuild threefold - they run once the brain is rebuilt (_after_atlas_done).
            self._after_atlas_steps = steps[1:]
            steps = steps[:1]
        for name, step in steps:
            try:
                step()
            except Exception:  # noqa: BLE001
                log.exception("%s failed", name)

    def _scan_clock_finish(self, stitched: bool) -> None:
        """Stop the clock and say, once, what the whole thing took."""
        if self._scan_t0 is None:
            return
        total = time.monotonic() - self._scan_t0
        took = self._scan_took_s if self._scan_took_s is not None else total
        error = getattr(self, "_scan_stitch_error", "")
        self._scan_stitch_error = ""
        self._scan_t0 = None
        self._scan_clock.stop()
        if stitched:
            log.info("total %s from Start: scanning %s, then %s finishing the "
                     "mosaic and %s the stitched images",
                     format_duration(total), format_duration(took),
                     format_duration(total - took),
                     "stopped writing" if error else "writing")
            self.chip_scan.set_state(
                False, f"took {self._clock(total)} (scan {self._clock(took)} "
                       f"+ stitch {self._clock(total - took)})")
        else:
            log.info("total %s from Start", format_duration(total))
            self.chip_scan.set_state(False, f"took {self._clock(total)}")
        self.chip_scan.setVisible(True)

    def _scan_clock_failed(self) -> None:
        if self._scan_t0 is None:
            return
        spent = time.monotonic() - self._scan_t0
        self._scan_t0 = None
        self._atlas_prep_stop()
        self._scan_clock.stop()
        self._scan_stitch_pending = set()
        self.chip_scan.set_state(False, f"failed after {self._clock(spent)}",
                                 warn=True)
        self.chip_scan.setVisible(True)

    def _on_progress(self, p: Progress) -> None:
        self.progress.setValue(int(p.fraction * 100))
        # The elapsed time and the estimate live on the Scan chip, which
        # ticks by itself; here only the estimate is noted for it.
        if p.eta_s is not None:
            self._scan_eta = (float(p.eta_s), time.monotonic())
        self.statusBar().showMessage(
            f"tile {p.tile_index}/{p.n_tiles}    image {p.images_saved}/{p.n_images}    "
            f"{p.message}"
        )

    # Placing fields by their seams (seamwarp.measure_rigid, solve_positions):
    # a seam may disagree with the solution by this much before it can be
    # dropped as an outlier, and no field moves further than the second -
    # the measured offsets on a whole slide reach ~4 um; ten means a bad
    # solve, not a real correction.
    REGISTER_FLOOR_UM = 0.5
    REGISTER_MAX_UM = 10.0

    def _seam_gains_to_mosaic(self, streams: list) -> int:
        """The gains each streamed file was written with, onto the mosaic's
        fields (as Mosaic.level_gains leaves its own), so a later rendering of
        this run - the zoomed view, a rewrite - draws the same brightness.
        Returns how many tiles carry one."""
        mosaic = self.mosaic
        by_tile: dict = {}
        steps: dict = {}
        lamps: list = []
        for stream in streams or []:
            gate = stream.get("gate")
            if gate is None or not gate.registering or stream.get("worker") is None:
                continue
            gate.final_offsets()                  # the last rows solved and frozen
            for t in gate.tiles():
                if t.source and t.gain != 1.0:
                    by_tile[(t.channel, t.source)] = float(t.gain)
            for c, st in gate.gain_steps.items():
                steps.setdefault(c, []).append(st)
            for c, r, step in gate.lamp_events:
                lamps.append(f"{c} {'down' if step > 0 else 'up'} {100 * abs(np.expm1(-step)):.0f}% "
                             f"from row {r}")
        for e in mosaic._placed:
            g = by_tile.get((e["channel"], e.get("source")))
            if g is not None:
                e["gain"] = g
                mosaic._solved_gains[(e["channel"], e["source"])] = g
        for c in sorted(steps):
            gs = np.array([g for (ch, _s), g in by_tile.items() if ch == c])
            st = steps[c][-1]
            log.info("seam leveling: %s - %d field gain(s), %.3f..%.3f (sd %.1f%%); "
                     "left at every seam: side by side %+.1f%%, above/below %+.1f%%",
                     c, gs.size, gs.min() if gs.size else 1.0, gs.max() if gs.size else 1.0,
                     100 * float(np.std(np.log(gs))) if gs.size else 0.0,
                     100 * st.get("x", 0.0), 100 * st.get("y", 0.0))
        if lamps:
            # A lamp that changed between rows is leveled (stream.BandGate._lamp_targets), but it is worth knowing:
            # a slide scanned while a lamp settles (4 Nov 2026, 568 on a run's first slide)
            msg = "Lamp changed during the scan (leveled): " + "; ".join(lamps)
            log.warning(msg)
            self.statusBar().showMessage(msg, 30000)
        return len(by_tile)

    def _place_by_seams(self, summary: Optional[RunSummary] = None,
                        streams: Optional[list] = None) -> int:
        """Place every field by its seams; the number of fields placed.

        Each seam's whole overlap was registered while the scan ran (the
        seam scout's rigid shifts); the shifts are solved for one offset per
        field (seamwarp.solve_positions) and the offsets reach every stitched
        file through detail.plan_from_mosaic. A streamed file's gate has
        been doing it row by row, and its offsets are the ones that file was
        written with - so they enter here as fixed, and only what no gate
        placed (a run stitched after the scan, a region that could not
        stream) is solved now, around them. Until 3 Oct 2026 the lattice
        placed every field; on a whole slide, against seam-straddling frames
        taken right after the scan, it put the seams 0.71 um off (median; Y
        1.06 um), and placing the fields by their seams 0.21 um (Y 0.16).

        Written to registered_offsets.json beside the scan's records.
        """
        store = getattr(self, "_seam_store", None)
        mosaic = self.mosaic
        if store is None or mosaic is None:
            return 0
        um = float(mosaic.um_per_px)
        fixed: dict = {}
        for stream in streams or []:
            gate = stream.get("gate")
            if gate is not None and gate.registering and stream.get("worker") is not None:
                fixed.update(gate.final_offsets())
        shifts = store.rigid_shifts()
        offsets, stats = solve_positions(shifts, floor_px=self.REGISTER_FLOOR_UM / um,
                                         frozen=fixed, min_seams=1,
                                         max_px=self.REGISTER_MAX_UM / um)
        if not offsets:
            log.info("seam registration: no seam could be registered - the "
                     "calibrated lattice places the stitched files")
            return 0
        mosaic.solved_offsets = offsets
        res = seam_residuals(shifts, offsets) * um
        mags = np.array([np.hypot(*v) for v in offsets.values()]) * um
        log.info("seam registration: %d field(s) placed by %d seam(s)%s; they "
                 "move %.2f um (median, largest %.2f) and the seams agree with "
                 "the placement to %.2f um (median; p90 %.2f)",
                 len(offsets), len(shifts),
                 f", {len(fixed)} of them while streaming" if fixed else "",
                 float(np.median(mags)), float(mags.max()),
                 float(np.median(res)) if len(res) else 0.0,
                 float(np.percentile(res, 90)) if len(res) else 0.0)
        try:
            out = Path(summary.output_dir) if summary is not None else None
            if out is not None and out.is_dir():
                (out / "registered_offsets.json").write_text(json.dumps({
                    "units": "um, mosaic axes, added to each field's calibrated "
                             "lattice position",
                    "um_per_mosaic_px": um,
                    "seams": len(shifts),
                    "streamed": len(fixed),
                    "seam_disagreement_um": {
                        "median": float(np.median(res)) if len(res) else None,
                        "p90": float(np.percentile(res, 90)) if len(res) else None},
                    "offsets_um": {f: [dx * um, dy * um]
                                   for f, (dx, dy) in sorted(offsets.items())}},
                    indent=1), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            log.warning("could not write registered_offsets.json: %s", exc)
        return len(offsets)

    def _on_scan_done(self, summary: RunSummary) -> None:
        self._scan_clock_scanned()
        if getattr(summary, "n_tiles", 0):
            self._mark_focused()              # the scan focused its fields with this objective
        worker, self.scan = self.scan, None
        if worker is not None:
            worker.wait(5000)
        self._busy(False)
        self._last_scan_dir = summary.output_dir
        # The streamed writers wait while the leveling below decides whether
        # their files are still wanted (released or stopped further down).
        for stream in getattr(self, "_streams", []):
            try:
                stream["gate"].hold()
            except Exception:  # noqa: BLE001
                log.exception("could not hold a streaming stitch")
        if self.mosaic is not None:
            # Whatever is still queued or in flight is placed before the run is
            # called finished, or the last field would be missing from the
            # picture and from the stitch.
            self._drain_registration()
            # The first fields were corrected from an illumination profile
            # estimated on almost nothing; re-place them with the final one.
            # The preview's final polish comes later (_polish_preview), once
            # the stitched files are written.
            self.mosaic.finalise()
            self.lbl_mosaic.setText(f"{self.mosaic.describe()}   "
                                    f"{self.mosaic.alignment_summary()}")
            self._render_mosaic()
            self._export_registered_positions(summary)
        try:
            self._unmix_after_scan(summary)
        except Exception:  # noqa: BLE001
            log.exception("bleed-through: not applied after the scan - continuing")
        log.info("scan finished: %s", summary.describe())
        self._harvest_scan_focus(summary.output_dir)
        self._note_field_seconds(summary)
        for failure in summary.failures[:10]:
            log.error("  %s", failure)
        self.statusBar().showMessage(summary.describe())
        # Each remaining step guarded on its own: an exception escaping this
        # slot dies invisibly in the Qt event loop, and on 2026-08-23 one
        # (the scout join) silently cost a whole run its stitched images.
        # The flat refinement and the camera-angle measurement are started
        # further down, once it is known whether they can wait for the stitch.
        # The MOSAIC's lamp-reference refinement (_refine_flat_reference) is
        # DISABLED. It ran once, on 2026-08-24, and made the reference three
        # times worse (leftover rms 0.013 -> 0.042, and it put back a dark
        # corner at 0.59): the mosaic only sees tile-slot thumbnails, 74 x 54
        # on a whole slide, and a lamp profile whose defect is a corner cannot
        # be measured at that resolution. The same algorithm on FULL-RESOLUTION
        # frames does work (rms 0.035 -> 0.011, verified offline on two runs),
        # so the refinement belongs on the saved frames, not on the live
        # mosaic - lampcal.py, run below by _auto_refine_flat since it was
        # verified end to end on 2026-08-26. "Store from this scan" remains
        # the way to update the reference by hand.
        try:
            scout = getattr(self, "_seam_scout", None)
            if scout is not None:
                # The last fields' rigid shifts are what place them: the scout
                # finishes those (~50 ms a seam; their knots are skipped)
                # before it stops.
                scout.finish()
                scout.join(5.0)
                if scout.is_alive():
                    scout.stop()
                    log.warning("seam scout still busy after 5 s - stopped")
                self._seam_scout = None
                log.info("seam scout: %d seam(s) measured during the scan, "
                         "%d registered", scout.measured, scout.registered)
        except Exception:  # noqa: BLE001
            self._seam_scout = None
            log.exception("seam scout shutdown failed - continuing to the stitch")
        stitched = self.chk_save_stitched.isChecked()
        keep_tiles = self.chk_save_tiles.isChecked()
        # The streamed writes have been running all along: releasing their
        # gates is all that is left, and they have only their last bands to
        # finish. Regions that could not be streamed still stitch here -
        # _start_stitching skips the folders that were.
        streams, self._streams = getattr(self, "_streams", []), []
        streamed = 0
        restitch = False
        missing = False
        for stream in streams:
            try:
                stream["gate"].close()
            except Exception:  # noqa: BLE001
                log.exception("could not release a streaming stitch")
            streamed += 1 if stream.get("worker") is not None else 0
            gate = stream.get("gate")
            got = len(gate.tiles()) if gate is not None else 0
            want = len(stream.get("corners") or ())
            # Tiles, not fields: every channel of a field arrives as its own.
            want *= max(1, len(stream.get("channels") or ()))
            if want and got < want:
                log.warning("streaming stitch: only %d of %d planned tile(s) "
                            "reached the writer - the stitched image is "
                            "incomplete", got, want)
                restitch = missing = True
        # Place each field by its seams before anything else is written: the
        # streamed files' gates have been doing it as they went, and any
        # later write of this run - a rewrite, a region stitched now - must
        # use the same offsets, or its channels would not register with them.
        if self.mosaic is not None:
            self.mosaic.solved_offsets = {}
            if self.chk_align.isChecked():
                try:
                    self._place_by_seams(summary, streams)
                except Exception:  # noqa: BLE001
                    self.mosaic.solved_offsets = {}
                    log.exception("seam registration failed - the calibrated "
                                  "lattice places the stitched files")
        if self.mosaic is not None and getattr(self.mosaic, "seam_leveled", False):
            try:
                self._seam_gains_to_mosaic(streams)
            except Exception:  # noqa: BLE001
                log.exception("seam leveling: the gains did not reach the mosaic")
        # Bands written during the scan predate the leveling finalise() just
        # ran. If the gains matter (spread beyond 2%), or fields were missing
        # when their band was written, the streamed file does not show what
        # the canvas shows - rewrite it from the final state. Missing fields
        # stale every channel; leveling only the channels it moved.
        lv = (getattr(self.mosaic, "last_level", None) or {})             if self.mosaic is not None else {}
        # Since 8 Oct 2026 the gains are a smooth drift curve (level_gains),
        # so what decides is what they do at a seam - over 1% between two
        # overlapping tiles is a step someone could see - or a drift past 5%
        # anywhere. A slow trend of a percent or two over a section stays in
        # the streamed file: a 10x section rewritten for it cost 5-6 s, and
        # the per-tile gains that used to trip the old 2%-spread rule were
        # mostly a ramp the leveling itself made out of constant seam steps.
        levelled = sorted(
            name for name, c in lv.get("channels", {}).items()
            if c.get("step", c.get("spread", 1.0)) > self.RESTITCH_STEP
            or c.get("max_dev", 0.0) > self.RESTITCH_DRIFT)
        if streamed and levelled:
            restitch = True
        restitch = restitch and streamed and bool(self.chk_save_stitched.isChecked())
        restitch_channels = None if missing else levelled
        for stream in streams:
            w = stream.get("worker")
            if restitch and w is not None and w.isRunning() and (
                    missing or set(stream.get("channels") or ())
                    <= set(levelled)):
                # Every channel it is writing is about to be written again:
                # its last bands are not worth waiting for. At 10x they were
                # ~4 s after the last field, before the rewrite (4.8 s for a
                # section) could begin (8 Oct 2026). It stops at its next
                # band and removes its partial file.
                w.superseded = True
                w.abort()
                stream["gate"].abort()
            else:
                stream["gate"].release()
        if restitch:
            for stream in streams:
                w = stream.get("worker")
                if w is not None:
                    # its file is about to be rewritten; QThread.wait(ms)
                    if not w.wait(30_000):
                        log.warning("a streaming writer did not finish in "
                                    "30 s - not rewriting its file")
                        restitch = False
        if restitch:
            log.info("streamed stitch is stale (%s) - rewriting %s from the "
                     "finished mosaic",
                     "missing fields" if missing else "leveling",
                     "every channel" if restitch_channels is None
                     else "channel(s) " + ", ".join(restitch_channels))
        if getattr(self, "_stream_unrouted", 0):
            log.warning("streaming stitch: %d field(s) matched no region",
                        self._stream_unrouted)
        if streamed:
            log.info("%d stitched image(s) were written during the scan - "
                     "only their last band(s) remain", streamed)
            if not keep_tiles:
                log.info("tile images are kept: a scan that stitches while it "
                         "runs never deletes them")
        # The flat refinement and the camera-angle measurement are for the
        # NEXT scan. Both read every frame of this one off disk, and run
        # alongside the stitch they slowed the write the user is waiting for
        # by a quarter (a leveling rewrite: 18.2 s, against 13.8 s alone,
        # 2026-09-29). So they wait for it - unless its tiles are about to be
        # removed, when they must read them first (and the removal waits for
        # them: _tiles_reading).
        deleting = stitched and not keep_tiles and not streamed
        folder = summary.output_dir
        steps = [("flat refinement", lambda d=folder: self._auto_refine_flat(d)),
                 ("auto-rotation", lambda d=folder: self._auto_rotation(d))]
        if deleting or not stitched or self.mosaic is None:
            for name, step in steps:
                try:
                    step()
                except Exception:  # noqa: BLE001
                    log.exception("%s failed - continuing", name)
        else:
            self._after_scan_stitch.extend(steps)
        if stitched and self.mosaic is not None:
            self._start_stitching(delete_tiles=deleting,
                                  restitch_streamed=restitch,
                                  restitch_channels=restitch_channels)
        if stitched and self.mosaic is not None and not deleting:
            # After the files, with the flat refinement: it competes with
            # the rewrite for the cores, and the files do not depend on it.
            self._after_scan_stitch.insert(0, ("preview polish",
                                               self._polish_preview))
        else:
            self._polish_preview()      # before any tile is removed
        atlas_next = False
        if getattr(self, "_atlas_prep", None) is not None:
            if stitched and self.mosaic is not None and not summary.aborted:
                atlas_next = True
                # First of all, once the files are written: the user is waiting for it, and the flat
                # refinement and the preview polish are for later.
                self._after_scan_stitch.insert(0, ("atlas registration",
                                                   lambda d=folder: self._register_scan_atlas(d)))
            else:
                self._atlas_prep_stop()
        if stitched and keep_tiles:
            what = ("Stitched images (stitched_ch*.tif) are being written - "
                    "the progress window follows along. The tile images "
                    "and TileConfiguration_ch*.txt are kept as well.")
        elif stitched:
            what = ("Stitched images (stitched_ch*.tif) are being written - "
                    "the progress window follows along. The individual "
                    "tile images will be removed once they are complete, as "
                    "configured.")
        else:
            what = "TileConfiguration_ch*.txt are ready for Fiji Grid/Collection stitching."
        self._scan_clock_await_stitch()
        if atlas_next:
            # the atlas registration follows by itself: nothing to click here
            log.info("scan complete: %s - saved to %s; the atlas registration follows", summary.describe(),
                     summary.output_dir)
            self.statusBar().showMessage(f"Scan complete: {summary.describe()} - the atlas registration "
                                         f"follows once the stitched images are written", 20000)
            self._atlas_wait("Scan complete. Writing the last of the stitched images...")
            return
        QMessageBox.information(
            self, "Scan complete",
            f"{summary.describe()}\n\nSaved to:\n{summary.output_dir}\n\n{what}",
        )

    # ------------------------------------------------------------ bleed-through (unmix.py)

    def _unmix_saved(self) -> tuple:
        """(the rule kept for every scan - {} for none, whether it is applied after every scan)."""
        from . import unmix as U                                 # noqa: PLC0415
        try:
            rule = U.clean(json.loads(str(self.settings.value("unmix/rule", "{}") or "{}")))
        except ValueError:
            rule = {}
        return rule, self.settings.value("unmix/after_scan", False, type=bool)

    def _show_unmix(self) -> None:
        from . import unmix as U                                 # noqa: PLC0415
        now = self.mosaic.unmix if self.mosaic is not None else {}
        rule, after = self._unmix_saved()
        if now:
            text = f"corrected: {U.describe(now)}"
        elif after and rule:
            text = f"after the scan: {U.describe(rule)}"
        else:
            text = ""
        if hasattr(self, "lbl_unmix"):
            self.lbl_unmix.setText(text)

    def _unmix_channels(self) -> list:
        """The channels of the scan on screen, else those the channel table would scan."""
        if self.mosaic is not None:
            return list(self.mosaic.views)
        names = []
        for r in range(self.tbl.rowCount()):
            item = self.tbl.item(r, CH_NAME)
            if item is not None and item.text().strip():
                names.append(item.text().strip())
        return names

    def _unmix_dialog(self) -> None:
        """Bleed-through for the scan on screen: measured from its preview, or typed; kept beside its images once
        it has finished (now, or when it does), and for every scan after it if asked."""
        from .unmixdialog import ask_rule                       # noqa: PLC0415
        from . import unmix as U                                 # noqa: PLC0415
        rule, after = self._unmix_saved()
        channels = self._unmix_channels()
        now = (self.mosaic.unmix if self.mosaic is not None else {}) or rule
        if len(channels) < 2:
            self._warn("Bleed-through", "Two channels or more are needed.")
            return

        def measure(t, s):
            if self.mosaic is None or not self.mosaic.covered.any():
                return 0.0, "Nothing scanned yet to measure by: type the fraction, or measure after a scan."
            frac, n = U.estimate(self.mosaic.planes[t], self.mosaic.planes[s])
            if frac <= 0:
                return 0.0, f"Nothing in {s} bright enough to measure by in this scan."
            return frac, (f"{100 * frac:.1f}% - from this scan's preview ({n} pixels of {s} at its brightest); "
                          "the atlas window measures it on the full-resolution images.")
        if self.mosaic is None:
            where = "No scan on screen: the rule is kept for the scans to come."
        elif getattr(self, "_unmix_root", None) is not None:
            where = f"For the scan on screen, kept beside its images in {self._unmix_root}."
        else:
            where = "For the scan on screen, kept beside its images when it finishes."
        got = ask_rule(self, channels, now, measure, what=where,
                       check_text="Apply after every scan (until changed here)", check_value=after)
        if got is None:
            return
        new, every = got
        self.settings.setValue("unmix/after_scan", bool(every))
        if every or not new:
            self.settings.setValue("unmix/rule", json.dumps(new))
        if self.mosaic is not None:
            self._apply_unmix(new)
        self._show_unmix()

    def _apply_unmix(self, rules: dict) -> None:
        """Take `rules` off the preview (Mosaic.set_unmix), keep them beside the finished scan's images, and show
        them in any image or atlas window open on that scan."""
        from . import unmix as U                                 # noqa: PLC0415
        rules = self.mosaic.set_unmix(rules)
        self._mosaic_generation += 1
        self.view.clear_detail()
        self._render_mosaic()
        root = getattr(self, "_unmix_root", None)
        if root is None:
            return                                               # kept when the scan finishes
        folders = U.scan_folders(root)
        for f in folders:
            try:
                U.write(f, rules)
            except OSError as exc:
                log.warning("bleed-through: not kept beside %s (%s)", f, exc)
        log.info("bleed-through: %s - kept in %d folder(s) under %s", U.describe(rules) or "none",
                 len(folders), root)
        inside = {str(Path(f).resolve()) for f in folders}
        for w in list(getattr(self, "_image_windows", [])):
            try:
                if w.folder is not None and str(Path(w.folder).resolve()) in inside:
                    w.set_rule(rules, keep=False)
            except Exception:  # noqa: BLE001
                log.exception("bleed-through: an image window not updated")
        for w in self.findChildren(QMainWindow):
            if hasattr(w, "set_unmix") and hasattr(w, "entries"):
                try:
                    if any(str(Path(e.folder).resolve()) in inside for e in w.entries):
                        w.set_unmix(rules)
                except Exception:  # noqa: BLE001
                    log.exception("bleed-through: an atlas window not updated")

    def _unmix_after_scan(self, summary) -> None:
        """At the end of a scan: the rule set during it, else the one kept for every scan (if so set), applied to
        the preview and kept beside the scan's images."""
        if self.mosaic is None:
            return
        self._unmix_root = Path(summary.output_dir)
        rule, after = self._unmix_saved()
        rules = self.mosaic.unmix or (rule if after else {})
        if rules:
            self._apply_unmix(rules)
        self._show_unmix()

    # When the leveling's gains make a streamed file stale (see _on_scan_done)
    RESTITCH_STEP = 1.01
    RESTITCH_DRIFT = 0.05

    def _polish_preview(self) -> None:
        """The preview's final polish, run once the stitched files are written.

        Every seam gets the fine pass with the FULL caches in hand - live
        registration is a lottery of what happened to be cached, and the
        losers sat at thumbnail precision, visibly stepping at the narrow
        blend band. Bounded: a huge scan skips rather than stall the window
        for a minute. It moves only the preview: the stitched files are
        placed by the lattice and the seams (plan_from_mosaic), and the
        leveling gains they take came out identical solved before or after
        it (10x section, 165 tiles, 8 Oct 2026) - so it no longer holds up
        their rewrite (1.7-2.5 s at 10x, and run beside it, it slowed the
        rewrite by as much). The stitched files the zoomed view reads stay
        valid through it: they are placed by the lattice and the seams, not
        by the preview.
        """
        if self.mosaic is None:
            return
        if len(getattr(self.mosaic, "_fields", ())) <= 150:
            kept = list(self.mosaic.stitched)
            try:
                polished = self.mosaic.polish()
            except Exception:  # noqa: BLE001
                log.exception("final polish failed - the preview keeps its "
                              "live registration")
                polished = None
            self.mosaic.stitched = kept
            if polished:
                log.info("%s", polished)
                # A stitch started before the polish was planned from the
                # same files and gains: the zoomed view may still read it.
                worker = self._stitcher
                if worker is not None and worker.isRunning():
                    worker.layout = self.mosaic.layout_version
        else:
            log.info("final polish skipped: %d fields is too many to "
                     "re-register on the window thread",
                     len(self.mosaic._fields))
        self.lbl_mosaic.setText(f"{self.mosaic.describe()}   "
                                f"{self.mosaic.alignment_summary()}")
        self._render_mosaic()

    def _drain_registration(self, timeout_s: float = 30.0) -> None:
        """Finish every outstanding field, on this thread if need be."""
        if self.mosaic is None:
            return
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            # Held locally: processEvents() can deliver the worker's result and
            # clear the attribute between the test and the wait.
            worker = self._registrar
            if worker is None:
                break
            QApplication.processEvents()
            worker.wait(50)
        QApplication.processEvents()
        for job in list(self.mosaic.ready):
            self.mosaic.ready.remove(job)
            dx, dy, refined, used_all = self.mosaic.register_field(job)
            self.mosaic.place_field(job, dx, dy, refined, used_all)

    def _on_scan_failed(self, message: str) -> None:
        self._scan_clock_failed()
        worker, self.scan = self.scan, None
        if worker is not None:
            worker.wait(5000)
        self._busy(False)
        log.error("scan failed: %s", message)
        self._warn("Scan failed", message.split("\n")[0])

    # ---------------------------------------------------------------- settings

    def _config_dict(self) -> dict:
        return {
            "config_version": CONFIG_VERSION,
            "port": self.port_edit.currentText(),
            "hl04_host": self.hl04_edit.currentText(),
            "use_autofocus": self.use_af.isChecked(),
            "auto_home": self.auto_home.isChecked(),
            "fov_x": self.fov_x.value(),
            "fov_y": self.fov_y.value(),
            "sensor_px_um": self.sensor_px.value(),
            "objective_mag": self.obj_mag.value(),
            "overlap_pct": self.overlap_spin.value(),
            "usable_pct": self.usable_spin.value(),
            "corner_a": self.corner_a,
            "corner_b": self.corner_b,
            "areas": [r.to_dict() for r in self.regions],
            "holder_areas": [r.to_dict() for r in self.holder],
            "find_search": self.cmb_search.currentData(),
            "find_every": self.cmb_survey_every.currentData(),
            "find_margin_um": self.spin_survey_margin.value(),
            "find_split": self.chk_survey_split.isChecked(),
            "focus_cap_by_objective": dict(self._focus_caps),
            # per objective: the channels, focus exposure, field of view and reach limits last used with it
            "lens_profiles": self._lens_profiles_for_save(),
            "atlas_after_scan": self.chk_atlas_after.isChecked(),
            "atlas_reading_order": self.cmb_atlas_order.currentData(),
            "find_then_scan": self.chk_find_then_scan.isChecked(),
            "find_slots": None if self.holder_slots is None else sorted(self.holder_slots),
            "output_dir": self.out_dir.text(),
            "pixel_format": self.fmt_combo.currentText(),
            "settle_ms": self.settle_spin.value(),
            "laser_af_mode": self._laser_mode(),
            "fine_focus": self.chk_fine.isChecked(),
            "fine_focus_span_um": self.fine_span.value(),
            "fine_focus_steps": self.fine_steps.value(),
            "fine_focus_exposure_us": self.fine_exp.value(),
            "fine_focus_channel": self.fine_channel.currentText(),
            "adaptive_focus": self.chk_adaptive.isChecked(),
            "serpentine": self.chk_snake.isChecked(),
            "save_tiles": self.chk_save_tiles.isChecked(),
            "save_stitched": self.chk_save_stitched.isChecked(),
            "flip_x": self.chk_flip_x.isChecked(),
            "flip_y": self.chk_flip_y.isChecked(),
            "reverse_x": self.chk_rev_x.isChecked(),
            "reverse_y": self.chk_rev_y.isChecked(),
            "align_seams": self.chk_align.isChecked(),
            "tile_rotation_deg": self.rot_spin.value(),
            "stitch_channel": self.stitch_channel.currentText(),
            "flat_field": self.chk_flatten.isChecked(),
            "blend_seams": self.chk_blend.isChecked(),
            "fov_scale": self._fov_scale,
            "adaptive_tol_um": self.adaptive_tol.value(),
            "image_mode": self.image_mode.currentIndex(),
            "live_display": {"mode": LIVE_DISPLAY["mode"], "black_pct": LIVE_DISPLAY["black_pct"],
                             "white_pct": LIVE_DISPLAY["white_pct"]},
            # The divisor the saved exposures were written AT. The mode and
            # the exposure column are rescaled by separate steps, so a save
            # landing between them stores one with the other's numbers -
            # which is how a restart came back in FAST mode showing Full
            # detail's exposures (user, 2026-08-23). Recording it lets the
            # restore repair the pair instead of trusting the order.
            "image_exp_div": getattr(self, "_image_exp_div", 1),
            "step_um": self.step_spin.value(),
            "step_z_um": self.step_z_spin.value(),
            # From the spin box, not the scope: the setting has to survive a
            # session that never had hardware attached, and the scope is told
            # about it whenever one connects.
            "autofocus_offset_um": self.offset_spin.value(),
            # (median, epoch) - lets the next session's first laser press
            # jump straight to the specimen instead of hunting.
            "field_seconds": getattr(self, "_field_seconds", {}),
            # per objective: {tag: [median, epoch]}
            "lock_delta_by_objective": {
                tag: [self._recent_lock_delta(tag), max(t for t, _d, o in self._lock_delta_log() if o == tag)]
                for tag in {o for _t, _d, o in self._lock_delta_log()}
                if self._recent_lock_delta(tag) is not None},
            "autofocus_band_um": self.band_spin.value(),
            "af_reference_t": getattr(self, "_af_reference_t", None),
            "last_position_um": list(self.last_position) if self.last_position else None,
            "focus_points": list(self._focus_points),
            # gain_db was left out until 2026-09-30, so every channel's gain
            # went back to 0 dB at each restart - hidden while a camera-wide
            # box existed, fatal now that the row is the only gain there is.
            "channels": [
                {"name": c.name, "led_channel": c.led_channel,
                 "filter_position": c.filter_position, "intensity": c.intensity,
                 "exposure_us": c.exposure_us, "gain_db": c.gain_db,
                 "enabled": c.enabled}
                for c in self._read_channels()
            ],
        }

    def _apply_config(self, cfg: dict) -> None:
        # Restoring a config sets the FoV boxes, which must not read as a
        # hand-edit: the fov_scale belonging to the RESTORED numbers is
        # restored right afterwards, and a reset between the two would fire a
        # misleading log line on every launch.
        self._in_config_restore = True
        try:
            self._apply_config_body(cfg)
        finally:
            self._in_config_restore = False

    def _apply_config_body(self, cfg: dict) -> None:
        # Which stored defaults are stale. One gate per default that had to
        # override what installs already held; they are separate numbers on
        # purpose, since a config written after the imaging fix but before the
        # layout was measured is stale for one and current for the other.
        version = int(cfg.get("config_version", 1))
        stale_imaging = version < 2          # Mono8 at 36 dB with the LEDs at 10%
        stale_layout = version < 3           # flip_x, before the layout was measured
        self.port_edit.setCurrentText(cfg.get("port", "COM3"))
        self.hl04_edit.setCurrentText(cfg.get("hl04_host", "169.254.66.83"))
        self.use_af.setChecked(bool(cfg.get("use_autofocus", True)))
        self.auto_home.setChecked(bool(cfg.get("auto_home", True)))
        self.sensor_px.setValue(float(cfg.get("sensor_px_um", self.sensor_px.value())))
        # A stored objective is a deliberate choice and outranks the HL04's
        # objective-1 reading on the next connect.
        if "objective_mag" in cfg:
            self.obj_mag.setValue(float(cfg["objective_mag"]))
            self._objective_edited = True
        self.fov_x.setValue(float(cfg.get("fov_x", self.fov_x.value())))
        self.fov_y.setValue(float(cfg.get("fov_y", self.fov_y.value())))
        # Configs written before version 16 carry an old default (20%, then
        # 10%) rather than a choice, so they take the current one.
        self.overlap_spin.setValue(DEFAULT_OVERLAP_PCT if version < 16
                                   else float(cfg.get("overlap_pct", DEFAULT_OVERLAP_PCT)))
        self.usable_spin.setValue(float(cfg.get("usable_pct", 100.0)))
        self.corner_a = tuple(cfg["corner_a"]) if cfg.get("corner_a") else None
        self.corner_b = tuple(cfg["corner_b"]) if cfg.get("corner_b") else None
        # Marked areas are as slow to set as the corners are, so they persist
        # with them; anything unreadable is dropped rather than failing the load.
        self.regions = []
        for entry in cfg.get("areas") or []:
            try:
                self.regions.append(Region.from_dict(entry))
            except Exception as exc:  # noqa: BLE001
                log.warning("ignoring a stored scan area: %s", exc)
        self.holder = []
        for entry in cfg.get("holder_areas") or []:
            try:
                self.holder.append(Region.from_dict(entry))
            except Exception as exc:  # noqa: BLE001
                log.warning("ignoring a stored slide-holder area: %s", exc)
        for combo, key in ((self.cmb_search, "find_search"), (self.cmb_survey_every, "find_every")):
            k = combo.findData(cfg.get(key))
            if k >= 0:
                combo.setCurrentIndex(k)
        self.spin_survey_margin.setValue(float(cfg.get("find_margin_um", findtissue.MARGIN_UM)))
        self.chk_survey_split.setChecked(bool(cfg.get("find_split", False)))
        self._focus_caps = {str(k): float(v) for k, v in (cfg.get("focus_cap_by_objective") or {}).items()
                            if isinstance(v, (int, float)) and v > 0}
        self._apply_focus_cap()
        self._lens_profiles = {str(k): dict(v) for k, v in (cfg.get("lens_profiles") or {}).items()
                               if isinstance(v, dict)}
        self._apply_reach()
        from . import _depth                                    # noqa: PLC0415
        self.chk_atlas_after.setChecked(bool(cfg.get("atlas_after_scan", False)) and _depth.available())
        if cfg.get("atlas_reading_order") in ("rows", "columns"):
            make_settings().setValue("atlas/reading_order", cfg["atlas_reading_order"])
            self._show_atlas_order()
        self.chk_find_then_scan.setChecked(bool(cfg.get("find_then_scan", False)))
        slots = cfg.get("find_slots")
        self.holder_slots = None if slots is None else {int(v) for v in slots}
        self._refresh_holder()
        self.out_dir.setText(cfg.get("output_dir", self.out_dir.text()))
        if stale_imaging:
            log.info("settings predate the imaging defaults - keeping Mono16 at "
                     "0 dB with full LED rather than the stored Mono8 values")
        else:
            # A stored camera-wide "gain_db" is ignored: that box set only the
            # preview, and is gone - each channel's row carries its gain.
            self.fmt_combo.setCurrentText(cfg.get("pixel_format", "Mono16"))
        # Configs written before version 13 carry the 50 ms settle chosen
        # when the stage took half a second to stop ringing. It settles in
        # a quarter of that now, so the old value is overridden rather than
        # loaded - the same treatment the overlap default got at version 11.
        self.settle_spin.setValue(DEFAULT_SETTLE_MS if version < 13
                                  else int(cfg.get("settle_ms", DEFAULT_SETTLE_MS)))
        # Before version 9 this was a checkbox: on meant a lock at every
        # field. The measurements that produced the sparing mode say that is
        # rarely what anyone wanted, so a config from then adopts the new
        # default; only "autofocus off" carries over as a decision.
        if version >= 9:
            wanted = str(cfg.get("laser_af_mode", "seed"))
        else:
            wanted = "seed" if cfg.get("autofocus_each_field", True) else "off"
        idx = self.laser_mode.findData(wanted)
        self.laser_mode.setCurrentIndex(idx if idx >= 0 else 0)
        # Configs written before refinement became the default carry False,
        # which would quietly go back to focusing on the coverslip.
        self.chk_fine.setChecked(True if version < 4
                                 else bool(cfg.get("fine_focus", True)))
        # After the objective, and guarded: _objective_changed would
        # otherwise recompute the span from the restored magnification and
        # overwrite the span the user actually saved.
        self._span_following = True
        try:
            self.fine_span.setValue(float(cfg.get("fine_focus_span_um", 120.0)))
        finally:
            self._span_following = False
        self.fine_steps.setValue(int(cfg.get("fine_focus_steps", 9)))
        # 150 ms came from a 10% LED that no longer applies; 50 ms was then
        # too little - see DEFAULT_FOCUS_EXPOSURE_US - so both are replaced.
        self.fine_exp.setValue(
            DEFAULT_FOCUS_EXPOSURE_US if version < 12 else
            float(cfg.get("fine_focus_exposure_us", DEFAULT_FOCUS_EXPOSURE_US)))
        self.chk_adaptive.setChecked(bool(cfg.get("adaptive_focus", True)))
        # Configs written before version 14 carry the old 5 um tolerance,
        # which the measured surface roughness rarely lets earn trust.
        self.adaptive_tol.setValue(
            DEFAULT_ADAPTIVE_TOL_UM if version < 14
            else float(cfg.get("adaptive_tol_um", DEFAULT_ADAPTIVE_TOL_UM)))
        # Set directly, not via setCurrentIndex's signal: _on_image_mode
        # rescales the exposure column, and a restore must not rescale
        # exposures that were SAVED at that mode already.
        ld = cfg.get("live_display") or {}
        if isinstance(ld, dict) and hasattr(self, "cmb_live_display"):
            i = self.cmb_live_display.findData(ld.get("mode", "full"))
            if i >= 0:
                self.cmb_live_display.setCurrentIndex(i)
            if ld.get("black_pct") is not None:
                self.sp_live_black.setValue(float(ld["black_pct"]))
            if ld.get("white_pct") is not None:
                self.sp_live_white.setValue(float(ld["white_pct"]))
        idx = int(cfg.get("image_mode", 0))
        sensitive = idx == 2                   # "Sensitive" (before 2026-10-21): 2x2, its exposures kept
        if sensitive:
            idx = 1
        if 0 <= idx < self.image_mode.count():
            self.image_mode.blockSignals(True)
            try:
                self.image_mode.setCurrentIndex(idx)
            finally:
                self.image_mode.blockSignals(False)
            self._image_exp_div = int(IMAGE_MODES[idx][2])
        # Always on since 2026-08-21 - the control is gone, so a stored False
        # would be a setting nobody could see or undo (raster order costs
        # ~680 mm of extra travel per slide and helps nothing).
        self.chk_snake.setChecked(True)
        # Tiles off and stitched on is the default since version 8; a config
        # written before then carries the old default, not a choice.
        tiles_on = bool(cfg.get("save_tiles", False)) if version >= 8 else False
        stitched_on = bool(cfg.get("save_stitched", True)) if version >= 8 else True
        if not (tiles_on or stitched_on):
            stitched_on = True
        self.chk_save_tiles.setChecked(tiles_on)
        self.chk_save_stitched.setChecked(stitched_on)
        # Settings written before the layout was measured carry flip_x=False,
        # which is wrong on this instrument; keep the measured default.
        if stale_layout:
            self.chk_flip_x.setChecked(DEFAULT_FLIP_X)
            self.chk_flip_y.setChecked(DEFAULT_FLIP_Y)
        else:
            self.chk_flip_x.setChecked(bool(cfg.get("flip_x", DEFAULT_FLIP_X)))
            self.chk_flip_y.setChecked(bool(cfg.get("flip_y", DEFAULT_FLIP_Y)))
        # Absent in configs written before 2026-08-23, when the orientation
        # still lived in the camera's own volatile state; False matches what
        # a Blackfly boots with, so an upgrade changes nothing by itself.
        self.chk_rev_x.setChecked(bool(cfg.get("reverse_x", False)))
        self.chk_rev_y.setChecked(bool(cfg.get("reverse_y", False)))
        self.chk_align.setChecked(bool(cfg.get("align_seams", True)))
        # Configs from before the settings wipe was found carry 0 deg / 1.0 -
        # not measurements, just the blank-window values that overwrote them.
        # The measured instrument defaults win over those; a config written
        # since is trusted.
        # Rotation no longer restores from the window config either - the
        # calibration file per objective is the authority, loaded right
        # after restore. The config's copy feeds the one-time migration.
        self.chk_flatten.setChecked(bool(cfg.get("flat_field", True)))
        self.chk_blend.setChecked(bool(cfg.get("blend_seams", True)))
        # fov_scale no longer restores from the window config: the
        # calibration file is the authority (loaded per objective right after
        # restore), and the config's copy exists only so the one-time
        # migration can carry a pre-calibration-era machine across.
        wanted_stitch = cfg.get("stitch_channel")
        if wanted_stitch:
            i = self.stitch_channel.findText(wanted_stitch)
            if i >= 0:
                self.stitch_channel.setCurrentIndex(i)
        # Before version 10 there was one step for all three axes, defaulting
        # to 200 um - too coarse for focus and too fine for the stage.
        if version >= 11:
            self.step_spin.setValue(float(cfg.get("step_um", DEFAULT_STEP_XY_UM)))
            self.step_z_spin.setValue(float(cfg.get("step_z_um", DEFAULT_STEP_Z_UM)))
        else:
            self.step_spin.setValue(DEFAULT_STEP_XY_UM)
            self.step_z_spin.setValue(DEFAULT_STEP_Z_UM)
        if cfg.get("channels") and not stale_imaging:
            specs = [ChannelSpec(**c) for c in cfg["channels"]]
            self._fill_rows(specs)
            self._rebuild_led_bar(specs)
            self._set_test_buttons_enabled(self.scope is not None)
        # Reconcile the exposures with the mode they came back in. Both were
        # saved, but not necessarily at the same instant - see image_exp_div.
        saved_div = int(cfg.get("image_exp_div", 0) or 0)
        now_div = int(getattr(self, "_image_exp_div", 1))
        if sensitive:                           # its exposures are 2x2's as they stand: none rescaled
            saved_div = now_div
        if saved_div and saved_div != now_div and cfg.get("channels"):
            factor = saved_div / float(now_div)
            for r in range(self.tbl.rowCount()):
                spin = self._table_spin(r, CH_EXPOSURE)
                if spin is not None:
                    spin.setValue(max(spin.minimum(),
                                      min(spin.maximum(),
                                          spin.value() * factor)))
            log.info("exposures were saved for a different image mode "
                     "(divisor %d, now %d) - rescaled by x%.3g to match",
                     saved_div, now_div, factor)
        # After the channel list exists, or there is nothing to select.
        wanted = cfg.get("fine_focus_channel")
        if wanted:
            i = self.fine_channel.findText(wanted)
            if i >= 0:
                self.fine_channel.setCurrentIndex(i)
        if cfg.get("autofocus_offset_um") is not None:
            self.offset_spin.setValue(float(cfg["autofocus_offset_um"]))
        stored = cfg.get("field_seconds")
        if isinstance(stored, dict):
            self._field_seconds = {str(k): float(v)
                                   for k, v in stored.items()
                                   if isinstance(v, (int, float))}
        # Age-gated like the rest of the focus history: an old delta may be another sample's, and a wrong one
        # only costs the one direct sweep it loses. Per objective; the single delta older settings kept does not
        # say which objective it was measured with, so it is not carried over.
        for tag, entry in (cfg.get("lock_delta_by_objective") or {}).items():
            try:
                self._lock_delta_log().append((float(entry[1]), float(entry[0]), str(tag)))
            except (TypeError, ValueError, IndexError):
                continue
        if cfg.get("autofocus_band_um") is not None:
            self.band_spin.setValue(float(cfg["autofocus_band_um"]))
        if cfg.get("af_reference_t") is not None:
            self._af_reference_t = float(cfg["af_reference_t"])
        saved_pos = cfg.get("last_position_um")
        if saved_pos and len(saved_pos) == 3:
            self.last_position = tuple(float(v) for v in saved_pos)
            self.btn_goto_saved.setEnabled(True)
            self.btn_goto_saved.setText(
                f"Go to saved: {self.last_position[0]:.0f}, "
                f"{self.last_position[1]:.0f}, {self.last_position[2]:.0f} um")
        self._focus_points = [tuple(p) for p in cfg.get("focus_points", [])]
        self._refit_focus_plane()
        self._refresh_offset_label()
        self._refresh_corner_label()
        self._update_summary()
        self._refresh_objective_bar()

    def _save_config(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save settings", str(Path.home() / "fathomscan-settings.json"),
            "JSON (*.json)")
        if not path:
            return
        try:
            Path(path).write_text(json.dumps(self._config_dict(), indent=2), encoding="utf-8")
            log.info("settings saved to %s", path)
        except Exception as exc:  # noqa: BLE001
            self._warn("Save failed", str(exc))

    def _load_config(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load settings", str(Path.home()),
                                              "JSON (*.json)")
        if not path:
            return
        try:
            self._apply_config(json.loads(Path(path).read_text(encoding="utf-8")))
            log.info("settings loaded from %s", path)
        except Exception as exc:  # noqa: BLE001
            self._warn("Load failed", str(exc))

    def _save_section_states(self) -> None:
        """Kept as a no-op hook: every section starts folded, by design.

        Which panels were left open at the end of one session is a poor guide to
        what the next one needs, and reopening several at once buries the image.
        """

    def _restore_settings(self) -> None:
        geometry = self.settings.value("window/geometry")
        if isinstance(geometry, QByteArray):
            self.restoreGeometry(geometry)
        state = self.settings.value("window/splitter")
        if isinstance(state, QByteArray):
            self.splitter.restoreState(state)
        stored_cfg = self.settings.value("config/last")
        if isinstance(stored_cfg, str) and stored_cfg:
            try:
                self._apply_config(json.loads(stored_cfg))
            except Exception as exc:  # noqa: BLE001
                log.debug("could not restore last settings: %s", exc)
            self._refresh_areas()

    def _save_soon(self) -> None:
        """Write the settings shortly, so an unclean exit costs nothing."""
        if self._restore_enabled:
            self._save_timer.start()

    def _persist_settings(self) -> None:
        # A window built with restore=False holds defaults, not the user's
        # state - writing them out would erase whatever the user had. This
        # happened: a test called this on a blank window and wiped the marked
        # corners and the measured pixel scale from the real settings.
        if not self._restore_enabled:
            return
        self.settings.setValue("window/geometry", self.saveGeometry())
        self.settings.setValue("window/splitter", self.splitter.saveState())
        self._save_section_states()
        try:
            self.settings.setValue("config/last", json.dumps(self._config_dict()))
        except Exception as exc:  # noqa: BLE001
            log.debug("could not persist settings: %s", exc)

    # ----------------------------------------------------------------- closing

    def closeEvent(self, event) -> None:
        if self._restore_enabled:
            self._persist_settings()
        self._atlas_prep_stop()
        if self.scan is not None:
            self.scan.abort()
            self.scan.wait(10_000)
        if self.jog is not None:
            self.jog.wait(5_000)
        for window in list(self._image_windows):
            window.close()
        self._image_windows.clear()
        if self._stitcher is not None:
            self._stitcher.abort()          # a partial file is removed, tiles kept
        for task in list(self._tasks):
            task.wait(5_000)
        self._disconnect()
        super().closeEvent(event)


def app_icon() -> QIcon:
    """The application mark, at every size Windows may ask for.

    A .ico rather than a single PNG so the taskbar, the window corner and the
    file explorer each get an image drawn for their own size instead of one
    resampled to fit. Missing artwork is not worth a crash - the app simply
    keeps the default icon.
    """
    path = Path(__file__).resolve().parent / "assets" / "fathomscan.ico"
    if not path.exists():
        log.debug("no application icon at %s", path)
        return QIcon()
    return QIcon(str(path))


def _claim_taskbar_identity() -> None:
    """Tell Windows this is FathomScan, not python.exe.

    Without an explicit AppUserModelID a pythonw process inherits the
    interpreter's identity, so the taskbar shows the generic Python icon,
    groups FathomScan with any other Python window, and pins the interpreter
    rather than the application. Must run BEFORE the first window exists.
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes                                      # noqa: PLC0415
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "HattoriLab.FathomScan")
    except Exception as exc:                               # noqa: BLE001
        log.debug("could not set the taskbar identity: %s", exc)


def _log_uncaught_errors() -> None:
    """Errors nothing caught written into the log (fathomscan.log), on the main thread and on any other. Started
    without a console (pythonw.exe: the shortcuts, the installer's fathomscan.exe, a restart after an update) their
    tracebacks went nowhere; with a console they still print there too."""
    before, before_thread = sys.excepthook, threading.excepthook

    def hook(kind, value, tb):
        if not issubclass(kind, KeyboardInterrupt):
            log.critical("uncaught error", exc_info=(kind, value, tb))
        if sys.stderr is not None:
            before(kind, value, tb)

    def thread_hook(args):
        if args.exc_type is not SystemExit:
            log.critical("uncaught error on thread %s", getattr(args.thread, "name", "?"),
                         exc_info=(args.exc_type, args.exc_value, args.exc_traceback))
        if sys.stderr is not None:
            before_thread(args)

    sys.excepthook, threading.excepthook = hook, thread_hook


def _show_when_drawn(window) -> None:
    """showMaximized(), but on Windows the window stays invisible (DWM-cloaked) until its first drawing is done:
    otherwise Windows shows a screen-sized white rectangle for ~0.3 s before the dark window replaces it
    (17 Dec 2026). The window exists, is maximised and is painted all the while - only not shown - and is
    revealed on the next turn of the event loop after its first paint, or after 3 s whatever happens."""
    if sys.platform != "win32":
        window.showMaximized()
        return
    import ctypes                                                 # noqa: PLC0415
    DWMWA_CLOAK = 13

    def cloak(on: bool) -> bool:
        try:
            value = ctypes.c_int(1 if on else 0)
            return ctypes.windll.dwmapi.DwmSetWindowAttribute(
                ctypes.c_void_p(int(window.winId())), DWMWA_CLOAK, ctypes.byref(value), ctypes.sizeof(value)) == 0
        except Exception:  # noqa: BLE001 - never let this stop the window appearing
            return False

    if not cloak(True):
        window.showMaximized()
        return
    state = {"done": False}

    def reveal():
        if state["done"]:
            return
        state["done"] = True
        window.removeEventFilter(watcher)
        cloak(False)

    class _FirstPaint(QObject):
        def eventFilter(self, obj, ev):                           # noqa: N802
            if obj is window and ev.type() == QEvent.Paint and not state["done"]:
                QTimer.singleShot(0, reveal)
            return False

    watcher = _FirstPaint(window)
    window.installEventFilter(watcher)
    QTimer.singleShot(3000, reveal)
    window.showMaximized()


def main(splash=None) -> int:
    """The application. `splash`: the small window python -m fathomscan shows while this module loads, closed
    once the main window is up (its QApplication is the one used)."""
    logging.basicConfig(level=logging.INFO)
    _log_uncaught_errors()
    # The lamp is switched off by the acquisition thread the moment its frame
    # arrives, and that thread has to re-acquire the GIL to do it. At CPython's
    # default 5 ms switch interval a busy GUI thread - which is exactly what a
    # scan's first moments are, allocating the live mosaic, loading flat-field
    # references, flushing the log - holds it long enough to leave the
    # SPECIMEN LIT. Measured on this rig, 9-frame focus sweep, 50 ms exposure:
    #
    #   quiet                          80 ms per pulse
    #   two busy python threads       232 ms  (user saw the first sweep's
    #                                          pulses were visibly longer)
    #   same load, 0.5 ms interval     83 ms
    #
    # A tenth of the default was set for that (sys.setswitchinterval(0.0005)).
    # It no longer pays: on today's code a whole-brain run (4 slides, the
    # stitch and the atlas preparation behind the scan, 16 Oct 2026) took
    # 6:44 to scan at 0.5 ms against 3:52 at the default - each slide's
    # stitch finished 31-56 s into the next slide's scan, not 5-12 s, and the
    # scan's fields took twice as long meanwhile - and the focus lamp was
    # lit LONGER: 148 sweeps over 60 ms past their exposure (74 ms a pulse)
    # against 1 (38 ms). So CPython's default stands.
    from . import _depth                                        # noqa: PLC0415
    if _depth.available():                                      # the atlas part is DEPTH's; without it, no atlas
        from . import atlas as _atlas                           # DEPTH's fits in processes of their own
        _atlas.DEPTH_WORKERS = 0
        _atlas.FIT_PROCESSES = 0                                # and the pieces' fit to the atlas (fit_pool)
    _claim_taskbar_identity()
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("FathomScan")
    app.setOrganizationName(SETTINGS_ORG)
    app.setWindowIcon(app_icon())
    # Every window's taskbar button reads FathomScan, shows the icon from its file, and starts FathomScan when
    # pinned (taskbar.py). Left to itself Windows calls the button "Python" and its icon went blank after start-up.
    from . import taskbar                                       # noqa: PLC0415
    package = Path(__file__).resolve().parent
    # A pinned button starts it windowless (pythonw.exe), as the shortcuts do: run_fathomscan.bat - or python.exe -
    # kept a console window open beside the application (17 Dec 2026).
    # Run from its folder (not installed into the environment, as run_fathomscan.bat does it) the folder is named in
    # the command: a pin starts in no folder of its own, and `-m fathomscan` alone found nothing and quit silently.
    windowless = Path(sys.executable).with_name("pythonw.exe")
    if sys.platform == "win32" and windowless.is_file():
        from importlib.util import find_spec                     # noqa: PLC0415
        source = package.parent
        installed = find_spec("fathomscan") is not None and not (source / "pyproject.toml").is_file()
        relaunch = (f'"{windowless}" -m fathomscan' if installed else
                    f'"{windowless}" -c "import runpy, sys; sys.path.insert(0, r\'{source}\'); '
                    f'runpy.run_module(\'fathomscan\', run_name=\'__main__\', alter_sys=True)"')
    else:
        relaunch = taskbar.relaunch_command("fathomscan", package.parent / "run_fathomscan.bat")
    taskbar.Identity("HattoriLab.FathomScan", "FathomScan", package / "assets" / "fathomscan.ico",
                     relaunch).install(app)
    window = MainWindow()
    # No 3-D surface is made before the first show any more. One was (23 Oct 2026: a 3-D view added to a window
    # already on screen made Windows destroy and recreate it, ~90 s after start). It made the whole window flash
    # white whenever it was activated again - at every launch, when the startup popup closed - and the idle
    # warm-up's hidden 3-D view no longer recreates the window without it (17 Dec 2026: camera connected, 3 runs
    # each; with it 3 of 3 flashed, without it 0 of 3, and the window kept its handle through the warm-up).
    # Maximised, not merely large: the mosaic and the log both want the room,
    # and this comes after any restored geometry so it always wins.
    _show_when_drawn(window)
    if splash is not None:
        splash.finish(window)
    # The stitcher's compiled inner loop is compiled - or read back from
    # __pycache__ - now, on a thread of its own, so neither the first zoom
    # nor the first band of a scan's stitch waits the seconds it takes.
    from .detail import warm_compiled                    # noqa: PLC0415
    from .finefocus import warm_compiled as warm_focus   # noqa: PLC0415
    threading.Thread(target=lambda: (warm_compiled(), warm_focus()), name="warm-renderer",
                     daemon=True).start()
    # The atlas's code and the 3-D view once the window is idle (also after the startup connection closes its
    # window; whichever comes first, once)
    QTimer.singleShot(5000, window._idle_warm_up)
    # A newer FathomScan or DEPTH? At most once a day, in the background, once the window has settled.
    QTimer.singleShot(8000, window.btn_updates.schedule_check)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
