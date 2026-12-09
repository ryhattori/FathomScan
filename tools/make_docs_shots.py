"""Grab the screenshots the README and the manual use, straight from the real window.

    python tools/make_docs_shots.py
    python tools/make_docs_shots.py SCAN_DIR [--refs DIR] [--objective 4] [--fields N]

Each panel section is rendered on its own rather than cropped out of a
full-window capture, so the images stay legible at README width and do not go
stale in the way a hand-cropped screenshot does - re-run this after any UI
change and the documentation follows.

With a finished scan folder (its acquisition.json, and the fields it kept
with "Save tiles"), the window is shown as it looks during that scan: the
scan's settings in the panel and its fields replayed into the live mosaic, so
the pictures show a real specimen rather than an empty preview. --refs names
a folder holding the calibration.json and the lamp and dark references the
scan was taken with; without it the mosaic is shown uncorrected. --fields
stops the replay part-way, as the window looks mid-scan.

Runs with NO hardware (auto_camera / auto_stage off), so what it captures is
what a user sees before connecting anything: some controls are disabled, and
that is honest.

Deliberately NOT the offscreen Qt platform. Offscreen has no font database on
this machine and renders every glyph as an empty box; a real platform plugin
is the only way to get type in the picture. The window is never put on the
screen (WA_DontShowOnScreen), so nothing flashes up while it runs.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

# Before _isolate, whose setdefault would otherwise pin us to offscreen.
os.environ["QT_QPA_PLATFORM"] = "windows"
import _isolate  # noqa: E402,F401  - keeps this off the real settings.ini

from PySide6.QtCore import QPoint, QRect, Qt, QTimer  # noqa: E402
from PySide6.QtGui import QColor, QFont, QPainter, QPen  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox, QWidget  # noqa: E402

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))

from fathomscan.gui import IMAGE_MODES, MainWindow  # noqa: E402

OUT = ROOT / "docs" / "shots"
WINDOW_SIZE = (1920, 1080)
ACCENT = QColor("#4a9eff")

# (file stem, section key, also-expand)
#
# "fov" and "flatref" are NESTED INSIDE the calibration section, so grabbing
# them needs the parent open too - on its own each returned a 0x0 image, an
# unexpanded widget with a default 640x480 geometry that never laid out.
SECTIONS = [
    ("connect", "connection", ()),
    ("camera", "camera", ()),
    ("stage", "stage", ()),
    ("region", "region", ()),
    ("fov", "fov", ("calibration",)),
    ("flatref", "flatref", ("calibration",)),
]

# (file stem, section key, first widget attribute, last widget attribute,
#  also-expand)
#
# A whole section is too tall to sit beside one step, so these grab the span
# between two named widgets instead - the picture then matches the step it
# illustrates rather than the box the step happens to live in. Same nesting
# rule as above: a span inside a nested section needs its parent open.
SPANS = [
    ("channels", "acquisition", "tbl", "tbl", ()),
    ("startscan", "acquisition", "lbl_summary", "btn_start", ()),
    ("focus", "acquisition", "chk_fine", "image_mode", ()),
    # Starts one widget EARLIER than the button it is about: an 8 px pad
    # above a button clips the bottom edge of whatever sits over it, and that
    # sliver reads as a rendering fault rather than as layout.
    ("square", "camera", "btn_cam_connect", "btn_square", ()),
]


def spin(app, ms: int) -> None:
    """Run the event loop for a while.

    processEvents() alone never runs deferred deletes, so a strip rebuilt a
    moment ago would still hold its old widgets in the grab.
    """
    QTimer.singleShot(ms, app.quit)
    app.exec()


def span_rect(section, first, last) -> QRect:
    """The rectangle covering two widgets, in the section's own coordinates."""
    top_left = first.mapTo(section, QPoint(0, 0))
    bottom = last.mapTo(section, QPoint(last.width(), last.height()))
    pad = 8
    return QRect(
        max(0, min(top_left.x(), 0) + pad),
        max(0, top_left.y() - pad),
        section.width() - 2 * pad,
        bottom.y() - top_left.y() + 2 * pad,
    )


def use_references(refs: Path) -> None:
    """Give the isolated window the calibration a scan was taken with."""
    data = Path(_isolate._data)                                  # noqa: SLF001
    names = (["calibration.json"]
             + [p.name for p in refs.glob("flat_reference_*.npy")]
             # where each reference came from, which the panel's status shows
             + [p.name for p in refs.glob("flat_reference_*.json")]
             + [p.name for p in refs.glob("dark_reference_*.npz")])
    for name in names:
        if (refs / name).is_file():
            shutil.copy2(refs / name, data / name)


def show_scan_settings(w: MainWindow, acq_json: dict, objective) -> None:
    """Put a scan's own settings in the panel, through the normal restore."""
    src = acq_json["config"]
    cfg = w._config_dict()                                       # noqa: SLF001
    if objective:
        cfg["objective_mag"] = float(objective)
    cfg["fov_x"], cfg["fov_y"] = (float(v) for v in src["fov_um"])
    cfg["corner_a"], cfg["corner_b"] = list(src["corner_a"]), list(src["corner_b"])
    cfg["overlap_pct"] = 100.0 * float(src.get("min_overlap", 0.1))
    cfg["channels"] = [dict(c) for c in src["channels"]]
    mode = 1 if int(src.get("image_binning", 1)) == 2 else 0
    cfg["image_mode"] = mode
    # The exposures a scan records are the ones it used, i.e. already at its
    # mode - said so, or the restore would rescale them a second time.
    cfg["image_exp_div"] = int(IMAGE_MODES[mode][2])
    cfg["laser_af_mode"] = src.get("laser_af_mode", "seed")
    # Focus as it is set now, which is what the manual describes.
    cfg["fine_focus_span_um"] = float(src.get("fine_focus_span_um", 120.0))
    cfg["fine_focus_steps"] = int(src.get("fine_focus_steps", 5))
    cfg["fine_focus_exposure_us"] = 15_000.0
    cfg["settle_ms"] = 0.0
    cfg["output_dir"] = r"D:\Scans"
    w._apply_config(cfg)                                         # noqa: SLF001
    w.chk_flip_x.setChecked(bool(src.get("invert_stitch_x", False)))
    w.chk_flip_y.setChecked(bool(src.get("invert_stitch_y", False)))


def replay_scan(app, w: MainWindow, scan: Path, acq_json: dict, fields) -> int:
    """Feed a finished scan's fields into the live mosaic, as the scan did."""
    import tifffile                                              # noqa: PLC0415

    from fathomscan.acquisition import Acquisition, ScanConfig   # noqa: PLC0415
    from fathomscan.hardware import ChannelSpec                  # noqa: PLC0415

    src = acq_json["config"]
    keys = ("name", "led_channel", "filter_position", "intensity", "exposure_us",
            "enabled", "gain_db")
    specs = [ChannelSpec(**{k: c[k] for k in keys if k in c}) for c in src["channels"]]
    cfg = ScanConfig(corner_a=tuple(src["corner_a"]), corner_b=tuple(src["corner_b"]),
                     fov_um=tuple(src["fov_um"]), channels=specs, output_dir=scan,
                     min_overlap=float(src.get("min_overlap", 0.1)),
                     usable_fraction=float(src.get("usable_fraction", 1.0)),
                     serpentine=bool(src.get("serpentine", True)))
    acq = Acquisition(None, None, cfg)
    mosaic = w._start_mosaic(acq, cfg.active_channels())         # noqa: SLF001
    done, tiles = 0, []
    for rec in acq_json["records"]:
        if rec["tile"] not in tiles:
            if fields is not None and len(tiles) >= fields:
                break
            tiles.append(rec["tile"])
        path = scan / rec["file"]
        if not path.exists():
            continue
        thumb, fine = mosaic.prepare(tifffile.imread(str(path)))
        w._on_tile_ready(rec["channel"], rec["actual_x_um"],        # noqa: SLF001
                         rec["actual_y_um"], thumb, "", fine)
        done += 1
        app.processEvents()
    w._drain_registration(timeout_s=120.0)                       # noqa: SLF001
    w._auto_levels_all()                                         # noqa: SLF001
    w._render_mosaic()                                           # noqa: SLF001
    spin(app, 400)
    return done


def annotate(pix, marks) -> None:
    """Number the parts of the window, for the manual's key to them."""
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing, True)
    font = QFont("Segoe UI", 12)
    font.setBold(True)
    p.setFont(font)
    r = 15
    for n, pt in enumerate(marks, 1):
        p.setPen(QPen(QColor("#0b1118"), 3))
        p.setBrush(ACCENT)
        p.drawEllipse(pt, r, r)
        p.setPen(QColor("#0b1118"))
        p.drawText(QRect(pt.x() - r, pt.y() - r, 2 * r, 2 * r), Qt.AlignCenter, str(n))
    p.end()


def window_marks(w: MainWindow) -> list:
    """Where each numbered badge goes, in window coordinates."""
    def at(widget: QWidget, dx: int, dy: int) -> QPoint:
        return widget.mapTo(w, QPoint(dx, dy))

    # On an edge or in empty space, never over a control's text.
    strip = getattr(w.illum_bar, "_strip_area", w.illum_bar)
    panel = w.splitter.widget(0)
    return [
        at(panel, panel.width() - 60, 22),                       # 1 the sections
        at(strip, strip.width() // 2, 2),                        # 2 the strip
        at(w.view, 30, 30),                                      # 3 the image
        at(w.lbl_stats, w.lbl_stats.width() - 30, 10),           # 4 the readout
        at(w.bottom_tabs, w.bottom_tabs.width() - 30, 14),       # 5 log / controls
        at(w.chip_stage, -22, w.chip_stage.height() // 2),       # 6 status chips
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("scan", nargs="?", help="a finished scan folder to show")
    ap.add_argument("--refs", help="calibration + references the scan was taken with")
    ap.add_argument("--objective", type=float, help="the scan's objective, e.g. 4")
    ap.add_argument("--fields", type=int, help="replay only this many fields")
    args = ap.parse_args()

    scan = Path(args.scan) if args.scan else None
    acq_json = None
    if scan is not None:
        acq_json = json.loads((scan / "acquisition.json").read_text(encoding="utf-8"))
    if args.refs:
        use_references(Path(args.refs))

    app = QApplication.instance() or QApplication([])
    w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
    w.setAttribute(Qt.WA_DontShowOnScreen, True)
    w.resize(*WINDOW_SIZE)
    w.show()
    spin(app, 500)

    OUT.mkdir(parents=True, exist_ok=True)
    written = []

    def save(pix, stem):
        path = OUT / f"{stem}.png"
        pix.save(str(path))
        written.append((path, pix.width(), pix.height()))

    if acq_json is not None:
        show_scan_settings(w, acq_json, args.objective)
        spin(app, 300)
        n = replay_scan(app, w, scan, acq_json, args.fields)
        print(f"  replayed {n} images from {scan.name}")

    # The whole window first, for "The window".
    for sec in w.sections.values():
        sec.set_expanded(False)
    if "acquisition" in w.sections:
        w.sections["acquisition"].set_expanded(True)
    spin(app, 300)
    w._refit_panel()                                             # noqa: SLF001
    spin(app, 300)
    pix = w.grab()
    save(pix, "window")
    annotate(pix, window_marks(w))
    save(pix, "window_annotated")

    # The mosaic's own controls, when there is a mosaic to control.
    if w.mosaic is not None:
        w.bottom_tabs.setCurrentIndex(1)
        spin(app, 200)
        save(w.bottom_tabs.grab(), "mosaic_controls")
        w.bottom_tabs.setCurrentIndex(0)

    # Then each section on its own.
    for stem, key, also in SECTIONS:
        sec = w.sections.get(key)
        if sec is None:
            print(f"  no section named {key!r} - skipped")
            continue
        for other in w.sections.values():
            other.set_expanded(False)
        # Parents before the target, so a nested section has somewhere to
        # lay out in before it is asked for its size.
        for other_key in also:
            if other_key in w.sections:
                w.sections[other_key].set_expanded(True)
        sec.set_expanded(True)
        spin(app, 150)
        w._refit_panel()                                         # noqa: SLF001
        spin(app, 150)
        save(sec.grab(), stem)

    # Spans, one per documented step.
    for stem, key, first_name, last_name, also in SPANS:
        sec = w.sections.get(key)
        first = getattr(w, first_name, None)
        last = getattr(w, last_name, None)
        if sec is None or first is None or last is None:
            print(f"  no {key!r}/{first_name!r}/{last_name!r} - {stem} skipped")
            continue
        for other in w.sections.values():
            other.set_expanded(False)
        for other_key in also:
            if other_key in w.sections:
                w.sections[other_key].set_expanded(True)
        sec.set_expanded(True)
        spin(app, 150)
        w._refit_panel()                                         # noqa: SLF001
        spin(app, 150)
        save(sec.grab(span_rect(sec, first, last)), stem)

    # The strip above the image, which is not a section.
    if getattr(w, "illum_bar", None) is not None:
        save(w.illum_bar.grab(), "illumination")

    # A finished scan opened in its own viewer (File -> View images).
    if scan is not None:
        stitched = sorted(scan.glob("stitched_ch*.tif"))
        if stitched:
            from fathomscan.imagewindow import open_images       # noqa: PLC0415
            viewer = open_images(w, [str(p) for p in stitched])
            if viewer is not None:
                viewer.setAttribute(Qt.WA_DontShowOnScreen, True)
                viewer.resize(1100, 820)
                viewer.show()
                spin(app, 3000)
                save(viewer.grab(), "imagewindow")
                viewer.close()

    for path, wd, ht in written:
        print(f"  {path.relative_to(ROOT)}  {wd} x {ht}")
    w.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
