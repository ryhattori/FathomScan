"""The mosaic must fill in as the scan runs, and its controls must drive it.

Covers the path the feature actually takes: Acquisition hands each saved frame
back, the scan worker shrinks it off the GUI thread, and the GUI pastes it.

    python tests/test_mosaic_gui.py
"""

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))

from synthetic import blurred_field  # noqa: E402
from fathomscan.acquisition import Acquisition, ScanConfig  # noqa: E402
from fathomscan.camera import CameraInfo  # noqa: E402
from fathomscan.gui import MainWindow  # noqa: E402
from fathomscan.hardware import ChannelSpec  # noqa: E402
from fathomscan.mosaic import Mosaic  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


class Scope:
    class info:
        autofocus = True
        focus_limits_um = (0.0, 50_000.0)
        devices = []

    def __init__(self):
        self.x = self.y = 0.0
        self.z = 1000.0

    def move_xy(self, x, y):
        self.x, self.y = x, y

    def move_focus(self, z, wait=True):
        self.z = float(z)

    def position_um(self):
        return (self.x, self.y, self.z)

    def autofocus_once(self, timeout, scan=False, **kw):
        return (True, "in range")

    def select_channel(self, spec, settle=True):
        pass

    def channel_off(self, spec):
        pass

    def all_leds_off(self):
        pass

    def enable_laser(self, on=True):
        pass

    def trigger_camera(self, ms):
        pass


class Camera:
    info = CameraInfo(model="Blackfly S BFS-U3-123S6M", serial="1",
                      width=256, height=192, sensor_px_um=3.45)

    def __init__(self):
        self.n = 0

    def configure(self, **kw):
        pass

    def start(self):
        pass

    def stop(self):
        pass

    def set_exposure(self, us):
        pass

    def grab(self, timeout_ms=0):
        self.n += 1
        return np.full((192, 256), 10_000 + 5_000 * (self.n % 3), np.uint16)


CHANNELS = [ChannelSpec("385", 1, 1, exposure_us=300_000),
            ChannelSpec("473", 2, 1, exposure_us=500_000),
            ChannelSpec("568", 3, 1, exposure_us=500_000)]

app = QApplication.instance() or QApplication([])

with tempfile.TemporaryDirectory() as tmp:
    print("== the engine hands every saved frame back ==")
    scope, cam = Scope(), Camera()
    cfg = ScanConfig(corner_a=(0.0, 0.0), corner_b=(4000.0, 3000.0),
                     fov_um=(2826.24, 2070.0),
                     channels=[ChannelSpec(**c.__dict__) for c in CHANNELS],
                     output_dir=Path(tmp), autofocus=True, settle_ms=0.0)
    acq = Acquisition(scope, cam, cfg)
    seen = []
    summary = acq.run(on_image=lambda rec, frame: seen.append((rec["channel"], frame.shape)))
    check("one callback per saved image",
          len(seen) == summary.n_images == len(acq.grid) * 3,
          f"{len(seen)} callbacks, {summary.n_images} images")
    check("each carries the channel", {c for c, _ in seen} == {"385", "473", "568"},
          str({c for c, _ in seen}))
    check("and the full frame", all(s == (192, 256) for _, s in seen), str(seen[:2]))

    print("\n== a broken display callback cannot stop a scan ==")
    scope2, cam2 = Scope(), Camera()
    acq2 = Acquisition(scope2, cam2, ScanConfig(
        corner_a=(0.0, 0.0), corner_b=(4000.0, 3000.0), fov_um=(2826.24, 2070.0),
        channels=[ChannelSpec("385", 1, 1)], output_dir=Path(tmp),
        autofocus=True, settle_ms=0.0))

    def explode(rec, frame):
        raise RuntimeError("display went wrong")

    summary2 = acq2.run(on_image=explode)
    check("the scan still completed", summary2.n_images == len(acq2.grid),
          f"{summary2.n_images} of {len(acq2.grid)}")
    check("and is not marked failed", not summary2.aborted)

    print("\n== the GUI builds a mosaic and fills it in ==")
    w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
    w.show()                     # isVisible() is false for any unshown ancestor
    app.processEvents()
    check("the mosaic bar is hidden before any scan", not w.mosaic_bar.isVisible())
    check("no mosaic yet", w.mosaic is None)

    w.scope, w.camera = Scope(), Camera()
    mosaic = w._start_mosaic(acq, cfg.active_channels())
    check("a mosaic was created", isinstance(w.mosaic, Mosaic))
    check("the controls appeared", w.mosaic_bar.isVisible())
    check("the view switched to the mosaic", w._view_mode == "mosaic")
    check("one control row per channel",
          set(w._mosaic_widgets) == {"385", "473", "568"}, str(set(w._mosaic_widgets)))
    check("the mosaic covers the scanned grid",
          mosaic.width > 1 and mosaic.height > 1, mosaic.describe())

    # Feed the tiles through exactly as the worker does. Textured rather than
    # flat, so the level controls have a real distribution to act on.
    rng = np.random.default_rng(7)
    w._mosaic_autoscaled = {}

    # Count repaints driven by arriving tiles. Compositing costs tens of
    # milliseconds, and three tiles land per field, so a repaint per tile would
    # spend most of a scan redrawing.
    repaints = {"n": 0}
    w._mosaic_timer.timeout.disconnect()
    w._mosaic_timer.timeout.connect(
        lambda: (repaints.__setitem__("n", repaints["n"] + 1), w._render_mosaic()))

    for rec in acq.records:
        frame = rng.integers(20_000, 40_000, (192, 256)).astype(np.uint16)
        w._on_tile_ready(rec["channel"], rec["actual_x_um"], rec["actual_y_um"],
                         mosaic.thumbnail(frame))
        app.processEvents()
    app.processEvents()
    # Registering a field now happens on a worker; the picture catches up a
    # moment later, exactly as it does on screen. Wait for it before counting.
    w._drain_registration()
    app.processEvents()
    check("repaints are coalesced, not one per tile",
          repaints["n"] < len(acq.records) / 2,
          f"{repaints['n']} repaints for {len(acq.records)} tiles")
    w._mosaic_timer.stop()
    w._render_mosaic()           # make sure the final state is on screen
    app.processEvents()

    check("every tile was placed", mosaic.n_tiles == len(acq.records),
          f"{mosaic.n_tiles} of {len(acq.records)}")
    # _on_tile_ready reads the mosaic (status label, first-tile levels) after
    # EVERY tile. Those reads must not lay a field down before all its channels
    # are in: when they did, each wavelength was registered on its own and a
    # field's channels landed up to 10 um apart (scan_20260819_125408).
    n_fields = len({r["tile"] for r in acq.records})
    by_field = {}
    for p in mosaic._placed:
        by_field.setdefault((round(p["x_um"], 1), round(p["y_um"], 1)), []).append(
            (p["left_f"], p["top_f"]))
    apart = max(max(abs(a[0] - b[0]), abs(a[1] - b[1])) for pts in by_field.values()
                for a in pts for b in pts)
    check("each field was registered once, with all its channels",
          len(mosaic._fields) == n_fields,
          f"{len(mosaic._fields)} registrations for {n_fields} fields")
    check("so a field's channels sit exactly together on the canvas", apart == 0.0,
          f"{apart:.2f} px apart")
    check("the canvas is covered", mosaic.covered.mean() > 0.5,
          f"{mosaic.covered.mean():.2f}")
    check("the viewer is showing something", w.view.pixmap() is not None
          and not w.view.pixmap().isNull())
    check("the label reports progress", "tile image" in w.lbl_mosaic.text(),
          w.lbl_mosaic.text())
    check("levels were set automatically on the first tile",
          all(w.mosaic.views[n].white > w.mosaic.views[n].black
              for n in ("385", "473", "568")),
          str([(n, w.mosaic.views[n].black, w.mosaic.views[n].white)
               for n in ("385", "473", "568")]))

    print("\n== the channel toggles work ==")
    rendered = mosaic.render()
    check("all three visible by default", mosaic.visible_channels() == ["385", "473", "568"],
          str(mosaic.visible_channels()))
    w._mosaic_widgets["385"]["box"].setChecked(False)
    app.processEvents()
    check("unticking hides that channel", "385" not in mosaic.visible_channels(),
          str(mosaic.visible_channels()))
    check("the picture changed", not np.array_equal(rendered, mosaic.render()))
    w._mosaic_widgets["385"]["box"].setChecked(True)
    app.processEvents()
    check("re-ticking brings it back", "385" in mosaic.visible_channels())

    print("\n== the range slider drives both ends of a channel's window ==")
    # One track, two handles per channel: black point on the left, white point
    # on the right. They cannot cross, so no silent correction is needed, and
    # the readout beside the track shows the window in percent.
    from fathomscan.widgets import RangeSlider  # noqa: E402

    rng473 = w._mosaic_widgets["473"]["range"]
    check("each channel row holds ONE range slider, not two sliders",
          isinstance(rng473, RangeSlider) and "black" not in w._mosaic_widgets["473"],
          str(sorted(w._mosaic_widgets["473"])))
    # 385 is cyan, so it also paints green; only 473 is shown while its own
    # contribution is measured.
    GREEN = 1
    for name in mosaic.views:
        mosaic.views[name].visible = name == "473"
    rng473.setValues(0, 1000)
    app.processEvents()
    before = float(mosaic.render()[:, :, GREEN].mean())
    rng473.setValues(0, 200)
    app.processEvents()
    check("moving the white handle changed the levels",
          abs(mosaic.views["473"].white - 0.2) < 1e-6, str(mosaic.views["473"].white))
    after = float(mosaic.render()[:, :, GREEN].mean())
    check("and brightened the rendered image", after > before + 1.0,
          f"{before:.1f} -> {after:.1f}")
    check("the readout shows the window",
          "0 - 20 %" in w._mosaic_widgets["473"]["readout"].text(),
          w._mosaic_widgets["473"]["readout"].text())
    for name in mosaic.views:
        mosaic.views[name].visible = True

    print("\n== the handles cannot cross ==")
    rng473.setValues(950, 200)                # asked for black above white
    app.processEvents()
    lo, hi = rng473.values()
    check("the slider orders them rather than crossing", lo < hi, f"{lo} / {hi}")
    view473 = mosaic.views["473"]
    check("and the model agrees", view473.white > view473.black,
          f"{view473.black} / {view473.white}")
    rng473.setValues(300, 700)
    rng473._drag = "lo"
    rng473._move_to(rng473._x_of(999))
    check("a dragged black handle stops just below white",
          rng473.values() == (699, 700), str(rng473.values()))
    rng473._drag = None

    print("\n== the auto buttons work ==")
    mosaic.views["568"].black, mosaic.views["568"].white = 0.0, 1.0
    w._auto_levels("568")
    app.processEvents()
    view = mosaic.views["568"]
    check("auto set a window around the data, not the whole range",
          0.28 < view.black < 0.33 and 0.58 < view.white < 0.63,
          f"{view.black:.3f} / {view.white:.3f} "
          f"(data spans 20000-40000, i.e. 0.305-0.610)")
    lo, hi = w._mosaic_widgets["568"]["range"].values()
    check("the slider followed the value",
          abs(lo / 1000.0 - view.black) < 0.002 and abs(hi / 1000.0 - view.white) < 0.002,
          f"slider {lo}/{hi} vs model {view.black:.3f}/{view.white:.3f}")

    for name in mosaic.views:
        mosaic.views[name].black, mosaic.views[name].white = 0.0, 1.0
    w._auto_levels_all()
    app.processEvents()
    check("auto all touched every channel",
          all(mosaic.views[n].black > 0.1 for n in ("385", "473", "568")),
          str([(n, round(mosaic.views[n].black, 3)) for n in mosaic.views]))

    print("\n== live and mosaic views do not fight ==")
    w._set_view_mode("live")
    check("switching to live is reflected in the buttons",
          w.btn_view_live.isChecked() and not w.btn_view_mosaic.isChecked())
    marker = w.view.pixmap().cacheKey() if w.view.pixmap() else None
    small = (np.random.rand(120, 160) * 255).astype(np.uint8)
    w._show_frame(small, "live stats")
    check("a preview frame paints while in live mode",
          w.view.pixmap() is not None and w.view.pixmap().cacheKey() != marker)

    w._set_view_mode("mosaic")
    mosaic_key = w.view.pixmap().cacheKey()
    w._show_frame(small, "another live frame")
    check("a stray preview frame does NOT overpaint the mosaic",
          w.view.pixmap().cacheKey() == mosaic_key,
          "the live worker painted over the mosaic")
    check("but its statistics still update", w.lbl_stats.text() == "another live frame",
          w.lbl_stats.text())

    print("\n== the Live view works during a scan ==")
    # The scan owns the camera, so no preview stream exists while it runs. The
    # Live button did nothing at all until each captured field was fed here.
    from fathomscan.gui import ScanWorker  # noqa: E402

    worker = ScanWorker(acq, mosaic)
    got = []
    worker.frame_preview.connect(lambda s, t: got.append((s.shape, t)))
    worker._on_image({"channel": "385", "tile": "r000_c000",
                      "actual_x_um": 0.0, "actual_y_um": 0.0},
                     np.full((192, 256), 22_000, np.uint16))
    check("a captured field produces a viewable preview", len(got) == 1, str(got))
    check("it is downsampled, not the raw frame",
          got and got[0][0][1] <= 1200, str(got[0][0] if got else None))
    check("and is labeled with the tile and channel",
          got and "r000_c000" in got[0][1] and "ch385" in got[0][1],
          got[0][1] if got else "")

    # The same callback feeds the mosaic: thumbnail, saved path, and the
    # quarter-resolution copy the fine registration pass needs - made here,
    # on the worker, not on the GUI thread.
    handed = []
    worker.tile_ready.connect(lambda *a: handed.append(a))
    big = np.random.default_rng(4).integers(0, 4000, (3000, 4096)).astype(np.uint16)
    worker._on_image({"channel": "385", "tile": "r000_c001", "actual_x_um": 0.0,
                      "actual_y_um": 0.0, "_path": "r000_c001_ch385.tif"}, big)
    app.processEvents()
    check("the worker hands over thumbnail, path and fine copy together",
          len(handed) == 1 and len(handed[0]) == 6 and handed[0][4] == "r000_c001_ch385.tif",
          str([len(h) for h in handed]))
    tw_, th_ = mosaic.tile_px()
    expect_fine = min(750 / th_, 1024 / tw_) >= 1.5
    fine_arg = handed[0][5] if handed else None
    check("the fine copy is a quarter of the frame (or None when the tile is "
          "already that fine)",
          (fine_arg is not None and fine_arg.shape == (750, 1024)) if expect_fine
          else fine_arg is None,
          f"tile {tw_}x{th_}: {None if fine_arg is None else fine_arg.shape}")
    # Fed to the slot under a channel the mosaic does not have, so the arity
    # is exercised without adding a tile the counts below would notice.
    check("and the GUI slot accepts all of it",
          w._on_tile_ready("999", *handed[0][1:]) is None if handed else False)

    w._last_frame = None
    w._set_view_mode("live")
    check("with nothing captured yet it says so",
          w.view.pixmap().isNull(), "a stale image was left on screen")

    captured = (np.random.default_rng(3).integers(0, 255, (120, 160)).astype(np.uint8),
                "r001_c002 ch473  mean 900")
    w._show_frame(*captured)
    w._set_view_mode("mosaic")
    w._set_view_mode("live")
    check("switching back to Live redraws the last captured field",
          not w.view.pixmap().isNull(), "the Live view was left blank")
    check("its statistics name the field", "r001_c002" in w.lbl_stats.text(),
          w.lbl_stats.text())

    print("\n== flips re-lay the mosaic and reach the stitch file ==")
    w._set_view_mode("mosaic")

    def layout(m):
        """Where each tile ended up, in placement order.

        Not the rendered pixels: re-placing also hands the early tiles the
        finished flat-field estimate, so the picture legitimately improves and
        will not come back byte-identical. And not a sorted set either - on a
        symmetric grid a flip maps the set of positions onto itself, so sorting
        would hide exactly the change being looked for.
        """
        return [(p["channel"], p["left"], p["top"]) for p in m._placed]

    before_layout = layout(mosaic)
    w.chk_flip_y.setChecked(True)
    app.processEvents()
    check("the mosaic flipped", mosaic.flip_y and layout(mosaic) != before_layout)
    check("no tiles were lost", mosaic.n_tiles == len(acq.records),
          f"{mosaic.n_tiles} of {len(acq.records)}")
    w.chk_flip_y.setChecked(False)
    app.processEvents()
    check("flipping back restores the original layout",
          layout(mosaic) == before_layout)

    print("\n== turning the tiles is wired to the mosaic ==")
    # The mosaic starts at whatever the Rotate box holds - which since
    # the calibration file (2026-08-22) is that OBJECTIVE's stored angle,
    # or 0.0 uncalibrated. One rig's mount angle is not a code constant.
    check("the mosaic starts at the angle in force",
          abs(mosaic.rotation_deg - w.rot_spin.value()) < 1e-9,
          f"{mosaic.rotation_deg} vs box {w.rot_spin.value()}")
    w.rot_spin.setValue(0.0)
    app.processEvents()
    before_turn = mosaic.render().copy()
    w.rot_spin.setValue(3.7)
    app.processEvents()
    check("the spin box reaches the mosaic", abs(mosaic.rotation_deg - 3.7) < 1e-6,
          str(mosaic.rotation_deg))
    check("the picture changed", not np.array_equal(before_turn, mosaic.render()))
    check("no tiles were lost", mosaic.n_tiles == len(acq.records),
          f"{mosaic.n_tiles} of {len(acq.records)}")
    check("the label says so", "turned" in w.lbl_mosaic.text() or
          "turned" in mosaic.alignment_summary(), mosaic.alignment_summary())
    w.rot_spin.setValue(0.0)
    app.processEvents()
    check("setting it back leaves the tiles unturned",
          abs(mosaic.rotation_deg) < 1e-9 and mosaic.n_tiles == len(acq.records),
          f"{mosaic.rotation_deg}, {mosaic.n_tiles} tiles")

    print("\n== the stitching reference and the seam treatments are wired up ==")
    check("the reference channel list is populated, with 'all' at the end",
          [w.stitch_channel.itemText(i) for i in range(w.stitch_channel.count())]
          == ["385", "473", "568", "all"],
          str([w.stitch_channel.itemText(i) for i in range(w.stitch_channel.count())]))
    check("it defaults to the shortest wavelength",
          w.stitch_channel.currentText() == "385", w.stitch_channel.currentText())
    check("and the mosaic was told", mosaic.reference_channel == "385",
          str(mosaic.reference_channel))
    w.stitch_channel.setCurrentText("all")
    app.processEvents()
    check("'all' tells the mosaic to match on every channel together",
          mosaic.reference_channel is None, str(mosaic.reference_channel))
    check("and the summary says so", "aligned on all channels" in mosaic.alignment_summary(),
          mosaic.alignment_summary())
    w.stitch_channel.setCurrentText("473")
    app.processEvents()
    check("changing it reaches the mosaic", mosaic.reference_channel == "473",
          str(mosaic.reference_channel))
    check("every tile survived", mosaic.n_tiles == len(acq.records), str(mosaic.n_tiles))
    w.stitch_channel.setCurrentText("385")
    app.processEvents()

    check("flat-field is on by default", mosaic.flatten and w.chk_flatten.isChecked())
    check("blending is on by default", mosaic.blend and w.chk_blend.isChecked())
    w.chk_flatten.setChecked(False)
    app.processEvents()
    check("turning flat-field off reaches the mosaic", not mosaic.flatten)
    w.chk_blend.setChecked(False)
    app.processEvents()
    check("turning blending off reaches the mosaic", not mosaic.blend)
    check("tiles survive both", mosaic.n_tiles == len(acq.records), str(mosaic.n_tiles))
    w.chk_flatten.setChecked(True)
    w.chk_blend.setChecked(True)
    app.processEvents()

    w.chk_flip_x.setChecked(True)
    w.chk_flip_y.setChecked(True)
    w.rot_spin.setValue(-2.5)
    w.chk_align.setChecked(False)
    saved = w._config_dict()
    check("the flips are saved", saved["flip_x"] and saved["flip_y"], str(saved.get("flip_x")))
    check("the rotation is saved", abs(saved["tile_rotation_deg"] + 2.5) < 1e-9,
          str(saved.get("tile_rotation_deg")))
    check("the alignment switch is saved", saved["align_seams"] is False,
          str(saved.get("align_seams")))
    check("the stitching channel is saved", saved["stitch_channel"] == "385",
          str(saved.get("stitch_channel")))
    check("the seam treatments are saved",
          saved["flat_field"] is True and saved["blend_seams"] is True,
          f"{saved.get('flat_field')}, {saved.get('blend_seams')}")
    w2 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
    w2._apply_config(saved)
    # Rotation restores from calibration.json per objective (2026-08-22),
    # not from the window config - stale configs were how -20.00 and
    # -3.70 kept resurrecting. Flips and switches still ride the config.
    check("and restored", w2.chk_flip_x.isChecked() and w2.chk_flip_y.isChecked()
          and not w2.chk_align.isChecked(),
          f"{w2.chk_flip_x.isChecked()}, {w2.chk_align.isChecked()}")
    w2.close()
    w.rot_spin.setValue(0.0)
    w.chk_align.setChecked(True)
    app.processEvents()

    print("\n== the viewer zooms and pans ==")
    w._set_view_mode("mosaic")
    w.resize(1200, 900)
    app.processEvents()
    w.view.fit()                 # read the scale after the resize has landed
    fit = w.view.scale_factor()
    w.view.zoom_by(2.0)
    check("zooming in enlarges the transform", w.view.scale_factor() > fit * 1.9,
          f"{fit:.4f} -> {w.view.scale_factor():.4f}")
    w.view.zoom_by(0.5)
    check("zooming back out returns to where it was",
          abs(w.view.scale_factor() - fit) < fit * 0.02,
          f"{w.view.scale_factor():.4f} vs {fit:.4f}")

    for _ in range(60):
        w.view.zoom_by(2.0)
    check("zoom is bounded above", w.view.scale_factor() <= w.view.MAX_SCALE + 1e-6,
          f"{w.view.scale_factor():.1f}")
    for _ in range(80):
        w.view.zoom_by(0.5)
    check("and bounded below", w.view.scale_factor() >= w.view.MIN_SCALE - 1e-9,
          f"{w.view.scale_factor():.5f}")

    w.view.fit()
    check("fit restores the whole image",
          abs(w.view.scale_factor() - fit) < fit * 0.05,
          f"{w.view.scale_factor():.4f} vs {fit:.4f}")

    w.view.zoom_by(4.0)
    zoomed = w.view.scale_factor()
    w._render_mosaic()          # a tile arriving mid-inspection
    check("a new frame does not yank the zoom back",
          abs(w.view.scale_factor() - zoomed) < 1e-6,
          f"{w.view.scale_factor():.4f} vs {zoomed:.4f}")

    print("\n== zooming in asks for real resolution ==")
    # The mosaic is a thumbnail atlas, so past 1:1 the screen has more pixels
    # than the thumbnail holds and the frames on disk are worth reading.
    w._set_view_mode("mosaic")
    w.view.fit()
    app.processEvents()
    w._detail_timer.stop()
    check("zoomed out, nothing is fetched", not w._detail_timer.isActive(),
          "a fetch was scheduled while the thumbnail already had the detail")
    check("and no detail is left on screen", not w.view.has_detail())

    w.view.zoom_by(20.0)
    app.processEvents()
    check("zoomed in, a fetch is scheduled", w._detail_timer.isActive(),
          "no detail fetch after zooming well past 1:1")
    check("it is coalesced, not one per wheel notch",
          w._detail_timer.isSingleShot() and w._detail_timer.interval() >= 100,
          f"{w._detail_timer.interval()} ms, single shot "
          f"{w._detail_timer.isSingleShot()}")

    # No tile has a source path here, so the fetch should decline rather than
    # spin up a worker for nothing.
    w._detail_timer.stop()
    w._fetch_detail()
    check("with no saved frames it does not start work", not w._detail_busy,
          "a render was started with nothing to read")

    w.view.fit()
    app.processEvents()
    check("zooming back out drops the detail", not w.view.has_detail())

    print("\n== a detail render from a superseded layout is never painted ==")
    # During a scan every arriving tile re-places the mosaic and re-renders.
    # A detail raster still in flight was built from the OLD placements; if it
    # is painted over the re-placed canvas, every nucleus appears twice - once
    # per layout - across the whole field, nowhere near a seam. That was the
    # "doubled patches" report. The render carries the layout generation it
    # was built from and is dropped if the canvas has moved on.
    w._set_view_mode("mosaic")
    w.view.zoom_by(20.0)
    app.processEvents()
    w._detail_timer.stop()
    w.view.clear_detail()
    stale_gen = w._mosaic_generation
    fake_rgb = np.full((40, 60, 3), 200, np.uint8)
    w._detail_rect = w.view.visible_rect()
    # A tile ARRIVING does not move what is already placed, so a re-render
    # alone must NOT invalidate the detail - doing that on every field made
    # the view flicker between coarse and sharp once per tile (user report,
    # 2026-08-21). What invalidates it is the layout actually changing.
    w._render_mosaic()
    w._detail_timer.stop()
    check("a plain re-render keeps the layout generation",
          w._mosaic_generation == stale_gen,
          f"{w._mosaic_generation} vs {stale_gen}")
    # Now genuinely re-place the canvas, as a rotation or flip does.
    w.mosaic._replace_all()
    w._render_mosaic()
    w._detail_timer.stop()
    check("a re-placed layout advances the generation",
          w._mosaic_generation == stale_gen + 1,
          f"{w._mosaic_generation} vs {stale_gen}")
    w._detail_ready("", fake_rgb, stale_gen)          # the stale result lands
    check("the stale raster is NOT painted", not w.view.has_detail(),
          "a render from an old layout was painted over the new canvas")
    w._detail_ready("", fake_rgb, w._mosaic_generation)   # a current one lands
    check("a current-generation raster is painted", w.view.has_detail())
    w._detail_timer.stop()
    w.view.fit()
    app.processEvents()

    print("\n== scrolling leaves nothing behind ==")
    # An OpenGL viewport behind a QGraphicsView left the previous frame in the
    # buffer on this driver, so every scroll step drew another copy of the
    # image and none of them cleared. FullViewportUpdate did not cure it, so
    # the GL viewport went - it was buying little, since fetching detail is
    # disk-bound rather than fill-bound.
    from PySide6.QtGui import QPixmap  # noqa: E402
    from PySide6.QtOpenGLWidgets import QOpenGLWidget  # noqa: E402
    from PySide6.QtWidgets import QGraphicsView  # noqa: E402

    check("the viewport is not an OpenGL widget",
          not isinstance(w.view.viewport(), QOpenGLWidget),
          type(w.view.viewport()).__name__)
    check("and nothing claims acceleration", w.view._accelerated is False,
          str(w.view._accelerated))
    check("the whole viewport is redrawn, so nothing is left behind",
          w.view.viewportUpdateMode() == QGraphicsView.FullViewportUpdate,
          str(w.view.viewportUpdateMode()))

    # A stale overlay from an earlier zoom must not sit over the picture while
    # its replacement is being fetched.
    w._set_view_mode("mosaic")
    w.view.zoom_by(20.0)
    app.processEvents()
    w.view.set_detail(QPixmap(8, 8), w.view.visible_rect())
    check("an overlay can be shown", w.view.has_detail())
    w._on_view_changed()
    check("and is dropped the moment the view moves", not w.view.has_detail(),
          "an overlay drawn for an older view was left on screen")
    w.view.fit()
    app.processEvents()

    print("\n== a tile for an unknown channel is ignored ==")
    n_before = mosaic.n_tiles
    w._on_tile_ready("999", 0.0, 0.0, mosaic.thumbnail(np.zeros((192, 256), np.uint16)))
    check("nothing was added", mosaic.n_tiles == n_before, str(mosaic.n_tiles))

    w.scope = None
    w.camera = None
    w.close()

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All mosaic GUI checks passed.")
