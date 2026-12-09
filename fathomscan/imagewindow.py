"""A window for saved images: merge the channels, set the levels, save it.

Deliberately the same controls as the live mosaic - a visibility box, a
two-handled black/white slider and an Auto button per channel - because the
arithmetic underneath is the same (see compose.py). Someone who has adjusted a
scan while it ran already knows how to use this.

The window is modeless and owns its own copy of the pixels, so several can be
open at once and none of them touches the scan.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QCheckBox, QFileDialog, QLabel, QMainWindow, QMessageBox, QPushButton,
    QVBoxLayout, QWidget,
)

from . import unmix as U
from .compose import Composite, load_layers
from .widgets import (
    BORDER, SURFACE, EnhanceBar, EnhanceWorker, ImageView, RangeSlider, hline, row,
)

log = logging.getLogger(__name__)

# A preview larger than this is drawn from every nth pixel; the full image is
# still what gets saved.
PREVIEW_MAX_PX = 3000


class ImageWindow(QMainWindow):
    """Show a composite, let it be adjusted, and save the result."""

    def __init__(self, composite: Composite, title: str = "Images",
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.composite = composite
        # The processing runs on a thread; the picture is drawn from whatever
        # is ready and redrawn when it lands.
        composite.defer_enhancement = True
        self._enhancer: Optional[EnhanceWorker] = None
        self._step = 1
        self.setWindowTitle(title)
        self.resize(1100, 800)
        self._rows: dict = {}

        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        self.view = ImageView()
        self.view.set_um_per_px(composite.um_per_px)
        lay.addWidget(self.view, 1)

        panel = QWidget()
        panel.setObjectName("mosaicBar")
        panel.setStyleSheet(
            f"QWidget#mosaicBar {{ background:{SURFACE}; border:1px solid {BORDER}; "
            f"border-radius:6px; }}")
        self._panel = QVBoxLayout(panel)
        self._panel.setContentsMargins(10, 8, 10, 8)
        self._panel.setSpacing(6)
        lay.addWidget(panel)

        for layer in composite.layers:
            self._panel.addWidget(self._layer_row(layer))
        self._panel.addWidget(hline())

        # The same processing controls as the scan view, driving the same
        # Enhancement - a picture adjusted during a scan and re-opened here
        # cannot drift apart.
        self.enhance_bar = EnhanceBar()
        self.enhance_bar.changed.connect(self._apply_enhancement)
        self._panel.addWidget(self.enhance_bar)

        self.lbl = QLabel()
        self.lbl.setObjectName("readout")
        btn_auto = QPushButton("Auto all")
        btn_auto.clicked.connect(self._auto_all)
        btn_add = QPushButton("Add image...")
        btn_add.setToolTip("Merge another channel of the same field into this view.")
        btn_add.clicked.connect(self._add_image)
        btn_save = QPushButton("Save as...")
        btn_save.setProperty("accent", True)
        btn_save.setToolTip(
            "Write what is on screen. A .tif keeps the pixel size in its\n"
            "resolution tags, so Fiji measures correctly; with exactly one\n"
            "channel visible it is saved 16-bit, keeping the measurement\n"
            "rather than the picture.")
        btn_save.clicked.connect(self._save)
        self.btn_unmix = QPushButton("Bleed-through...")
        self.btn_unmix.setToolTip(
            "Take a fixed fraction of one channel off another - a fluorophore that also\n"
            "shows in another channel (tdTomato in the 473 channel through this\n"
            "microscope's multiband filter). What is shown and saved here is corrected;\n"
            "the files are not changed. Kept beside the images (bleedthrough.json), so\n"
            "the scan window and the atlas window show the same.")
        self.btn_unmix.clicked.connect(self._unmix_dialog)
        self._panel.addWidget(row(self.lbl, self.btn_unmix, btn_auto, btn_add, btn_save))

        # Bleed-through (unmix.py): the rule in force, and each corrected layer's own pixels as the file has them
        self.rule: dict = {}
        self._raw: dict = {}
        kept = U.read(self.folder) if self.folder is not None else None
        if kept:
            self.set_rule(kept, keep=False)

        self.setCentralWidget(page)
        # F: the channels but the first (a nuclear stain, usually) hidden and shown again - what a marker adds
        self._flickered: list = []
        QShortcut(QKeySequence("F"), self, activated=self._flicker)
        self._redraw()

    # ------------------------------------------------------------------ rows

    def _layer_row(self, layer) -> QWidget:
        box = QCheckBox(layer.name)
        box.setChecked(layer.visible)
        r, g, b = layer.colour
        box.setStyleSheet(f"QCheckBox {{ color: rgb({r},{g},{b}); font-weight:600; }}")
        box.setFixedWidth(90)
        box.toggled.connect(lambda on, lay=layer: self._set_visible(lay, on))

        slider = RangeSlider(1000, colour=layer.colour)
        slider.setValues(int(layer.black * 1000), int(layer.white * 1000))
        slider.valuesChanged.connect(
            lambda lo, hi, lay=layer: self._set_levels(lay, lo, hi))

        readout = QLabel()
        readout.setObjectName("hint")
        readout.setFixedWidth(112)

        auto = QPushButton("Auto")
        auto.setFixedWidth(58)
        auto.clicked.connect(lambda _=False, lay=layer: self._auto_one(lay))

        self._rows[id(layer)] = {"slider": slider, "readout": readout, "box": box}
        self._sync_readout(layer)
        return row(box, slider, readout, auto)

    def _sync_readout(self, layer) -> None:
        widgets = self._rows.get(id(layer))
        if widgets:
            widgets["readout"].setText(
                f"{layer.black * 100:.0f} - {layer.white * 100:.0f} %")

    def _sync_slider(self, layer) -> None:
        widgets = self._rows.get(id(layer))
        if widgets:
            widgets["slider"].setValues(int(layer.black * 1000), int(layer.white * 1000))
        self._sync_readout(layer)

    # --------------------------------------------------------------- actions

    def _apply_enhancement(self, enhancement) -> None:
        self.composite.enhance = enhancement
        self._redraw()

    def _start_enhancement(self) -> None:
        if self._enhancer is not None:
            return
        pending = self.composite.pending_enhancement(self._step)
        if pending is None:
            return
        planes, keys, enhancement = pending
        worker = EnhanceWorker({n: p.copy() for n, p in planes.items()}, keys, enhancement)
        worker.done.connect(lambda out, k, wk=worker: self._enhancement_ready(out, k, wk))
        self._enhancer = worker
        worker.start()

    def _enhancement_ready(self, results, keys, worker) -> None:
        worker.wait(2000)
        if self._enhancer is worker:
            self._enhancer = None
        if results and self.composite.install_enhanced(results, keys, self._step):
            self._redraw()
        else:
            self._start_enhancement()

    def _flicker(self) -> None:
        if self._flickered:
            for layer in self._flickered:
                layer.visible = True
                self._rows[id(layer)]["box"].setChecked(True)
            self._flickered = []
        else:
            self._flickered = [lay for lay in self.composite.layers[1:] if lay.visible]
            for layer in self._flickered:
                layer.visible = False
                self._rows[id(layer)]["box"].setChecked(False)
        self._redraw()

    def _set_visible(self, layer, on: bool) -> None:
        layer.visible = bool(on)
        self._redraw()

    def _set_levels(self, layer, lo: int, hi: int) -> None:
        layer.black, layer.white = lo / 1000.0, hi / 1000.0
        layer.clamp()
        self._sync_readout(layer)
        self._redraw()

    def _auto_one(self, layer) -> None:
        layer.auto_levels()
        self._sync_slider(layer)
        self._redraw()

    def _auto_all(self) -> None:
        self.composite.auto_levels()
        for layer in self.composite.layers:
            self._sync_slider(layer)
        self._redraw()

    def _add_image(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Add an image of the same field", "",
            "Images (*.tif *.tiff *.png);;All files (*)")
        if not paths:
            return
        try:
            extra = load_layers(paths)
        except Exception as exc:                            # noqa: BLE001
            QMessageBox.warning(self, "Could not open", str(exc))
            return
        if extra.shape != self.composite.shape:
            QMessageBox.warning(
                self, "Different size",
                f"That image is {extra.shape[1]} x {extra.shape[0]} px but this view "
                f"is {self.composite.shape[1]} x {self.composite.shape[0]} px.")
            return
        for layer in extra.layers:
            self.composite.layers.append(layer)
            self._panel.insertWidget(len(self.composite.layers) - 1, self._layer_row(layer))
        if self.rule:
            self.set_rule(self.rule, keep=False)
        self._redraw()

    def _save(self) -> None:
        single = self.composite.render_grey() is not None
        suggested = "composite.tif"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save the image as", suggested,
            "TIFF (*.tif);;PNG (*.png);;JPEG (*.jpg)")
        if not path:
            return
        try:
            written = self.composite.save(path, keep_16bit=single)
        except Exception as exc:                            # noqa: BLE001
            log.error("could not save: %s", exc)
            QMessageBox.warning(self, "Could not save", str(exc))
            return
        note = ("one channel visible, so it was saved 16-bit"
                if single else "saved as it is displayed")
        if self.rule and any(lay.name in self.rule for lay in self.composite.visible_layers()):
            note += f", bleed-through taken off ({U.describe(self.rule)})"
        if not self.composite.enhance.is_identity():
            note += f", with {self.composite.enhance.describe()}"
        QMessageBox.information(self, "Saved", f"{written}\n\n{note}.")

    # ---------------------------------------------------------- bleed-through

    @property
    def folder(self) -> Optional[Path]:
        """The one folder every layer's file is in (where the bleed-through rule is kept), or None."""
        dirs = {str(Path(lay.path).parent) for lay in self.composite.layers if lay.path}
        return Path(dirs.pop()) if len(dirs) == 1 and all(lay.path for lay in self.composite.layers) else None

    def _raw_of(self, layer) -> np.ndarray:
        return self._raw.get(id(layer), layer.data)

    def set_rule(self, rules: Optional[dict], keep: bool = True) -> None:
        """Take each target's bleed-through off (unmix.apply on the layers as their files have them; the source's
        tissue level from the source itself), or put the layers back with {}. `keep`: the rule kept beside the
        images too, for the scan window and the atlas window."""
        by_name = {lay.name: lay for lay in self.composite.layers}
        rules = U.clean(rules, by_name)
        for lay in self.composite.layers:                     # back as the files have them
            raw = self._raw.pop(id(lay), None)
            if raw is not None:
                lay.data = raw
                lay._cache_key = lay._cache = None             # noqa: SLF001
        for t, srcs in rules.items():
            lay = by_name[t]
            raw = lay.data
            sources = [(by_name[s].data, k, U.tissue_level(U.small(by_name[s].data))) for s, k in srcs.items()]
            lay.data = U.apply_u16(raw, sources)
            lay._cache_key = lay._cache = None                 # noqa: SLF001
            self._raw[id(lay)] = raw
        self.rule = rules
        if keep and self.folder is not None:
            try:
                U.write(self.folder, rules)
            except OSError as exc:
                log.warning("bleed-through: not kept beside the images (%s)", exc)
        self._redraw()

    def _unmix_dialog(self) -> None:
        from .unmixdialog import ask_rule                      # noqa: PLC0415
        names = [lay.name for lay in self.composite.layers]
        if len(names) < 2:
            QMessageBox.information(self, "Bleed-through", "Open two channels or more.")
            return
        by_name = {lay.name: lay for lay in self.composite.layers}

        def measure(t, s):
            frac, n = U.estimate(U.small(self._raw_of(by_name[t])), U.small(self._raw_of(by_name[s])))
            if frac <= 0:
                return 0.0, f"Nothing in {s} bright enough to measure by here."
            return frac, f"{100 * frac:.1f}% ({n} pixels of {s} at its brightest)."
        where = (f"Kept beside the images in {self.folder}." if self.folder is not None
                 else "These images are in different folders: the rule is not kept, only shown here.")
        got = ask_rule(self, names, self.rule, measure, what=where)
        if got is not None:
            self.set_rule(got[0])

    # ---------------------------------------------------------------- render

    def _redraw(self) -> None:
        h, w = self.composite.shape
        step = max(1, int(np.ceil(max(h, w) / PREVIEW_MAX_PX)))
        self._step = step
        rgb = np.ascontiguousarray(self.composite.render(downsample=step))
        self._start_enhancement()
        image = QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1],
                       QImage.Format_RGB888).copy()
        self.view.setPixmap(QPixmap.fromImage(image))
        # The preview may be decimated; the bar has to describe what is drawn.
        self.view.set_um_per_px(self.composite.display_um_per_px(step))
        names = ", ".join(lay.name for lay in self.composite.visible_layers()) or "nothing"
        drawn = self.composite.display_um_per_px(step)
        scale = f"   {drawn:.3f} um/px" if drawn else "   pixel size unknown"
        shown = f"   (shown at 1/{step})" if step > 1 else ""
        work = self.composite.enhance
        proc = "" if work.is_identity() else f"   [{work.describe()}]"
        if getattr(self, "rule", None):
            proc += f"   [corrected: {U.describe(self.rule)}]"
        self.lbl.setText(f"{w} x {h} px{scale}{shown}   showing {names}{proc}")


def open_images(parent, paths) -> Optional[ImageWindow]:
    """Load `paths` into a new window, reporting any problem to the user."""
    try:
        composite = load_layers(paths)
    except Exception as exc:                                # noqa: BLE001
        QMessageBox.warning(parent, "Could not open", str(exc))
        return None
    names = [Path(p).name for p in paths]
    title = names[0] if len(names) == 1 else f"{len(names)} images - {Path(paths[0]).parent.name}"
    window = ImageWindow(composite, title=title, parent=parent)
    window.setAttribute(Qt.WA_DeleteOnClose, False)     # the caller keeps a reference
    window.show()
    log.info("opened %d image(s): %s", len(names), ", ".join(names))
    return window
