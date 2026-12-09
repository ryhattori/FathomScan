"""Make the manual's example images from a finished scan.

    python tools/make_docs_examples.py SCAN_DIR

SCAN_DIR is a scan folder holding stitched_ch*.tif (and acquisition.json, for
the field outlines). Writes to docs/examples/:

    slide.jpg     the whole stitched slide, every channel merged
    zoom.jpg      one section, and a patch of it at the saved resolution
    channels.jpg  one section in each channel, and merged
    fields.jpg    the same section with the camera fields outlined

The stitched files are read through memory maps, so a slide of several
hundred megapixels per channel is cropped and decimated without loading it.
Colors are the application's own (mosaic.DISPLAY_COLOURS); the levels are
fixed percentiles of the whole slide, so every picture shows the slide the
same way.

The crops are fractions of the upright slide and default to the example
scan's sections; --section and --detail move them for another scan.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "docs" / "examples"

# Levels per channel: (low percentile, high percentile, weight in the merge).
# The weight keeps a channel that is bright everywhere from washing the
# merge out in its own color.
LEVELS = {"385": (20.0, 99.6, 0.95), "473": (20.0, 99.95, 0.55), "568": (20.0, 99.2, 1.0)}
DEFAULT_LEVELS = (20.0, 99.6, 1.0)

FONT = "Segoe UI"


def stitched(scan: Path) -> dict:
    import tifffile                                              # noqa: PLC0415
    maps = {}
    for path in sorted(scan.glob("stitched_ch*.tif")):
        name = path.stem.replace("stitched_ch", "")
        maps[name] = tifffile.memmap(str(path))
    return maps


def um_per_px(scan: Path) -> float:
    import tifffile                                              # noqa: PLC0415
    path = next(iter(sorted(scan.glob("stitched_ch*.tif"))))
    with tifffile.TiffFile(str(path)) as tf:
        meta = json.loads(tf.pages[0].description or "{}")
    return float(meta.get("fathomscan", {}).get("um_per_px", 1.0))


class Upright:
    """Crops of a stitched image turned a quarter clockwise, read lazily.

    The stitched files keep the stage's orientation; the example slide's
    sections lie on their side in it. Turning them for display changes
    nothing about the data.
    """

    def __init__(self, m, turn: bool):
        self.m, self.turn = m, turn
        h, w = m.shape
        self.shape = (w, h) if turn else (h, w)

    def crop(self, r0: int, r1: int, c0: int, c1: int, step: int = 1) -> np.ndarray:
        if not self.turn:
            return np.asarray(self.m[r0:r1:step, c0:c1:step], np.float32)
        h = self.m.shape[0]
        a = np.asarray(self.m[h - c1:h - c0:step, r0:r1:step], np.float32)
        return np.rot90(a, -1)


def channel_levels(images: dict) -> dict:
    out = {}
    for name, img in images.items():
        h, w = img.shape
        sample = img.crop(0, h, 0, w, 16)
        tissue = sample[sample > 0]
        lo_p, hi_p, weight = LEVELS.get(name, DEFAULT_LEVELS)
        out[name] = (float(np.percentile(tissue, lo_p)),
                     float(np.percentile(tissue, hi_p)), weight)
    return out


def colour_of(name: str, i: int):
    from fathomscan.mosaic import display_colour                # noqa: PLC0415
    return np.asarray(display_colour(name, i), np.float32) / 255.0


def merge(parts: dict, levels: dict, only=None) -> np.ndarray:
    rgb = None
    for i, (name, grey) in enumerate(parts.items()):
        if only is not None and name != only:
            continue
        lo, hi, weight = levels[name]
        v = np.clip((grey - lo) / max(hi - lo, 1.0), 0.0, 1.0)
        if only is None:
            v = v * weight
        part = v[..., None] * colour_of(name, i)
        rgb = part if rgb is None else rgb + part
    return (np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)


def region(images: dict, levels: dict, r0, r1, c0, c1, step=1, only=None):
    parts = {n: img.crop(r0, r1, c0, c1, step) for n, img in images.items()}
    return merge(parts, levels, only)


def to_qimage(rgb: np.ndarray):
    from PySide6.QtGui import QImage                             # noqa: PLC0415
    rgb = np.ascontiguousarray(rgb)
    h, w, _ = rgb.shape
    return QImage(rgb.tobytes(), w, h, 3 * w, QImage.Format_RGB888).copy()


def nice_length(um: float) -> float:
    """A round scale-bar length no longer than `um`."""
    for v in (10_000, 5_000, 2_000, 1_000, 500, 200, 100, 50, 20, 10):
        if v <= um:
            return float(v)
    return 10.0


def scale_bar(p, x_right: int, y_bottom: int, um_px: float, max_px: int) -> None:
    from PySide6.QtCore import QRect, Qt                         # noqa: PLC0415
    from PySide6.QtGui import QColor, QFont                      # noqa: PLC0415
    um = nice_length(max_px * um_px)
    px = int(round(um / um_px))
    label = f"{um / 1000:g} mm" if um >= 1000 else f"{um:g} µm"
    p.fillRect(QRect(x_right - px, y_bottom - 6, px, 6), QColor("#ffffff"))
    font = QFont(FONT, 11)
    font.setBold(True)
    p.setFont(font)
    p.setPen(QColor("#ffffff"))
    p.drawText(QRect(x_right - px - 40, y_bottom - 30, px + 40, 20),
               Qt.AlignRight | Qt.AlignBottom, label)


def label(p, x: int, y: int, text: str, size: int = 13, colour="#e6edf3") -> None:
    from PySide6.QtGui import QColor, QFont                      # noqa: PLC0415
    font = QFont(FONT, size)
    font.setBold(True)
    p.setFont(font)
    p.setPen(QColor(colour))
    p.drawText(x, y, text)


def save(img, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    img.save(str(path), "JPG", 90)
    print(f"  {path.relative_to(ROOT)}  {img.width()} x {img.height()}")
    return path


def field_lines(scan: Path, images: dict, turn: bool):
    """Where neighboring fields meet, in upright pixels: (rows, cols)."""
    acq = json.loads((scan / "acquisition.json").read_text(encoding="utf-8"))
    import tifffile                                              # noqa: PLC0415
    path = next(iter(sorted(scan.glob("stitched_ch*.tif"))))
    with tifffile.TiffFile(str(path)) as tf:
        meta = json.loads(tf.pages[0].description or "{}")["fathomscan"]
    x0, y0, x1, y1 = meta["stage_rect_um"]
    h, w = next(iter(images.values())).m.shape
    tiles = acq["grid"]["tiles"]
    xs = sorted({round(t["x_um"], 3) for t in tiles})
    ys = sorted({round(t["y_um"], 3) for t in tiles})
    flip_y = bool(acq["config"].get("invert_stitch_y", False))
    flip_x = bool(acq["config"].get("invert_stitch_x", False))
    cols = [(a + b) / 2 for a, b in zip(xs, xs[1:])]
    rows = [(a + b) / 2 for a, b in zip(ys, ys[1:])]
    col_px = [(x - x0) / (x1 - x0) * w for x in cols]
    row_px = [(y - y0) / (y1 - y0) * h for y in rows]
    if flip_x:
        col_px = [w - c for c in col_px]
    if flip_y:
        row_px = [h - r for r in row_px]
    if not turn:
        return row_px, col_px
    # A quarter turn clockwise: original columns become rows, and original
    # rows become columns counted from the other side.
    return col_px, [h - 1 - r for r in row_px]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("scan", help="a scan folder with stitched_ch*.tif")
    ap.add_argument("--no-turn", action="store_true",
                    help="keep the stage's orientation instead of turning a quarter")
    ap.add_argument("--section", default="0.370,0.489,0.489",
                    help="center x, center y, size - fractions of the upright slide")
    ap.add_argument("--detail", default="0.3715,0.425",
                    help="center x, center y of the full-resolution patch - fractions "
                         "of the slide")
    args = ap.parse_args()

    os.environ.setdefault("QT_QPA_PLATFORM", "windows")          # for the fonts
    from PySide6.QtCore import QPoint, QRect, Qt                 # noqa: PLC0415
    from PySide6.QtGui import (QColor, QGuiApplication, QImage,  # noqa: PLC0415
                               QPainter, QPen)
    app = QGuiApplication.instance() or QGuiApplication([])      # noqa: F841

    scan = Path(args.scan)
    turn = not args.no_turn
    images = {n: Upright(m, turn) for n, m in stitched(scan).items()}
    if not images:
        print(f"no stitched_ch*.tif in {scan}")
        return 1
    H, W = next(iter(images.values())).shape
    upp = um_per_px(scan)
    levels = channel_levels(images)
    print(f"  {len(images)} channels, {W} x {H} px at {upp:.3f} um/px")

    # ---------------------------------------------------------- the slide
    step = max(1, int(np.ceil(W / 2000)))
    slide = to_qimage(region(images, levels, 0, H, 0, W, step))
    p = QPainter(slide)
    p.setRenderHint(QPainter.Antialiasing, True)
    scale_bar(p, slide.width() - 24, slide.height() - 20, upp * step, 260)
    p.end()
    save(slide, "slide.jpg")

    # ------------------------------------------------ one section, a patch
    sx, sy, ss = (float(v) for v in args.section.split(","))
    size = int(ss * H)
    sc0, sr0 = int(sx * W) - size // 2, int(sy * H) - size // 2
    sc0, sr0 = max(0, min(W - size, sc0)), max(0, min(H - size, sr0))
    dx, dy = (float(v) for v in args.detail.split(",")[:2])

    # zoom.jpg: the section, and a patch of it pixel for pixel as saved
    panel = 700
    s_step = max(1, size // panel)
    section = to_qimage(region(images, levels, sr0, sr0 + size, sc0, sc0 + size, s_step))
    section = section.scaled(panel, panel, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    dwp, dhp = int(panel * 1.5), panel                   # native pixels, not scaled
    dc0 = int(dx * W) - dwp // 2
    dr0 = int(dy * H) - dhp // 2
    detail = to_qimage(region(images, levels, dr0, dr0 + dhp, dc0, dc0 + dwp, 1))
    gap = 60
    canvas = QImage(panel + gap + dwp, panel + 44, QImage.Format_RGB888)
    canvas.fill(QColor("#0b1118"))
    p = QPainter(canvas)
    p.setRenderHint(QPainter.Antialiasing, True)
    x2 = panel + gap
    p.drawImage(0, 0, section)
    p.drawImage(x2, 0, detail)
    k = section.height() / size
    box = QRect(int((dc0 - sc0) * k), int((dr0 - sr0) * k), int(dwp * k), int(dhp * k))
    pen = QPen(QColor("#fbbf24"), 2)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    p.drawRect(box)
    pen.setStyle(Qt.DashLine)
    p.setPen(pen)
    p.drawLine(box.topRight(), QPoint(x2, 0))
    p.drawLine(box.bottomRight(), QPoint(x2, panel - 1))
    p.setPen(QPen(QColor("#fbbf24"), 2))
    p.drawRect(QRect(x2, 0, dwp - 1, panel - 1))
    scale_bar(p, panel - 16, panel - 16, upp * size / section.height(), 220)
    scale_bar(p, x2 + dwp - 16, panel - 16, upp, 260)
    label(p, 0, panel + 30, "one section of the slide", 14)
    label(p, x2, panel + 30, f"the boxed patch, every pixel as saved ({upp:.2f} µm per pixel)", 14)
    p.end()
    save(canvas, "zoom.jpg")

    # channels.jpg: the section in each channel, then merged
    cell = 520
    c_step = max(1, size // cell)
    names = list(images)
    tiles = []
    for name in names + [None]:
        rgb = region(images, levels, sr0, sr0 + size, sc0, sc0 + size, c_step, only=name)
        tiles.append((name, to_qimage(rgb).scaled(cell, cell, Qt.KeepAspectRatio,
                                                  Qt.SmoothTransformation)))
    pad = 12
    canvas = QImage(len(tiles) * (cell + pad) - pad, cell + 44, QImage.Format_RGB888)
    canvas.fill(QColor("#0b1118"))
    p = QPainter(canvas)
    p.setRenderHint(QPainter.Antialiasing, True)
    for i, (name, im) in enumerate(tiles):
        x = i * (cell + pad)
        p.drawImage(x, 0, im)
        text = f"{name} nm" if name else "merged"
        colour = "#e6edf3"
        if name:
            r, g, b = (int(v * 255) for v in colour_of(name, names.index(name)))
            colour = QColor(r, g, b).lighter(115).name()
        label(p, x, cell + 30, text, 14, colour)
    scale_bar(p, canvas.width() - 16, cell - 16, upp * size / cell, 180)
    p.end()
    save(canvas, "channels.jpg")

    # fields.jpg: where the camera fields meet, drawn over the section
    if (scan / "acquisition.json").exists():
        f_cell = 900
        f_step = max(1, size // f_cell)
        img = to_qimage(region(images, levels, sr0, sr0 + size, sc0, sc0 + size, f_step))
        img = img.scaled(f_cell, f_cell, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        k3 = img.height() / size
        rows_px, cols_px = field_lines(scan, images, turn)
        p = QPainter(img)
        p.setRenderHint(QPainter.Antialiasing, True)
        pen = QPen(QColor(255, 255, 255, 200), 2, Qt.DashLine)
        p.setPen(pen)
        for r in rows_px:
            y = (r - sr0) * k3
            if 0 <= y <= img.height():
                p.drawLine(0, int(y), img.width(), int(y))
        for c in cols_px:
            x = (c - sc0) * k3
            if 0 <= x <= img.width():
                p.drawLine(int(x), 0, int(x), img.height())
        scale_bar(p, img.width() - 20, img.height() - 20, upp * size / img.height(), 220)
        p.end()
        save(img, "fields.jpg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
