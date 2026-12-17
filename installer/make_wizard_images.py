"""The setup wizard's pictures, in the programs' dark look (as the update and install windows): the large one beside
the first and last pages, and the small one at the top right of the others, each at the sizes Windows' scaling asks
for (100, 125, 150, 200 %). Written to installer/wizard/ and named by depth.iss / fathomscan.iss; run again when the
mark changes (the same file is in both repositories):

    python installer/make_wizard_images.py
"""
from __future__ import annotations

import sys
import re
from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

HERE = Path(__file__).resolve().parent
OUT = HERE / "wizard"
#: per program (pyproject's name): the name shown, its mark, and a line on what it does
PROGRAMS = {
    "depth-registration": ("DEPTH", "depth_gui/assets/depth.svg", "Brain sections placed in the 3-D mouse brain atlas"),
    "fathomscan": ("FathomScan", "fathomscan/assets/fathomscan.svg", "Whole-slide fluorescence scanning"),
}
_project = re.search(r'(?m)^name\s*=\s*"([^"]+)"', (HERE.parent / "pyproject.toml").read_text(encoding="utf-8")).group(1)
NAME, _mark, TAGLINE = PROGRAMS[_project]
MARK = HERE.parent / _mark
BG = QColor(13, 17, 23)                     # the windows' background
TEXT = QColor(230, 237, 243)
DIM = QColor(139, 148, 158)
SCALES = (1.0, 1.25, 1.5, 2.0)


def large(scale: float) -> QImage:
    w, h = round(164 * scale), round(314 * scale)
    img = QImage(w, h, QImage.Format_RGB32)
    img.fill(BG)
    p = QPainter(img)
    p.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing | QPainter.SmoothPixmapTransform)
    side = 96 * scale
    QSvgRenderer(str(MARK)).render(p, QRectF((w - side) / 2, 70 * scale, side, side))
    f = QFont("Segoe UI", 1)
    f.setPixelSize(round(26 * scale))
    f.setBold(True)
    p.setFont(f)
    p.setPen(TEXT)
    while f.pixelSize() > 10 and p.fontMetrics().horizontalAdvance(NAME) > w - 16 * scale:   # a longer name: smaller
        f.setPixelSize(f.pixelSize() - 1)
        p.setFont(f)
    p.drawText(QRectF(0, 178 * scale, w, 36 * scale), Qt.AlignHCenter | Qt.AlignVCenter, NAME)
    f.setBold(False)
    f.setPixelSize(round(11 * scale))
    p.setFont(f)
    p.setPen(DIM)
    p.drawText(QRectF(12 * scale, 214 * scale, w - 24 * scale, 40 * scale), Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap,
               TAGLINE)
    p.end()
    return img


def small(scale: float) -> QImage:
    s = round(55 * scale)
    img = QImage(s, s, QImage.Format_RGB32)
    img.fill(BG)
    p = QPainter(img)
    p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
    pad = 4 * scale
    QSvgRenderer(str(MARK)).render(p, QRectF(pad, pad, s - 2 * pad, s - 2 * pad))
    p.end()
    return img


def main() -> int:
    app = QGuiApplication.instance() or QGuiApplication(sys.argv)  # noqa: F841 - fonts need it
    OUT.mkdir(exist_ok=True)
    for sc in SCALES:
        pct = round(sc * 100)
        large(sc).save(str(OUT / f"large-{pct}.bmp"))
        small(sc).save(str(OUT / f"small-{pct}.bmp"))
    print("written:", ", ".join(sorted(p.name for p in OUT.glob("*.bmp"))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
