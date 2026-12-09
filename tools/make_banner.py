"""Render the README banner from its vector source.

    python tools/make_banner.py

The README points at the PNG rather than the SVG on purpose: an SVG in a
README is rendered by whoever is reading it, with whatever fonts they happen
to have, so the wordmark would land differently on every machine. Rasterising
here once fixes the type.

Drawn at 2x and written at that size, so the banner stays sharp on a
high-DPI display; GitHub scales it down to the column width.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SVG = ROOT / "docs" / "banner.svg"
PNG = ROOT / "docs" / "banner.png"
SCALE = 2


def main() -> int:
    from PySide6.QtGui import QGuiApplication, QImage, QPainter    # noqa: PLC0415
    from PySide6.QtSvg import QSvgRenderer                         # noqa: PLC0415

    if not SVG.exists():
        print(f"no such file: {SVG}")
        return 1

    app = QGuiApplication.instance() or QGuiApplication([])        # noqa: F841
    renderer = QSvgRenderer(str(SVG))
    if not renderer.isValid():
        print(f"{SVG.name} is not valid SVG")
        return 1

    size = renderer.defaultSize()
    image = QImage(size.width() * SCALE, size.height() * SCALE,
                   QImage.Format_ARGB32)
    image.fill(0)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.Antialiasing, True)
    painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
    painter.setRenderHint(QPainter.TextAntialiasing, True)
    renderer.render(painter)
    painter.end()

    PNG.parent.mkdir(parents=True, exist_ok=True)
    if not image.save(str(PNG), "PNG"):
        print(f"could not write {PNG}")
        return 1
    print(f"wrote {PNG.relative_to(ROOT)}  {image.width()} x {image.height()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
