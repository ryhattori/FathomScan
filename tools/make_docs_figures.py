"""Render the documentation's schematics from their vector sources.

    python tools/make_docs_figures.py            # every docs/figures/*.svg
    python tools/make_docs_figures.py scan focus # just these

Same reasoning as tools/make_banner.py: the README and the manual point at
the PNGs, because an SVG is drawn by whoever reads it, with whatever fonts they
happen to have, and the labels would land differently on every machine.
Rasterising here once fixes the type.

Drawn at 2x, so the figures stay sharp on a high-DPI display; GitHub scales
them down to the column width.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "docs" / "figures"
SCALE = 2


def render(svg: Path) -> Path | None:
    from PySide6.QtGui import QImage, QPainter                     # noqa: PLC0415
    from PySide6.QtSvg import QSvgRenderer                         # noqa: PLC0415

    renderer = QSvgRenderer(str(svg))
    if not renderer.isValid():
        print(f"  {svg.name} is not valid SVG - skipped")
        return None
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
    png = svg.with_suffix(".png")
    if not image.save(str(png), "PNG"):
        print(f"  could not write {png}")
        return None
    print(f"  {png.relative_to(ROOT)}  {image.width()} x {image.height()}")
    return png


def main(names: list[str]) -> int:
    from PySide6.QtGui import QGuiApplication                      # noqa: PLC0415

    app = QGuiApplication.instance() or QGuiApplication([])        # noqa: F841
    svgs = sorted(FIGURES.glob("*.svg"))
    if names:
        svgs = [s for s in svgs if s.stem in names]
    if not svgs:
        print(f"nothing to render in {FIGURES}")
        return 1
    failed = [s for s in svgs if render(s) is None]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
