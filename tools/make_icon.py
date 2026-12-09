"""Render the application mark to a multi-size Windows .ico.

    python tools/make_icon.py

Every size is rendered from the SVG separately rather than downscaled from
one big raster: a 16 px icon that was resampled from 256 px is mush, while
one drawn at 16 px keeps its edges on the pixel grid.

The .ico is packed here rather than left to Qt, which writes a single image
per file. Windows has read PNG-compressed icon entries since Vista, so each
size goes in as a PNG - smaller than the old BGRA-plus-mask form and with no
mask to get wrong.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Sizes Windows actually asks for: taskbar and tray at 16, small icons at 20
# and 24 on scaled displays, list views at 32 and 48, and 256 for the file
# explorer's extra-large view.
SIZES = (16, 20, 24, 32, 48, 64, 128, 256)


def render(svg: Path, size: int) -> bytes:
    """One PNG of the mark, drawn at `size` from the vector source."""
    from PySide6.QtCore import QBuffer, QByteArray                # noqa: PLC0415
    from PySide6.QtGui import QImage, QPainter                    # noqa: PLC0415
    from PySide6.QtSvg import QSvgRenderer                        # noqa: PLC0415

    image = QImage(size, size, QImage.Format_ARGB32)
    image.fill(0)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.Antialiasing, True)
    painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
    try:
        QSvgRenderer(str(svg)).render(painter)
    finally:
        painter.end()
    data = QByteArray()
    buffer = QBuffer(data)
    buffer.open(QBuffer.WriteOnly)
    image.save(buffer, "PNG")
    buffer.close()
    return bytes(data)


def pack_ico(pngs: dict) -> bytes:
    """A multi-size .ico from {size: png bytes}."""
    entries = sorted(pngs.items())
    header = struct.pack("<HHH", 0, 1, len(entries))      # reserved, type 1, count
    offset = len(header) + 16 * len(entries)
    directory, payload = b"", b""
    for size, png in entries:
        # 256 is written as 0 in the directory - one byte cannot hold it.
        byte = 0 if size >= 256 else size
        directory += struct.pack("<BBBBHHII", byte, byte, 0, 0, 1, 32,
                                 len(png), offset)
        payload += png
        offset += len(png)
    return header + directory + payload


def main() -> int:
    from PySide6.QtGui import QGuiApplication                     # noqa: PLC0415

    svg = ROOT / "fathomscan" / "assets" / "fathomscan.svg"
    if not svg.exists():
        print(f"no such file: {svg}")
        return 1
    # Qt needs an application object before it will paint.
    app = QGuiApplication.instance() or QGuiApplication([])
    pngs = {size: render(svg, size) for size in SIZES}
    ico = svg.with_name("fathomscan.ico")
    ico.write_bytes(pack_ico(pngs))
    png = svg.with_name("fathomscan-256.png")
    png.write_bytes(pngs[256])
    print(f"wrote {ico.name} ({len(ico.read_bytes()):,} bytes, "
          f"sizes {', '.join(str(s) for s in SIZES)})")
    print(f"wrote {png.name}")
    del app
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
