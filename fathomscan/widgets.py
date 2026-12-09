"""Reusable UI pieces: collapsible sections, status chips, and the app stylesheet."""

from __future__ import annotations

import logging
import math
import tempfile
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, Qt, QThread, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap, QPolygon, QTransform
from PySide6.QtGui import QValidator
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFrame, QGraphicsItem, QGraphicsScene, QGraphicsView,
    QHBoxLayout, QLabel, QProgressBar, QProgressDialog, QPushButton, QSizePolicy, QSlider, QToolButton,
    QVBoxLayout, QWidget,
)

# Dark theme. A microscope room is kept dim and the preview is mostly black, so
# a bright panel beside it is both fatiguing and a poor reference for judging an
# image. Accent and status colors are lifted from their light-theme values:
# saturated mid-tones that read well on white go muddy on a dark background.
ACCENT = "#4a9eff"
OK_COLOR = "#3fb950"
WARN_COLOR = "#d29922"
BAD_COLOR = "#f85149"

# RECONSTRUCTED 2026-08-26. A patch script of mine deleted this block and the
# stylesheet below it while removing an unrelated helper, and there was no
# backup, shadow copy or intact bytecode to restore from. The values were
# recovered by sampling a screenshot of the running application taken shortly
# before the loss, so the surfaces match what was on screen: section headers
# and the status bar #21262d, inputs and section bodies #1b1f24, the window
# #16191d, the preview #0b0d10, the log #0f1216. Anything that was NOT
# visible in that screenshot - hover and pressed states, the exact scrollbar
# metrics - is a best reconstruction and may differ in small ways from what
# was here before.
BG = "#16191d"          # window
SURFACE = "#21262d"     # section headers, table headers, the status bar
INPUT_BG = "#1b1f24"    # spin boxes, combos, section bodies
BORDER = "#30363d"
BORDER_HI = "#3d444d"
TEXT = "#e6edf3"
TEXT_DIM = "#8b949e"
TEXT_OFF = "#596270"    # disabled labels and buttons
PREVIEW_BG = "#0b0d10"  # behind the image
LOG_BG = "#0f1216"


log = logging.getLogger(__name__)


def _arrow_icons() -> tuple[str, str, str]:
    """Render the spin arrows and the checkbox tick, returning their paths.

    Qt stylesheets can only put an *image* in an arrow or indicator sub-control,
    so these are painted once at startup rather than shipped as assets.
    Requires a QApplication to exist, hence the lazy call from build_stylesheet.

    The filenames carry the theme, because these are cached on disk between
    runs: reusing the light theme's dark-gray arrows on a dark background would
    leave them invisible.
    """
    folder = Path(tempfile.gettempdir()) / "fathomscan-ui"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, points in (
        ("arrow_up_dark.png", [QPoint(0, 5), QPoint(8, 5), QPoint(4, 0)]),
        ("arrow_down_dark.png", [QPoint(0, 0), QPoint(8, 0), QPoint(4, 5)]),
    ):
        path = folder / name
        if not path.exists():
            pix = QPixmap(9, 6)
            pix.fill(Qt.transparent)
            painter = QPainter(pix)
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor("#adb6c0"))
            painter.drawPolygon(QPolygon(points))
            painter.end()
            pix.save(str(path))
        paths.append(path.as_posix())

    # The tick sits on the accent-colored indicator, so it is drawn dark.
    tick = folder / "tick_dark.png"
    if not tick.exists():
        pix = QPixmap(12, 12)
        pix.fill(Qt.transparent)
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.Antialiasing)
        pen = QPen(QColor("#0d1117"))
        pen.setWidth(2)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        painter.setPen(pen)
        painter.drawPolyline(QPolygon([QPoint(2, 6), QPoint(5, 9), QPoint(10, 3)]))
        painter.end()
        pix.save(str(tick))
    paths.append(tick.as_posix())
    return paths[0], paths[1], paths[2]


# RECONSTRUCTED with the block above - see the note there. Every object name
# and dynamic property the application actually sets is covered: readout,
# hint, summary, log, preview, illumBar, mosaicBar, sectionHeader,
# sectionBody, and the accent/danger button properties.
_QSS = """
QWidget {{ background: {BG}; color: {TEXT}; font-size: 12px; }}
QMainWindow, QDialog {{ background: {BG}; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: {BG}; }}

QLabel {{ background: transparent; color: {TEXT}; }}
QLabel:disabled {{ color: {TEXT_OFF}; }}
QLabel#readout {{
    background: {INPUT_BG}; border: 1px solid {BORDER}; border-radius: 5px;
    padding: 5px 8px; color: {TEXT_DIM}; font-family: Consolas, monospace;
}}
QLabel#hint {{ color: {TEXT_DIM}; font-size: 11px; }}
QLabel#summary {{
    background: {INPUT_BG}; border: 1px solid {BORDER}; border-radius: 6px;
    padding: 8px 10px; color: {TEXT_DIM};
}}

QPushButton {{
    background: {SURFACE}; border: 1px solid {BORDER_HI}; border-radius: 5px;
    padding: 6px 12px; color: {TEXT};
}}
QPushButton:hover:!disabled {{ background: #2b3138; border-color: {ACCENT}; }}
QPushButton:pressed {{ background: #171b20; }}
QPushButton:disabled {{ color: {TEXT_OFF}; background: #1b1f24; border-color: {BORDER}; }}
QPushButton[accent="true"] {{
    background: {ACCENT}; border: 1px solid {ACCENT}; color: #0d1117; font-weight: 600;
}}
QPushButton[accent="true"]:hover:!disabled {{ background: #5fb0ff; }}
QPushButton[accent="true"]:disabled {{ background: #26333f; border-color: {BORDER}; color: {TEXT_OFF}; }}
QPushButton[danger="true"] {{ color: {BAD_COLOR}; border-color: #5a2a2a; }}
QPushButton[danger="true"]:hover:!disabled {{ background: #33201f; border-color: {BAD_COLOR}; }}
QPushButton:checked {{ background: {ACCENT}; color: #0d1117; border-color: {ACCENT}; }}

QToolButton {{ background: transparent; border: none; color: {TEXT}; }}
QToolButton#sectionHeader {{
    background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 6px;
    padding: 8px 10px; font-weight: 600; text-align: left; color: {TEXT};
}}
QToolButton#sectionHeader:hover {{ border-color: {BORDER_HI}; }}
QFrame#sectionBody {{
    background: {INPUT_BG}; border: 1px solid {BORDER}; border-top: none;
    border-bottom-left-radius: 6px; border-bottom-right-radius: 6px;
    padding: 8px;
}}

QLineEdit, QPlainTextEdit, QTextEdit,
QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {INPUT_BG}; border: 1px solid {BORDER}; border-radius: 5px;
    padding: 4px 6px; color: {TEXT}; selection-background-color: {ACCENT};
    selection-color: #0d1117;
}}
QLineEdit:focus, QPlainTextEdit:focus, QSpinBox:focus,
QDoubleSpinBox:focus, QComboBox:focus {{ border-color: {ACCENT}; }}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled,
QComboBox:disabled {{ color: {TEXT_OFF}; background: #191d22; }}
QPlainTextEdit#log {{
    background: {LOG_BG}; border: 1px solid {BORDER}; border-radius: 6px;
    color: {TEXT_DIM}; font-family: Consolas, monospace; font-size: 11px;
}}

QSpinBox::up-button, QDoubleSpinBox::up-button {{
    subcontrol-origin: border; subcontrol-position: top right; width: 16px;
    border-left: 1px solid {BORDER}; border-top-right-radius: 5px;
    background: {SURFACE};
}}
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border; subcontrol-position: bottom right; width: 16px;
    border-left: 1px solid {BORDER}; border-bottom-right-radius: 5px;
    background: {SURFACE};
}}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{ background: #2b3138; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url({UP_ARROW}); }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url({DOWN_ARROW}); }}

QComboBox::drop-down {{
    subcontrol-origin: padding; subcontrol-position: center right; width: 18px;
    border-left: 1px solid {BORDER};
}}
QComboBox::down-arrow {{ image: url({DOWN_ARROW}); }}
QComboBox QAbstractItemView {{
    background: {INPUT_BG}; border: 1px solid {BORDER_HI};
    selection-background-color: {ACCENT}; selection-color: #0d1117;
    color: {TEXT}; outline: none;
}}

QCheckBox, QRadioButton {{ background: transparent; color: {TEXT}; spacing: 7px; }}
QCheckBox:disabled, QRadioButton:disabled {{ color: {TEXT_OFF}; }}
QCheckBox::indicator, QRadioButton::indicator {{
    width: 15px; height: 15px; border: 1px solid {BORDER_HI};
    border-radius: 3px; background: {INPUT_BG};
}}
QCheckBox::indicator:checked {{
    background: {ACCENT}; border-color: {ACCENT}; image: url({TICK});
}}
QCheckBox::indicator:disabled {{ border-color: {BORDER}; background: #191d22; }}

QGroupBox {{
    border: 1px solid {BORDER}; border-radius: 6px; margin-top: 10px;
    padding-top: 8px;
}}
QGroupBox::title {{ subcontrol-origin: margin; left: 9px; color: {TEXT_DIM}; }}

QTableWidget, QTableView {{
    background: {INPUT_BG}; alternate-background-color: #1e2329;
    gridline-color: {BORDER}; border: 1px solid {BORDER}; border-radius: 5px;
    selection-background-color: #2a3d52; selection-color: {TEXT};
}}
QHeaderView::section {{
    background: {SURFACE}; color: {TEXT_DIM}; border: none;
    border-right: 1px solid {BORDER}; border-bottom: 1px solid {BORDER};
    padding: 5px 6px; font-weight: 600;
}}
QTableWidget QLineEdit {{ border-radius: 3px; padding: 1px 3px; }}

QTabWidget::pane {{ border: 1px solid {BORDER}; border-radius: 6px; top: -1px; }}
QTabBar::tab {{
    background: {BG}; color: {TEXT_DIM}; border: 1px solid {BORDER};
    border-bottom: none; border-top-left-radius: 5px;
    border-top-right-radius: 5px; padding: 6px 14px; margin-right: 2px;
}}
QTabBar::tab:selected {{ background: {SURFACE}; color: {TEXT}; }}
QTabBar::tab:disabled {{ color: {TEXT_OFF}; }}

QWidget#illumBar, QWidget#mosaicBar {{
    background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 6px;
}}
QGraphicsView#preview, QGraphicsView {{
    background: {PREVIEW_BG}; border: 1px solid {BORDER}; border-radius: 6px;
}}

QProgressBar {{
    background: {INPUT_BG}; border: 1px solid {BORDER}; border-radius: 5px;
    height: 8px; text-align: center; color: {TEXT_DIM};
}}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 4px; }}
QProgressDialog {{ min-width: 380px; }}
QProgressDialog QProgressBar {{                  /* tall enough to show its percentage (the 8 px bar hid it) */
    min-height: 20px; max-height: 20px; color: {TEXT}; font-weight: 600;
}}

QSlider::groove:horizontal {{
    height: 4px; background: {BORDER}; border-radius: 2px;
}}
QSlider::handle:horizontal {{
    width: 12px; margin: -5px 0; background: {TEXT_DIM};
    border: 1px solid {BORDER_HI}; border-radius: 6px;
}}
QSlider::handle:horizontal:hover {{ background: {TEXT}; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}

QScrollBar:vertical {{ background: {BG}; width: 11px; margin: 0; }}
QScrollBar:horizontal {{ background: {BG}; height: 11px; margin: 0; }}
QScrollBar::handle:vertical, QScrollBar::handle:horizontal {{
    background: #39414a; border-radius: 5px; min-height: 28px; min-width: 28px;
}}
QScrollBar::handle:hover {{ background: #4a535e; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

QStatusBar {{ background: {SURFACE}; color: {TEXT_DIM}; }}
QStatusBar::item {{ border: none; }}
QMenuBar {{ background: {SURFACE}; color: {TEXT}; }}
QMenuBar::item:selected {{ background: {ACCENT}; color: #0d1117; }}
QToolButton#manualButton {{
    background: transparent; border: 1px solid {BORDER_HI}; border-radius: 4px;
    padding: 1px 10px; margin: 2px 6px; color: {TEXT};
}}
QToolButton#manualButton:hover {{ background: {ACCENT}; border-color: {ACCENT}; color: #0d1117; }}
QPushButton#updatesButton {{
    background: transparent; border: 1px solid {BORDER_HI}; border-radius: 4px;
    padding: 1px 10px; margin: 2px 0px 2px 6px; color: {TEXT}; min-height: 0px;
}}
QPushButton#updatesButton:hover {{ background: {ACCENT}; border-color: {ACCENT}; color: #0d1117; }}
QPushButton#updatesButton[news="true"] {{ font-weight: bold; border-color: {ACCENT}; color: {ACCENT}; }}
QPushButton#updatesButton[news="true"]:hover {{ color: #0d1117; }}
QMenu {{ background: {INPUT_BG}; border: 1px solid {BORDER_HI}; color: {TEXT}; }}
QMenu::item:selected {{ background: {ACCENT}; color: #0d1117; }}
QToolTip {{
    background: {SURFACE}; color: {TEXT}; border: 1px solid {BORDER_HI};
    padding: 5px;
}}
QSplitter::handle {{ background: {BORDER}; width: 3px; }}
QSplitter::handle:hover {{ background: {ACCENT}; }}

/* Message boxes and file dialogs are separate top-level windows. A
   stylesheet set on the main window never reaches them, and even applied
   application-wide nothing paints their background unless the rules name
   them - so an unnamed dialog opens bright white in a dim microscope room. */
QMessageBox, QFileDialog, QInputDialog, QProgressDialog {{
    background: {BG}; color: {TEXT};
}}
QMessageBox QLabel, QInputDialog QLabel, QProgressDialog QLabel {{
    background: transparent; color: {TEXT};
}}
QFileDialog QListView, QFileDialog QTreeView {{
    background: {INPUT_BG}; color: {TEXT}; border: 1px solid {BORDER};
    selection-background-color: {ACCENT}; selection-color: #0d1117;
}}
QFileDialog QLabel, QFileDialog QComboBox, QFileDialog QLineEdit {{
    color: {TEXT};
}}
QFileDialog QToolButton {{
    background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 4px;
    padding: 3px 6px;
}}
"""


def build_stylesheet() -> str:
    """The application stylesheet. Call after QApplication exists."""
    up, down, tick = _arrow_icons()
    return _QSS.format(
        ACCENT=ACCENT, BAD_COLOR=BAD_COLOR, BG=BG, SURFACE=SURFACE,
        INPUT_BG=INPUT_BG, BORDER=BORDER, BORDER_HI=BORDER_HI, TEXT=TEXT,
        TEXT_DIM=TEXT_DIM, TEXT_OFF=TEXT_OFF, LOG_BG=LOG_BG,
        PREVIEW_BG=PREVIEW_BG,
        UP_ARROW=up, DOWN_ARROW=down, TICK=tick,
    )


def wavelength_to_rgb(nm: float) -> tuple[int, int, int]:
    """Approximate visible color of a wavelength (Bruton's piecewise fit).

    The usual intensity roll-off at the spectrum edges is deliberately NOT
    applied: it would render 385 nm as near-black, and this is used to color a
    button, where the point is to be recognisable rather than photometric.
    Wavelengths below 380 nm are clamped to violet.
    """
    w = max(380.0, min(780.0, float(nm)))
    if w < 440:
        r, g, b = -(w - 440) / 60.0, 0.0, 1.0
    elif w < 490:
        r, g, b = 0.0, (w - 440) / 50.0, 1.0
    elif w < 510:
        r, g, b = 0.0, 1.0, -(w - 510) / 20.0
    elif w < 580:
        r, g, b = (w - 510) / 70.0, 1.0, 0.0
    elif w < 645:
        r, g, b = 1.0, -(w - 645) / 65.0, 0.0
    else:
        r, g, b = 1.0, 0.0, 0.0
    # Bruton's fit turns the near-UV end magenta; pulling red back renders a
    # 385 nm lamp as the violet people actually associate with UV.
    if w < 420:
        r *= 0.55
    gamma = 0.85
    return tuple(int(round(255 * (max(0.0, c) ** gamma))) for c in (r, g, b))


def led_button_qss(nm: Optional[float]) -> str:
    """Style for a latching LED button: plain when off, the lamp's own color when on."""
    if nm is None:
        return ""
    r, g, b = wavelength_to_rgb(nm)
    colour = f"rgb({r},{g},{b})"
    darker = f"rgb({int(r * 0.82)},{int(g * 0.82)},{int(b * 0.82)})"

    # Perceived luminance decides whether the label reads better black or white.
    luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
    text = "#101318" if luminance > 0.6 else "#ffffff"

    # When the button is OFF the wavelength color is the text on a dark panel,
    # so a deep lamp color like 385 nm has to be LIFTED to stay legible - the
    # opposite of what the light theme needed.
    lift = 1.0 if luminance >= 0.45 else min(2.6, 0.45 / max(luminance, 0.05))
    label = f"rgb({min(255, int(r * lift))},{min(255, int(g * lift))}," \
            f"{min(255, int(b * lift))})"
    return f"""
QPushButton {{
    background: {SURFACE}; border: 1px solid {BORDER_HI}; border-radius: 5px;
    padding: 5px 10px; font-weight: 600; color: {label};
}}
QPushButton:hover:!checked:!disabled {{ border-color: {colour}; background: #2b3138; }}
QPushButton:disabled {{ color: {TEXT_OFF}; background: #1b1f24; border-color: {BORDER}; }}
QPushButton:checked {{
    background: {colour}; border: 2px solid {darker}; color: {text}; font-weight: 700;
}}
"""


class StatusChip(QLabel):
    """Small colored pill showing the state of one subsystem."""

    def __init__(self, label: str) -> None:
        super().__init__()
        self._label = label
        self.setAlignment(Qt.AlignCenter)
        self.set_state(False, "not connected")

    def set_state(self, ok: bool, detail: str = "", warn: bool = False) -> None:
        colour = OK_COLOR if ok else (WARN_COLOR if warn else TEXT_DIM)
        # A tinted dark fill rather than a pale one: on this background a light
        # pill glows brighter than anything else on screen.
        bg = "#132b1c" if ok else ("#2e2410" if warn else "#232830")
        self.setText(f"  {self._label}: {detail}  ")
        self.setStyleSheet(
            f"background:{bg}; color:{colour}; border:1px solid {colour}; "
            f"border-radius:9px; padding:2px 6px; font-weight:600; font-size:11px;"
        )


class RangeSlider(QWidget):
    """One track, two handles: the black and white points of a channel.

    Two separate sliders made the pair read as unrelated numbers, and a black
    point could be dragged above the white one and silently corrected. Here
    the handles ride the same track, cannot cross, and the span between them
    is filled in the channel's own color so the display window is visible
    at a glance. Values are integers in [0, maximum]; drag a handle, or click
    the track to move the nearer one.
    """

    valuesChanged = Signal(int, int)       # low, high

    HANDLE_W = 10
    TRACK_H = 4

    def __init__(self, maximum: int = 1000, colour: tuple[int, int, int] = (74, 158, 255)) -> None:
        super().__init__()
        self._max = max(1, int(maximum))
        self._lo, self._hi = 0, self._max
        self._colour = colour
        self._drag = None                  # "lo" | "hi" | None
        self.setMinimumHeight(22)
        self.setMinimumWidth(80)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setCursor(Qt.PointingHandCursor)

    # -- values

    def values(self) -> tuple[int, int]:
        return self._lo, self._hi

    def setValues(self, lo: int, hi: int) -> None:
        lo = int(min(max(lo, 0), self._max))
        hi = int(min(max(hi, 0), self._max))
        if hi < lo:
            lo, hi = hi, lo
        if (lo, hi) == (self._lo, self._hi):
            return
        self._lo, self._hi = lo, hi
        self.update()
        self.valuesChanged.emit(self._lo, self._hi)

    def setColour(self, colour: tuple[int, int, int]) -> None:
        self._colour = colour
        self.update()

    # -- geometry

    def _track(self) -> tuple[int, int]:
        pad = self.HANDLE_W // 2 + 2
        return pad, max(pad + 1, self.width() - pad)

    def _x_of(self, value: int) -> int:
        x0, x1 = self._track()
        return int(round(x0 + (x1 - x0) * value / self._max))

    def _value_at(self, x: float) -> int:
        x0, x1 = self._track()
        return int(round(min(max((x - x0) / (x1 - x0), 0.0), 1.0) * self._max))

    # -- painting

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        x0, x1 = self._track()
        cy = self.height() // 2
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(BORDER_HI))
        p.drawRoundedRect(x0, cy - self.TRACK_H // 2, x1 - x0, self.TRACK_H, 2, 2)
        r, g, b = self._colour
        p.setBrush(QColor(r, g, b, 190))
        lx, hx = self._x_of(self._lo), self._x_of(self._hi)
        p.drawRoundedRect(lx, cy - self.TRACK_H // 2, max(2, hx - lx), self.TRACK_H, 2, 2)
        for x, active in ((lx, self._drag == "lo"), (hx, self._drag == "hi")):
            p.setBrush(QColor(ACCENT if active else TEXT))
            p.setPen(QPen(QColor(BG), 1))
            p.drawRoundedRect(x - self.HANDLE_W // 2, cy - 8, self.HANDLE_W, 16, 3, 3)
        p.end()

    # -- interaction

    def _nearest(self, x: float) -> str:
        return "lo" if abs(x - self._x_of(self._lo)) <= abs(x - self._x_of(self._hi)) else "hi"

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.LeftButton:
            return
        self._drag = self._nearest(event.position().x())
        self._move_to(event.position().x())
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self._drag is None:
            return
        self._move_to(event.position().x())
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        self._drag = None
        self.update()
        event.accept()

    def _move_to(self, x: float) -> None:
        v = self._value_at(x)
        if self._drag == "lo":
            self.setValues(min(v, self._hi - 1), self._hi)
        else:
            self.setValues(self._lo, max(v, self._lo + 1))


def scale_bar_length(um_per_screen_px: float, target_px: float = 160.0,
                     min_px: float = 70.0) -> tuple[float, str, float]:
    """Pick a round bar length for the current zoom.

    Returns (length_um, label, length_px). The length is 1, 2 or 5 times a
    power of ten so the number reads at a glance, and the unit follows the
    zoom: nanometres deep in, millimeters out at whole-slide.
    """
    if not (um_per_screen_px > 0) or um_per_screen_px != um_per_screen_px:
        return (0.0, "", 0.0)
    want_um = target_px * um_per_screen_px
    exp = math.floor(math.log10(want_um))
    for mant in (1.0, 2.0, 5.0, 10.0):
        length = mant * (10.0 ** exp)
        if length / um_per_screen_px >= min_px:
            break
    px = length / um_per_screen_px
    if length >= 1000.0:
        value, unit = length / 1000.0, "mm"
    elif length >= 1.0:
        value, unit = length, "\u00b5m"
    else:
        value, unit = length * 1000.0, "nm"
    text = f"{value:.0f} {unit}" if abs(value - round(value)) < 0.05 else f"{value:g} {unit}"
    return (length, text, px)


def outline_path(labels, sx: float = 1.0, sy: float = 1.0, ox: float = 0.0, oy: float = 0.0,
                 skip: Optional[tuple] = None) -> QPainterPath:
    """The borders between differently labeled pixels of `labels` (rows x cols) as one path along the pixels'
    edges - pixel (r, c) spans x c..c+1, y r..r+1 - scaled by (sx, sy) and moved by (ox, oy). `skip`: (x0, y0, x1,
    y1) in the labels' own pixels, a rectangle whose borders are left out (a sharper picture shows its own there).
    Straight runs are one line each."""
    import numpy as np                                          # noqa: PLC0415
    lab = np.asarray(labels)
    path = QPainterPath()
    if lab.ndim != 2 or lab.shape[0] < 1 or lab.shape[1] < 1:
        return path
    h, w = lab.shape
    v = lab[:, 1:] != lab[:, :-1]                               # (h, w-1): a border at x = c + 1, rows r..r+1
    hz = lab[1:, :] != lab[:-1, :]                              # (h-1, w): a border at y = r + 1, columns c..c+1
    if skip is not None:
        x0, y0, x1, y1 = (int(round(t)) for t in skip)
        v[max(0, y0):max(0, y1), max(0, x0 - 1):max(0, x1)] = False
        hz[max(0, y0 - 1):max(0, y1), max(0, x0):max(0, x1)] = False

    def runs(m):                                                # each row's runs of True: (row, start, stop)
        if m.size == 0:
            return np.zeros(0, int), np.zeros(0, int), np.zeros(0, int)
        p = np.zeros((m.shape[0], m.shape[1] + 2), np.int8)
        p[:, 1:-1] = m
        d = np.diff(p, axis=1)
        rs, cs = np.nonzero(d == 1)
        _re, ce = np.nonzero(d == -1)
        return rs, cs, ce
    # vertical borders: runs along each column of v (rows in a column = runs of v.T's rows)
    cols, r0s, r1s = runs(v.T)
    for c, a, b in zip(cols.tolist(), r0s.tolist(), r1s.tolist()):
        x = ox + (c + 1) * sx
        path.moveTo(x, oy + a * sy)
        path.lineTo(x, oy + b * sy)
    rows, c0s, c1s = runs(hz)
    for r, a, b in zip(rows.tolist(), c0s.tolist(), c1s.tolist()):
        y = oy + (r + 1) * sy
        path.moveTo(ox + a * sx, y)
        path.lineTo(ox + b * sx, y)
    return path


class ImageView(QGraphicsView):
    """The image pane: scroll to zoom, drag to pan, double-click to fit.

    A plain QLabel cannot zoom without rescaling the pixmap by hand on every
    wheel event and reimplementing panning. A graphics view already has the
    transform, the scrollbars and the anchoring, so the wheel handler only has
    to pick a scale factor.

    New images keep whatever zoom is in force, so watching a mosaic fill in
    while zoomed on one corner is not interrupted every time a tile lands.
    """

    MIN_SCALE = 0.02
    MAX_SCALE = 60.0

    # Emitted with (x0, y0, x1, y1) in image pixels once a rectangle is drawn.
    region_drawn = Signal(float, float, float, float)
    # Emitted after the visible area changes - zoom, pan or resize - so the
    # window can fetch real resolution for whatever is now on screen.
    view_changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("preview")
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._item = self._scene.addPixmap(QPixmap())
        # the atlas's outlines as vector lines over the picture (set_outlines): one screen pixel or thinner at any
        # zoom - drawn into the picture they were a picture pixel wide, magnified with it
        self._outline = self._scene.addPath(QPainterPath())
        self._outline.setZValue(2)
        self._outline_detail = self._scene.addPath(QPainterPath())
        self._outline_detail.setZValue(3)
        self._outline_labels = None
        self._outline_skip = None
        self._points = self._scene.addPath(QPainterPath())       # set_points: cells, as dots
        self._points.setZValue(4)
        self.set_outline_style((255, 215, 0), 1.0, 1.0)
        self._placeholder = self._scene.addText("")
        self._placeholder.setDefaultTextColor(QColor(TEXT_DIM))
        self._fitted = False

        self._drawing = False
        self._origin = None
        self._rubber = None
        self._boxes: list = []
        self._detail = None
        # Micrometers per image pixel, for the scale bar. None hides it: an
        # unlabeled bar, or one left over from a different subject, is worse
        # than none.
        self._um_per_px: Optional[float] = None

        # Deliberately NOT an OpenGL viewport. One was tried, to hand the
        # transform to the GPU: with QOpenGLWidget behind a QGraphicsView this
        # driver leaves the previous frame in the buffer, so scrolling smeared
        # copies of the image across the window that never cleared, and
        # FullViewportUpdate did not cure it. The GPU was never buying much
        # here anyway - fetching detail is disk-bound, not fill-bound - so the
        # feature goes rather than the correctness.
        self._accelerated = False

        # Belt and braces against the same class of artefact: repaint the whole
        # viewport rather than trusting the dirty rectangles, since this view
        # moves a large pixmap and an overlay together.
        self.setViewportUpdateMode(QGraphicsView.FullViewportUpdate)

        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setFrameShape(QFrame.NoFrame)
        # Small enough to fit a modest screen. 640 x 460 made the whole
        # window unable to shrink below 1877 x 826, so on a 1280 x 752
        # Remote Desktop session it could not maximise and hung off the
        # edges (2026-08-24). The view scales what it draws, so a smaller
        # floor costs nothing but a smaller picture.
        self.setMinimumSize(240, 180)

    # -- content

    def setText(self, text: str) -> None:
        """Message shown when there is no image, matching QLabel's API."""
        self._item.setPixmap(QPixmap())
        self._placeholder.setPlainText(text)
        self._placeholder.setVisible(True)
        self._fitted = False

    def pixmap(self) -> QPixmap:
        return self._item.pixmap()

    def setPixmap(self, pixmap: QPixmap) -> None:
        """Show an image. The first one is fitted; later ones keep the zoom."""
        had = not self._item.pixmap().isNull()
        same_size = had and self._item.pixmap().size() == pixmap.size()
        self._item.setPixmap(pixmap)
        self._placeholder.setVisible(False)
        self._scene.setSceneRect(self._item.boundingRect())
        # A different image size means a different subject - a mosaic replacing
        # the camera preview, say - so the old zoom would be meaningless.
        if not self._fitted or not same_size:
            self.fit()

    def fit(self) -> None:
        if self._item.pixmap().isNull():
            return
        # Twice: the first pass can add or remove a scrollbar, which changes the
        # viewport it just fitted to. The second converges on the real size.
        self.fitInView(self._item, Qt.KeepAspectRatio)
        self.fitInView(self._item, Qt.KeepAspectRatio)
        self._fitted = True
        self.view_changed.emit()

    def scale_factor(self) -> float:
        return float(self.transform().m11())

    def set_um_per_px(self, um_per_px: Optional[float]) -> None:
        """Tell the view what one image pixel is worth, or None for unknown."""
        value = None
        if um_per_px is not None and um_per_px > 0 and um_per_px == um_per_px:
            value = float(um_per_px)
        if value != self._um_per_px:
            self._um_per_px = value
            self.viewport().update()

    def um_per_px(self) -> Optional[float]:
        return self._um_per_px

    def _draw_scale_bar(self, painter: QPainter, k: float = 1.0) -> None:
        """A bar in the corner, in viewport pixels so zoom cannot move it (`k` times larger in every way, on a
        picture k times the viewport's size: render_image)."""
        if self._um_per_px is None or self._item.pixmap().isNull():
            return
        scale = self.scale_factor()
        if scale <= 0:
            return
        length_um, text, bar_px = scale_bar_length(self._um_per_px / scale)
        if bar_px <= 0 or bar_px > self.viewport().width() * 0.6:
            return
        painter.save()
        painter.resetTransform()
        painter.setRenderHint(QPainter.Antialiasing, k != 1.0)
        if k != 1.0:
            f = painter.font()
            f.setPointSizeF(max(1.0, f.pointSizeF()) * k)
            painter.setFont(f)
            bar_px *= k
        margin, thick = 14 * k, 5 * k
        vp = self.viewport().rect()
        if k != 1.0:
            vp = QRect(0, 0, int(round(vp.width() * k)), int(round(vp.height() * k)))
        x1 = vp.right() - margin
        x0 = x1 - int(round(bar_px))
        y = vp.bottom() - margin - thick
        metrics = painter.fontMetrics()
        tw = metrics.horizontalAdvance(text)
        th = metrics.height()
        box = QRectF(min(x0, x1 - tw) - 8, y - th - 6, max(bar_px, tw) + 16, th + thick + 12)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(0, 0, 0, 140))          # legible over any image
        painter.drawRoundedRect(box, 4, 4)
        painter.setBrush(QColor(255, 255, 255))
        painter.drawRect(QRectF(x0, y, bar_px, thick))
        painter.setPen(QColor(255, 255, 255))
        painter.drawText(QPointF(x1 - tw, y - 4), text)
        painter.restore()

    def render_image(self, k: float = 4.0) -> QImage:
        """The view as it is shown - what is on screen, at its zoom and position, with everything drawn over the
        picture (outlines, names, points, the scale bar) - drawn again k times larger: lines, dots and text k times
        bigger with it, the picture itself drawn from its own pixels, not from the screen's."""
        vp = self.viewport().rect()
        k = float(k) * float(self.devicePixelRatioF())                # k times what the screen shows, in its pixels
        img = QImage(max(1, int(round(vp.width() * k))), max(1, int(round(vp.height() * k))),
                     QImage.Format_ARGB32_Premultiplied)
        img.fill(self.backgroundBrush().color() if self.backgroundBrush().style() != Qt.NoBrush else QColor(0, 0, 0))
        kept = []
        for it in self.scene().items():                         # cosmetic lines k times wider, no screen caches
            if hasattr(it, "pen"):
                pen = it.pen()
                if pen.isCosmetic():
                    wide = QPen(pen)
                    wide.setWidthF(max(pen.widthF(), 1.0) * k)
                    kept.append((it, "pen", pen))
                    it.setPen(wide)
            if it.cacheMode() != QGraphicsItem.NoCache:
                kept.append((it, "cache", it.cacheMode()))
                it.setCacheMode(QGraphicsItem.NoCache)
            if it.flags() & QGraphicsItem.ItemIgnoresTransformations:  # names and side letters: k times larger,
                kept.append((it, "transform", it.transform()))          # their offsets from their spots with them
                it.setTransform(it.transform() * QTransform.fromScale(k, k))
        p = QPainter(img)
        try:
            p.setRenderHint(QPainter.Antialiasing, True)
            p.setRenderHint(QPainter.SmoothPixmapTransform, True)
            p.setRenderHint(QPainter.TextAntialiasing, True)
            self.render(p, QRectF(img.rect()), vp)
            self._draw_scale_bar(p, k)
        finally:
            p.end()
            for it, what, old in kept:
                if what == "pen":
                    it.setPen(old)
                elif what == "transform":
                    it.setTransform(old)
                else:
                    it.setCacheMode(old)
        return img

    def visible_rect(self) -> QRectF:
        """The part of the image on screen, in image pixels."""
        return self.mapToScene(self.viewport().rect()).boundingRect()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self.viewport())
        try:
            self._draw_scale_bar(painter)
        finally:
            painter.end()

    def set_detail(self, pixmap: QPixmap, rect: QRectF) -> None:
        """Lay a full-resolution raster over the region it covers.

        Drawn above the thumbnail rather than replacing it, so the surrounding
        context stays visible and a failed or slow fetch degrades to the
        overview instead of to nothing.
        """
        if self._detail is None:
            self._detail = self._scene.addPixmap(pixmap)
            self._detail.setZValue(1)
        else:
            self._detail.setPixmap(pixmap)
        self._detail.setPos(rect.topLeft())
        w = pixmap.width() or 1
        h = pixmap.height() or 1
        self._detail.setTransform(
            QTransform().scale(rect.width() / w, rect.height() / h))
        self._detail.setVisible(True)

    def clear_detail(self) -> None:
        if self._detail is not None:
            self._detail.setVisible(False)
        self._outline_detail.setVisible(False)
        if self._outline_skip is not None:              # the coarse outlines again where the detail was
            self._outline_skip = None
            if self._outline_labels is not None:
                self._outline.setPath(outline_path(self._outline_labels))

    def set_points(self, xs, ys, rgb=(60, 230, 90), size_px: float = 3.0) -> None:
        """Dots at picture positions (xs, ys; None: none), `size_px` screen pixels across at any zoom."""
        if xs is None or not len(xs):
            self._points.setVisible(False)
            return
        path = QPainterPath()
        for x, y in zip(list(map(float, xs)), list(map(float, ys))):
            path.moveTo(x, y)
            path.lineTo(x + 1e-3, y)
        col = QColor(int(rgb[0]), int(rgb[1]), int(rgb[2]))
        col.setAlphaF(0.8)
        pen = QPen(col, float(size_px))
        pen.setCosmetic(True)
        pen.setCapStyle(Qt.RoundCap)
        self._points.setPen(pen)
        self._points.setPath(path)
        self._points.setVisible(True)

    def set_outline_style(self, rgb, opacity: float, width_px: float) -> None:
        """The outlines' color (r, g, b 0-255), opacity (0-1) and width in screen pixels (may be below 1)."""
        c = QColor(int(rgb[0]), int(rgb[1]), int(rgb[2]))
        c.setAlphaF(max(0.0, min(1.0, float(opacity))))
        pen = QPen(c, max(0.05, float(width_px)))
        pen.setCosmetic(True)
        pen.setCapStyle(Qt.FlatCap)
        for it in (self._outline, self._outline_detail):
            it.setPen(pen)
        self.setRenderHint(QPainter.Antialiasing, True)

    def set_outlines(self, labels) -> None:
        """Draw the outlines of `labels` (the picture's own pixels; None: none)."""
        self._outline_labels = labels
        self._outline_skip = None
        if labels is None:
            self._outline.setVisible(False)
            self._outline_detail.setVisible(False)
            return
        self._outline.setPath(outline_path(labels))
        self._outline.setVisible(True)

    def set_detail_outlines(self, labels, rect: QRectF) -> None:
        """The outlines of a sharper picture laid over `rect` (set_detail): its labels' own, there, in place of the
        coarse ones (None: the coarse ones everywhere)."""
        if labels is None or self._outline_labels is None:
            self._outline_detail.setVisible(False)
            return
        h, w = labels.shape[:2]
        self._outline_detail.setPath(outline_path(labels, rect.width() / max(w, 1), rect.height() / max(h, 1),
                                                  rect.left(), rect.top()))
        self._outline_detail.setVisible(True)
        skip = (rect.left(), rect.top(), rect.right(), rect.bottom())
        if skip != self._outline_skip:
            self._outline_skip = skip
            self._outline.setPath(outline_path(self._outline_labels, skip=skip))

    def has_detail(self) -> bool:
        return self._detail is not None and self._detail.isVisible()

    # -- interaction

    def zoom_by(self, factor: float) -> None:
        target = self.scale_factor() * factor
        if target < self.MIN_SCALE:
            factor = self.MIN_SCALE / self.scale_factor()
        elif target > self.MAX_SCALE:
            factor = self.MAX_SCALE / self.scale_factor()
        if abs(factor - 1.0) > 1e-9:
            self.scale(factor, factor)
            self.view_changed.emit()

    def scrollContentsBy(self, dx: int, dy: int) -> None:
        super().scrollContentsBy(dx, dy)
        self.view_changed.emit()

    def wheelEvent(self, event) -> None:
        if self._item.pixmap().isNull():
            return
        delta = event.angleDelta().y()
        if not delta:
            return
        self.zoom_by(1.0015 ** delta)     # smooth on trackpads, brisk on wheels
        event.accept()

    def mouseDoubleClickEvent(self, event) -> None:
        if self._drawing:
            return                        # a stray double-click must not refit
        self.fit()
        event.accept()

    # -- drawing regions

    def start_region(self) -> None:
        """Arm the next drag to draw a rectangle instead of panning."""
        self._drawing = True
        self._origin = None
        self.setDragMode(QGraphicsView.NoDrag)
        self.setCursor(Qt.CrossCursor)

    def cancel_region(self) -> None:
        self._drawing = False
        self._origin = None
        if self._rubber is not None:
            self._scene.removeItem(self._rubber)
            self._rubber = None
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.unsetCursor()

    def is_drawing(self) -> bool:
        return self._drawing

    def show_regions(self, rects: list, labels: Optional[list] = None) -> None:
        """Draw the accepted regions, replacing whatever was shown before.

        `rects` are (x0, y0, x1, y1) in image pixels.
        """
        for item in self._boxes:
            self._scene.removeItem(item)
        self._boxes = []
        for i, (x0, y0, x1, y1) in enumerate(rects):
            box = self._scene.addRect(QRectF(QPointF(x0, y0), QPointF(x1, y1)),
                                      QPen(QColor(ACCENT), 0))
            box.setPen(self._region_pen())
            self._boxes.append(box)
            if labels and i < len(labels):
                text = self._scene.addText(labels[i])
                text.setDefaultTextColor(QColor(ACCENT))
                text.setPos(min(x0, x1), min(y0, y1))
                self._boxes.append(text)

    @staticmethod
    def _region_pen() -> QPen:
        pen = QPen(QColor(ACCENT))
        # Zero width means one screen pixel whatever the zoom, so a region
        # outline stays legible when zoomed right out.
        pen.setWidth(0)
        pen.setCosmetic(True)
        return pen

    def mousePressEvent(self, event) -> None:
        if self._drawing and event.button() == Qt.LeftButton:
            self._origin = self.mapToScene(event.position().toPoint())
            if self._rubber is not None:
                self._scene.removeItem(self._rubber)
            self._rubber = self._scene.addRect(QRectF(self._origin, self._origin),
                                               self._region_pen())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drawing and self._origin is not None and self._rubber is not None:
            here = self.mapToScene(event.position().toPoint())
            self._rubber.setRect(QRectF(self._origin, here).normalized())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._drawing and self._origin is not None and event.button() == Qt.LeftButton:
            end = self.mapToScene(event.position().toPoint())
            start, self._origin = self._origin, None
            self._drawing = False
            if self._rubber is not None:
                self._scene.removeItem(self._rubber)
                self._rubber = None
            self.setDragMode(QGraphicsView.ScrollHandDrag)
            self.unsetCursor()
            self.region_drawn.emit(start.x(), start.y(), end.x(), end.y())
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        # Only re-fit while untouched; once zoomed, the view is the user's.
        fit = self._fit_scale()
        if self._fitted and abs(self.scale_factor() - fit) < fit * 0.02:
            self.fit()

    def _fit_scale(self) -> float:
        rect = self._item.boundingRect()
        if rect.isEmpty():
            return self.scale_factor()
        return min(self.viewport().width() / rect.width(),
                   self.viewport().height() / rect.height())


class MsSpinBox(QDoubleSpinBox):
    """An exposure box that reads and takes MILLISECONDS but holds
    MICROSECONDS.

    Every exposure in the app is stored, saved and passed as exposure_us;
    only people read milliseconds - "15 ms", not "15000.00 us", where a
    slip of a factor of 1000 is one extra or missing zero (2026-09-30). So
    value()/setValue()/ranges/steps stay in microseconds, and only the text
    changes: callers cannot tell the difference.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDecimals(0)                  # value() is whole microseconds
        self.setSuffix(" ms")

    def textFromValue(self, value: float) -> str:
        return f"{value / 1000.0:.3f}".rstrip("0").rstrip(".") or "0"

    def _ms(self, text: str) -> Optional[float]:
        t = text.strip()
        if self.suffix() and t.endswith(self.suffix().strip()):
            t = t[:-len(self.suffix().strip())].strip()
        try:
            return float(t) * 1000.0
        except ValueError:
            return None

    def valueFromText(self, text: str) -> float:
        us = self._ms(text)
        return self.value() if us is None else round(us)

    def validate(self, text: str, pos: int):
        t = text.strip()
        if self.suffix() and t.endswith(self.suffix().strip()):
            t = t[:-len(self.suffix().strip())].strip()
        if t in ("", "."):
            return (QValidator.Intermediate, text, pos)
        us = self._ms(text)
        if us is None:
            return (QValidator.Invalid, text, pos)
        if not self.minimum() <= us <= self.maximum():
            return (QValidator.Intermediate, text, pos)
        return (QValidator.Acceptable, text, pos)


class CollapsibleSection(QWidget):
    """A titled panel that folds away. Starts collapsed unless told otherwise."""

    toggled_by_user = Signal(bool)

    def __init__(self, title: str, expanded: bool = False) -> None:
        super().__init__()
        self.title = title

        self.header = QToolButton()
        self.header.setObjectName("sectionHeader")
        self.header.setText(title)
        self.header.setCheckable(True)
        self.header.setChecked(expanded)
        self.header.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.header.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.header.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.header.clicked.connect(self._on_click)

        self.body = QFrame()
        self.body.setObjectName("sectionBody")
        self.body.setVisible(expanded)
        self._body_layout = QVBoxLayout(self.body)
        self._body_layout.setContentsMargins(10, 10, 10, 10)
        self._body_layout.setSpacing(7)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self.header)
        outer.addWidget(self.body)

    def _on_click(self, checked: bool) -> None:
        self.set_expanded(checked)
        self.toggled_by_user.emit(checked)

    def set_expanded(self, expanded: bool) -> None:
        self.header.setChecked(expanded)
        self.header.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.body.setVisible(expanded)

    def is_expanded(self) -> bool:
        return self.header.isChecked()

    def add_widget(self, widget: QWidget) -> None:
        self._body_layout.addWidget(widget)

    def add_layout(self, layout) -> None:
        self._body_layout.addLayout(layout)


class EnhanceWorker(QThread):
    """Runs the display processing away from the GUI thread.

    Denoising and deconvolving three million-pixel planes is around a second.
    Paid on the GUI thread it froze the window every time a field arrived
    during a scan, and for a whole second whenever a setting was changed. The
    planes handed here are copies, so the scan can keep writing tiles into the
    originals while this runs.

    The channels then go one per core (see accel.py), which is a further 2.5x
    and the reason this is a second rather than three.
    """

    done = Signal(object, object)          # {channel: plane}, {channel: key}

    def __init__(self, planes: dict, keys: dict, enhancement) -> None:
        super().__init__()
        self._planes = planes
        self._keys = keys
        self._enhancement = enhancement

    def run(self) -> None:
        try:
            out = self._enhancement.apply_many(self._planes)
        except Exception as exc:                          # noqa: BLE001
            log.warning("display processing failed: %s", exc)
            out = {}
        self.done.emit(out, self._keys)


class RegisterWorker(QThread):
    """Works out where one field belongs, away from the GUI thread.

    Matching a field against its neighbors is 150-500 ms of FFTs, and it was
    being paid on the GUI thread every time a field landed. The job carries
    its own snapshot of the neighbors (Mosaic.take_field), so this reads
    nothing the GUI thread might be changing; only the placement afterwards
    touches the mosaic, and that is fast and stays where it was.
    """

    done = Signal(object, object)          # job, (dx, dy, refined, used_all)

    def __init__(self, mosaic, job: dict) -> None:
        super().__init__()
        self._mosaic = mosaic
        self._job = job

    def run(self) -> None:
        try:
            answer = self._mosaic.register_field(self._job)
        except Exception as exc:                          # noqa: BLE001
            log.warning("registering a field failed: %s", exc)
            answer = (0.0, 0.0, False, False)
        self.done.emit(self._job, answer)


class EnhanceBar(QWidget):
    """The display-processing controls, identical in both windows.

    One widget rather than two similar rows, so a picture adjusted while a
    scan runs and the same picture re-opened afterwards cannot drift apart -
    they are driving the same Enhancement object through the same controls.

    Nothing here is applied to what is written by a scan; it is display only,
    and the viewer's Save writes what is displayed.
    """

    changed = Signal(object)          # emits the Enhancement

    def __init__(self, compact: bool = False) -> None:
        super().__init__()
        from .enhance import (                              # noqa: PLC0415
            DEBLUR_CHOICES, DENOISE_CHOICES, Enhancement)
        self._enhancement = Enhancement()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)

        self.denoise = QComboBox()
        self.denoise.addItems(DENOISE_CHOICES)
        self.denoise.setToolTip(
            "Take out shot noise and hot pixels.\n\n"
            "median: a 3x3 median - speckle and dead pixels go, edges stay.\n"
            "median + smooth: also a small blur, for judging a picture at low\n"
            "magnification rather than measuring it.")
        self.deblur = QComboBox()
        self.deblur.addItems(DEBLUR_CHOICES)
        self.deblur.setToolTip(
            "Undo some of the blur.\n\n"
            "sharpen: an unsharp mask - fast, and exaggerates edges.\n"
            "deconvolve: Richardson-Lucy against a Gaussian PSF - inverts the\n"
            "blur rather than exaggerating it, and cannot make negative light,\n"
            "which is why it suits fluorescence. It does amplify noise, so use\n"
            "it with denoise on.")
        self.background = QCheckBox("No background")
        self.background.setToolTip(
            "Subtract a heavily blurred copy: uneven background, haze from a\n"
            "thick section and lamp gradients all live at that scale, and the\n"
            "specimen does not. A floor is kept, so dim areas stay dim rather\n"
            "than going black.")
        self.gamma = QSlider(Qt.Horizontal)
        self.gamma.setRange(30, 300)          # 0.30 - 3.00
        self.gamma.setValue(100)
        self.gamma.setFixedWidth(96)
        self.gamma.setToolTip(
            "Gamma. Fluorescence has a huge dynamic range; above 1 this lifts\n"
            "the dim structures without clipping the bright ones. Free - it is\n"
            "folded into the display lookup table.")
        self.lbl_gamma = QLabel("1.00")
        self.lbl_gamma.setObjectName("hint")
        self.lbl_gamma.setFixedWidth(34)
        self.btn_reset = QPushButton("Reset")
        self.btn_reset.setFixedWidth(58)
        self.btn_reset.setToolTip("Back to no processing at all.")

        # The labels survive compact mode: two combos that both read "off"
        # with nothing naming them is what compact used to produce, and a
        # control nobody can identify may as well not exist. Compact keeps
        # its tighter spacing; it stops dropping identity.
        lay.addWidget(QLabel("Denoise"))
        lay.addWidget(self.denoise)
        lay.addWidget(QLabel("Deblur"))
        lay.addWidget(self.deblur)
        lay.addWidget(self.background)
        lay.addWidget(QLabel("Gamma"))
        lay.addWidget(self.gamma)
        lay.addWidget(self.lbl_gamma)
        lay.addWidget(self.btn_reset)
        lay.addStretch(1)

        for widget in (self.denoise, self.deblur):
            widget.currentIndexChanged.connect(self._emit)
        self.background.toggled.connect(self._emit)
        self.gamma.valueChanged.connect(self._emit)
        self.btn_reset.clicked.connect(self.reset)

    def enhancement(self):
        return self._enhancement

    def reset(self) -> None:
        for widget in (self.denoise, self.deblur):
            widget.setCurrentIndex(0)
        self.background.setChecked(False)
        self.gamma.setValue(100)

    def _emit(self, *_args) -> None:
        from .enhance import Enhancement                    # noqa: PLC0415
        gamma = self.gamma.value() / 100.0
        self.lbl_gamma.setText(f"{gamma:.2f}")
        self._enhancement = Enhancement(
            denoise=self.denoise.currentText(),
            deblur=self.deblur.currentText(),
            background=self.background.isChecked(),
            gamma=gamma,
        )
        self.changed.emit(self._enhancement)


def hline() -> QFrame:
    line = QFrame()
    line.setFrameShape(QFrame.HLine)
    line.setStyleSheet(f"color:{BORDER};")
    return line


def row(*widgets: QWidget, stretch_last: bool = True) -> QWidget:
    holder = QWidget()
    lay = QHBoxLayout(holder)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(6)
    for i, wdg in enumerate(widgets):
        lay.addWidget(wdg, 1 if (stretch_last and i == len(widgets) - 1) else 0)
    return holder


class ProgressDialog(QProgressDialog):
    """A QProgressDialog whose bar and Cancel button do not overlap. The stylesheet makes the bar 20 px tall (to
    show its percentage), which Qt's own layout of the dialog does not allow for: it sized the window for the thin
    bar and put Cancel on top of the bar (2026-12-07). Here the label, the bar and the button are stacked by hand."""

    MARGIN, SPACING = 11, 8

    def _place(self) -> None:
        lab, bar, btn = self.findChild(QLabel), self.findChild(QProgressBar), self.findChild(QPushButton)
        if lab is None or bar is None:
            return
        m, sp, w = self.MARGIN, self.SPACING, self.width()
        lab.setWordWrap(True)
        lh = max(lab.sizeHint().height(), lab.heightForWidth(w - 2 * m))
        lab.setGeometry(m, m, w - 2 * m, lh)
        y = m + lh + sp
        bh = max(bar.sizeHint().height(), bar.minimumHeight())
        bar.setGeometry(m, y, w - 2 * m, bh)
        y += bh
        if btn is not None and not btn.isHidden():
            bs = btn.sizeHint()
            y += sp
            btn.setGeometry(w - m - bs.width(), y, bs.width(), bs.height())
            y += bs.height()
        y += m
        if self.minimumHeight() != y:
            self.setMinimumHeight(y)
        if self.height() != y:
            self.resize(w, y)

    def resizeEvent(self, event) -> None:                       # noqa: N802
        super().resizeEvent(event)
        self._place()

    def showEvent(self, event) -> None:                         # noqa: N802
        super().showEvent(event)
        self._place()

    def setLabelText(self, text: str) -> None:                  # noqa: N802
        super().setLabelText(text)
        self._place()
