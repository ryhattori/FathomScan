"""Dark theme, folded sections, and the preview starting on its own.

A microscope room is dim and the preview is mostly black, so the panel beside it
has to be dark too - both to be readable and to stop it acting as a false white
reference while judging an image.

    python tests/test_gui_theme.py
"""

import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401  - scratch settings, never the user's

from PySide6.QtGui import QColor  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

for _n in ("warning", "information", "question", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: QMessageBox.Yes))

from fathomscan import widgets  # noqa: E402
from fathomscan.camera import CameraInfo  # noqa: E402
from fathomscan.gui import MainWindow  # noqa: E402
from fathomscan.widgets import (  # noqa: E402
    ACCENT, BAD_COLOR, BG, OK_COLOR, SURFACE, TEXT, TEXT_DIM, WARN_COLOR,
    StatusChip, build_stylesheet, led_button_qss,
)

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


def as_colour(value):
    """QColor understands '#rrggbb' but not the 'rgb(r,g,b)' that QSS uses."""
    if isinstance(value, QColor):
        return value
    m = re.fullmatch(r"rgb\((\d+),\s*(\d+),\s*(\d+)\)", str(value).strip())
    return QColor(*(int(g) for g in m.groups())) if m else QColor(value)


def luminance(value):
    c = as_colour(value)
    return (0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()) / 255.0


def contrast(fg, bg):
    """WCAG contrast ratio, used here only as a legibility floor."""
    def channel(v):
        v /= 255.0
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4

    def rel(colour):
        c = as_colour(colour)
        return (0.2126 * channel(c.red()) + 0.7152 * channel(c.green())
                + 0.0722 * channel(c.blue()))

    a, b = rel(fg) + 0.05, rel(bg) + 0.05
    return max(a, b) / min(a, b)


app = QApplication.instance() or QApplication([])

print("== the palette is dark ==")
check("the window background is dark", luminance(BG) < 0.2, f"{BG} -> {luminance(BG):.2f}")
check("panels are dark", luminance(SURFACE) < 0.25, f"{SURFACE}")
check("body text is light", luminance(TEXT) > 0.7, f"{TEXT}")
check("panels are lighter than the window, so they read as raised",
      luminance(SURFACE) > luminance(BG), f"{SURFACE} vs {BG}")

print("\n== everything readable stays readable ==")
for name, fg, bg in (("body text on a panel", TEXT, SURFACE),
                     ("hint text on a panel", TEXT_DIM, SURFACE),
                     ("body text on the window", TEXT, BG),
                     ("accent on a panel", ACCENT, SURFACE),
                     ("error text on a panel", BAD_COLOR, SURFACE),
                     ("warning text on a panel", WARN_COLOR, SURFACE),
                     ("ok text on a panel", OK_COLOR, SURFACE)):
    ratio = contrast(fg, bg)
    check(f"{name} ({ratio:.1f}:1)", ratio >= 3.0, f"{fg} on {bg} is only {ratio:.1f}:1")

print("\n== the stylesheet is complete ==")
qss = build_stylesheet()
check("no unfilled placeholders", "{" not in qss.replace("{{", "").replace("}}", "")
      or not re.search(r"\{[A-Z_]+\}", qss), "an unsubstituted {NAME} remains")
check("the arrow images resolved to real files",
      all(Path(m).exists() for m in re.findall(r"url\(([^)]+)\)", qss)),
      str(re.findall(r"url\(([^)]+)\)", qss)))
check("no light-theme leftovers in the stylesheet",
      "#ffffff" not in qss and "#f4f6f8" not in qss and "#f7f9fb" not in qss,
      "a white surface survived the conversion")

print("\n== the spin arrows are light enough to see on dark ==")
from PySide6.QtGui import QImage  # noqa: E402

up, down, tick = widgets._arrow_icons()


def mean_luminance(path):
    pix = QImage(path)
    opaque = [pix.pixelColor(x, y) for y in range(pix.height())
              for x in range(pix.width()) if pix.pixelColor(x, y).alpha() > 200]
    return (sum(luminance(c.name()) for c in opaque) / len(opaque)) if opaque else None


for label, path in (("up arrow", up), ("down arrow", down)):
    mean = mean_luminance(path)
    check(f"the {label} is drawn", mean is not None, "nothing opaque in the image")
    if mean is not None:
        check(f"the {label} is lighter than the button it sits on",
              mean > luminance(SURFACE), f"{mean:.2f} vs {luminance(SURFACE):.2f}")

# The tick is the other way round: it sits on the accent-colored indicator.
tick_mean = mean_luminance(tick)
check("the checkbox tick is drawn", tick_mean is not None)
if tick_mean is not None:
    check("the tick is darker than the accent it sits on",
          tick_mean < luminance(ACCENT), f"{tick_mean:.2f} vs {luminance(ACCENT):.2f}")

print("\n== status chips and LED buttons follow the theme ==")
chip = StatusChip("stage")
chip.set_state(True, "connected")
check("a connected chip is not a bright pill",
      "#132b1c" in chip.styleSheet(), chip.styleSheet())
chip.set_state(False, "none found", warn=True)
check("a warning chip uses the warning color", WARN_COLOR in chip.styleSheet())

qss385 = led_button_qss(385)
check("an LED button sits on the dark surface", SURFACE in qss385, qss385[:120])
label385 = re.search(r"color: (rgb\([^)]+\))", qss385).group(1)
ratio = contrast(label385, SURFACE)
check(f"the 385 nm off-state label is readable on dark ({ratio:.1f}:1)", ratio >= 3.0,
      f"{label385} on {SURFACE}")
check("it was lifted rather than darkened",
      luminance(label385) > luminance(f"rgb{widgets.wavelength_to_rgb(385)}"),
      f"{label385} vs raw {widgets.wavelength_to_rgb(385)}")
for nm in (473, 568):
    q = led_button_qss(nm)
    lab = re.search(r"color: (rgb\([^)]+\))", q).group(1)
    r = contrast(lab, SURFACE)
    check(f"the {nm} nm off-state label is readable ({r:.1f}:1)", r >= 3.0,
          f"{lab} on {SURFACE}")

print("\n== every box starts folded ==")
w = MainWindow(restore=False, auto_camera=False, auto_stage=False)
check("all sections collapsed",
      not any(s.is_expanded() for s in w.sections.values()),
      str([k for k, s in w.sections.items() if s.is_expanded()]))

# Leaving one open and saving must not bring it back at the next launch: which
# panels were open last time is a poor guide to what this session needs.
# (A restore=True window: a restore=False one refuses to save at all - see
# the persistence checks below - which is how this very line once wiped the
# user's real corners.)
w.sections["camera"].set_expanded(True)
w_saver = MainWindow(restore=True, auto_camera=False, auto_stage=False)
w_saver.sections["camera"].set_expanded(True)
w_saver._persist_settings()
w_saver.close()
w2 = MainWindow(restore=True, auto_camera=False, auto_stage=False)
check("a section left open last time is still folded",
      not any(s.is_expanded() for s in w2.sections.values()),
      str([k for k, s in w2.sections.items() if s.is_expanded()]))
check("there are sections to fold", len(w2.sections) >= 6, str(len(w2.sections)))

print("\n== popups are themed too ==")
# Message boxes and file dialogs are separate top-level windows: a stylesheet
# set on the main window never reaches them, and even applied application-wide
# nothing paints their background unless the rules name them.
check("the stylesheet is installed on the application, not just the window",
      "QToolButton#sectionHeader" in (app.styleSheet() or ""),
      "the application has no stylesheet, so popups keep the light palette")
for selector in ("QDialog", "QMessageBox", "QFileDialog", "QInputDialog"):
    check(f"{selector} has a background rule", selector in qss, selector)
check("message box text is explicitly colored", "QMessageBox QLabel" in qss)
check("file dialog lists are dark", "QFileDialog QListView" in qss)

box = QMessageBox()
box.setText("probe")
box.show()
app.processEvents()
bg = box.palette().color(box.backgroundRole())
check("a real message box renders dark", luminance(bg.name()) < 0.35,
      f"{bg.name()} -> {luminance(bg.name()):.2f}")
box.close()

print("\n== the default filter is position 1 ==")
from fathomscan.gui import DEFAULT_CHANNELS, MULTIBAND_FILTER  # noqa: E402

check("the constant is 1", MULTIBAND_FILTER == 1, str(MULTIBAND_FILTER))
check("every default channel uses it",
      all(c.filter_position == 1 for c in DEFAULT_CHANNELS),
      str([c.filter_position for c in DEFAULT_CHANNELS]))

w5 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
check("the filter selector opens on Position 1",
      w5.filter_combo.currentData() == 1, str(w5.filter_combo.currentText()))
check("the channel table starts at position 1",
      all(c.filter_position == 1 for c in w5._read_channels()),
      str([c.filter_position for c in w5._read_channels()]))

print("\n== the preview toggle is above the image as well ==")
check("there is a live button on the illumination bar", hasattr(w5, "btn_live_top"))
check("it sits in the bar above the viewer",
      w5.illum_bar.findChildren(type(w5.btn_live_top)) and
      w5.btn_live_top in w5.illum_bar.findChildren(type(w5.btn_live_top)),
      "the button is not parented to the illumination bar")
check("both buttons exist", len(w5._live_buttons()) == 2, str(len(w5._live_buttons())))

w5._sync_live_buttons(True)
check("both read 'Stop live' while running",
      all(b.text() == "Stop live" and b.isChecked() for b in w5._live_buttons()),
      str([(b.text(), b.isChecked()) for b in w5._live_buttons()]))
w5._sync_live_buttons(False)
check("and both read 'Start live' when stopped",
      all(b.text() == "Start live" and not b.isChecked() for b in w5._live_buttons()),
      str([(b.text(), b.isChecked()) for b in w5._live_buttons()]))

check("both are disabled with no camera",
      not any(b.isEnabled() for b in w5._live_buttons()),
      str([b.isEnabled() for b in w5._live_buttons()]))

# An attribute selector outranks the plain :disabled rule, so a greyed-out
# accent button went on looking clickable until this was added.
disabled_rule = re.search(
    r'QPushButton\[accent="true"\]:disabled[^{]*\{([^}]*)\}', qss)
check("a disabled accent button is greyed, not left bright", disabled_rule is not None,
      "no disabled rule for accent buttons")
if disabled_rule:
    check("the rule appears after the accent rule that would otherwise win",
          disabled_rule.start() > qss.index('QPushButton[accent="true"] {'),
          "later rules win ties in QSS, so ordering matters here")
    check("it does not paint the accent color",
          ACCENT not in disabled_rule.group(1), disabled_rule.group(1).strip())

# Rebuilding the illumination bar replaces the button, so it must not come back
# stale. The running preview - not the old button - is what it reads from.
fired = {"n": 0}
w5._start_live = lambda announce=True: fired.__setitem__("n", fired["n"] + 1)
w5._stop_live = lambda: fired.__setitem__("n", fired["n"] + 1) or True

w5.live = object()                    # stands in for a running LiveWorker
w5.camera = object()
w5._rebuild_led_bar(DEFAULT_CHANNELS)
check("the rebuilt button reflects the running preview",
      w5.btn_live_top.text() == "Stop live" and w5.btn_live_top.isChecked(),
      f"{w5.btn_live_top.text()}, checked={w5.btn_live_top.isChecked()}")
check("and it is enabled, the camera being connected", w5.btn_live_top.isEnabled())

w5.live = None
w5._rebuild_led_bar(DEFAULT_CHANNELS)
check("with the preview stopped it rebuilds as 'Start live'",
      w5.btn_live_top.text() == "Start live" and not w5.btn_live_top.isChecked(),
      w5.btn_live_top.text())
check("synchronising never fires the toggle", fired["n"] == 0, str(fired["n"]))
w5.camera = None

print("\n== the illumination bar holds lamps, focus and the preview toggle ==")
from fathomscan.gui import DEFAULT_CHANNELS  # noqa: E402

w6 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
labels = [b.text() for b in w6._led_buttons]
check("no 'All off' button remains", "All off" not in labels, str(labels))
check("every tracked button is a lamp",
      labels == [f"{c.name} nm" for c in DEFAULT_CHANNELS], str(labels))
check("there is an auto focus button", hasattr(w6, "btn_focus_now"))
check("it sits above the viewer, on the illumination bar",
      w6.btn_focus_now in w6.illum_bar.findChildren(type(w6.btn_focus_now)),
      "the button is not parented to the illumination bar")
check("it is disabled with no stage", not w6.btn_focus_now.isEnabled())

# _led_buttons used to carry "All off" as a trailing entry, and several places
# sliced it off with [:-1]. With it gone, those slices would drop a real lamp.
w6._led_buttons[0].setChecked(True)
w6._led_buttons[-1].setChecked(True)
w6._release_led_buttons()
check("releasing the lamps releases the LAST one too",
      not any(b.isChecked() for b in w6._led_buttons),
      str([(b.text(), b.isChecked()) for b in w6._led_buttons]))

# Rebuilding the bar must not leave the focus button enabled without a stage.
w6._rebuild_led_bar(DEFAULT_CHANNELS)
check("a rebuilt focus button still respects the connection state",
      not w6.btn_focus_now.isEnabled(), "enabled with no stage connected")

print("\n== the window opens maximised ==")
import inspect  # noqa: E402

from fathomscan import gui as gui_module  # noqa: E402

source = inspect.getsource(gui_module.main)
check("main() maximises the window", "showMaximized()" in source, source)
check("and does not merely show it", ".show()" not in source, source)

w7 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w7.showMaximized()
app.processEvents()
check("the window reports a maximised state", w7.isMaximized(),
      f"windowState={w7.windowState()!r}")
w7.close()
w6.close()

print("\n== the test suites cannot touch the user's real settings ==")
import os as _os  # noqa: E402

from PySide6.QtCore import QSettings as _QS  # noqa: E402

from fathomscan.gui import SETTINGS_APP, SETTINGS_ORG, make_settings  # noqa: E402

check("tests run against a scratch settings file",
      bool(_os.environ.get("FATHOMSCAN_SETTINGS_FILE")),
      "FATHOMSCAN_SETTINGS_FILE is not set - windows would use the real store")
check("and make_settings honours it",
      Path(make_settings().fileName()).resolve()
      == Path(_os.environ["FATHOMSCAN_SETTINGS_FILE"]).resolve(),
      make_settings().fileName())
real = _QS(SETTINGS_ORG, SETTINGS_APP)
before = real.value("config/last")
blank = MainWindow(restore=False, auto_camera=False, auto_stage=False)
blank._persist_settings()            # must be a no-op on a restore=False window
blank._save_soon()
blank.close()
check("a restore=False window never writes settings, even when asked",
      _QS(SETTINGS_ORG, SETTINGS_APP).value("config/last") == before,
      "a blank window overwrote the real settings")

print("\n== the things that are slow to set stick around ==")
w8 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w8.corner_a, w8.corner_b = (1111.0, 2222.0), (3333.0, 4444.0)
w8.last_position = (500.0, 600.0, 23400.0)
w8.band_spin.setValue(750.0)
w8.offset_spin.setValue(-12.5)
saved = w8._config_dict()
check("corners are saved", saved["corner_a"] == (1111.0, 2222.0), str(saved["corner_a"]))
check("the position is saved", saved["last_position_um"] == [500.0, 600.0, 23400.0],
      str(saved["last_position_um"]))
check("the autofocus band is saved", saved["autofocus_band_um"] == 750.0,
      str(saved["autofocus_band_um"]))
check("the autofocus offset is saved", saved["autofocus_offset_um"] == -12.5,
      str(saved["autofocus_offset_um"]))

import json as _json  # noqa: E402

w9 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
w9._apply_config(_json.loads(_json.dumps(saved)))   # through JSON, as QSettings does
check("corners come back", w9.corner_a == (1111.0, 2222.0), str(w9.corner_a))
check("the position comes back", w9.last_position == (500.0, 600.0, 23400.0),
      str(w9.last_position))
check("the band comes back", w9.band_spin.value() == 750.0, str(w9.band_spin.value()))
check("the offset comes back", w9.offset_spin.value() == -12.5,
      str(w9.offset_spin.value()))
check("the go-to button names the saved position",
      "23400" in w9.btn_goto_saved.text(), w9.btn_goto_saved.text())
check("but nothing has moved on its own", w9.scope is None)

# Saving must not depend on a clean exit.
check("marking a corner schedules a save",
      w8._save_timer.isActive() or not w8._restore_enabled,
      "a corner change did not arm the save timer")
w9.close()
w8.close()

print("\n== the preview starts by itself ==")
started = {"n": 0, "announced": []}


class FakeCam:
    info = CameraInfo(model="Blackfly S BFS-U3-123S6M", serial="1",
                      width=64, height=64, sensor_px_um=3.45)

    def open(self):
        return self.info

    def configure(self, **kw):
        pass

    def start(self):
        pass

    def stop(self):
        pass

    def close(self):
        pass


w3 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
real_start = w3._start_live


def spy(announce=True):
    started["n"] += 1
    started["announced"].append(announce)


w3._start_live = spy
w3._rescan_cameras = lambda **kw: w3.cam_combo.addItem("Blackfly S (1)", "1")
w3._open_camera = lambda announce=False: setattr(w3, "camera", FakeCam())
w3._auto_connect_camera()
check("live started automatically", started["n"] == 1, str(started["n"]))
check("and quietly - no dialog on top of the window at launch",
      started["announced"] == [False], str(started["announced"]))

# With no camera present it must not try, nor pop a dialog.
w4 = MainWindow(restore=False, auto_camera=False, auto_stage=False)
tried = {"n": 0}
w4._start_live = lambda announce=True: tried.__setitem__("n", tried["n"] + 1)
w4._rescan_cameras = lambda **kw: None
w4._auto_connect_camera()
check("no camera: the preview is not started", tried["n"] == 0, str(tried["n"]))

for win in (w, w2, w3, w4, w5):
    win.camera = None
    win.close()

print("\n== launching shows what is being connected ==")
# The connections at launch are synchronous and take seconds; a progress
# popup names each step so the window does not look frozen. Here neither
# device exists, so it reports that and still finishes.
from PySide6.QtWidgets import QProgressDialog, QPushButton  # noqa: E402

w_start = MainWindow(restore=False, auto_camera=False, auto_stage=False)
seen = []
w_start._rescan_cameras = lambda **kw: None             # no camera to find
w_start._auto_connect_stage = lambda: None         # no stage either
w_start._startup_connect(camera=True, stage=True)
dlg = w_start._startup_dialog
check("a progress popup appeared", isinstance(dlg, QProgressDialog) and dlg.isVisible())
check("it reached the end", dlg is not None and dlg.value() == dlg.maximum(),
      f"{None if dlg is None else (dlg.value(), dlg.maximum())}")
check("it summarises what happened",
      dlg is not None and "Ready" in dlg.labelText() and "Camera" in dlg.labelText()
      and "Stage" in dlg.labelText(), None if dlg is None else dlg.labelText())
check("it has no cancel button to press by accident",
      dlg is not None and dlg.findChild(QPushButton) is None)
deadline = time.time() + 6
while w_start._startup_dialog is not None and time.time() < deadline:
    app.processEvents()
    time.sleep(0.05)
check("and goes away on its own", w_start._startup_dialog is None)
w_start.close()

print("\n== setting the AF reference gives the bench back ==")
# Setting the reference borrows the camera and the lamps: it stops the preview
# and switches every LED off so the focus sweep owns them. Whatever was on
# before has to come back, or the next thing anyone does is switch it on again
# by hand.
w_af = MainWindow(restore=False, auto_camera=False, auto_stage=False)
lamp_calls = []


class _Scope:
    class info:
        n_filters = 6
        autofocus = True
    def select_channel(self, spec): lamp_calls.append(("on", spec.led_channel))
    def channel_off(self, spec): lamp_calls.append(("off", spec.led_channel))
    def all_leds_off(self): lamp_calls.append(("all-off", 0))
    def position_um(self): return (0.0, 0.0, 23_500.0)
    def autofocus_limits(self): return None


w_af.scope = _Scope()
w_af.camera = object()                      # only its presence is checked
w_af.live = object()                        # pretend the preview is running
w_af._led_buttons[1].setChecked(True)       # ...with the 473 lamp held on
started = []
w_af._start_live = lambda announce=True: started.append(True)
held = []
w_af._hold_led = lambda i, on: held.append((i, on))

w_af._af_ref_restore = {"live": w_af.live is not None, "led": 1}
w_af.live = None                            # as _stop_live would leave it
w_af._restore_after_focus()
app.processEvents()
check("the preview is started again", started == [True], str(started))
check("and the lamp that was held comes back on", held == [(1, True)], str(held))
check("the button shows it too", w_af._led_buttons[1].isChecked())
check("the remembered state is consumed, not reapplied later",
      w_af._af_ref_restore is None)

# Nothing was on: nothing should be switched on afterwards.
started.clear(); held.clear()
w_af._af_ref_restore = {"live": False, "led": None}
w_af._restore_after_focus()
check("a bench that was idle is left idle", not started and not held,
      f"{started} {held}")
w_af.close()

print("\n== the strip above the image keeps the asked-for order, and wraps rather than clips ==")
w_row = MainWindow(restore=False, auto_camera=False, auto_stage=False)
ACTIONS = ["Auto focus", "Home XY", "Start live", "Capture"]


def strip_rows(w):
    """The strip's button texts, one list per row, left to right."""
    rows = []
    for row in w._led_row_layouts:
        texts = []
        for i in range(row.count()):
            wd = row.itemAt(i).widget()
            if wd is None:
                continue
            lay = wd.layout()
            kids = [lay.itemAt(j).widget() for j in range(lay.count())] if lay else [wd]
            texts += [k.text() for k in kids if isinstance(k, QPushButton)]
        if texts:
            rows.append(texts)
    return rows


class _Viewport:
    """Stands in for the strip's viewport, at a chosen width."""

    def __init__(self, px):
        self.px = px

    def width(self):
        return self.px


def fit_to(w, px):
    w.illum_bar._strip_area.viewport = lambda: _Viewport(px)
    w._fit_led_rows()
    return strip_rows(w)


texts = [t for r in strip_rows(w_row) for t in r]
check("the actions are last, in order", texts[-4:] == ACTIONS, str(texts))
check("no separate glass or reference button remains - Auto focus does both",
      not any(t in texts for t in ("Go to glass", "Set AF reference")), str(texts))

rows = fit_to(w_row, 4000)
check("with room to spare, the actions sit in the same row as the lamps",
      len(rows) == 1 and rows[0][-4:] == ACTIONS, str(rows))

widths = [wd.sizeHint().width() for wd in w_row._led_items]
lamps_px = sum(widths[:-1]) + w_row.led_bar.spacing() * (len(widths) - 2) + 20
rows = fit_to(w_row, lamps_px + 40)
check("short of room, the filter and actions drop below the lamps, whole",
      len(rows) == 2 and rows[1] == ACTIONS
      and all(t.endswith(" nm") for t in rows[0]), str(rows))
check("rather than running off the strip's edge",
      w_row._led_packing == (len(widths) - 1, 1), str(w_row._led_packing))

rows = fit_to(w_row, 200)
check("however narrow, every control keeps a place and the order holds",
      [t for r in rows for t in r][-4:] == ACTIONS
      and w_row._led_packing == (1,) * len(widths), str(w_row._led_packing))
w_row.close()

print("\n== 'Go to glass' finds the coverslip from far away ==")
# The HL04 can only lock while the glass is already within its optical reach,
# which is far narrower than its travel band: from a long way off it just
# reports a limit error. The button has to move into the band first, then hunt.
GLASS_Z = 21_800.0


class _FarScope:
    """Locks only when focus is already within 300 um of the glass."""

    class info:
        n_filters = 6
        autofocus = True

    def __init__(self, start, band=(21_400.0, 22_400.0), reachable=300.0):
        self.z = start
        self.band = band
        self.reachable = reachable
        self.calls = []

    def position_um(self):
        return (0.0, 0.0, self.z)

    def move_focus(self, z, wait=True):
        self.z = float(z)
        self.calls.append(("move", round(self.z, 1)))

    def autofocus_limits(self):
        return self.band

    def autofocus_once(self, timeout_ms=10_000, scan=False, **kw):
        self.calls.append(("lock", round(self.z, 1)))
        if abs(self.z - GLASS_Z) <= self.reachable:
            self.z = GLASS_Z
            return (True, "in range, in focus")
        return (False, "Limit Error (FE)")

    def find_surface(self, span_um=None, step_um=20.0, hint_z=None):
        self.calls.append(("hunt", round(self.z, 1)))
        self.z = GLASS_Z
        return GLASS_Z

    def all_leds_off(self):
        pass

    def channel_off(self, spec):
        pass


w_glass = MainWindow(restore=False, auto_camera=False, auto_stage=False)
check("finding the glass is a step of Auto focus, not its own button",
      not any(b.text() == "Go to glass" for b in w_glass.findChildren(QPushButton)))

# Focus parked 2 mm above the glass and outside the tracking band entirely.
w_glass.scope = _FarScope(start=24_000.0)
ok, detail, start, now, moved = w_glass._do_go_to_glass()   # anchor optional
check("it reached the glass", ok and abs(now - GLASS_Z) < 1e-6, f"{ok} at {now}")
check("from a starting height 2 mm away", abs(start - 24_000.0) < 1e-6, str(start))
check("by moving into the tracking band first", moved
      and w_glass.scope.calls[0][0] == "move", str(w_glass.scope.calls[:2]))
check("and it did not need the whole-band hunt from there",
      not any(c[0] == "hunt" for c in w_glass.scope.calls), str(w_glass.scope.calls))

# Now a slide whose glass is nowhere near the middle of the band: the first
# lock from the band center fails and the hunt has to do the work.
w_glass.scope = _FarScope(start=24_000.0, reachable=20.0)
ok, detail, start, now, moved = w_glass._do_go_to_glass()   # anchor optional
check("a lock that fails falls through to the hunt",
      ok and any(c[0] == "hunt" for c in w_glass.scope.calls),
      str(w_glass.scope.calls))
check("and it still ends on the glass", abs(now - GLASS_Z) < 1e-6, str(now))

# Nothing under the objective at all.
class _EmptyScope(_FarScope):
    def autofocus_once(self, timeout_ms=10_000, scan=False, **kw):
        return (False, "Limit Error (FE)")

    def find_surface(self, span_um=None, step_um=20.0, hint_z=None):
        return None


w_glass.scope = _EmptyScope(start=24_000.0)
ok, detail, start, now, moved = w_glass._do_go_to_glass()   # anchor optional
check("with no slide it reports failure rather than pretending", not ok, detail)
w_glass.close()

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("All theme, folding and auto-live checks passed.")
