"""The program's own button on the Windows taskbar: its name, its icon, and what starts it again when pinned.

A program run by python.exe is, to Windows, Python: its taskbar button reads "Python", and the icon Windows
shows there is its own guess, which it can lose after the first window (the icon was seen to go blank once the
program was up). Two things make it the program's:

- claim(app_id), before any window exists: the process gets an identity of its own, so its windows are not grouped
  with every other Python program's;
- Identity(...).install(app), once the QApplication exists: every window that gets a taskbar button is given the
  icon FILE, the program's name, and the command that starts it (the shell's "relaunch" properties). The taskbar
  then reads the icon from the file itself, at the size it wants, however the window came and went; a pinned
  button starts the program, not a bare Python.

Windows only; everywhere else both do nothing. Both programs keep this file to the letter.
"""
from __future__ import annotations

import ctypes
import logging
import sys
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QEvent, QObject, Qt

log = logging.getLogger(__name__)

_FMTID = (0x9F4C2855, 0x9F79, 0x4B39, (0xA8, 0xD0, 0xE1, 0xD4, 0x2D, 0xE1, 0xD5, 0xF3))   # System.AppUserModel.*
_PID_RELAUNCH_COMMAND, _PID_RELAUNCH_ICON, _PID_RELAUNCH_NAME, _PID_ID = 2, 3, 4, 5
_IID_PROPERTY_STORE = (0x886D8EEB, 0x8CF2, 0x4446, (0x8D, 0x02, 0xCD, 0xBA, 0x1D, 0xBD, 0xCF, 0x99))
_VT_LPWSTR = 31


class _GUID(ctypes.Structure):
    _fields_ = [("a", ctypes.c_uint32), ("b", ctypes.c_uint16), ("c", ctypes.c_uint16), ("d", ctypes.c_ubyte * 8)]

    def __init__(self, a, b, c, d) -> None:
        super().__init__(a, b, c, (ctypes.c_ubyte * 8)(*d))


class _PropertyKey(ctypes.Structure):
    _fields_ = [("fmtid", _GUID), ("pid", ctypes.c_uint32)]


class _PropVariant(ctypes.Structure):                           # only the text kind is used here
    _fields_ = [("vt", ctypes.c_uint16), ("r1", ctypes.c_uint16), ("r2", ctypes.c_uint16), ("r3", ctypes.c_uint16),
                ("text", ctypes.c_wchar_p), ("pad", ctypes.c_void_p)]


def claim(app_id: str) -> bool:
    """Tell Windows this process is `app_id`, not python.exe. Before the first window exists."""
    if sys.platform != "win32":
        return False
    try:
        return ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(ctypes.c_wchar_p(app_id)) == 0
    except Exception as exc:                                    # noqa: BLE001 - only the taskbar's looks
        log.debug("could not set the taskbar identity: %s", exc)
        return False


def set_window_identity(hwnd: int, app_id: str, name: str, icon: Optional[Path], relaunch: str) -> bool:
    """Give one window (its native handle) the program's identity on the taskbar. False if Windows refused."""
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        shell32 = ctypes.windll.shell32
        shell32.SHGetPropertyStoreForWindow.argtypes = [ctypes.c_void_p, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
        shell32.SHGetPropertyStoreForWindow.restype = ctypes.c_long
        store = ctypes.c_void_p()
        if shell32.SHGetPropertyStoreForWindow(hwnd, ctypes.byref(_GUID(*_IID_PROPERTY_STORE)), ctypes.byref(store)) != 0 \
                or not store:
            return False
        vtable = ctypes.cast(ctypes.cast(store, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
        set_value = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_PropertyKey),
                                       ctypes.POINTER(_PropVariant))(vtable[6])        # IPropertyStore::SetValue
        release = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtable[2])       # IUnknown::Release
        ok = True
        try:
            # the identity first; the command and the name go together (Windows uses neither without the other)
            values = [(_PID_ID, app_id), (_PID_RELAUNCH_COMMAND, relaunch), (_PID_RELAUNCH_NAME, name)]
            if icon is not None and Path(icon).is_file():
                values.append((_PID_RELAUNCH_ICON, f"{Path(icon).resolve()},0"))
            for pid, text in values:
                key = _PropertyKey(_GUID(*_FMTID), pid)
                value = _PropVariant(_VT_LPWSTR, 0, 0, 0, text, None)                  # the store copies the text
                ok = set_value(store, ctypes.byref(key), ctypes.byref(value)) == 0 and ok
        finally:
            release(store)
        return ok
    except Exception as exc:                                    # noqa: BLE001 - only the taskbar's looks
        log.debug("could not set a window's taskbar identity: %s", exc)
        return False


def relaunch_command(module: str, launcher: Optional[Path] = None) -> str:
    """What starts the program again: its launcher (a .bat) when it has one, else this Python with -m module."""
    if launcher is not None and Path(launcher).is_file():
        return f'cmd.exe /c ""{Path(launcher).resolve()}""'
    return f'"{sys.executable}" -m {module}'


class Identity(QObject):
    """Gives every window of the application that gets a taskbar button the program's identity, as it is shown."""

    def __init__(self, app_id: str, name: str, icon: Optional[Path], relaunch: str, parent=None) -> None:
        super().__init__(parent)
        self.app_id, self.name, self.icon, self.relaunch = app_id, name, icon, relaunch
        self.done: set = set()                                   # native handles already given it

    def install(self, app) -> "Identity":
        if sys.platform == "win32":
            self.setParent(app)
            app.installEventFilter(self)
            for w in app.topLevelWidgets():                      # windows already up
                self.apply(w)
        return self

    def apply(self, widget) -> bool:
        try:
            if not widget.isWindow() or widget.windowHandle() is None:
                return False
            kind = widget.windowFlags() & Qt.WindowType_Mask
            if kind not in (Qt.Window, Qt.Dialog):               # not menus, tips, the splash, pop-ups
                return False
            hwnd = int(widget.winId())
        except RuntimeError:                                     # the widget is already gone
            return False
        if hwnd in self.done:
            return True
        if set_window_identity(hwnd, self.app_id, self.name, self.icon, self.relaunch):
            self.done.add(hwnd)
            return True
        return False

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt's
        if event.type() in (QEvent.Show, QEvent.WinIdChange) and obj.isWidgetType():
            self.apply(obj)                                      # a window made again by Windows gets it again
        return False
