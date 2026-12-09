"""The program's own taskbar button (taskbar.py): a window is given the program's identity, name, icon file and
start command, and Windows holds them; the program installs this for every window it shows.

    python tests/test_taskbar.py
"""
import ctypes
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
PACKAGE = "depth_gui" if (ROOT / "depth_gui").is_dir() else "fathomscan"
taskbar = __import__(f"{PACKAGE}.taskbar", fromlist=["x"])

from PySide6.QtWidgets import QApplication, QDialog, QMenu, QWidget  # noqa: E402

FAILED = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail if not ok else ''}")
    if not ok:
        FAILED.append(name)


def stored(hwnd: int, pid: int) -> str:
    """What Windows holds for one of a window's System.AppUserModel properties."""
    shell32 = ctypes.windll.shell32
    shell32.SHGetPropertyStoreForWindow.argtypes = [ctypes.c_void_p, ctypes.POINTER(taskbar._GUID),
                                                    ctypes.POINTER(ctypes.c_void_p)]
    store = ctypes.c_void_p()
    shell32.SHGetPropertyStoreForWindow(hwnd, ctypes.byref(taskbar._GUID(*taskbar._IID_PROPERTY_STORE)), ctypes.byref(store))
    vtable = ctypes.cast(ctypes.cast(store, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
    get_value = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(taskbar._PropertyKey),
                                   ctypes.POINTER(taskbar._PropVariant))(vtable[5])
    key = taskbar._PropertyKey(taskbar._GUID(*taskbar._FMTID), pid)
    value = taskbar._PropVariant()
    get_value(store, ctypes.byref(key), ctypes.byref(value))
    text = value.text if value.vt == taskbar._VT_LPWSTR else ""
    ctypes.windll.ole32.PropVariantClear(ctypes.byref(value))
    ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtable[2])(store)
    return text or ""


app = QApplication.instance() or QApplication([])
icon = next((ROOT / PACKAGE / "assets").glob("*.ico"))

print("== the command that starts the program again ==")
check("this Python with -m, without a launcher",
      taskbar.relaunch_command("some_module") == f'"{sys.executable}" -m some_module')
bat = ROOT / "tests" / "test_taskbar.py"                         # any file that is there stands in for a launcher
check("the launcher when there is one", taskbar.relaunch_command("m", bat) == f'cmd.exe /c ""{bat.resolve()}""')
check("a launcher that is not there is not used", taskbar.relaunch_command("m", ROOT / "no_such.bat").endswith("-m m"))

print("\n== which windows get it ==")
ident = taskbar.Identity("Test.App", "Test App", icon, "cmd.exe /c test")
calls = []
real = taskbar.set_window_identity
taskbar.set_window_identity = lambda hwnd, *a: calls.append((hwnd, a)) or True
w, d, m = QWidget(), QDialog(), QMenu()
child = QWidget(w)
for x in (w, d, m):
    x.show()
app.processEvents()
check("a window and a dialog", ident.apply(w) and ident.apply(d) and len(calls) == 2, str(calls))
check("with the identity, the name, the icon file and the command",
      calls[0][1] == ("Test.App", "Test App", icon, "cmd.exe /c test"), str(calls[0]))
check("not a menu, nor a widget inside a window", not ident.apply(m) and not ident.apply(child) and len(calls) == 2)
check("a window is given it once", ident.apply(w) and len(calls) == 2)
if sys.platform == "win32":
    ident.install(app)
    later = QWidget()
    later.show()
    app.processEvents()
    check("installed, a window shown later gets it by itself", any(h == int(later.winId()) for h, _a in calls), str(calls))
    later.close()
taskbar.set_window_identity = real
for x in (w, d, m):
    x.close()

if sys.platform == "win32":
    print("\n== Windows holds them (a real window, never shown) ==")
    user32 = ctypes.windll.user32
    user32.CreateWindowExW.restype = ctypes.c_void_p
    user32.CreateWindowExW.argtypes = [ctypes.c_uint32, ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32] + [ctypes.c_int] * 4 \
        + [ctypes.c_void_p] * 4
    hwnd = user32.CreateWindowExW(0, "STATIC", "taskbar test", 0x00CF0000, 0, 0, 200, 100, None, None, None, None)
    check("a window to try it on", bool(hwnd))
    check("it is accepted", taskbar.set_window_identity(hwnd, "Test.App", "Test App", icon, "cmd.exe /c test"))
    check("the identity", stored(hwnd, taskbar._PID_ID) == "Test.App", stored(hwnd, taskbar._PID_ID))
    check("the name", stored(hwnd, taskbar._PID_RELAUNCH_NAME) == "Test App")
    check("the command", stored(hwnd, taskbar._PID_RELAUNCH_COMMAND) == "cmd.exe /c test")
    check("the icon, as a file and an index", stored(hwnd, taskbar._PID_RELAUNCH_ICON) == f"{icon.resolve()},0",
          stored(hwnd, taskbar._PID_RELAUNCH_ICON))
    user32.DestroyWindow.argtypes = [ctypes.c_void_p]
    user32.DestroyWindow(hwnd)
    check("a window that is not there is refused, not an error", taskbar.set_window_identity(0x7FFFFFF0, "a", "b", icon, "c") is False)

print("\n== in the program ==")
main_file = ROOT / PACKAGE / ("app.py" if PACKAGE == "depth_gui" else "gui.py")
source = main_file.read_text(encoding="utf-8")
main_body = source[source.rindex("\ndef main("):]
check("main() installs it once the application exists, before the first window is made",
      "taskbar" in source and 0 < main_body.index("setWindowIcon(app_icon())")
      < min(i for i in (main_body.find("_name_windows_on_taskbar(app)"), main_body.find(".install(app)")) if i > 0)
      < min(i for i in (main_body.find("open_window(argv)"), main_body.find("window = MainWindow()")) if i > 0))

print()
print("FAILED: " + ", ".join(FAILED) if FAILED else "all passed")
sys.exit(1 if FAILED else 0)
