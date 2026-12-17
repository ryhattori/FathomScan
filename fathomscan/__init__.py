"""FathomScan - multi-channel tile-scan acquisition for whole-slide fluorescence microscopy.

Built for the Zaber Nucleus stage.

Drives the Zaber stage/illuminator/filter turret and a FLIR camera together so
every captured frame is written to disk already tagged with the stage
coordinates and channel it came from.

Copyright (C) 2026 Ryoma Hattori

This program is free software: you can redistribute it and/or modify it under
the terms of the GNU General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version.

This program is distributed in the hope that it will be useful, but WITHOUT
ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
FOR A PARTICULAR PURPOSE.  See the GNU General Public License for more
details.

You should have received a copy of the GNU General Public License along with
this program.  If not, see <https://www.gnu.org/licenses/>.
"""

__version__ = "1.0.0"


def _windows_version_without_console() -> None:
    """platform.uname() asks Windows its version, before Python 3.12, by running `cmd /c ver`. A program with no
    console (pythonw.exe: the application and every one of its fit's processes) gets a console window for each:
    `import numba` (platform.machine()) in each of DEPTH's fit's 16 processes opened 16 command prompts at once on
    opening a folder (17 Dec 2026). The version is read here from sys.getwindowsversion() instead, which is what
    platform falls back on anyway; Python 3.12 and later run no command."""
    import platform
    import sys
    if sys.platform != "win32" or sys.version_info >= (3, 12) or not callable(getattr(platform, "_syscmd_ver", None)):
        return

    def _syscmd_ver(system="", release="", version="", supported_platforms=("win32", "win16", "dos")):
        v = sys.getwindowsversion()
        major, minor, build = v[:3]                               # as `ver` gives it (platform_version: kernel32.dll's)
        return system or "Microsoft Windows", release or f"{major}.{minor}.{build}", f"{major}.{minor}.{build}"

    platform._syscmd_ver = _syscmd_ver


_windows_version_without_console()


def _workers_without_console() -> None:
    """The fit's worker processes started with pythonw.exe when this program has no console: started as python.exe
    with none (the Updates button's restart, `python -m depth_gui` detached), each of its 16 workers - python.exe
    too, a console program - got a console window of its own on opening a folder and on rebuilding the brain (17 Dec
    2026, after an update). From a terminal they keep python.exe and print to it as before."""
    import sys
    if sys.platform != "win32":
        return
    from pathlib import Path
    exe = Path(sys.executable)
    windowless = exe.with_name("pythonw.exe")
    if exe.name.lower() != "python.exe" or not windowless.is_file():
        return
    try:
        import ctypes
        if ctypes.windll.kernel32.GetConsoleWindow():               # a console to share: as it is
            return
    except (AttributeError, OSError):
        return
    import multiprocessing
    multiprocessing.set_executable(str(windowless))


_workers_without_console()
