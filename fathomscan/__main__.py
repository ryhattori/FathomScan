"""python -m fathomscan (run_fathomscan.bat): a small window at once, then the application. Its code takes 4-7 s
to load before its window can show - the stage's library 2.3 s, scipy 0.6 s, more just after a restart - and
nothing on the screen meanwhile reads as a launch that failed.

The application's code is loaded only when this runs as the program: the atlas's worker processes (spawned) load
this module again, and need none of it."""
import sys


def _splash():
    """The splash window (the application's mark, 'Starting FathomScan...'), or None if it cannot be shown."""
    try:
        if sys.platform == "win32":                             # as gui._claim_taskbar_identity: before any window
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("HattoriLab.FathomScan")
        from pathlib import Path

        from PySide6.QtCore import Qt
        from PySide6.QtGui import QPixmap
        from PySide6.QtWidgets import QApplication, QSplashScreen
        app = QApplication(sys.argv)
        splash = QSplashScreen(QPixmap(str(Path(__file__).resolve().parent / "assets" / "fathomscan-256.png")))
        splash.showMessage("Starting FathomScan...", Qt.AlignBottom | Qt.AlignHCenter, Qt.white)
        splash.show()
        app.processEvents()
        return splash
    except Exception:                                           # noqa: BLE001 - only a courtesy
        return None


if __name__ == "__main__":
    _shown = _splash()
    from .gui import main
    sys.exit(main(splash=_shown))
