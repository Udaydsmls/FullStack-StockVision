"""Application entry point: ``python -m stockvision_desktop`` or ``stockvision-desktop``."""

import sys

from PySide6.QtWidgets import QApplication

from . import theme
from .main_window import MainWindow
from .settings import APPLICATION, ORGANIZATION


def _set_windows_app_id():
    """Give the app its own taskbar group instead of python.exe's."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("StockVision.Desktop")
    except Exception:
        pass


def main(argv=None):
    _set_windows_app_id()
    app = QApplication(argv if argv is not None else sys.argv)
    app.setOrganizationName(ORGANIZATION)
    app.setApplicationName(APPLICATION)
    app.setApplicationDisplayName("StockVision")
    theme.apply(app)

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
