"""Colours, fonts and the Qt style sheet shared by every widget.

The palette is a muted slate dark theme in the style of TradingView and
Koyfin. Greens and reds are desaturated so the chart reads as calm rather than
neon, and the borders sit only a few shades above the background.
"""

import pyqtgraph as pg
from PySide6.QtGui import QColor, QFont, QPalette

# Surfaces, darkest to lightest.
BACKGROUND = "#141821"  # chart and window
PANEL = "#181d28"  # toolbar, side panel, status bar
CARD = "#1c2130"  # watchlist cards, a step above the side panel
RAISED = "#1f2533"  # inputs, menus, selected rows
HOVER = "#252c3c"
BORDER = "#252b39"
GRID = "#2a3141"

# Text.
TEXT = "#d6dae3"
MUTED = "#808899"
SUBTLE = "#5d6578"

# Accents.
ACCENT = "#6b8fe8"
UP = "#4caf8d"  # soft teal-green
DOWN = "#e0707a"  # soft coral-red
NEUTRAL = TEXT
CROSSHAIR = "#5d6578"

# Kept for code that predates the palette above.
GRID_ALPHA = 0.35

FONT_FAMILIES = ["Segoe UI Variable Text", "Segoe UI", "Inter", "Helvetica Neue", "Arial"]

STYLE_SHEET = f"""
* {{ outline: none; }}
QMainWindow, QDialog {{ background: {BACKGROUND}; }}
QWidget {{ color: {TEXT}; }}
QMainWindow::separator {{ background: {BORDER}; width: 1px; height: 1px; }}

/* ---------------- toolbar ---------------- */
QToolBar {{
    background: {PANEL}; border: none; border-bottom: 1px solid {BORDER};
    spacing: 6px; padding: 8px 12px;
}}
QToolBar::separator {{ background: {BORDER}; width: 1px; margin: 6px 6px; }}
QLabel#tickerTitle {{ font-size: 15pt; font-weight: 600; padding: 0 2px 0 4px; }}
QLabel#headerPrice {{ font-size: 13pt; font-weight: 500; padding: 0 2px 0 8px; }}
QLabel#fieldLabel {{ color: {SUBTLE}; padding: 0 2px 0 6px; }}

QFrame#segments {{ background: {RAISED}; border-radius: 8px; }}
QPushButton#segment {{
    background: transparent; border: none; border-radius: 6px;
    color: {MUTED}; padding: 4px 10px; font-weight: 500;
}}
QPushButton#segment:hover {{ color: {TEXT}; }}
QPushButton#segment:checked {{ background: {HOVER}; color: {TEXT}; }}

QToolButton, QPushButton {{
    background: transparent; border: 1px solid transparent; border-radius: 7px;
    padding: 5px 10px; color: {TEXT};
}}
QToolButton:hover, QPushButton:hover {{ background: {HOVER}; }}
QToolButton:pressed, QPushButton:pressed {{ background: {RAISED}; }}
QToolButton::menu-indicator {{ image: none; width: 0; }}
QPushButton#predictButton {{ border: 1px solid {BORDER}; color: {MUTED}; }}
QPushButton#predictButton:disabled {{ color: {SUBTLE}; border-color: {BORDER}; }}

QComboBox {{
    background: transparent; border: 1px solid transparent; border-radius: 7px;
    padding: 5px 8px; color: {TEXT}; min-height: 18px;
}}
QComboBox:hover {{ background: {HOVER}; }}
QComboBox::drop-down {{ border: none; width: 16px; }}
QComboBox QAbstractItemView {{
    background: {RAISED}; border: 1px solid {BORDER}; border-radius: 6px;
    selection-background-color: {HOVER}; padding: 4px;
}}

QLineEdit {{
    background: {RAISED}; border: 1px solid transparent; border-radius: 8px;
    padding: 7px 10px; selection-background-color: {ACCENT};
}}
QLineEdit:focus {{ border-color: {ACCENT}; }}
QPushButton#addButton {{
    background: {RAISED}; border-radius: 8px; padding: 6px 12px; font-size: 12pt; color: {MUTED};
}}
QPushButton#addButton:hover {{ background: {HOVER}; color: {TEXT}; }}

/* ---------------- menus & tooltips ---------------- */
QMenuBar {{ background: {PANEL}; padding: 2px 6px; }}
QMenuBar::item {{ padding: 4px 10px; border-radius: 5px; }}
QMenuBar::item:selected {{ background: {HOVER}; }}
QMenu {{ background: {RAISED}; border: 1px solid {BORDER}; border-radius: 8px; padding: 6px; }}
QMenu::item {{ padding: 6px 22px 6px 10px; border-radius: 5px; }}
QMenu::item:selected {{ background: {HOVER}; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 5px 8px; }}
QMenu::indicator {{ width: 14px; height: 14px; margin-left: 4px; }}
QToolTip {{
    background: {RAISED}; color: {TEXT}; border: 1px solid {BORDER};
    border-radius: 6px; padding: 6px 8px;
}}

/* ---------------- watchlist ---------------- */
QDockWidget {{ color: {MUTED}; }}
QDockWidget::title {{
    background: {PANEL}; padding: 10px 12px; text-align: left;
}}
QDockWidget::close-button, QDockWidget::float-button {{
    background: transparent; border: none; border-radius: 4px; padding: 2px;
}}
QDockWidget::close-button:hover, QDockWidget::float-button:hover {{ background: {HOVER}; }}
QWidget#watchlistPanel {{ background: {PANEL}; }}
QTableView {{ background: {PANEL}; border: none; selection-background-color: {RAISED}; }}
QListView#watchlistCards {{ background: {PANEL}; border: none; }}
QHeaderView {{ background: {PANEL}; }}
QHeaderView::section {{
    background: {PANEL}; color: {SUBTLE}; border: none; border-bottom: 1px solid {BORDER};
    padding: 6px 8px; font-size: 8.5pt;
}}
QLabel#mutedLabel {{ color: {SUBTLE}; font-size: 8.5pt; padding: 2px 4px; }}

/* ---------------- chart & status ---------------- */
QLabel#chartReadout {{ background: {BACKGROUND}; color: {TEXT}; padding: 8px 14px 4px 14px; }}
QStatusBar {{ background: {PANEL}; color: {MUTED}; border-top: 1px solid {BORDER}; }}
QStatusBar::item {{ border: none; }}

/* ---------------- DEV mode (model lab) ---------------- */
#labRoot QWidget {{ font-size: 10.5pt; }}
QPushButton#devButton {{
    border: 1px solid {BORDER}; border-radius: 7px; padding: 5px 14px; font-weight: 700;
    color: {MUTED}; letter-spacing: 1px;
}}
QPushButton#devButton:hover {{ color: {TEXT}; background: {HOVER}; }}
QPushButton#devButton:checked {{ background: {ACCENT}; border-color: {ACCENT}; color: #ffffff; }}
QWidget#labRoot, QWidget#labPage {{ background: {BACKGROUND}; }}
QScrollArea {{ background: {BACKGROUND}; border: none; }}
QListWidget#labNav {{
    background: {PANEL}; border: none; border-right: 1px solid {BORDER}; padding: 14px 8px; outline: none;
}}
QListWidget#labNav::item {{ padding: 10px 12px; border-radius: 8px; color: {MUTED}; margin: 1px 0; }}
QListWidget#labNav::item:selected {{ background: {HOVER}; color: {TEXT}; }}
QListWidget#labNav::item:hover:!selected {{ color: {TEXT}; }}
QLabel#pageTitle {{ font-size: 17pt; font-weight: 600; }}
QLabel#pageSubtitle {{ color: {MUTED}; padding-bottom: 4px; }}
QFrame#card {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 12px; }}
QFrame#card QLabel {{ background: transparent; }}
QLabel#cardTitle {{ font-size: 12pt; font-weight: 600; }}
QLabel#cardHint {{ color: {MUTED}; font-size: 9.5pt; }}
QLabel#formLabel {{ color: {MUTED}; }}
QLabel#latestCall {{ padding: 4px 2px; }}
QLabel#deviceLabel {{
    color: {MUTED}; background: {RAISED}; border-radius: 6px; padding: 4px 10px; font-size: 9.5pt;
}}
QLabel#deviceLabel[gpu="true"] {{ color: {UP}; background: rgba(76, 175, 141, 38); }}
QFrame#stat {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px; }}
QLabel#statValue {{ font-size: 15pt; font-weight: 600; background: transparent; }}
QLabel#statCaption {{ color: {MUTED}; font-size: 9pt; background: transparent; }}
QPushButton#primaryButton {{
    background: {ACCENT}; color: #ffffff; border: none; border-radius: 8px; padding: 8px 18px; font-weight: 600;
}}
QPushButton#primaryButton:hover {{ background: #7d9df0; }}
QPushButton#primaryButton:disabled {{ background: {RAISED}; color: {SUBTLE}; }}
QPushButton#secondaryButton {{
    background: {RAISED}; border: 1px solid {BORDER}; border-radius: 8px; padding: 6px 14px;
}}
QPushButton#secondaryButton:hover {{ background: {HOVER}; }}
QPushButton#secondaryButton:disabled {{ color: {SUBTLE}; }}
#labRoot QComboBox {{ background: {RAISED}; border: 1px solid transparent; border-radius: 7px; padding: 5px 8px; }}
#labRoot QComboBox:hover {{ border-color: {BORDER}; }}
QSpinBox, QDoubleSpinBox {{
    background: {RAISED}; border: 1px solid transparent; border-radius: 7px; padding: 4px 6px; min-height: 20px;
}}
QSpinBox:focus, QDoubleSpinBox:focus {{ border-color: {ACCENT}; }}
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
    width: 14px; border: none; background: transparent;
}}
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator, QListWidget::indicator {{
    width: 15px; height: 15px; border-radius: 4px; border: 1px solid {SUBTLE}; background: {RAISED};
}}
QCheckBox::indicator:checked, QListWidget::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QListWidget#sectorList, QListWidget#jobList {{
    background: {RAISED}; border: none; border-radius: 8px; padding: 4px; outline: none;
}}
QListWidget#sectorList::item {{ padding: 5px 6px; border-radius: 5px; }}
QListWidget#jobList {{ background: {PANEL}; }}
QListWidget#jobList::item {{ padding: 10px 10px; border-radius: 7px; margin: 1px 0; }}
QListWidget#jobList::item:selected {{ background: {HOVER}; color: {TEXT}; }}
QProgressBar {{ background: {RAISED}; border: none; border-radius: 4px; max-height: 8px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 4px; }}
QTableWidget {{
    background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px; alternate-background-color: {PANEL};
    selection-background-color: {HOVER}; selection-color: {TEXT}; gridline-color: {BORDER};
}}
QTableWidget::item {{ padding: 4px 8px; }}
QPlainTextEdit {{
    background: {BACKGROUND}; border: 1px solid {BORDER}; border-radius: 8px; color: {MUTED};
    font-family: Consolas, monospace; font-size: 9pt;
}}
QSplitter::handle {{ background: transparent; width: 12px; }}

QScrollBar:vertical {{ background: transparent; width: 8px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {GRID}; border-radius: 3px; min-height: 28px; }}
QScrollBar::handle:vertical:hover {{ background: {SUBTLE}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
"""


def color(hex_color, alpha=1.0):
    """A QColor from a hex string with an optional 0-1 opacity."""
    result = QColor(hex_color)
    result.setAlphaF(alpha)
    return result


def css_rgba(hex_color, alpha):
    """``rgba(...)`` for style sheets, which don't accept #AARRGGBB everywhere."""
    c = QColor(hex_color)
    return f"rgba({c.red()}, {c.green()}, {c.blue()}, {round(alpha * 255)})"


def direction_color(value):
    """Green for a rise, red for a fall, neutral for no change or no data."""
    if value is None or value == 0:
        return QColor(NEUTRAL)
    return QColor(UP if value > 0 else DOWN)


def ui_font(point_size=10.0, weight=QFont.Normal):
    font = QFont()
    font.setFamilies(FONT_FAMILIES)
    font.setPointSizeF(point_size)
    font.setWeight(weight)
    return font


def apply(app):
    app.setStyle("Fusion")
    app.setFont(ui_font(10))
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(BACKGROUND))
    palette.setColor(QPalette.WindowText, QColor(TEXT))
    palette.setColor(QPalette.Base, QColor(RAISED))
    palette.setColor(QPalette.AlternateBase, QColor(PANEL))
    palette.setColor(QPalette.Text, QColor(TEXT))
    palette.setColor(QPalette.PlaceholderText, QColor(SUBTLE))
    palette.setColor(QPalette.Button, QColor(RAISED))
    palette.setColor(QPalette.ButtonText, QColor(TEXT))
    palette.setColor(QPalette.Highlight, QColor(HOVER))
    palette.setColor(QPalette.HighlightedText, QColor(TEXT))
    palette.setColor(QPalette.ToolTipBase, QColor(RAISED))
    palette.setColor(QPalette.ToolTipText, QColor(TEXT))
    app.setPalette(palette)
    app.setStyleSheet(STYLE_SHEET)
    pg.setConfigOptions(antialias=True, background=BACKGROUND, foreground=MUTED)


def use_dark_title_bar(widget):
    """Windows 10/11: dark title bar tinted to match the toolbar."""
    import sys

    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes

        hwnd = wintypes.HWND(int(widget.winId()))
        dwm = ctypes.windll.dwmapi
        on = ctypes.c_int(1)
        dwm.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(on), ctypes.sizeof(on))  # immersive dark mode
        c = QColor(PANEL)
        colorref = ctypes.c_int(c.red() | (c.green() << 8) | (c.blue() << 16))
        dwm.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(colorref), ctypes.sizeof(colorref))  # caption colour (Win 11)
    except Exception:
        pass
