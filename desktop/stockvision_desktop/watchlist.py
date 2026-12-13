"""The side-panel watchlist, grouped by market sector.

Tickers sit under collapsible sector headers (GICS sectors plus Indices & ETFs
and Crypto; see ``sectors.py``). Each ticker is painted by ``WatchlistDelegate``
as a rounded card in the style of Robinhood/Koyfin watchlists: bold symbol, an
intraday sparkline against the previous close, the last price (green/red by its
one-minute move) and the day's change as a pill. Each header shows how many
tickers it holds and their average move today.
"""

import re
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from PySide6.QtCore import QAbstractTableModel, QModelIndex, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QKeySequence,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QMenu,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .market_data import fetch_quotes, lookup_symbol
from .sectors import OTHER, SECTOR_ORDER, sector_rank
from .settings import COLLAPSED_KEY, load_watchlist, read_list, save_watchlist, write_list
from .workers import run_in_pool

COLUMNS = ("Symbol", "Today", "Last", "Chg %")
SYMBOL, TREND, LAST, CHANGE_PCT = range(len(COLUMNS))
SPARKLINE_ROLE = Qt.UserRole + 1
BASELINE_ROLE = Qt.UserRole + 2
HEADER_ROLE = Qt.UserRole + 3  # True on sector header rows
COUNT_ROLE = Qt.UserRole + 4  # header: number of tickers in the group
GROUP_CHANGE_ROLE = Qt.UserRole + 5  # header: average day change % of the group
COLLAPSED_ROLE = Qt.UserRole + 6  # header: whether the group is collapsed
REFRESH_MS = 60_000
FLASH_MS = 900
CARD_HEIGHT = 50
HEADER_HEIGHT = 34
CARD_GAP = 4  # QListView spacing is applied on every side, so cards sit 2x this apart
TICKER_PATTERN = re.compile(r"^[A-Z0-9.^=\-]{1,15}$")

HEADER, TICKER = "header", "ticker"


@dataclass
class _Row:
    kind: str  # HEADER or TICKER
    name: str  # group name for headers, symbol for tickers
    group: str


def _normalize_groups(groups):
    """Accept ``[(group, [tickers])]`` or a plain ``[tickers]`` (one "Watchlist" group)."""
    groups = list(groups)
    if groups and all(isinstance(g, str) for g in groups):
        return [("Watchlist", groups)]
    return [(str(name), list(tickers)) for name, tickers in groups]


class WatchlistModel(QAbstractTableModel):
    """A flat list of rows: each group's header followed by its tickers.

    Quotes arrive in batches through ``update_quotes``. Collapsing a group is
    model state (so the delegate can draw the chevron); hiding the rows is the
    view's job.
    """

    def __init__(self, groups=(), parent=None):
        super().__init__(parent)
        self._rows = []
        seen = set()
        for name, tickers in _normalize_groups(groups):
            unique = []
            for ticker in (t.upper() for t in tickers):
                if ticker not in seen:
                    seen.add(ticker)
                    unique.append(ticker)
            if not unique:
                continue
            self._rows.append(_Row(HEADER, name, name))
            self._rows.extend(_Row(TICKER, t, name) for t in unique)
        self._quotes = {}
        self._collapsed = set()
        self._flash = {}  # ticker -> +1 / -1 for a brief highlight after a price change
        self._flash_timer = QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.setInterval(FLASH_MS)
        self._flash_timer.timeout.connect(self._clear_flash)

    # ------------------------------------------------------------- Qt model API

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self._rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(COLUMNS)

    def flags(self, index):
        if not index.isValid():
            return Qt.NoItemFlags
        if self._rows[index.row()].kind == HEADER:
            return Qt.ItemIsEnabled
        return Qt.ItemIsEnabled | Qt.ItemIsSelectable

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if orientation == Qt.Horizontal and role == Qt.DisplayRole:
            return COLUMNS[section]
        return None

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        row = self._rows[index.row()]
        if row.kind == HEADER:
            return self._header_data(row.name, index.column(), role)

        ticker = row.name
        quote = self._quotes.get(ticker)
        column = index.column()
        if role == Qt.DisplayRole:
            return self._display(ticker, quote, column)
        if role == HEADER_ROLE:
            return False
        if role == Qt.ForegroundRole and quote is not None:
            if column == LAST:
                return theme.direction_color(quote.minute_change)
            if column == CHANGE_PCT:
                return theme.direction_color(quote.day_change)
        if role == Qt.BackgroundRole and ticker in self._flash:
            return theme.color(theme.UP if self._flash[ticker] > 0 else theme.DOWN, 0.14)
        if role == SPARKLINE_ROLE and quote is not None:
            return quote.sparkline
        if role == BASELINE_ROLE and quote is not None and quote.day_change is not None:
            return quote.price - quote.day_change
        if role == Qt.ToolTipRole and quote is not None:
            minute = "n/a" if quote.minute_change is None else f"{quote.minute_change:+,.2f}"
            day = "n/a" if quote.day_change is None else f"{quote.day_change:+,.2f}"
            return f"{ticker} · {row.group}\n{quote.price:,.2f}\nLast minute: {minute}\nToday: {day}"
        if role == Qt.UserRole:
            return ticker
        return None

    def _header_data(self, group, column, role):
        if role == Qt.DisplayRole:
            return group if column == SYMBOL else None
        if role == HEADER_ROLE:
            return True
        if role == COUNT_ROLE:
            return len(self.group_tickers(group))
        if role == COLLAPSED_ROLE:
            return group in self._collapsed
        if role == GROUP_CHANGE_ROLE:
            moves = [
                q.day_change_pct
                for q in (self._quotes.get(t) for t in self.group_tickers(group))
                if q is not None and q.day_change_pct is not None
            ]
            return sum(moves) / len(moves) if moves else None
        if role == Qt.ToolTipRole:
            return f"{group}: click to {'expand' if group in self._collapsed else 'collapse'}"
        return None

    @staticmethod
    def _display(ticker, quote, column):
        if column == SYMBOL:
            return ticker
        if column == TREND:
            return None
        if quote is None:
            return "—"
        if column == LAST:
            arrow = ""
            if quote.minute_change:
                arrow = " ▲" if quote.minute_change > 0 else " ▼"
            return f"{quote.price:,.2f}{arrow}"
        pct = quote.day_change_pct
        return "—" if pct is None else f"{pct:+.2f}%"

    # ------------------------------------------------------------------ queries

    def tickers(self):
        return [r.name for r in self._rows if r.kind == TICKER]

    def groups(self):
        """``[(group, [tickers])]`` in display order."""
        result = []
        for row in self._rows:
            if row.kind == HEADER:
                result.append((row.name, []))
            else:
                result[-1][1].append(row.name)
        return result

    def group_names(self):
        return [r.name for r in self._rows if r.kind == HEADER]

    def group_tickers(self, group):
        return [r.name for r in self._rows if r.kind == TICKER and r.group == group]

    def group_of(self, ticker):
        row = self.row_of(ticker)
        return self._rows[row].group if row >= 0 else None

    def is_header(self, row):
        return 0 <= row < len(self._rows) and self._rows[row].kind == HEADER

    def ticker_at(self, row):
        if 0 <= row < len(self._rows) and self._rows[row].kind == TICKER:
            return self._rows[row].name
        return None

    def group_at(self, row):
        return self._rows[row].group if 0 <= row < len(self._rows) else None

    def quote(self, ticker):
        return self._quotes.get(ticker.upper()) if ticker else None

    def row_of(self, ticker):
        ticker = (ticker or "").upper()
        for i, row in enumerate(self._rows):
            if row.kind == TICKER and row.name == ticker:
                return i
        return -1

    def header_row(self, group):
        for i, row in enumerate(self._rows):
            if row.kind == HEADER and row.name == group:
                return i
        return -1

    # ----------------------------------------------------------------- collapse

    def is_collapsed(self, group):
        return group in self._collapsed

    def collapsed_groups(self):
        return [g for g in self.group_names() if g in self._collapsed]

    def set_collapsed(self, group, collapsed):
        if collapsed:
            self._collapsed.add(group)
        else:
            self._collapsed.discard(group)
        row = self.header_row(group)
        if row >= 0:
            self.dataChanged.emit(self.index(row, 0), self.index(row, len(COLUMNS) - 1))

    # ------------------------------------------------------------------ editing

    def add(self, ticker, group=OTHER):
        """Append ``ticker`` to ``group``, creating the group in sector order if needed."""
        ticker = ticker.upper()
        if self.row_of(ticker) >= 0:
            return False
        header = self.header_row(group)
        if header < 0:
            position = len(self._rows)
            for i, row in enumerate(self._rows):
                if row.kind == HEADER and sector_rank(row.name) > sector_rank(group):
                    position = i
                    break
            self.beginInsertRows(QModelIndex(), position, position + 1)
            self._rows[position:position] = [_Row(HEADER, group, group), _Row(TICKER, ticker, group)]
            self.endInsertRows()
        else:
            position = header + 1 + len(self.group_tickers(group))
            self.beginInsertRows(QModelIndex(), position, position)
            self._rows.insert(position, _Row(TICKER, ticker, group))
            self.endInsertRows()
        self._refresh_header(group)
        return True

    def remove(self, row):
        """Remove the ticker at ``row`` (and its group's header if it was the last one)."""
        ticker = self.ticker_at(row)
        if ticker is None:
            return None
        group = self._rows[row].group
        self.beginRemoveRows(QModelIndex(), row, row)
        self._rows.pop(row)
        self.endRemoveRows()
        self._quotes.pop(ticker, None)
        self._flash.pop(ticker, None)
        if not self.group_tickers(group):
            header = self.header_row(group)
            self.beginRemoveRows(QModelIndex(), header, header)
            self._rows.pop(header)
            self.endRemoveRows()
            self._collapsed.discard(group)
        else:
            self._refresh_header(group)
        return ticker

    def move(self, row, delta):
        """Move a ticker one place up or down within its group."""
        target = row + delta
        if delta not in (-1, 1) or self.ticker_at(row) is None or self.ticker_at(target) is None:
            return False
        if self._rows[row].group != self._rows[target].group:
            return False
        # Qt's destination is the row *before which* the item lands, counted before removal.
        destination = target if delta < 0 else target + 1
        if not self.beginMoveRows(QModelIndex(), row, row, QModelIndex(), destination):
            return False
        self._rows.insert(target, self._rows.pop(row))
        self.endMoveRows()
        return True

    def move_to_group(self, ticker, group):
        """Re-file ``ticker`` under ``group``, keeping its quote."""
        row = self.row_of(ticker)
        if row < 0 or self._rows[row].group == group:
            return False
        quote = self._quotes.get(ticker.upper())
        self.remove(row)
        self.add(ticker, group)
        if quote is not None:
            self.update_quotes({ticker.upper(): quote})
        return True

    def update_quotes(self, quotes):
        for ticker, quote in quotes.items():
            if self.row_of(ticker) < 0:
                continue
            old = self._quotes.get(ticker)
            if old is not None and quote.price != old.price:
                self._flash[ticker] = 1 if quote.price > old.price else -1
            self._quotes[ticker] = quote
        self._emit_all_changed()
        if self._flash:
            self._flash_timer.start()

    def _refresh_header(self, group):
        row = self.header_row(group)
        if row >= 0:
            self.dataChanged.emit(self.index(row, 0), self.index(row, len(COLUMNS) - 1))

    def _clear_flash(self):
        self._flash.clear()
        self._emit_all_changed()

    def _emit_all_changed(self):
        if self._rows:
            self.dataChanged.emit(self.index(0, 0), self.index(len(self._rows) - 1, len(COLUMNS) - 1))


class WatchlistDelegate(QStyledItemDelegate):
    """Paints sector headers and ticker cards (see the module docstring).

    The view lists column 0; a card's other values are read from sibling
    columns of the same row, so the model stays a plain table.
    """

    PAD = 12
    RADIUS = 10
    SYMBOL_WIDTH = 64
    PRICE_WIDTH = 88
    SPARK_MAX_WIDTH = 84

    def sizeHint(self, option, index):
        height = HEADER_HEIGHT if index.data(HEADER_ROLE) else CARD_HEIGHT
        return QSize(option.rect.width(), height)

    def paint(self, painter, option, index):
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        if index.data(HEADER_ROLE):
            self._paint_header(painter, option, index)
        else:
            self._paint_card(painter, option, index)
        painter.restore()

    # ------------------------------------------------------------------ header

    def _paint_header(self, painter, option, index):
        rect = QRectF(option.rect).adjusted(4, 10, -4, 0)  # extra space above each section
        hovered = bool(option.state & QStyle.State_MouseOver)
        collapsed = bool(index.data(COLLAPSED_ROLE))
        text_color = QColor(theme.TEXT if hovered else theme.MUTED)

        # Chevron: ▸ when collapsed, ▾ when open.
        cx, cy = rect.left() + 5, rect.center().y()
        chevron = QPainterPath()
        if collapsed:
            chevron.moveTo(cx - 2, cy - 4)
            chevron.lineTo(cx + 3, cy)
            chevron.lineTo(cx - 2, cy + 4)
        else:
            chevron.moveTo(cx - 4, cy - 2)
            chevron.lineTo(cx, cy + 3)
            chevron.lineTo(cx + 4, cy - 2)
        painter.setPen(QPen(text_color, 1.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(chevron)

        name_font = theme.ui_font(8.5, QFont.DemiBold)
        name_font.setLetterSpacing(QFont.PercentageSpacing, 108)
        painter.setFont(name_font)
        name = (index.data(Qt.DisplayRole) or "").upper()
        name_rect = rect.adjusted(16, 0, 0, 0)
        painter.setPen(text_color)
        painter.drawText(name_rect, Qt.AlignVCenter | Qt.AlignLeft, name)

        count_x = name_rect.left() + QFontMetrics(name_font).horizontalAdvance(name) + 8
        painter.setFont(theme.ui_font(8.5))
        painter.setPen(QColor(theme.SUBTLE))
        painter.drawText(QRectF(count_x, rect.top(), 40, rect.height()), Qt.AlignVCenter | Qt.AlignLeft, str(index.data(COUNT_ROLE) or 0))

        change = index.data(GROUP_CHANGE_ROLE)
        if change is not None:
            painter.setFont(theme.ui_font(8.5, QFont.DemiBold))
            painter.setPen(theme.direction_color(change))
            painter.drawText(rect.adjusted(0, 0, -8, 0), Qt.AlignVCenter | Qt.AlignRight, f"{change:+.2f}%")

    # -------------------------------------------------------------------- card

    def _paint_card(self, painter, option, index):
        card = QRectF(option.rect).adjusted(0.5, 0.5, -0.5, -0.5)
        selected = bool(option.state & QStyle.State_Selected)
        hovered = bool(option.state & QStyle.State_MouseOver)

        shape = QPainterPath()
        shape.addRoundedRect(card, self.RADIUS, self.RADIUS)
        if selected:
            background, border = QColor(theme.HOVER), theme.color(theme.ACCENT, 0.55)
        elif hovered:
            background, border = theme.color(theme.HOVER, 0.75), QColor(theme.BORDER)
        else:
            background, border = QColor(theme.CARD), theme.color(theme.BORDER, 0.6)
        painter.setPen(QPen(border, 1))
        painter.setBrush(background)
        painter.drawPath(shape)
        flash = index.data(Qt.BackgroundRole)
        if isinstance(flash, QColor):
            painter.setPen(Qt.NoPen)
            painter.setBrush(flash)
            painter.drawPath(shape)

        def cell(column, role=Qt.DisplayRole):
            return index.siblingAtColumn(column).data(role)

        def tone_of(column):
            value = cell(column, Qt.ForegroundRole)
            return value if isinstance(value, QColor) else QColor(theme.TEXT)

        inner = card.adjusted(self.PAD, 0, -self.PAD, 0)

        # Symbol, left.
        painter.setFont(theme.ui_font(10.5, QFont.DemiBold))
        painter.setPen(QColor(theme.TEXT))
        symbol_rect = QRectF(inner.left(), inner.top(), self.SYMBOL_WIDTH, inner.height())
        painter.drawText(symbol_rect, Qt.AlignVCenter | Qt.AlignLeft, cell(SYMBOL) or "")

        # Change pill, right; last price just left of it.
        pill = self._paint_pill(painter, inner, cell(CHANGE_PCT) or "—", tone_of(CHANGE_PCT))
        price_rect = QRectF(pill.left() - 8 - self.PRICE_WIDTH, inner.top(), self.PRICE_WIDTH, inner.height())
        price_text = cell(LAST) or "—"
        painter.setFont(theme.ui_font(10, QFont.Medium))
        painter.setPen(tone_of(LAST) if price_text != "—" else QColor(theme.SUBTLE))
        painter.drawText(price_rect, Qt.AlignVCenter | Qt.AlignRight, price_text)

        # Sparkline in the space between.
        spark_left = symbol_rect.right() + 6
        spark_right = min(price_rect.left() - 4, spark_left + self.SPARK_MAX_WIDTH)
        if spark_right - spark_left > 24:
            spark = QRectF(spark_left, card.top(), spark_right - spark_left, card.height())
            self._paint_sparkline(painter, spark, cell(TREND, SPARKLINE_ROLE), cell(TREND, BASELINE_ROLE))

    def _paint_pill(self, painter, area, text, tone):
        """Draw the change pill right-aligned in ``area``; returns the pill's rect."""
        font = theme.ui_font(9, QFont.DemiBold)
        painter.setFont(font)
        metrics = QFontMetrics(font)
        width = max(metrics.horizontalAdvance("+00.00%"), metrics.horizontalAdvance(text)) + 16
        height = 24
        pill = QRectF(area.right() - width, area.center().y() - height / 2, width, height)
        if text == "—":
            painter.setPen(QColor(theme.SUBTLE))
            painter.drawText(pill, Qt.AlignCenter, text)
            return pill
        painter.setPen(Qt.NoPen)
        painter.setBrush(theme.color(tone.name(), 0.15))
        painter.drawRoundedRect(pill, 6, 6)
        painter.setPen(tone)
        painter.drawText(pill, Qt.AlignCenter, text)
        return pill

    @staticmethod
    def _paint_sparkline(painter, rect, points, baseline):
        if not points or len(points) < 2:
            return
        values = np.asarray(points, dtype=float)
        area = QRectF(rect).adjusted(2, 13, -2, -13)
        lo, hi = float(values.min()), float(values.max())
        if baseline is not None:
            lo, hi = min(lo, baseline), max(hi, baseline)
        span = (hi - lo) or 1.0

        def to_point(i, v):
            x = area.left() + area.width() * i / (len(values) - 1)
            y = area.bottom() - (v - lo) / span * area.height()
            return QPointF(x, y)

        reference = baseline if baseline is not None else values[0]
        hex_tone = theme.UP if values[-1] >= reference else theme.DOWN

        line = QPainterPath(to_point(0, values[0]))
        for i, v in enumerate(values[1:], start=1):
            line.lineTo(to_point(i, v))

        fill = QPainterPath(line)
        fill.lineTo(area.right(), area.bottom())
        fill.lineTo(area.left(), area.bottom())
        fill.closeSubpath()
        gradient = QLinearGradient(area.topLeft(), area.bottomLeft())
        gradient.setColorAt(0.0, theme.color(hex_tone, 0.22))
        gradient.setColorAt(1.0, theme.color(hex_tone, 0.0))
        painter.setPen(Qt.NoPen)
        painter.setBrush(gradient)
        painter.drawPath(fill)

        if baseline is not None:
            y = to_point(0, baseline).y()
            painter.setPen(QPen(theme.color(theme.SUBTLE, 0.8), 1, Qt.DotLine))
            painter.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))

        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(theme.color(hex_tone, 0.95), 1.4))
        painter.drawPath(line)


class WatchlistWidget(QWidget):
    tickerSelected = Signal(str)
    quotesUpdated = Signal()
    message = Signal(str)

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.setObjectName("watchlistPanel")
        self._settings = settings
        self._busy = False
        self._last_update = None
        self.model = WatchlistModel(load_watchlist(settings), self)
        for group in read_list(settings, COLLAPSED_KEY, []):
            self.model.set_collapsed(group, True)

        self._input = QLineEdit()
        self._input.setPlaceholderText("Add symbol…")
        self._input.setClearButtonEnabled(True)
        self._input.returnPressed.connect(self.add_from_input)
        self._add_button = QPushButton("+")
        self._add_button.setObjectName("addButton")
        self._add_button.setCursor(Qt.PointingHandCursor)
        self._add_button.setToolTip("Add to watchlist (Enter). New symbols are filed under their sector.")
        self._add_button.clicked.connect(self.add_from_input)

        self._view = QListView()
        self._view.setObjectName("watchlistCards")
        self._view.setModel(self.model)
        self._view.setModelColumn(SYMBOL)
        self._view.setItemDelegate(WatchlistDelegate(self._view))
        self._view.setMouseTracking(True)
        self._view.setSpacing(CARD_GAP)
        self._view.setSelectionMode(QAbstractItemView.SingleSelection)
        self._view.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._view.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self._view.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._view.setFocusPolicy(Qt.StrongFocus)
        self._view.setFrameShape(QFrame.NoFrame)
        self._view.setContextMenuPolicy(Qt.CustomContextMenu)
        self._view.customContextMenuRequested.connect(self._show_context_menu)
        self._view.clicked.connect(self._on_clicked)
        self._view.selectionModel().currentRowChanged.connect(self._on_current_row_changed)
        QShortcut(QKeySequence.Delete, self._view, self.remove_selected, context=Qt.WidgetShortcut)
        for signal in (self.model.rowsInserted, self.model.rowsRemoved, self.model.rowsMoved):
            signal.connect(self._apply_collapsed)
        self._apply_collapsed()

        self._updated = QLabel("Waiting for prices…")
        self._updated.setObjectName("mutedLabel")

        add_row = QHBoxLayout()
        add_row.setSpacing(6)
        add_row.addWidget(self._input, 1)
        add_row.addWidget(self._add_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 8)
        layout.setSpacing(6)
        layout.addLayout(add_row)
        layout.addWidget(self._view, 1)
        layout.addWidget(self._updated)

        self._timer = QTimer(self)
        self._timer.setInterval(REFRESH_MS)
        self._timer.timeout.connect(self.refresh)

    # ------------------------------------------------------------------ public

    def start(self):
        self.refresh()
        self._timer.start()

    def current_ticker(self):
        return self.model.ticker_at(self._view.currentIndex().row())

    def select(self, ticker):
        row = self.model.row_of(ticker) if ticker else -1
        if row < 0:
            tickers = self.model.tickers()
            row = self.model.row_of(tickers[0]) if tickers else -1
        if row < 0:
            return
        group = self.model.group_at(row)
        if self.model.is_collapsed(group):
            self.set_group_collapsed(group, False)
        index = self.model.index(row, SYMBOL)
        self._view.setCurrentIndex(index)
        self._view.scrollTo(index)

    def set_group_collapsed(self, group, collapsed):
        self.model.set_collapsed(group, collapsed)
        self._apply_collapsed()
        self._save()

    def set_all_collapsed(self, collapsed):
        for group in self.model.group_names():
            self.model.set_collapsed(group, collapsed)
        self._apply_collapsed()
        self._save()

    def refresh(self):
        tickers = self.model.tickers()
        if self._busy or not tickers:
            return
        self._busy = True
        run_in_pool(fetch_quotes, tickers, on_result=self._on_quotes, on_error=self._on_quotes_failed)

    def add_from_input(self):
        ticker = self._input.text().strip().upper()
        if not ticker:
            return
        if not TICKER_PATTERN.match(ticker):
            self.message.emit(f"'{ticker}' doesn't look like a ticker symbol")
            return
        if self.model.row_of(ticker) >= 0:
            self._input.clear()
            self.select(ticker)
            self.message.emit(f"{ticker} is already in {self.model.group_of(ticker)}")
            return
        self._set_adding(True)
        self.message.emit(f"Looking up {ticker}…")
        run_in_pool(
            lookup_symbol,
            ticker,
            on_result=lambda found: self._on_lookup(ticker, found),
            on_error=lambda error: self._on_lookup_failed(ticker, error),
        )

    def remove_selected(self):
        row = self._view.currentIndex().row()
        if self.model.ticker_at(row) is None:
            return
        ticker = self.model.remove(row)
        self._save()
        self.message.emit(f"Removed {ticker} from the watchlist")

    def move_selected(self, delta):
        row = self._view.currentIndex().row()
        if self.model.move(row, delta):
            self._save()

    def move_selected_to(self, group):
        ticker = self.current_ticker()
        if ticker and self.model.move_to_group(ticker, group):
            self._save()
            self.select(ticker)
            self.message.emit(f"Moved {ticker} to {group}")

    # ---------------------------------------------------------------- handlers

    def _apply_collapsed(self, *_):
        for row in range(self.model.rowCount()):
            hidden = not self.model.is_header(row) and self.model.is_collapsed(self.model.group_at(row))
            self._view.setRowHidden(row, hidden)

    def _on_clicked(self, index):
        if self.model.is_header(index.row()):
            group = self.model.group_at(index.row())
            self.set_group_collapsed(group, not self.model.is_collapsed(group))

    def _on_current_row_changed(self, current, _previous):
        ticker = self.model.ticker_at(current.row()) if current.isValid() else None
        if ticker:
            self.tickerSelected.emit(ticker)

    def _on_quotes(self, quotes):
        self._busy = False
        self.model.update_quotes(quotes)
        self._last_update = datetime.now()
        self._update_footer()
        self.quotesUpdated.emit()

    def _update_footer(self):
        count = len(self.model.tickers())
        when = f"updated {self._last_update:%H:%M:%S}" if self._last_update else "waiting for prices…"
        self._updated.setText(f"{count} symbols  ·  {when}  ·  every {REFRESH_MS // 1000} s")

    def _on_quotes_failed(self, error):
        self._busy = False
        self._updated.setText("Price refresh failed — retrying next minute")
        self.message.emit(f"Price refresh failed: {error}")

    def _on_lookup(self, ticker, found):
        self._set_adding(False)
        if found is None:
            self.message.emit(f"No price data found for '{ticker}'")
            return
        quotes, group = found
        self.model.add(ticker, group)
        self.model.update_quotes(quotes)
        self._save()
        self._input.clear()
        self.select(ticker)
        self.quotesUpdated.emit()
        self.message.emit(f"Added {ticker} to {group}")

    def _on_lookup_failed(self, ticker, error):
        self._set_adding(False)
        self.message.emit(f"Couldn't look up '{ticker}': {error}")

    def _set_adding(self, adding):
        self._add_button.setEnabled(not adding)
        self._input.setEnabled(not adding)

    def _show_context_menu(self, pos):
        index = self._view.indexAt(pos)
        menu = QMenu(self)
        if index.isValid() and not self.model.is_header(index.row()):
            row = index.row()
            self._view.setCurrentIndex(index)
            group = self.model.group_at(row)
            menu.addAction("Move up", lambda: self.move_selected(-1)).setEnabled(self.model.group_at(row - 1) == group and not self.model.is_header(row - 1))
            menu.addAction("Move down", lambda: self.move_selected(1)).setEnabled(self.model.ticker_at(row + 1) is not None and self.model.group_at(row + 1) == group)
            move_to = menu.addMenu("Move to sector")
            for name in SECTOR_ORDER:
                if name != group:
                    move_to.addAction(name, lambda name=name: self.move_selected_to(name))
            menu.addSeparator()
            menu.addAction("Remove", self.remove_selected)
            menu.addSeparator()
        menu.addAction("Collapse all sectors", lambda: self.set_all_collapsed(True))
        menu.addAction("Expand all sectors", lambda: self.set_all_collapsed(False))
        menu.exec(self._view.viewport().mapToGlobal(pos))

    def _save(self):
        self._update_footer()
        save_watchlist(self._settings, self.model.groups())
        write_list(self._settings, COLLAPSED_KEY, self.model.collapsed_groups())
