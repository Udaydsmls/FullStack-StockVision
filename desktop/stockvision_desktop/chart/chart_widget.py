"""The main chart: candles plus overlay indicators, with optional sub-panes.

Bars are plotted at integer x positions (0..n-1) rather than real timestamps,
so nights and weekends don't leave gaps; the bottom axis maps indexes back to
dates. The look follows TradingView-style charts: price axis on the right, a
faint grid, a tag marking the last price and a watermark of the symbol.
"""

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from .. import theme
from ..indicators import INDICATORS, INDICATORS_BY_KEY, PANE_ORDER, panes_for
from ..market_data import INTRADAY_INTERVALS
from .candlestick_item import CandlestickItem

DEFAULT_VISIBLE_BARS = 150
RIGHT_MARGIN_BARS = 10
AXIS_WIDTH = 72
PANE_TITLES = {"volume": "Volume", "rsi": "RSI 14", "macd": "MACD 12 26 9"}
INTERVAL_NAMES = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "1H", "1d": "1D", "1wk": "1W"}
VOLUME_ALPHA = 0.35
HISTOGRAM_ALPHA = 0.55
FILL_ALPHA = 0.06


class IndexDateAxis(pg.AxisItem):
    """Bottom axis that labels bar indexes with their timestamps."""

    def __init__(self, **kwargs):
        super().__init__(orientation="bottom", **kwargs)
        self._labels = []

    def set_index(self, index, interval):
        fmt = "%b %d %H:%M" if interval in INTRADAY_INTERVALS else "%b %d '%y"
        self._labels = [ts.strftime(fmt) for ts in index]

    def tickStrings(self, values, scale, spacing):
        labels = []
        for value in values:
            i = int(round(value))
            on_bar = abs(value - i) < 1e-6 and 0 <= i < len(self._labels)
            labels.append(self._labels[i] if on_bar else "")
        return labels


class CompactAxis(pg.AxisItem):
    """Axis that shows large numbers as 1.2M / 3.4B instead of 1.2e+06."""

    def tickStrings(self, values, scale, spacing):
        return [_compact(value * scale) for value in values]


def _style_axis(axis):
    axis.setPen(pg.mkPen(theme.GRID))
    axis.setTextPen(pg.mkPen(theme.MUTED))
    axis.setStyle(tickLength=0, tickTextOffset=8, tickFont=theme.ui_font(8.5))


class ChartView(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._readout = QLabel(" ")
        self._readout.setObjectName("chartReadout")
        self._readout.setTextFormat(Qt.RichText)
        self._graphics = pg.GraphicsLayoutWidget()
        self._graphics.ci.setContentsMargins(8, 2, 0, 6)
        self._graphics.ci.layout.setVerticalSpacing(6)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._readout)
        layout.addWidget(self._graphics, 1)

        self._ticker = ""
        self._interval = "1d"
        self._df = None
        self._active = []
        self._y_series = []
        self._overlay_values = []  # (label, colour, values) shown in the readout

        # Every pane is built once and kept alive; panes are shown/hidden by adding
        # them to or removing them from the layout. Destroying PlotItems that have
        # child items attached crashes PySide6, so they are never thrown away.
        self._panes = {}  # pane -> PlotItem (all of them)
        self._axes = {}  # pane -> IndexDateAxis
        self._crosshair = {}  # pane -> vertical InfiniteLine
        self._data_items = {}  # pane -> items to remove on the next render
        self._visible = []  # panes currently in the layout, top to bottom
        for pane in ("price",) + PANE_ORDER:
            self._build_pane(pane)
        self._panes["price"].sigXRangeChanged.connect(self._fit_price_y)

        self._mouse_proxy = pg.SignalProxy(
            self._graphics.scene().sigMouseMoved, rateLimit=60, slot=self._on_mouse_moved
        )
        self._render(keep_view=False)

    # ------------------------------------------------------------------ public

    def set_bars(self, ticker, interval, df, keep_view=False):
        self._ticker = ticker
        self._interval = interval
        self._df = df
        self._watermark.setText(f"{ticker}  ·  {INTERVAL_NAMES.get(interval, interval)}")
        self._place_watermark()
        self._render(keep_view=keep_view)

    def set_indicators(self, keys):
        self._active = [k for k in keys if k in INDICATORS_BY_KEY]
        self._render(keep_view=True)

    def clear(self):
        self._df = None
        self._render(keep_view=False)

    @property
    def bar_count(self):
        return 0 if self._df is None else len(self._df)

    # ---------------------------------------------------------------- building

    def _build_pane(self, pane):
        axis = IndexDateAxis()
        right = CompactAxis(orientation="right") if pane == "volume" else pg.AxisItem(orientation="right")
        plot = pg.PlotItem(axisItems={"bottom": axis, "right": right})
        plot.hideAxis("left")
        plot.showAxis("right")
        for item in (axis, right):
            _style_axis(item)
        right.setWidth(AXIS_WIDTH)
        plot.showGrid(x=True, y=True, alpha=theme.GRID_ALPHA)
        plot.hideButtons()
        plot.setMenuEnabled(False)
        plot.getViewBox().setMouseEnabled(x=True, y=False)

        if pane == "price":
            plot.disableAutoRange(axis="y")
            self._hline = pg.InfiniteLine(angle=0, movable=False, pen=self._crosshair_pen())
            self._hline.hide()
            plot.addItem(self._hline, ignoreBounds=True)

            self._last_line = pg.InfiniteLine(
                angle=0,
                movable=False,
                label="{value:,.2f}",
                labelOpts={"position": 0.995, "color": "#ffffff", "anchors": [(1, 0.5), (1, 0.5)]},
            )
            self._last_line.label.setFont(theme.ui_font(8.5, QFont.DemiBold))
            self._last_line.setZValue(5)
            self._last_line.hide()
            plot.addItem(self._last_line, ignoreBounds=True)

            self._watermark = pg.TextItem("", color=theme.color(theme.TEXT, 0.045), anchor=(0.5, 0.5))
            self._watermark.setFont(theme.ui_font(42, QFont.DemiBold))
            self._watermark.setParentItem(plot.getViewBox())
            self._watermark.setZValue(-100)
            plot.getViewBox().sigResized.connect(self._place_watermark)
        else:
            plot.setXLink(self._panes["price"])
            title = pg.TextItem(PANE_TITLES.get(pane, pane), color=theme.SUBTLE, anchor=(0, 0))
            title.setFont(theme.ui_font(8.5))
            title.setParentItem(plot.getViewBox())
            title.setPos(6, 2)
            specs = [ind for ind in INDICATORS if ind.pane == pane]
            for level in sorted({level for ind in specs for level in ind.levels}):
                guide = pg.InfiniteLine(pos=level, angle=0, pen=pg.mkPen(theme.GRID, style=Qt.DashLine))
                plot.addItem(guide, ignoreBounds=True)
            y_range = next((ind.y_range for ind in specs if ind.y_range), None)
            if y_range:
                plot.disableAutoRange(axis="y")
                plot.setYRange(*y_range, padding=0.08)
            else:
                plot.enableAutoRange(axis="y")
                plot.setAutoVisible(y=True)

        vline = pg.InfiniteLine(angle=90, movable=False, pen=self._crosshair_pen())
        vline.hide()
        plot.addItem(vline, ignoreBounds=True)

        self._panes[pane] = plot
        self._axes[pane] = axis
        self._crosshair[pane] = vline
        self._data_items[pane] = []

    def _show_panes(self, panes):
        """Put exactly ``panes`` in the layout, top to bottom."""
        if panes == self._visible:
            return
        layout = self._graphics.ci
        for pane in self._visible:
            layout.removeItem(self._panes[pane])
        for row, pane in enumerate(panes):
            layout.addItem(self._panes[pane], row=row, col=0)
        for row in range(len(self._panes)):
            stretch = 0 if row >= len(panes) else (4 if row == 0 else 1)
            layout.layout.setRowStretchFactor(row, stretch)
        self._visible = list(panes)

    def _add_data(self, pane, item, z=0):
        item.setZValue(z)
        self._panes[pane].addItem(item)
        self._data_items[pane].append(item)
        return item

    def _render(self, keep_view):
        price = self._panes["price"]
        old_x_range = price.getViewBox().viewRange()[0] if (keep_view and self._y_series) else None

        for pane, items in self._data_items.items():
            for item in items:
                self._panes[pane].removeItem(item)
            items.clear()
        self._y_series = []
        self._overlay_values = []

        panes = ["price"] + panes_for(self._active)
        self._show_panes(panes)
        index = self._df.index if self._df is not None else []
        for pane in panes:
            axis = self._axes[pane]
            is_last = pane == panes[-1]
            axis.set_index(index, self._interval)
            axis.setStyle(showValues=is_last)
            axis.setHeight(None if is_last else 0)

        df = self._df
        if df is None or df.empty:
            self._last_line.hide()
            self._readout.setText(" ")
            return

        x = np.arange(len(df), dtype=float)
        candles = CandlestickItem()
        candles.set_data(df["Open"], df["High"], df["Low"], df["Close"])
        self._add_data("price", candles, z=1)
        self._y_series = [df["Low"].to_numpy(dtype=float), df["High"].to_numpy(dtype=float)]

        for key in self._active:
            self._draw_indicator(INDICATORS_BY_KEY[key], df, x)

        self._update_last_price(df)

        n = len(df)
        price.setLimits(xMin=-20, xMax=n + 40)
        if old_x_range is not None:
            price.setXRange(*old_x_range, padding=0)
        else:
            # Empty space after the last bar keeps the last-price tag clear of the candles.
            price.setXRange(max(-1, n - DEFAULT_VISIBLE_BARS), n + RIGHT_MARGIN_BARS, padding=0)
        self._fit_price_y()
        self._show_bar(n - 1)

    def _draw_indicator(self, indicator, df, x):
        pane = indicator.pane
        values = indicator.compute(df)
        curves = {}
        for series in indicator.series:
            y = values[series.column].to_numpy(dtype=float)
            if series.kind == "line":
                curve = pg.PlotDataItem(x, y, pen=pg.mkPen(theme.color(series.color, 0.9), width=1.3))
                curves[series.column] = self._add_data(pane, curve, z=2)
                if pane == "price":
                    self._y_series.append(y)
                    self._overlay_values.append((series.label, series.color, y))
            elif series.kind == "bar":
                brushes = [pg.mkBrush(theme.color(theme.UP if v >= 0 else theme.DOWN, HISTOGRAM_ALPHA)) for v in y]
                self._add_data(pane, pg.BarGraphItem(x=x, height=y, width=0.64, brushes=brushes, pen=None))
            elif series.kind == "volume":
                rising = df["Close"].to_numpy() >= df["Open"].to_numpy()
                brushes = [pg.mkBrush(theme.color(theme.UP if up else theme.DOWN, VOLUME_ALPHA)) for up in rising]
                self._add_data(pane, pg.BarGraphItem(x=x, height=y, width=0.64, brushes=brushes, pen=None))

        if indicator.fill:
            first, second, fill_color = indicator.fill
            if first in curves and second in curves:
                fill = pg.FillBetweenItem(curves[first], curves[second], brush=pg.mkBrush(theme.color(fill_color, FILL_ALPHA)))
                self._add_data(pane, fill, z=-1)

    def _update_last_price(self, df):
        last = float(df["Close"].iloc[-1])
        previous = float(df["Close"].iloc[-2]) if len(df) > 1 else float(df["Open"].iloc[-1])
        hex_color = theme.UP if last >= previous else theme.DOWN
        self._last_line.setPen(pg.mkPen(theme.color(hex_color, 0.55), width=1, style=Qt.DotLine))
        self._last_line.label.fill = pg.mkBrush(theme.color(hex_color, 0.95))
        # The label skips text updates while hidden, so show the line before moving it.
        self._last_line.show()
        self._last_line.setValue(last)
        self._last_line.label.valueChanged()

    def _place_watermark(self, *_):
        box = self._panes["price"].getViewBox()
        self._watermark.setPos(box.width() / 2, box.height() / 2)

    @staticmethod
    def _crosshair_pen():
        return pg.mkPen(theme.color(theme.CROSSHAIR, 0.8), width=1, style=Qt.DashLine)

    # ------------------------------------------------------------- interaction

    def _fit_price_y(self, *_):
        """Scale the price axis to the candles (and overlays) currently in view."""
        price = self._panes.get("price")
        if price is None or not self._y_series:
            return
        lo, hi = price.getViewBox().viewRange()[0]
        n = len(self._y_series[0])
        start, stop = max(0, int(np.floor(lo))), min(n, int(np.ceil(hi)) + 1)
        if stop <= start:
            return
        window = np.concatenate([s[start:stop] for s in self._y_series])
        window = window[np.isfinite(window)]
        if window.size == 0:
            return
        ymin, ymax = float(window.min()), float(window.max())
        pad = (ymax - ymin) * 0.08 or abs(ymax) * 0.01 or 1.0
        price.setYRange(ymin - pad, ymax + pad, padding=0)

    def _on_mouse_moved(self, event):
        pos = event[0]
        if self._df is None or self._df.empty:
            return
        for pane in self._visible:
            plot = self._panes[pane]
            if not plot.sceneBoundingRect().contains(pos):
                continue
            point = plot.getViewBox().mapSceneToView(pos)
            i = int(round(point.x()))
            if not 0 <= i < len(self._df):
                return
            for line in self._crosshair.values():
                line.setPos(i)
                line.show()
            if pane == "price":
                self._hline.setPos(point.y())
                self._hline.show()
            else:
                self._hline.hide()
            self._show_bar(i)
            return

    def leaveEvent(self, event):
        for line in self._crosshair.values():
            line.hide()
        self._hline.hide()
        if self._df is not None and not self._df.empty:
            self._show_bar(len(self._df) - 1)
        super().leaveEvent(event)

    def _show_bar(self, i):
        """Write the O/H/L/C/V readout (and overlay values) above the chart for bar ``i``."""
        df = self._df
        row = df.iloc[i]
        previous_close = float(df["Close"].iloc[i - 1]) if i > 0 else float(row["Open"])
        change = float(row["Close"]) - previous_close
        pct = 100.0 * change / previous_close if previous_close else 0.0
        tone = theme.direction_color(change).name()
        fmt = "%a %b %d, %Y  %H:%M" if self._interval in INTRADAY_INTERVALS else "%a %b %d, %Y"
        subtle = theme.SUBTLE

        def field(label, value, value_color=theme.TEXT):
            return (
                f"<span style='color:{subtle}'>{label}</span>&nbsp;"
                f"<span style='color:{value_color}'>{value}</span>&nbsp;&nbsp;&nbsp;"
            )

        first_line = (
            f"<span style='color:{theme.MUTED}'>{df.index[i].strftime(fmt)}</span>&nbsp;&nbsp;&nbsp;&nbsp;"
            + field("O", f"{row['Open']:,.2f}", tone)
            + field("H", f"{row['High']:,.2f}", tone)
            + field("L", f"{row['Low']:,.2f}", tone)
            + field("C", f"{row['Close']:,.2f}", tone)
            + field("Vol", _compact(row["Volume"]))
            + f"<span style='color:{tone}'>{change:+,.2f}&nbsp;({pct:+.2f}%)</span>"
        )
        overlays = "".join(
            field(label, f"{values[i]:,.2f}" if np.isfinite(values[i]) else "—", color)
            for label, color, values in self._overlay_values
        )
        html = f"<div style='line-height:150%'>{first_line}"
        if overlays:
            html += f"<br>{overlays}"
        self._readout.setText(html + "</div>")


def _compact(value):
    value = float(value)
    for unit, size in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(value) >= size:
            return f"{value / size:.1f}{unit}"
    return f"{value:,.0f}"
