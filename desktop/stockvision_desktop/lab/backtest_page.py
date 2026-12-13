"""DEV › Backtest: how a model did on the last week of 1-minute bars."""

import json

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from stockvision.lab import runs as lab_runs

from .. import theme
from ..chart.candlestick_item import CandlestickItem
from ..chart.chart_widget import IndexDateAxis, _style_axis
from ..widgets import StatTile

MAX_MARKERS = 600


def list_backtests():
    """[(label, path)] newest first, across every saved run."""
    if not lab_runs.LAB_DIR.exists():
        return []
    found = []
    for path in lab_runs.LAB_DIR.glob("*/backtests/*.json"):
        run_id = path.parent.parent.name
        try:
            name = json.loads((path.parent.parent / "metadata.json").read_text(encoding="utf-8")).get("name", run_id)
        except (OSError, ValueError):
            name = run_id
        found.append((path.stem, f"{name}  ·  backtest {path.stem}", str(path)))
    found.sort(reverse=True)
    return [(label, path) for _, label, path in found]


def _pct(value):
    return "—" if value is None else f"{value:.1%}"


class BacktestPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("labPage")
        self._data = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 24)
        layout.setSpacing(12)
        top = QHBoxLayout()
        title = QLabel("Backtest")
        title.setObjectName("pageTitle")
        top.addWidget(title)
        top.addStretch(1)
        self._picker = QComboBox()
        self._picker.setMinimumWidth(420)
        self._picker.currentIndexChanged.connect(self._on_pick)
        refresh = QPushButton("Refresh")
        refresh.setObjectName("secondaryButton")
        refresh.clicked.connect(self.reload_list)
        top.addWidget(self._picker)
        top.addWidget(refresh)
        layout.addLayout(top)
        self._subtitle = QLabel("Run a backtest from the Models page.")
        self._subtitle.setObjectName("pageSubtitle")
        layout.addWidget(self._subtitle)

        stats = QHBoxLayout()
        stats.setSpacing(10)
        self._tiles = {
            "hit_rate": StatTile("Hit rate"),
            "baseline": StatTile("Majority baseline"),
            "confident_hit_rate": StatTile("Hit rate, top 30% calls"),
            "ic": StatTile("IC (pred vs actual)"),
            "mae": StatTile("MAE (pp)"),
            "avg_pct": StatTile("Avg % per call (long/short)"),
            "calls": StatTile("Calls"),
        }
        for tile in self._tiles.values():
            stats.addWidget(tile)
        layout.addLayout(stats)

        splitter = QSplitter(Qt.Horizontal)
        self._table = QTableWidget(0, 6)
        self._table.setHorizontalHeaderLabels(["Ticker", "Calls", "Hit", "Baseline", "IC", "Avg %"])
        self._table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._table.verticalHeader().hide()
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SingleSelection)
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.setShowGrid(False)
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self._table.itemSelectionChanged.connect(self._on_ticker)
        splitter.addWidget(self._table)

        right = QWidget()
        r = QVBoxLayout(right)
        r.setContentsMargins(0, 0, 0, 0)
        r.setSpacing(6)
        self._latest = QLabel("")
        self._latest.setTextFormat(Qt.RichText)
        self._latest.setObjectName("latestCall")
        r.addWidget(self._latest)
        self._graphics = pg.GraphicsLayoutWidget()
        r.addWidget(self._graphics, 1)
        legend = QLabel(
            f"<span style='color:{theme.UP}'>▲▼ right call</span> &nbsp; <span style='color:{theme.DOWN}'>▲▼ wrong call</span>"
            f" &nbsp; <span style='color:{theme.MUTED}'>▲ = predicted up, ▼ = predicted down</span>"
        )
        legend.setTextFormat(Qt.RichText)
        legend.setObjectName("mutedLabel")
        r.addWidget(legend)
        splitter.addWidget(right)
        splitter.setSizes([440, 1100])
        layout.addWidget(splitter, 1)

        self._axes = [IndexDateAxis() for _ in range(3)]
        self._price = self._graphics.addPlot(row=0, col=0, axisItems={"bottom": self._axes[0]})
        self._equity = self._graphics.addPlot(row=1, col=0, axisItems={"bottom": self._axes[1]})
        self._calls = self._graphics.addPlot(row=2, col=0, axisItems={"bottom": self._axes[2]})
        for plot, title in (
            (self._price, "Test week, 1-minute"),
            (self._equity, "Cumulative % following one call at a time (long on ▲, short on ▼)"),
            (self._calls, "Predicted vs actual % move"),
        ):
            plot.showGrid(x=True, y=True, alpha=theme.GRID_ALPHA)
            plot.hideButtons()
            plot.setMenuEnabled(False)
            plot.getViewBox().setMouseEnabled(x=True, y=False)
            plot.setTitle(f"<span style='color:{theme.MUTED};font-size:9pt'>{title}</span>")
            for name in ("bottom", "left"):
                _style_axis(plot.getAxis(name))
        self._equity.setXLink(self._price)
        self._calls.setXLink(self._price)
        layout_ = self._graphics.ci.layout
        layout_.setRowStretchFactor(0, 3)
        layout_.setRowStretchFactor(1, 1)
        layout_.setRowStretchFactor(2, 1)
        self.reload_list()

    # ------------------------------------------------------------------ public

    def reload_list(self, select_path=None):
        current = select_path or self._picker.currentData()
        self._picker.blockSignals(True)
        self._picker.clear()
        for label, path in list_backtests():
            self._picker.addItem(label, path)
        index = self._picker.findData(current) if current else -1
        self._picker.setCurrentIndex(index if index >= 0 else (0 if self._picker.count() else -1))
        self._picker.blockSignals(False)
        self._on_pick()

    def load(self, path):
        self.reload_list(select_path=path)

    # ---------------------------------------------------------------- handlers

    def _on_pick(self, *_):
        path = self._picker.currentData()
        if not path:
            self._data = None
            self._table.setRowCount(0)
            return
        with open(path, encoding="utf-8") as handle:
            self._data = json.load(handle)
        d = self._data
        self._subtitle.setText(
            f"{d['model']} · {d['resolution']} bars → {d['horizon_minutes']}-minute calls · test week from {d['test_from'][:10]} · "
            f"a prediction every {d['stride']} min. The model never saw these days."
        )
        overall = d["overall"]
        better = (overall.get("hit_rate") or 0) - (overall.get("baseline") or 0)
        self._tiles["hit_rate"].set(_pct(overall.get("hit_rate")), theme.direction_color(better).name())
        self._tiles["baseline"].set(_pct(overall.get("baseline")))
        self._tiles["confident_hit_rate"].set(_pct(overall.get("confident_hit_rate")))
        self._tiles["ic"].set("—" if overall.get("ic") is None else f"{overall['ic']:+.3f}")
        self._tiles["mae"].set("—" if overall.get("mae") is None else f"{overall['mae']:.3f}")
        avg = overall.get("avg_pct")
        self._tiles["avg_pct"].set("—" if avg is None else f"{avg:+.4f}%", theme.direction_color(avg or 0).name())
        calls = overall.get("calls", overall.get("n", 0))
        self._tiles["calls"].set(f"{calls:,}", caption=f"Calls (of {overall.get('n', 0):,} minutes)")
        if overall.get("hit_rate") is None:
            self._tiles["hit_rate"].set("no calls", theme.MUTED)

        rows = sorted(d["per_ticker"].items(), key=lambda kv: -(kv[1].get("hit_rate") or 0))
        self._table.setRowCount(len(rows))
        for row, (ticker, m) in enumerate(rows):
            avg = m.get("avg_pct")
            cells = [ticker, f"{m.get('calls', m['n']):,}", _pct(m.get("hit_rate")), _pct(m.get("baseline")),
                     "—" if m.get("ic") is None else f"{m['ic']:+.3f}",
                     "—" if avg is None else f"{avg:+.4f}"]
            for col, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setData(Qt.UserRole, ticker)
                if col == 2 and m.get("hit_rate") is not None:
                    item.setForeground(theme.direction_color(m["hit_rate"] - (m.get("baseline") or 0.5)))
                if col == 5 and avg is not None:
                    item.setForeground(theme.direction_color(avg))
                self._table.setItem(row, col, item)
        if rows:
            self._table.selectRow(0)

    def _on_ticker(self):
        rows = self._table.selectionModel().selectedRows()
        if not rows or self._data is None:
            return
        ticker = self._table.item(rows[0].row(), 0).data(Qt.UserRole)
        self._draw(ticker, self._data["results"][ticker])

    def _draw(self, ticker, r):
        for plot in (self._price, self._equity, self._calls):
            plot.clear()
        bars = r["bars"]
        index = pd.to_datetime(bars["times"])
        x_of = {t: i for i, t in enumerate(bars["times"])}
        for axis in self._axes:
            axis.set_index(index, "1m")

        candles = CandlestickItem()
        candles.set_data(bars["open"], bars["high"], bars["low"], bars["close"])
        self._price.addItem(candles)

        predicted = np.asarray(r["predicted"], dtype=float)
        actual = np.asarray(r["actual"], dtype=float)
        xs = np.asarray([x_of.get(t, -1) for t in r["times"]])
        keep = xs >= 0
        xs, predicted, actual = xs[keep], predicted[keep], actual[keep]
        prices = np.asarray(r["price"], dtype=float)[keep]

        hits = np.sign(predicted) == np.sign(actual)
        pick = np.linspace(0, len(xs) - 1, min(MAX_MARKERS, len(xs))).astype(int) if len(xs) else []
        lows = np.asarray(bars["low"], dtype=float)
        highs = np.asarray(bars["high"], dtype=float)
        spots = []
        span = float(np.nanmax(highs) - np.nanmin(lows)) or 1.0
        for i in pick:
            up = predicted[i] > 0
            bar = int(xs[i])
            y = (lows[bar] - span * 0.012) if up else (highs[bar] + span * 0.012)
            tone = theme.UP if hits[i] else theme.DOWN
            spots.append({"pos": (bar, y), "symbol": "t1" if up else "t", "brush": pg.mkBrush(theme.color(tone, 0.85)), "pen": None, "size": 7})
        self._price.addItem(pg.ScatterPlotItem(spots=spots))
        self._price.setYRange(float(np.nanmin(lows)) - span * 0.04, float(np.nanmax(highs)) + span * 0.04, padding=0)

        # Follow one call at a time: take a call, hold it for the horizon, then take the next one.
        times = pd.to_datetime(np.asarray(r["times"])[keep])
        horizon = pd.Timedelta(minutes=self._data["horizon_minutes"])
        held, free_at = [], None
        for i, t in enumerate(times):
            if predicted[i] != 0 and (free_at is None or t >= free_at):
                held.append(i)
                free_at = t + horizon
        held = np.asarray(held, dtype=int)
        equity = np.cumsum(np.sign(predicted[held]) * actual[held]) if len(held) else np.array([])
        self._equity.addItem(pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen(theme.GRID, style=Qt.DashLine)))
        tone = theme.UP if (equity[-1] if len(equity) else 0) >= 0 else theme.DOWN
        if len(held):
            self._equity.plot(xs[held], equity, pen=pg.mkPen(tone, width=1.6), fillLevel=0, brush=theme.color(tone, 0.12))

        self._calls.addItem(pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen(theme.GRID, style=Qt.DashLine)))
        self._calls.plot(xs, actual, pen=pg.mkPen(theme.color(theme.MUTED, 0.6), width=1), name="actual")
        self._calls.plot(xs, predicted, pen=pg.mkPen(theme.ACCENT, width=1.4), name="predicted")
        self._price.setXRange(0, len(bars["times"]), padding=0.01)

        if len(xs):
            last = len(xs) - 1
            arrow = "▲" if predicted[last] > 0 else "▼"
            tone = theme.UP if predicted[last] > 0 else theme.DOWN
            verdict = "right" if hits[last] else "wrong"
            self._latest.setText(
                f"<b>{ticker}</b> &nbsp; last call of the week, {pd.Timestamp(r['times'][-1]):%a %b %d %H:%M}: "
                f"<span style='color:{tone}'><b>{arrow} {predicted[last]:+.4f}%</b></span> over the next "
                f"{self._data['horizon_minutes']} min · actually {actual[last]:+.3f}% ({verdict}) · price {prices[last]:,.2f}"
            )
