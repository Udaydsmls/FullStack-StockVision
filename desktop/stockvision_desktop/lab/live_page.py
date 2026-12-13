"""DEV › Live: follow a trained model's calls on live (yfinance-delayed) 1-minute bars."""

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
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from stockvision.lab import runs as lab_runs

from .. import theme
from ..widgets import StatTile

MAX_ROWS = 400


class LivePage(QWidget):
    def __init__(self, jobs, parent=None):
        super().__init__(parent)
        self.setObjectName("labPage")
        self._jobs = jobs
        self._job = None
        self._rows = {}  # (ticker, time) -> row items
        self._equity = []
        self._free_at = {}  # ticker -> time the previous counted call ends (no overlapping calls)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 24)
        layout.setSpacing(12)
        title = QLabel("Live test")
        title.setObjectName("pageTitle")
        subtitle = QLabel(
            "Each minute the model reads the newest 1-minute bar and calls the move over its horizon; every call is scored "
            "once the horizon has passed. yfinance's free data can lag the market by up to ~15 minutes."
        )
        subtitle.setObjectName("pageSubtitle")
        subtitle.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(subtitle)

        controls = QHBoxLayout()
        self._run = QComboBox()
        self._run.setMinimumWidth(380)
        self._run.currentIndexChanged.connect(self._on_run)
        self._tickers = QLineEdit()
        self._tickers.setPlaceholderText("Tickers, comma separated")
        self._start = QPushButton("Start")
        self._start.setObjectName("primaryButton")
        self._start.clicked.connect(self._toggle)
        reload = QPushButton("↻")
        reload.setObjectName("secondaryButton")
        reload.setToolTip("Reload the model list")
        reload.clicked.connect(self.reload_runs)
        controls.addWidget(QLabel("Model"))
        controls.addWidget(self._run, 2)
        controls.addWidget(reload)
        controls.addWidget(QLabel("Tickers"))
        controls.addWidget(self._tickers, 2)
        controls.addWidget(self._start)
        layout.addLayout(controls)

        stats = QHBoxLayout()
        self._tiles = {k: StatTile(c) for k, c in (("hit", "Hit rate"), ("resolved", "Scored calls"), ("pending", "Waiting to score"), ("age", "Data delay"))}
        for tile in self._tiles.values():
            stats.addWidget(tile)
        layout.addLayout(stats)

        self._table = QTableWidget(0, 6)
        self._table.setHorizontalHeaderLabels(["Bar time", "Ticker", "Call", "Price", "Actual", "Result"])
        self._table.verticalHeader().hide()
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.setShowGrid(False)
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self._table, 2)

        self._plot = pg.PlotWidget()
        self._plot.setMinimumHeight(160)
        self._plot.showGrid(x=True, y=True, alpha=0.25)
        self._plot.setTitle(f"<span style='color:{theme.MUTED};font-size:9pt'>Cumulative % following one call at a time per ticker</span>")
        self._curve = self._plot.plot([], [], pen=pg.mkPen(theme.ACCENT, width=1.6))
        layout.addWidget(self._plot, 1)

        jobs.jobEvent.connect(self._on_event)
        jobs.jobFinished.connect(self._on_finished)
        self.reload_runs()

    def reload_runs(self):
        current = self._run.currentData()
        self._run.blockSignals(True)
        self._run.clear()
        for run in lab_runs.list_runs():
            self._run.addItem(run.get("name", run["run_id"]), run)
        for i in range(self._run.count()):
            if current and self._run.itemData(i)["run_id"] == current["run_id"]:
                self._run.setCurrentIndex(i)
        self._run.blockSignals(False)
        self._on_run()

    def set_run(self, meta):
        self.reload_runs()
        for i in range(self._run.count()):
            if self._run.itemData(i)["run_id"] == meta["run_id"]:
                self._run.setCurrentIndex(i)
        self._on_run()

    def _on_run(self, *_):
        run = self._run.currentData()
        if run and self._job is None:
            self._tickers.setText(", ".join(run.get("tickers", [])[:8]))
        self._start.setEnabled(run is not None)

    def _toggle(self):
        if self._job is not None and self._job.active:
            self._jobs.cancel(self._job)
            return
        run = self._run.currentData()
        tickers = [t.strip().upper() for t in self._tickers.text().split(",") if t.strip()]
        if run is None or not tickers:
            return
        self._table.setRowCount(0)
        self._rows.clear()
        self._equity = []
        self._free_at = {}
        self._curve.setData([], [])
        for tile in self._tiles.values():
            tile.set("—")
        self._job = self._jobs.submit("live", f"{run.get('name', run['run_id'])} · {', '.join(tickers)}", {"run_id": run["run_id"], "tickers": tickers, "interval_s": 60})
        self._start.setText("Stop")
        self._run.setEnabled(False)

    def _on_event(self, job, event):
        if job is not self._job:
            return
        kind = event.get("type")
        if kind == "prediction":
            self._add_row(event)
            self._tiles["age"].set(f"{event.get('data_age_min', 0):.0f} min")
        elif kind == "resolved":
            self._resolve_row(event)
        elif kind == "status":
            hit = event.get("hit_rate")
            self._tiles["hit"].set("—" if hit is None else f"{hit:.0%}", None if hit is None else theme.direction_color(hit - 0.5).name())
            self._tiles["resolved"].set(str(event.get("resolved", 0)))
            self._tiles["pending"].set(str(event.get("pending", 0)))

    def _add_row(self, e):
        self._table.insertRow(0)
        up = e["predicted"] > 0
        tone = theme.direction_color(e["predicted"])
        cells = [
            pd.Timestamp(e["time"]).strftime("%a %H:%M"),
            e["ticker"],
            f"{'▲' if up else '▼'} {e['predicted']:+.3f}% in {e.get('horizon_minutes', '')} min",
            f"{e['price']:,.2f}",
            "…",
            "waiting",
        ]
        items = []
        for col, text in enumerate(cells):
            item = QTableWidgetItem(text)
            if col == 2:
                item.setForeground(tone)
            if col == 5:
                item.setForeground(theme.color(theme.MUTED))
            self._table.setItem(0, col, item)
            items.append(item)
        self._rows[(e["ticker"], e["time"])] = items
        while self._table.rowCount() > MAX_ROWS:
            self._table.removeRow(self._table.rowCount() - 1)

    def _resolve_row(self, e):
        items = self._rows.pop((e["ticker"], e["time"]), None)
        if items is not None:
            try:
                items[4].setText(f"{e['actual']:+.3f}%")
                items[4].setForeground(theme.direction_color(e["actual"]))
                verdict = "flat" if e.get("hit") is None else ("✓ right" if e["hit"] else "✗ wrong")
                items[5].setText(verdict)
                items[5].setForeground(theme.color(theme.MUTED if e.get("hit") is None else (theme.UP if e["hit"] else theme.DOWN)))
            except RuntimeError:
                pass  # the row scrolled out of the table
        start = pd.Timestamp(e["time"])
        free_at = self._free_at.get(e["ticker"])
        if e.get("hit") is not None and (free_at is None or start >= free_at):
            self._free_at[e["ticker"]] = start + pd.Timedelta(minutes=e.get("horizon_minutes") or 15)
            self._equity.append((self._equity[-1] if self._equity else 0.0) + float(np.sign(e["predicted"]) * e["actual"]))
            self._curve.setData(list(range(len(self._equity))), self._equity)

    def _on_finished(self, job):
        if job is self._job:
            self._start.setText("Start")
            self._run.setEnabled(True)
            self._job = None
