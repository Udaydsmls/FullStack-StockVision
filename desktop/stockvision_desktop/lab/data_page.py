"""DEV › Data: what the local bar cache holds, and a way to top it up."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from stockvision.lab import bars as lab_bars

from ..workers import run_in_pool

RESOLUTION_ORDER = ("1m", "5m", "15m", "1h")


def coverage_rows(tickers):
    rows = []
    for ticker in tickers:
        cells = {r: lab_bars.coverage(ticker, r) for r in RESOLUTION_ORDER}
        rows.append((ticker, cells))
    return rows


class DataPage(QWidget):
    def __init__(self, jobs, groups_provider, parent=None):
        super().__init__(parent)
        self.setObjectName("labPage")
        self._jobs = jobs
        self._groups = groups_provider
        self._job = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 24)
        layout.setSpacing(12)
        title = QLabel("Data")
        title.setObjectName("pageTitle")
        subtitle = QLabel(
            "Every download is merged into a local cache, so history keeps growing past yfinance's limits "
            "(about 30 days of 1-minute bars, 60 days of 5/15-minute, 2 years of hourly). Update regularly to collect more."
        )
        subtitle.setObjectName("pageSubtitle")
        subtitle.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(subtitle)

        controls = QHBoxLayout()
        self._scope = QComboBox()
        self._checks = {}
        for resolution in RESOLUTION_ORDER:
            box = QCheckBox(resolution)
            box.setChecked(True)
            self._checks[resolution] = box
        self._update = QPushButton("Update cache")
        self._update.setObjectName("primaryButton")
        self._update.clicked.connect(self._run_update)
        refresh = QPushButton("Refresh table")
        refresh.setObjectName("secondaryButton")
        refresh.clicked.connect(self.reload)
        controls.addWidget(QLabel("Symbols"))
        controls.addWidget(self._scope)
        for box in self._checks.values():
            controls.addWidget(box)
        controls.addStretch(1)
        controls.addWidget(refresh)
        controls.addWidget(self._update)
        layout.addLayout(controls)

        self._table = QTableWidget(0, 6)
        self._table.setHorizontalHeaderLabels(["Ticker", "Sector", "1m", "5m", "15m", "1h"])
        self._table.verticalHeader().hide()
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.setShowGrid(False)
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self._table, 1)
        self._status = QLabel("")
        self._status.setObjectName("mutedLabel")
        layout.addWidget(self._status)

        jobs.jobChanged.connect(self._on_job)
        jobs.jobFinished.connect(lambda job: job is self._job and self.reload())
        self.refresh_groups()

    def refresh_groups(self):
        current = self._scope.currentData()
        self._scope.blockSignals(True)
        self._scope.clear()
        self._scope.addItem("Whole watchlist", "__all__")
        for name, _ in self._groups():
            self._scope.addItem(name, name)
        index = self._scope.findData(current) if current else 0
        self._scope.setCurrentIndex(max(0, index))
        self._scope.blockSignals(False)

    def _tickers(self):
        groups = self._groups()
        choice = self._scope.currentData()
        if choice == "__all__":
            return [t for _, tickers in groups for t in tickers]
        return dict(groups).get(choice, [])

    def reload(self):
        groups = self._groups()
        sector_of = {t: name for name, tickers in groups for t in tickers}
        tickers = [t for _, members in groups for t in members]
        self._status.setText("Reading the cache…")
        run_in_pool(coverage_rows, tickers, on_result=lambda rows: self._fill(rows, sector_of), on_error=self._status.setText)

    def _fill(self, rows, sector_of):
        self._table.setRowCount(len(rows))
        total = 0
        for row, (ticker, cells) in enumerate(rows):
            self._table.setItem(row, 0, QTableWidgetItem(ticker))
            self._table.setItem(row, 1, QTableWidgetItem(sector_of.get(ticker, "")))
            for col, resolution in enumerate(RESOLUTION_ORDER, start=2):
                c = cells[resolution]
                total += c["bars"]
                text = "—" if not c["bars"] else f"{c['bars']:,} bars · {c['sessions']} sessions · to {c['last'][:10]}"
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignVCenter | Qt.AlignLeft)
                self._table.setItem(row, col, item)
        self._status.setText(f"{total:,} cached bars across {len(rows)} symbols")

    def _run_update(self):
        resolutions = [r for r, box in self._checks.items() if box.isChecked()]
        tickers = self._tickers()
        if not resolutions or not tickers:
            return
        label = self._scope.currentText()
        self._job = self._jobs.submit("update-data", f"{label} · {', '.join(resolutions)}", {"tickers": tickers, "resolutions": resolutions})
        self._update.setEnabled(False)

    def _on_job(self, job):
        if job is not self._job:
            return
        if job.active:
            self._status.setText(job.message or "Updating…")
        else:
            self._update.setEnabled(True)
            self._status.setText(f"Update {job.status}.")
