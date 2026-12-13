"""DEV › Models: the library of trained runs, with backtest / live-test / delete."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from stockvision.lab import runs as lab_runs

from .. import theme

COLUMNS = ("Name", "Model", "Trained on", "Bars → horizon", "Val hit", "Baseline", "IC", "Created")


def _pct(value):
    return "—" if value is None else f"{value:.1%}"


class ModelsPage(QWidget):
    backtestSubmitted = Signal(object)
    liveRequested = Signal(dict)  # run metadata

    def __init__(self, jobs, parent=None):
        super().__init__(parent)
        self.setObjectName("labPage")
        self._jobs = jobs
        self._runs = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 24)
        layout.setSpacing(12)
        title = QLabel("Models")
        title.setObjectName("pageTitle")
        subtitle = QLabel("Every finished training run. Backtest one on the last week of 1-minute bars, or follow it live.")
        subtitle.setObjectName("pageSubtitle")
        layout.addWidget(title)
        layout.addWidget(subtitle)

        self._table = QTableWidget(0, len(COLUMNS))
        self._table.setHorizontalHeaderLabels(COLUMNS)
        self._table.verticalHeader().hide()
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SingleSelection)
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.setShowGrid(False)
        self._table.setAlternatingRowColors(True)
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        self._table.verticalHeader().setDefaultSectionSize(34)
        self._table.itemSelectionChanged.connect(self._update_buttons)
        self._table.itemDoubleClicked.connect(lambda *_: self._backtest())
        layout.addWidget(self._table, 1)

        self._detail = QLabel("")
        self._detail.setObjectName("mutedLabel")
        self._detail.setWordWrap(True)
        layout.addWidget(self._detail)

        buttons = QHBoxLayout()
        refresh = QPushButton("Refresh")
        refresh.setObjectName("secondaryButton")
        refresh.clicked.connect(self.reload)
        self._delete = QPushButton("Delete")
        self._delete.setObjectName("secondaryButton")
        self._delete.clicked.connect(self._delete_run)
        buttons.addWidget(refresh)
        buttons.addWidget(self._delete)
        buttons.addStretch(1)
        buttons.addWidget(QLabel("Predict every"))
        self._stride = QSpinBox()
        self._stride.setRange(1, 60)
        self._stride.setValue(1)
        self._stride.setSuffix(" min")
        self._stride.setToolTip("1 = a prediction every minute of the test week. Statistical models are much slower, so use 15+.")
        buttons.addWidget(self._stride)
        self._backtest_button = QPushButton("Backtest on last week")
        self._backtest_button.setObjectName("primaryButton")
        self._backtest_button.clicked.connect(self._backtest)
        self._live_button = QPushButton("Live test")
        self._live_button.setObjectName("secondaryButton")
        self._live_button.clicked.connect(self._live)
        buttons.addWidget(self._backtest_button)
        buttons.addWidget(self._live_button)
        layout.addLayout(buttons)

        jobs.jobFinished.connect(lambda job: job.kind == "train" and job.status == "done" and self.reload())
        self.reload()

    def reload(self):
        selected = self.selected()
        self._runs = lab_runs.list_runs()
        self._table.setRowCount(len(self._runs))
        for row, run in enumerate(self._runs):
            validation = run.get("validation") or {}
            cells = [
                run.get("name", run["run_id"]),
                f"{run['model']} · {run.get('family', '')}",
                f"{(run.get('scope') or {}).get('label', '')} ({len(run.get('tickers', []))})",
                f"{run['resolution']} → {run['horizon_minutes']} min",
                _pct(validation.get("hit_rate")),
                _pct(validation.get("baseline")),
                "—" if validation.get("ic") is None else f"{validation['ic']:+.3f}",
                run.get("created", "").replace("T", " ")[:16],
            ]
            for col, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setData(Qt.UserRole, run["run_id"])
                if col == 4 and validation.get("hit_rate") is not None and validation.get("baseline") is not None:
                    item.setForeground(theme.direction_color(validation["hit_rate"] - validation["baseline"]))
                self._table.setItem(row, col, item)
        if selected:
            for row, run in enumerate(self._runs):
                if run["run_id"] == selected["run_id"]:
                    self._table.selectRow(row)
        elif self._runs:
            self._table.selectRow(0)
        self._update_buttons()

    def selected(self):
        rows = self._table.selectionModel().selectedRows() if self._table.selectionModel() else []
        return self._runs[rows[0].row()] if rows and rows[0].row() < len(self._runs) else None

    def _update_buttons(self):
        run = self.selected()
        for button in (self._delete, self._backtest_button, self._live_button):
            button.setEnabled(run is not None)
        if run is None:
            self._detail.setText("No trained models yet: queue one on the Train page." if not self._runs else "")
            return
        params = ", ".join(f"{k}={v}" for k, v in run.get("params", {}).items())
        tickers = ", ".join(run.get("tickers", [])[:20]) + (" …" if len(run.get("tickers", [])) > 20 else "")
        self._detail.setText(f"{run['run_id']} · tickers: {tickers}\nSettings: {params}")
        if run.get("backend") != "keras" and self._stride.value() < 15:
            self._stride.setValue(15)

    def _backtest(self):
        run = self.selected()
        if run is None:
            return
        cfg = {"run_id": run["run_id"], "stride": self._stride.value()}
        job = self._jobs.submit("backtest", run.get("name", run["run_id"]), cfg)
        self.backtestSubmitted.emit(job)

    def _live(self):
        run = self.selected()
        if run is not None:
            self.liveRequested.emit(run)

    def _delete_run(self):
        run = self.selected()
        if run is None:
            return
        answer = QMessageBox.question(self, "Delete model", f"Delete '{run.get('name', run['run_id'])}' and its backtests?")
        if answer == QMessageBox.Yes:
            lab_runs.delete_run(run["run_id"])
            self.reload()
