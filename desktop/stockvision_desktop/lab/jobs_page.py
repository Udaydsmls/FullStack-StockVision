"""DEV › Jobs: the queue of background jobs with progress, loss curves, trials and logs."""

import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import theme

STATUS_TONES = {
    "queued": theme.MUTED,
    "running": theme.ACCENT,
    "done": theme.UP,
    "failed": theme.DOWN,
    "cancelled": theme.SUBTLE,
}


class JobsPage(QWidget):
    openBacktest = Signal(str)  # path of a finished backtest
    openModels = Signal()

    def __init__(self, jobs, parent=None):
        super().__init__(parent)
        self.setObjectName("labPage")
        self._jobs = jobs
        self._items = {}  # job id -> QListWidgetItem
        self._current = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 24)
        layout.setSpacing(12)
        title = QLabel("Jobs")
        title.setObjectName("pageTitle")
        subtitle = QLabel("Training, searches, backtests and data updates run one after another in the background, even while you look at charts.")
        subtitle.setObjectName("pageSubtitle")
        layout.addWidget(title)
        layout.addWidget(subtitle)

        splitter = QSplitter(Qt.Horizontal)
        self._list = QListWidget()
        self._list.setObjectName("jobList")
        self._list.currentItemChanged.connect(self._on_select)
        splitter.addWidget(self._list)

        detail = QWidget()
        detail.setObjectName("card")
        d = QVBoxLayout(detail)
        d.setContentsMargins(18, 16, 18, 16)
        d.setSpacing(10)
        header = QHBoxLayout()
        self._title = QLabel("Select a job")
        self._title.setObjectName("cardTitle")
        self._status = QLabel("")
        header.addWidget(self._title, 1)
        header.addWidget(self._status)
        d.addLayout(header)
        self._progress = QProgressBar()
        self._progress.setTextVisible(False)
        d.addWidget(self._progress)
        self._message = QLabel("")
        self._message.setObjectName("mutedLabel")
        self._message.setWordWrap(True)
        d.addWidget(self._message)

        self._loss_plot = pg.PlotWidget()
        self._loss_plot.setMinimumHeight(200)
        self._loss_plot.showGrid(x=True, y=True, alpha=0.25)
        self._loss_plot.addLegend(offset=(-10, 10))
        self._loss_curve = self._loss_plot.plot([], [], pen=pg.mkPen(theme.ACCENT, width=2), name="train loss")
        self._val_curve = self._loss_plot.plot([], [], pen=pg.mkPen("#e3b25a", width=2), name="validation loss")
        self._loss_plot.setLabel("bottom", "epoch")
        d.addWidget(self._loss_plot)

        self._trials = QTableWidget(0, 4)
        self._trials.setHorizontalHeaderLabels(["Trial", "State", "Val loss", "Val hit"])
        self._trials.verticalHeader().hide()
        self._trials.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._trials.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self._trials.setMinimumHeight(180)
        d.addWidget(self._trials)

        self._result = QLabel("")
        self._result.setWordWrap(True)
        self._result.setTextFormat(Qt.RichText)
        d.addWidget(self._result)

        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setMaximumBlockCount(500)
        d.addWidget(self._log, 1)

        buttons = QHBoxLayout()
        self._cancel = QPushButton("Cancel job")
        self._cancel.setObjectName("secondaryButton")
        self._cancel.clicked.connect(lambda: self._current and self._jobs.cancel(self._current))
        self._open = QPushButton("")
        self._open.setObjectName("primaryButton")
        self._open.clicked.connect(self._open_result)
        buttons.addWidget(self._cancel)
        buttons.addStretch(1)
        buttons.addWidget(self._open)
        d.addLayout(buttons)
        splitter.addWidget(detail)
        splitter.setSizes([320, 900])
        layout.addWidget(splitter, 1)

        jobs.jobAdded.connect(self._on_added)
        jobs.jobChanged.connect(self._on_changed)
        self._show(None)

    def select(self, job):
        item = self._items.get(job.id)
        if item is not None:
            self._list.setCurrentItem(item)

    # ---------------------------------------------------------------- handlers

    def _on_added(self, job):
        item = QListWidgetItem()
        item.setData(Qt.UserRole, job.id)
        self._list.insertItem(0, item)
        self._items[job.id] = item
        self._update_item(job)
        if self._current is None:
            self._list.setCurrentItem(item)

    def _on_changed(self, job):
        self._update_item(job)
        if self._current is job:
            self._show(job)

    def _on_select(self, item, _previous):
        job = self._jobs.find(item.data(Qt.UserRole)) if item else None
        self._current = job
        self._show(job)

    def _update_item(self, job):
        item = self._items.get(job.id)
        if item is None:
            return
        progress = f" {job.progress:.0%}" if job.status == "running" and job.progress is not None else ""
        item.setText(f"{job.label}\n{job.status}{progress} · {job.created:%H:%M}")
        item.setForeground(theme.color(STATUS_TONES.get(job.status, theme.TEXT)) if job.status != "running" else theme.color(theme.TEXT))

    def _show(self, job):
        has = job is not None
        for widget in (self._progress, self._cancel, self._log):
            widget.setVisible(has)
        if not has:
            self._title.setText("No job selected")
            self._status.setText("")
            self._message.setText("Queue a training run, a Bayesian search or a backtest and it shows up here.")
            self._loss_plot.hide()
            self._trials.hide()
            self._result.setText("")
            self._open.hide()
            return
        self._title.setText(job.label)
        tone = STATUS_TONES.get(job.status, theme.TEXT)
        self._status.setText(job.status.upper())
        self._status.setStyleSheet(
            f"color: {tone}; background: {theme.css_rgba(tone, 0.15)}; border-radius: 6px; padding: 3px 8px; font-weight: 600;"
        )
        if job.progress is None and job.status == "running":
            self._progress.setRange(0, 0)
        else:
            self._progress.setRange(0, 1000)
            self._progress.setValue(int((job.progress or 0) * 1000))
        message = job.error if job.status == "failed" and job.error else job.message
        self._message.setText(f"{message}\nDevice: {job.device}" if job.device else message)
        self._cancel.setVisible(job.active)

        self._loss_plot.setVisible(job.kind == "train")
        if job.kind == "train":
            epochs = [e for e, *_ in job.epochs]
            self._loss_curve.setData(epochs, [l for _, l, _ in job.epochs])
            self._val_curve.setData(epochs, [v for *_, v in job.epochs])

        self._trials.setVisible(job.kind == "tune")
        if job.kind == "tune":
            self._trials.setRowCount(len(job.trials))
            for row, trial in enumerate(reversed(job.trials)):
                value = trial.get("value")
                hit = trial.get("val_hit")
                for col, text in enumerate(
                    [str(trial["number"]), trial["state"].lower(), "—" if value is None else f"{value:.4f}", "—" if hit is None else f"{hit:.1%}"]
                ):
                    self._trials.setItem(row, col, QTableWidgetItem(text))

        self._result.setText(self._describe_result(job))
        self._open.setVisible(job.status == "done" and job.kind in ("train", "backtest"))
        self._open.setText("View backtest" if job.kind == "backtest" else "Open in Models")

        lines = job.log[-200:]
        text = "\n".join(lines)
        if self._log.toPlainText() != text:
            self._log.setPlainText(text)
            self._log.verticalScrollBar().setValue(self._log.verticalScrollBar().maximum())

    @staticmethod
    def _describe_result(job):
        r = job.result
        if job.status != "done" or not r:
            return ""
        if job.kind == "train":
            v = r.get("validation") or {}
            hit, base = v.get("hit_rate"), v.get("baseline")
            if hit is None:
                return f"Saved <b>{r['name']}</b>. The model made no up/down calls on the validation data (flat forecast)."
            ic = v.get("ic")
            return (
                f"Saved <b>{r['name']}</b>. Validation: hit rate <b>{hit:.1%}</b> vs {base:.1%} for always guessing the "
                f"majority direction, IC {'—' if ic is None else f'{ic:+.3f}'}, MAE {v.get('mae') or 0:.3f} pp "
                f"over {v.get('calls', v.get('n', 0)):,} calls."
            )
        if job.kind == "backtest":
            o = r.get("overall") or {}
            if o.get("hit_rate") is None:
                return "Test week: the model made no up/down calls (flat forecast)."
            return f"Test week: hit rate <b>{o['hit_rate']:.1%}</b> vs baseline {o.get('baseline') or 0:.1%} over {o.get('calls', o.get('n', 0)):,} calls."
        if job.kind == "tune":
            return f"Best validation loss <b>{r['best_value']:.4f}</b> after {len(r['trials'])} trials."
        if job.kind == "update-data":
            return f"Updated {len(r.get('coverage', []))} caches."
        return ""

    def _open_result(self):
        job = self._current
        if job is None or not job.result:
            return
        if job.kind == "backtest" and job.result.get("path"):
            self.openBacktest.emit(job.result["path"])
        elif job.kind == "train":
            self.openModels.emit()
