"""DEV › Train: scope, data, model, hyperparameters, Bayesian search, queue training."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QBoxLayout,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from stockvision.lab import bars as lab_bars
from stockvision.lab.params import DEFAULT_HORIZON, is_neural, param_specs, valid_horizons
from stockvision.models import MODELS

from ..widgets import Card, CorrelationBars, SegmentedControl
from .param_form import ParamForm

RESOLUTION_LABELS = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "1H"}
FAMILY_ORDER = ("Attention", "Recurrent", "Convolutional", "Baseline", "Statistical")
DEFAULT_MODEL = "attn_lstm"


def history_estimate(resolution):
    """(sessions, bars per stock) yfinance can give for training after the embargo."""
    days = lab_bars.MAX_LOOKBACK_DAYS[resolution] - lab_bars.EMBARGO_DAYS
    sessions = int(days * 5 / 7)
    per_session = 390 / lab_bars.RESOLUTIONS[resolution]
    return sessions, int(sessions * per_session)


class TrainPage(QScrollArea):
    """Everything needed to set up a training run. Jobs are submitted to the shared JobManager."""

    jobSubmitted = Signal(object)

    def __init__(self, jobs, groups_provider, parent=None):
        super().__init__(parent)
        self._jobs = jobs
        self._groups = groups_provider
        self._tune_job = None
        self._correlate_job = None
        self._best_params = None
        self.setWidgetResizable(True)
        self.setFrameShape(QScrollArea.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        content = QWidget()
        content.setObjectName("labPage")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(24, 20, 24, 24)
        layout.setSpacing(16)
        title = QLabel("Train a model")
        title.setObjectName("pageTitle")
        subtitle = QLabel(
            f"Training never sees the last {lab_bars.EMBARGO_DAYS} days; the last {lab_bars.TEST_DAYS} days of 1-minute "
            "bars are kept for the backtest."
        )
        subtitle.setObjectName("pageSubtitle")
        subtitle.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(subtitle)
        self._device = QLabel("Checking for a GPU…")
        self._device.setObjectName("deviceLabel")
        layout.addWidget(self._device, 0, Qt.AlignLeft)
        self._probe_device()

        row = QBoxLayout(QBoxLayout.LeftToRight)
        self._columns = row
        row.setSpacing(16)
        left = QVBoxLayout()
        left.setSpacing(16)
        right = QVBoxLayout()
        right.setSpacing(16)
        left.addWidget(self._build_scope_card())
        left.addWidget(self._build_data_card())
        left.addStretch(1)
        right.addWidget(self._build_model_card())
        right.addWidget(self._build_tune_card())
        right.addStretch(1)
        row.addLayout(left, 5)
        row.addLayout(right, 6)
        layout.addLayout(row)
        layout.addWidget(self._build_footer())
        self.setWidget(content)

        self._jobs.jobChanged.connect(self._on_job_changed)
        self._jobs.jobFinished.connect(self._on_job_finished)
        self.refresh_groups()
        self._on_model_changed()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Side by side when there is room, stacked when the window is narrow.
        direction = QBoxLayout.LeftToRight if self.viewport().width() >= 1200 else QBoxLayout.TopToBottom
        if self._columns.direction() != direction:
            self._columns.setDirection(direction)

    def _probe_device(self):
        """Ask the runner (without loading Keras here) which device training will use."""
        from .lab_process import LabProcess

        probe = LabProcess(self)

        def on_event(event):
            if event.get("type") == "result":
                info = event.get("data") or {}
                gpu = info.get("device") == "gpu"
                extra = f" · {info['memory_gb']} GB" if info.get("memory_gb") else ""
                self._device.setText(f"{'⚡ GPU' if gpu else 'CPU'}: {info.get('label', 'unknown')}{extra}")
                self._device.setProperty("gpu", gpu)
                self._device.style().unpolish(self._device)
                self._device.style().polish(self._device)

        probe.event.connect(on_event)
        probe.finished.connect(lambda _code: probe.deleteLater())
        probe.start("device", {})

    # ------------------------------------------------------------------- cards

    def _build_scope_card(self):
        card = Card("What to train on", "One stock, or pool several sectors so the model sees many more examples.")
        self._scope_mode = SegmentedControl({"stock": "Single stock", "sectors": "Sectors"}, "stock", self._on_scope_mode)
        card.body.addWidget(self._scope_mode, 0, Qt.AlignLeft)

        stock_page = QWidget()
        self._stock_page = stock_page
        stock_layout = QHBoxLayout(stock_page)
        stock_layout.setContentsMargins(0, 0, 0, 0)
        self._stock = QComboBox()
        self._stock.setEditable(True)
        self._stock.setInsertPolicy(QComboBox.NoInsert)
        self._stock.currentTextChanged.connect(self._update_summary)
        stock_layout.addWidget(QLabel("Symbol"))
        stock_layout.addWidget(self._stock, 1)
        card.body.addWidget(stock_page)

        self._sector_list = QListWidget()
        self._sector_list.setObjectName("sectorList")
        self._sector_list.setMinimumHeight(190)
        self._sector_list.itemChanged.connect(self._update_summary)
        self._sector_list.hide()
        card.body.addWidget(self._sector_list)

        corr = QHBoxLayout()
        corr.setSpacing(8)
        self._corr_button = QPushButton("Find correlated sectors")
        self._corr_button.setObjectName("secondaryButton")
        self._corr_button.setToolTip("Correlate returns over the training span and suggest sectors that move with your target")
        self._corr_button.clicked.connect(self._run_correlation)
        self._threshold = QDoubleSpinBox()
        self._threshold.setRange(0.0, 0.99)
        self._threshold.setSingleStep(0.05)
        self._threshold.setValue(0.6)
        self._threshold.setPrefix("ρ ≥ ")
        corr.addWidget(self._corr_button)
        corr.addWidget(self._threshold)
        corr.addStretch(1)
        card.body.addLayout(corr)
        self._corr_status = QLabel("")
        self._corr_status.setObjectName("mutedLabel")
        self._corr_status.setWordWrap(True)
        card.body.addWidget(self._corr_status)
        self._corr_bars = CorrelationBars()
        self._corr_bars.hide()
        card.body.addWidget(self._corr_bars)
        self._apply_suggestion = QPushButton("Train on the suggested sectors")
        self._apply_suggestion.setObjectName("secondaryButton")
        self._apply_suggestion.hide()
        self._apply_suggestion.clicked.connect(self._apply_correlation)
        card.body.addWidget(self._apply_suggestion, 0, Qt.AlignLeft)
        self._suggested = []
        return card

    def _build_data_card(self):
        card = Card("Data", "Coarser bars reach further back. A model trained on 5-minute bars still predicts every minute on 1-minute data.")
        res_row = QHBoxLayout()
        res_row.addWidget(QLabel("Resolution"))
        self._resolution = SegmentedControl(RESOLUTION_LABELS, "5m", self._on_resolution)
        res_row.addWidget(self._resolution)
        res_row.addStretch(1)
        card.body.addLayout(res_row)
        self._res_info = QLabel("")
        self._res_info.setObjectName("mutedLabel")
        self._res_info.setWordWrap(True)
        card.body.addWidget(self._res_info)

        horizon_row = QHBoxLayout()
        horizon_row.addWidget(QLabel("Predict"))
        self._horizon_holder = QHBoxLayout()
        horizon_row.addLayout(self._horizon_holder)
        horizon_row.addWidget(QLabel("ahead"))
        horizon_row.addStretch(1)
        card.body.addLayout(horizon_row)
        self._horizon = None
        self._refresh = QCheckBox("Download the latest bars before training (merged into the local cache)")
        self._refresh.setChecked(True)
        card.body.addWidget(self._refresh)
        self._on_resolution("5m")
        return card

    def _build_model_card(self):
        card = Card("Model & hyperparameters")
        row = QHBoxLayout()
        self._model = QComboBox()
        names = sorted(MODELS, key=lambda n: (FAMILY_ORDER.index(MODELS[n]["family"]) if MODELS[n]["family"] in FAMILY_ORDER else 99, n))
        for name in names:
            self._model.addItem(f"{name}   ·   {MODELS[name]['family']}", name)
        self._model.setCurrentIndex(max(0, self._model.findData(DEFAULT_MODEL)))
        self._model.currentIndexChanged.connect(self._on_model_changed)
        reset = QPushButton("Reset to defaults")
        reset.setObjectName("secondaryButton")
        reset.clicked.connect(lambda: self._form.reset())
        row.addWidget(self._model, 1)
        row.addWidget(reset)
        card.body.addLayout(row)
        self._model_description = QLabel("")
        self._model_description.setObjectName("mutedLabel")
        self._model_description.setWordWrap(True)
        card.body.addWidget(self._model_description)
        self._form = ParamForm()
        card.body.addWidget(self._form)
        return card

    def _build_tune_card(self):
        card = Card(
            "Bayesian search",
            "Optuna tries settings, learns which regions score best and prunes hopeless trials early. "
            "Searches are saved: run it again to keep improving.",
        )
        row = QHBoxLayout()
        row.addWidget(QLabel("Trials"))
        self._trials = QSpinBox()
        self._trials.setRange(2, 500)
        self._trials.setValue(20)
        row.addWidget(self._trials)
        row.addWidget(QLabel("Time limit"))
        self._timeout = QSpinBox()
        self._timeout.setRange(0, 24 * 60)
        self._timeout.setSuffix(" min")
        self._timeout.setSpecialValueText("none")
        row.addWidget(self._timeout)
        row.addStretch(1)
        self._tune_button = QPushButton("Find best settings")
        self._tune_button.setObjectName("secondaryButton")
        self._tune_button.clicked.connect(self._run_tune)
        row.addWidget(self._tune_button)
        card.body.addLayout(row)
        self._tune_progress = QProgressBar()
        self._tune_progress.setTextVisible(False)
        self._tune_progress.hide()
        card.body.addWidget(self._tune_progress)
        self._tune_status = QLabel("")
        self._tune_status.setObjectName("mutedLabel")
        self._tune_status.setWordWrap(True)
        card.body.addWidget(self._tune_status)
        self._apply_best = QPushButton("Use the best settings")
        self._apply_best.setObjectName("secondaryButton")
        self._apply_best.hide()
        self._apply_best.clicked.connect(lambda: self._form.set_values(self._best_params or {}))
        card.body.addWidget(self._apply_best, 0, Qt.AlignLeft)
        return card

    def _build_footer(self):
        footer = QWidget()
        footer.setObjectName("footerBar")
        row = QHBoxLayout(footer)
        row.setContentsMargins(0, 0, 0, 0)
        self._summary = QLabel("")
        self._summary.setObjectName("mutedLabel")
        self._summary.setWordWrap(True)
        self._name = QLineEdit()
        self._name.setPlaceholderText("Run name (optional)")
        self._name.setMaximumWidth(280)
        self._queue = QPushButton("Queue training")
        self._queue.setObjectName("primaryButton")
        self._queue.setCursor(Qt.PointingHandCursor)
        self._queue.clicked.connect(self._queue_training)
        row.addWidget(self._summary, 1)
        row.addWidget(self._name)
        row.addWidget(self._queue)
        return footer

    # ------------------------------------------------------------------ inputs

    def refresh_groups(self):
        groups = self._groups()
        checked = set(self.checked_sectors())
        current_stock = self._stock.currentText()
        self._sector_list.blockSignals(True)
        self._sector_list.clear()
        for name, tickers in groups:
            item = QListWidgetItem(f"{name}   ·   {len(tickers)}")
            item.setData(Qt.UserRole, name)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if name in checked else Qt.Unchecked)
            item.setToolTip(", ".join(tickers))
            self._sector_list.addItem(item)
        self._sector_list.blockSignals(False)
        self._stock.blockSignals(True)
        self._stock.clear()
        for _, tickers in groups:
            for ticker in tickers:
                self._stock.addItem(ticker)
        self._stock.setCurrentText(current_stock or (groups[0][1][0] if groups and groups[0][1] else ""))
        self._stock.blockSignals(False)
        self._update_summary()

    def set_focus_ticker(self, ticker):
        """The chart's / watchlist's current symbol becomes the default single-stock target."""
        if ticker and self._scope_mode.value() == "stock":
            self._stock.setCurrentText(ticker)

    def checked_sectors(self):
        return [
            self._sector_list.item(i).data(Qt.UserRole)
            for i in range(self._sector_list.count())
            if self._sector_list.item(i).checkState() == Qt.Checked
        ]

    def set_checked_sectors(self, sectors):
        wanted = set(sectors)
        for i in range(self._sector_list.count()):
            item = self._sector_list.item(i)
            item.setCheckState(Qt.Checked if item.data(Qt.UserRole) in wanted else Qt.Unchecked)

    def model_name(self):
        return self._model.currentData()

    def scope(self):
        """(tickers, scope dict)."""
        if self._scope_mode.value() == "stock":
            ticker = self._stock.currentText().strip().upper()
            return ([ticker] if ticker else []), {"kind": "stock", "ticker": ticker, "label": ticker}
        groups = dict(self._groups())
        sectors = self.checked_sectors()
        tickers = sorted({t for s in sectors for t in groups.get(s, [])})
        label = sectors[0] if len(sectors) == 1 else (f"{len(sectors)} sectors" if sectors else "")
        return tickers, {"kind": "sectors", "sectors": sectors, "label": label}

    def run_config(self):
        tickers, scope = self.scope()
        return {
            "model": self.model_name(),
            "tickers": tickers,
            "scope": scope,
            "resolution": self._resolution.value(),
            "horizon": self._horizon.value() if self._horizon else DEFAULT_HORIZON,
            "params": self._form.values(),
            "refresh_data": self._refresh.isChecked(),
        }

    # ---------------------------------------------------------------- handlers

    def _on_scope_mode(self, mode):
        self._stock_page.setVisible(mode == "stock")
        self._sector_list.setVisible(mode != "stock")
        self._update_summary()

    def _on_resolution(self, resolution):
        minutes = lab_bars.RESOLUTIONS[resolution]
        horizons = valid_horizons(minutes)
        previous = self._horizon.value() if self._horizon else DEFAULT_HORIZON
        if self._horizon is not None:
            self._horizon.setParent(None)
            self._horizon.deleteLater()
        current = previous if previous in horizons else (DEFAULT_HORIZON if DEFAULT_HORIZON in horizons else horizons[0])
        self._horizon = SegmentedControl({h: (f"{h} min" if h < 60 else "1 hour") for h in horizons}, current, lambda _: self._update_summary())
        self._horizon_holder.addWidget(self._horizon)
        sessions, bars = history_estimate(resolution)
        self._res_info.setText(
            f"yfinance serves ~{lab_bars.MAX_LOOKBACK_DAYS[resolution]} days of {resolution} bars → about {sessions} sessions "
            f"(~{bars:,} bars) per stock for training, plus whatever the local cache has collected."
        )
        self._update_summary()

    def _on_model_changed(self):
        name = self.model_name()
        if not name:
            return
        model = MODELS[name]
        self._model_description.setText(f"{model['family']} · {model['description']}")
        self._form.set_specs(param_specs(name))
        neural = is_neural(name)
        if not neural:
            self._scope_mode.set_value("stock")
            self._on_scope_mode("stock")
        self._scope_mode.setEnabled(neural)
        self._scope_mode.setToolTip("" if neural else "Statistical models fit one price series, so they train on a single stock")
        self._apply_best.hide()
        self._update_summary()

    def _update_summary(self, *_):
        if not hasattr(self, "_summary"):
            return
        tickers, scope = self.scope()
        if not tickers:
            self._summary.setText("Pick a stock or at least one sector.")
            self._queue.setEnabled(False)
            return
        resolution = self._resolution.value()
        sessions, bars = history_estimate(resolution)
        horizon = self._horizon.value() if self._horizon else DEFAULT_HORIZON
        self._summary.setText(
            f"{self.model_name()} on {scope['label']} ({len(tickers)} stock{'s' if len(tickers) != 1 else ''}) · "
            f"{resolution} bars · predicts {horizon} min ahead · ~{bars * len(tickers):,} training bars"
        )
        self._queue.setEnabled(True)

    def _queue_training(self):
        cfg = self.run_config()
        if not cfg["tickers"]:
            return
        if self._name.text().strip():
            cfg["name"] = self._name.text().strip()
        title = f"{cfg['model']} · {cfg['scope']['label']} · {cfg['resolution']}→{cfg['horizon']}m"
        job = self._jobs.submit("train", title, cfg)
        self._name.clear()
        self.jobSubmitted.emit(job)

    def _run_tune(self):
        cfg = self.run_config()
        if not cfg["tickers"]:
            return
        cfg["trials"] = self._trials.value()
        if self._timeout.value():
            cfg["timeout_s"] = self._timeout.value() * 60
        title = f"{cfg['model']} · {cfg['scope']['label']} · {cfg['trials']} trials"
        self._tune_job = self._jobs.submit("tune", title, cfg)
        self._tune_button.setEnabled(False)
        self._tune_progress.show()
        self._tune_progress.setRange(0, 0)
        self._tune_status.setText("Queued. Each trial trains the model, so this can take a while.")
        self._apply_best.hide()

    def _run_correlation(self):
        tickers, scope = self.scope()
        if scope["kind"] == "stock":
            if not tickers:
                return
            target = {"ticker": tickers[0]}
        else:
            if not scope["sectors"]:
                self._corr_status.setText("Tick at least one sector to correlate against.")
                return
            target = {"sectors": scope["sectors"]}
        cfg = {
            "groups": {name: tickers for name, tickers in self._groups()},
            "target": target,
            "resolution": self._resolution.value(),
            "threshold": self._threshold.value(),
        }
        self._correlate_job = self._jobs.submit("correlate", scope["label"], cfg)
        self._corr_button.setEnabled(False)
        self._corr_status.setText("Correlating sector returns… (first run downloads each stock's bars)")

    def _apply_correlation(self):
        if not self._suggested:
            return
        self._scope_mode.set_value("sectors")
        self._on_scope_mode("sectors")
        self.set_checked_sectors(self._suggested)

    def _on_job_changed(self, job):
        if job is self._tune_job and job.status == "running":
            if job.progress is not None:
                self._tune_progress.setRange(0, 1000)
                self._tune_progress.setValue(int(job.progress * 1000))
            self._tune_status.setText(job.message)
        elif job is self._correlate_job and job.status == "running" and job.message:
            self._corr_status.setText(job.message)

    def _on_job_finished(self, job):
        if job is self._tune_job:
            self._tune_button.setEnabled(True)
            self._tune_progress.hide()
            if job.status == "done" and job.result:
                self._best_params = job.result["best_params"]
                self._form.set_values(self._best_params)
                hit = job.result.get("best_val_hit")
                hit_text = f", validation hit rate {hit:.1%}" if hit is not None else ""
                self._tune_status.setText(
                    f"Best of {len(job.result['trials'])} trials: validation loss {job.result['best_value']:.4f}{hit_text}. "
                    "The form now holds those settings."
                )
                self._apply_best.show()
            else:
                self._tune_status.setText(f"Search {job.status}: {job.error or ''}")
        elif job is self._correlate_job:
            self._corr_button.setEnabled(True)
            if job.status == "done" and job.result:
                result = job.result
                self._suggested = result["suggested"]
                self._corr_bars.set_ranking(result["ranking"], result["suggested"], result["threshold"])
                self._corr_bars.show()
                self._apply_suggestion.setVisible(bool(self._suggested))
                self._corr_status.setText(
                    f"Correlation of {result['resolution']} returns with {result['target']} over {result['observations']:,} bars. "
                    f"Suggested: {', '.join(self._suggested) or 'none above the threshold'}."
                )
            else:
                self._corr_status.setText(f"Correlation {job.status}: {job.error or ''}")
