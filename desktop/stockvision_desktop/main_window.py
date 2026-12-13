"""The top-level window: toolbar, chart, watchlist dock and status bar."""

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QDockWidget,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QToolButton,
    QWidget,
)

from . import settings as prefs
from . import theme
from .chart import ChartView
from .indicators import DEFAULT_INDICATORS, INDICATORS, INDICATORS_BY_KEY
from .market_data import DEFAULT_INTERVAL, INTERVALS, INTRADAY_INTERVALS, fetch_bars
from .model_picker import ModelPicker
from .watchlist import WatchlistWidget
from .widgets import SegmentedControl
from .workers import run_in_pool

CHART_REFRESH_MS = 60_000
INTERVAL_LABELS = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "1H", "1d": "1D", "1wk": "1W"}
INTERVAL_NAMES = {"1m": "1 minute", "5m": "5 minutes", "15m": "15 minutes", "1h": "1 hour", "1d": "1 day", "1wk": "1 week"}


class StayOpenMenu(QMenu):
    """A menu that stays open while checkable items are toggled."""

    def mouseReleaseEvent(self, event):
        action = self.activeAction()
        if action is not None and action.isCheckable() and action.isEnabled():
            action.trigger()
            return
        super().mouseReleaseEvent(event)


class MainWindow(QMainWindow):
    def __init__(self, settings=None):
        super().__init__()
        self._settings = settings or prefs.app_settings()
        self._ticker = None
        self._request_id = 0
        self._loading = False
        self._last_close = None

        self.setWindowTitle("StockVision")
        self.resize(1440, 880)

        self._chart = ChartView()
        self._lab = None  # DEV mode page, built the first time it is opened
        self._stack = QStackedWidget()
        self._stack.addWidget(self._chart)
        self.setCentralWidget(self._stack)

        self._watchlist = WatchlistWidget(self._settings)
        self._dock = QDockWidget("WATCHLIST", self)
        self._dock.setObjectName("watchlistDock")
        self._dock.setWidget(self._watchlist)
        self._dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        self._dock.setMinimumWidth(340)
        self.addDockWidget(Qt.LeftDockWidgetArea, self._dock)

        self._build_toolbar()
        self._build_menus()
        self.statusBar().showMessage("Ready")

        self._watchlist.tickerSelected.connect(self.load_ticker)
        self._watchlist.tickerSelected.connect(lambda t: self._lab and self._lab.set_focus_ticker(t))
        for signal in (self._watchlist.model.rowsInserted, self._watchlist.model.rowsRemoved):
            signal.connect(lambda *_: self._lab and self._lab.refresh_groups())
        self._watchlist.quotesUpdated.connect(self._update_header)
        self._watchlist.message.connect(lambda text: self.statusBar().showMessage(text, 8000))

        self._chart.set_indicators(self._active_indicators())

        self._chart_timer = QTimer(self)
        self._chart_timer.setInterval(CHART_REFRESH_MS)
        self._chart_timer.timeout.connect(self._refresh_chart)
        self._chart_timer.start()

        geometry = self._settings.value(prefs.GEOMETRY_KEY)
        if geometry is not None:
            self.restoreGeometry(geometry)
        state = self._settings.value(prefs.STATE_KEY)
        if state is not None:
            self.restoreState(state)

        self._watchlist.start()
        self._watchlist.select(self._settings.value(prefs.TICKER_KEY, None))

    # ----------------------------------------------------------------- toolbar

    def _build_toolbar(self):
        toolbar = self.addToolBar("Chart")
        toolbar.setObjectName("chartToolbar")
        toolbar.setMovable(False)

        self._title = QLabel("—")
        self._title.setObjectName("tickerTitle")
        self._price = QLabel("")
        self._price.setObjectName("headerPrice")
        self._change = QLabel("")
        toolbar.addWidget(self._title)
        toolbar.addWidget(self._price)
        toolbar.addWidget(self._change)
        chart_only = self._chart_actions = [toolbar.addSeparator()]

        saved = self._settings.value(prefs.INTERVAL_KEY, DEFAULT_INTERVAL)
        if saved not in INTERVALS:
            saved = DEFAULT_INTERVAL
        options = {key: (INTERVAL_LABELS.get(key, key), INTERVAL_NAMES.get(key, key)) for key in INTERVALS}
        self._interval = SegmentedControl(options, saved, self._on_interval_changed)
        chart_only.append(toolbar.addWidget(self._interval))
        chart_only.append(toolbar.addSeparator())

        self._indicator_button = QToolButton()
        self._indicator_button.setPopupMode(QToolButton.InstantPopup)
        self._indicator_button.setCursor(Qt.PointingHandCursor)
        self._indicator_menu = StayOpenMenu(self._indicator_button)
        active = set(prefs.read_list(self._settings, prefs.INDICATORS_KEY, DEFAULT_INDICATORS))
        self._indicator_actions = {}
        last_pane = "price"
        for indicator in INDICATORS:
            if indicator.pane != last_pane and last_pane == "price":
                self._indicator_menu.addSeparator()
            last_pane = indicator.pane
            action = self._indicator_menu.addAction(indicator.label)
            action.setCheckable(True)
            action.setChecked(indicator.key in active)
            action.toggled.connect(self._on_indicators_changed)
            self._indicator_actions[indicator.key] = action
        self._indicator_button.setMenu(self._indicator_menu)
        self._update_indicator_button()
        chart_only.append(toolbar.addWidget(self._indicator_button))
        chart_only.append(toolbar.addSeparator())

        model_label = QLabel("Model")
        model_label.setObjectName("fieldLabel")
        chart_only.append(toolbar.addWidget(model_label))
        self._models = ModelPicker()
        self._models.setCursor(Qt.PointingHandCursor)
        self._models.currentIndexChanged.connect(self._on_model_changed)
        chart_only.append(toolbar.addWidget(self._models))

        self._predict = QPushButton("Predict")
        self._predict.setObjectName("predictButton")
        self._predict.setEnabled(False)
        self._predict.setToolTip("Model predictions are coming in the next phase")
        chart_only.append(toolbar.addWidget(self._predict))

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        toolbar.addWidget(spacer)

        self._dev_button = QPushButton("DEV")
        self._dev_button.setObjectName("devButton")
        self._dev_button.setCheckable(True)
        self._dev_button.setCursor(Qt.PointingHandCursor)
        self._dev_button.setToolTip("Model lab: train, tune, backtest and live-test models (Ctrl+D)")
        self._dev_button.toggled.connect(self.set_dev_mode)
        toolbar.addWidget(self._dev_button)

        self._refresh_action = QAction("⟳  Refresh", self)
        self._refresh_action.setShortcut(QKeySequence.Refresh)
        self._refresh_action.setToolTip("Reload the chart and watchlist prices (F5)")
        self._refresh_action.triggered.connect(self.refresh_all)
        toolbar.addAction(self._refresh_action)

    def _build_menus(self):
        file_menu = self.menuBar().addMenu("&File")
        file_menu.addAction(self._refresh_action)
        file_menu.addSeparator()
        quit_action = file_menu.addAction("E&xit", self.close)
        quit_action.setShortcut(QKeySequence.Quit)

        view_menu = self.menuBar().addMenu("&View")
        toggle = self._dock.toggleViewAction()
        toggle.setText("&Watchlist")
        toggle.setShortcut(QKeySequence("Ctrl+W"))
        view_menu.addAction(toggle)
        view_menu.addMenu(self._indicator_menu).setText("&Indicators")
        view_menu.addSeparator()
        dev = view_menu.addAction("&DEV mode (model lab)")
        dev.setShortcut(QKeySequence("Ctrl+D"))
        dev.triggered.connect(self._dev_button.toggle)

    # ---------------------------------------------------------------- DEV mode

    def set_dev_mode(self, on):
        """Swap the chart for the model lab (jobs keep running when switching back)."""
        if on and self._lab is None:
            from .lab.lab_view import LabView

            self._lab = LabView(lambda: self._watchlist.model.groups())
            self._lab.jobs.activeCountChanged.connect(self._on_lab_jobs)
            self._lab.set_focus_ticker(self._ticker)
            self._stack.addWidget(self._lab)
        self._stack.setCurrentWidget(self._lab if on else self._chart)
        for action in self._chart_actions:
            action.setVisible(not on)
        # The lab gets the whole width; the watchlist comes back when leaving DEV mode.
        if on:
            self._dock_was_visible = self._dock.isVisible()
            self._dock.hide()
        elif getattr(self, "_dock_was_visible", False):
            self._dock.show()
        if self._dev_button.isChecked() != on:
            self._dev_button.setChecked(on)
        self.statusBar().showMessage("DEV mode: model lab" if on else "Chart", 3000)

    def _on_lab_jobs(self, count):
        self._dev_button.setText(f"DEV  · {count}" if count else "DEV")

    # -------------------------------------------------------------- data flow

    def load_ticker(self, ticker, keep_view=False):
        if not ticker:
            return
        if ticker != self._ticker:
            self._last_close = None
        self._ticker = ticker
        self._request_id += 1
        request_id = self._request_id
        interval = self._current_interval()

        self._title.setText(ticker)
        self._update_header()
        self.setWindowTitle(f"{ticker} — StockVision")
        self._models.populate(ticker, preferred=self._settings.value(prefs.MODEL_KEY, None))
        self._settings.setValue(prefs.TICKER_KEY, ticker)
        if not keep_view:
            self.statusBar().showMessage(f"Loading {ticker} · {INTERVAL_NAMES.get(interval, interval)}…")

        self._loading = True
        run_in_pool(
            fetch_bars,
            ticker,
            interval,
            on_result=lambda df: self._on_bars(request_id, ticker, interval, df, keep_view),
            on_error=lambda error: self._on_bars_failed(request_id, ticker, error),
        )

    def refresh_all(self):
        self._watchlist.refresh()
        self._refresh_chart(force=True)

    def _refresh_chart(self, force=False):
        """Pull new bars for the current chart; intraday charts change every minute."""
        if not self._ticker or self._loading:
            return
        if force or self._current_interval() in INTRADAY_INTERVALS:
            self.load_ticker(self._ticker, keep_view=True)

    def _on_bars(self, request_id, ticker, interval, df, keep_view):
        if request_id != self._request_id:
            return  # a newer request superseded this one
        self._loading = False
        self._last_close = float(df["Close"].iloc[-1])
        self._chart.set_bars(ticker, interval, df, keep_view=keep_view)
        self._update_header()
        last = df.index[-1]
        self.statusBar().showMessage(f"{ticker}: {len(df)} bars · last bar {last:%Y-%m-%d %H:%M}", 6000)

    def _on_bars_failed(self, request_id, ticker, error):
        if request_id != self._request_id:
            return
        self._loading = False
        self.statusBar().showMessage(f"Couldn't load {ticker}: {error}", 10000)

    def _update_header(self):
        """Show the live price and day change next to the symbol, Robinhood/TradingView style."""
        quote = self._watchlist.model.quote(self._ticker) if self._ticker else None
        price = quote.price if quote else self._last_close
        self._price.setText("" if price is None else f"{price:,.2f}")
        if quote is None or quote.day_change is None:
            self._change.setText("")
            self._change.setStyleSheet("")
            return
        tone = theme.UP if quote.day_change >= 0 else theme.DOWN
        background = theme.css_rgba(tone, 0.16)
        self._change.setText(f"{quote.day_change:+,.2f}  ({quote.day_change_pct:+.2f}%)")
        self._change.setStyleSheet(
            f"color: {tone}; background: {background}; border-radius: 6px; padding: 3px 8px; font-weight: 600;"
        )

    # --------------------------------------------------------------- controls

    def _current_interval(self):
        return self._interval.value() or DEFAULT_INTERVAL

    def _active_indicators(self):
        return [key for key, action in self._indicator_actions.items() if action.isChecked()]

    def _on_interval_changed(self, interval):
        self._settings.setValue(prefs.INTERVAL_KEY, interval)
        self.load_ticker(self._ticker)

    def _on_indicators_changed(self):
        keys = self._active_indicators()
        prefs.write_list(self._settings, prefs.INDICATORS_KEY, keys)
        self._update_indicator_button()
        self._chart.set_indicators(keys)

    def _update_indicator_button(self):
        count = len(self._active_indicators())
        self._indicator_button.setText(f"ƒx  Indicators · {count}" if count else "ƒx  Indicators")
        labels = [INDICATORS_BY_KEY[k].label for k in self._active_indicators()]
        self._indicator_button.setToolTip(", ".join(labels) or "No indicators shown")

    def _on_model_changed(self):
        name = self._models.current_model()
        if name:
            self._settings.setValue(prefs.MODEL_KEY, name)
            self.statusBar().showMessage(f"Model: {name} (predictions arrive in the next phase)", 5000)

    def showEvent(self, event):
        super().showEvent(event)
        theme.use_dark_title_bar(self)

    def closeEvent(self, event):
        running = self._lab.active_jobs() if self._lab else []
        if running:
            answer = QMessageBox.question(
                self,
                "Jobs still running",
                f"{len(running)} lab job(s) are still running or queued. Quit and stop them?",
            )
            if answer != QMessageBox.Yes:
                event.ignore()
                return
            self._lab.jobs.cancel_all()
        if self._dev_button.isChecked() and getattr(self, "_dock_was_visible", False):
            self._dock.show()  # save the chart layout, not DEV mode's
        self._settings.setValue(prefs.GEOMETRY_KEY, self.saveGeometry())
        self._settings.setValue(prefs.STATE_KEY, self.saveState())
        super().closeEvent(event)
