"""The DEV-mode page: a left navigation and the lab's pages, sharing one JobManager."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QListWidget, QListWidgetItem, QStackedWidget, QWidget

from .backtest_page import BacktestPage
from .data_page import DataPage
from .jobs import JobManager
from .jobs_page import JobsPage
from .live_page import LivePage
from .models_page import ModelsPage
from .train_page import TrainPage

PAGES = ("Train", "Jobs", "Models", "Backtest", "Live", "Data")
ICONS = {"Train": "◆", "Jobs": "≡", "Models": "▣", "Backtest": "↺", "Live": "●", "Data": "▤"}


class LabView(QWidget):
    def __init__(self, groups_provider, parent=None):
        super().__init__(parent)
        self.setObjectName("labRoot")
        self.jobs = JobManager(self)

        self._nav = QListWidget()
        self._nav.setObjectName("labNav")
        self._nav.setFixedWidth(176)
        for name in PAGES:
            item = QListWidgetItem(f"{ICONS[name]}   {name}")
            item.setData(Qt.UserRole, name)
            self._nav.addItem(item)

        self.train = TrainPage(self.jobs, groups_provider)
        self.jobs_page = JobsPage(self.jobs)
        self.models = ModelsPage(self.jobs)
        self.backtest = BacktestPage()
        self.live = LivePage(self.jobs)
        self.data = DataPage(self.jobs, groups_provider)
        self._pages = QStackedWidget()
        for page in (self.train, self.jobs_page, self.models, self.backtest, self.live, self.data):
            self._pages.addWidget(page)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._nav)
        layout.addWidget(self._pages, 1)

        self._nav.currentRowChanged.connect(self._on_nav)
        self._nav.setCurrentRow(0)

        # Cross-page flows.
        self.train.jobSubmitted.connect(self._show_job)
        self.models.backtestSubmitted.connect(self._show_job)
        self.models.liveRequested.connect(self._open_live)
        self.jobs_page.openBacktest.connect(self._open_backtest)
        self.jobs_page.openModels.connect(lambda: self.show_page("Models"))
        self.jobs.jobFinished.connect(self._on_job_finished)
        self.jobs.activeCountChanged.connect(self._on_active_count)

    # ------------------------------------------------------------------ public

    def show_page(self, name):
        self._nav.setCurrentRow(PAGES.index(name))

    def set_focus_ticker(self, ticker):
        self.train.set_focus_ticker(ticker)

    def refresh_groups(self):
        self.train.refresh_groups()
        self.data.refresh_groups()

    def active_jobs(self):
        return self.jobs.active_jobs()

    # ---------------------------------------------------------------- handlers

    def _on_nav(self, row):
        self._pages.setCurrentIndex(row)
        name = PAGES[row]
        if name == "Models":
            self.models.reload()
        elif name == "Backtest":
            self.backtest.reload_list()
        elif name == "Live":
            self.live.reload_runs()
        elif name == "Data":
            self.data.reload()

    def _show_job(self, job):
        self.show_page("Jobs")
        self.jobs_page.select(job)

    def _open_backtest(self, path):
        self.show_page("Backtest")
        self.backtest.load(path)

    def _open_live(self, meta):
        self.show_page("Live")
        self.live.set_run(meta)

    def _on_job_finished(self, job):
        if job.kind == "backtest" and job.status == "done":
            self.backtest.reload_list(select_path=job.result.get("path") if job.result else None)

    def _on_active_count(self, count):
        item = self._nav.item(PAGES.index("Jobs"))
        item.setText(f"{ICONS['Jobs']}   Jobs" + (f"   · {count}" if count else ""))
