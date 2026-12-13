"""Background lab jobs.

Heavy jobs (data updates, Bayesian searches, training, backtests) wait in a
queue and run one at a time, so several can be set up and left running.
Quick or long-lived interactive jobs (correlation, live tests) start at once.
Jobs keep running while the main window shows the chart.
"""

import itertools
from dataclasses import dataclass, field
from datetime import datetime

from PySide6.QtCore import QObject, Signal

from .lab_process import LabProcess

QUEUED_KINDS = {"update-data", "tune", "train", "backtest"}
TITLES = {
    "update-data": "Update data",
    "tune": "Bayesian search",
    "train": "Train",
    "backtest": "Backtest",
    "correlate": "Correlation",
    "live": "Live test",
}

_ids = itertools.count(1)


@dataclass
class Job:
    kind: str
    title: str
    config: dict
    id: int = field(default_factory=lambda: next(_ids))
    status: str = "queued"  # queued | running | done | failed | cancelled
    created: datetime = field(default_factory=datetime.now)
    started: datetime | None = None
    ended: datetime | None = None
    progress: float | None = None  # 0..1, None = indeterminate
    message: str = ""
    result: dict | None = None
    error: str | None = None
    epochs: list = field(default_factory=list)  # (epoch, loss, val_loss)
    trials: list = field(default_factory=list)  # trial events
    log: list = field(default_factory=list)
    events: list = field(default_factory=list)  # prediction/resolved events (live)
    device: str = ""  # e.g. "NVIDIA GeForce RTX 4070 Laptop GPU (CUDA, torch)"

    @property
    def active(self):
        return self.status in ("queued", "running")

    @property
    def label(self):
        return f"{TITLES.get(self.kind, self.kind)} · {self.title}"


class JobManager(QObject):
    jobAdded = Signal(object)
    jobChanged = Signal(object)
    jobEvent = Signal(object, dict)  # (job, raw event) for live feeds and charts
    jobFinished = Signal(object)
    activeCountChanged = Signal(int)

    def __init__(self, parent=None, process_factory=LabProcess):
        super().__init__(parent)
        self._factory = process_factory
        self.jobs = []
        self._processes = {}  # job id -> LabProcess

    # ------------------------------------------------------------------ public

    def submit(self, kind, title, config):
        job = Job(kind=kind, title=title, config=config)
        self.jobs.append(job)
        self.jobAdded.emit(job)
        if kind in QUEUED_KINDS:
            self._pump()
        else:
            self._start(job)
        self._count_changed()
        return job

    def cancel(self, job):
        if job.status == "queued":
            job.status = "cancelled"
            job.ended = datetime.now()
            self.jobChanged.emit(job)
            self.jobFinished.emit(job)
            self._count_changed()
        elif job.status == "running" and job.id in self._processes:
            job.status = "cancelled"
            self._processes[job.id].cancel()

    def cancel_all(self):
        for job in list(self.jobs):
            if job.active:
                self.cancel(job)

    def active_jobs(self):
        return [j for j in self.jobs if j.active]

    def find(self, job_id):
        return next((j for j in self.jobs if j.id == job_id), None)

    # ---------------------------------------------------------------- internal

    def _pump(self):
        if any(j.status == "running" and j.kind in QUEUED_KINDS for j in self.jobs):
            return
        nxt = next((j for j in self.jobs if j.status == "queued" and j.kind in QUEUED_KINDS), None)
        if nxt is not None:
            self._start(nxt)

    def _start(self, job):
        process = self._factory(self)
        self._processes[job.id] = process
        job.status = "running"
        job.started = datetime.now()
        process.event.connect(lambda event, job=job: self._on_event(job, event))
        process.finished.connect(lambda code, job=job: self._on_finished(job, code))
        process.start(job.kind, job.config)
        self.jobChanged.emit(job)

    def _on_event(self, job, event):
        kind = event.get("type")
        if kind == "progress":
            total = event.get("total") or 0
            job.progress = (event.get("current", 0) / total) if total else None
            job.message = event.get("message", job.message)
        elif kind == "epoch":
            job.epochs.append((event["epoch"], event.get("loss"), event.get("val_loss")))
            job.progress = event["epoch"] / max(1, event.get("epochs", 1))
            job.message = f"Epoch {event['epoch']}/{event.get('epochs')} · val loss {event.get('val_loss', 0):.4f}"
        elif kind == "trial":
            job.trials.append(event)
            total = event.get("total") or 0
            job.progress = (event.get("done", 0) / total) if total else None
            best = event.get("best_value")
            job.message = f"Trial {event.get('done')}/{total}" + (f" · best {best:.4f}" if best is not None else "")
        elif kind == "trial_epoch":
            job.message = f"Trial {event.get('number')} · epoch {event.get('epoch')}/{event.get('epochs')}"
        elif kind in ("prediction", "resolved", "status"):
            job.events.append(event)
            if kind == "status" and event.get("hit_rate") is not None:
                job.message = f"Hit rate {event['hit_rate']:.0%} over {event['resolved']} calls"
        elif kind == "device":
            job.device = event.get("label", "")
            job.log.append(f"Running on {job.device}")
        elif kind == "result":
            job.result = event.get("data")
        elif kind == "error":
            job.error = event.get("message")
        elif kind == "log":
            if event.get("level") != "debug":
                job.message = event.get("message", job.message)
        if kind == "log" or kind == "error":
            job.log.append(event.get("message", ""))
            job.log = job.log[-400:]
        self.jobEvent.emit(job, event)
        self.jobChanged.emit(job)

    def _on_finished(self, job, code):
        process = self._processes.pop(job.id, None)
        if process is not None:
            process.deleteLater()
        job.ended = datetime.now()
        if job.status != "cancelled":
            job.status = "done" if code == 0 and job.error is None else "failed"
            if job.status == "failed" and not job.error:
                tail = process.stderr_tail() if process is not None else ""
                job.error = tail.splitlines()[-1] if tail else f"Exited with code {code}"
        job.progress = 1.0 if job.status == "done" else job.progress
        self.jobChanged.emit(job)
        self.jobFinished.emit(job)
        self._pump()
        self._count_changed()

    def _count_changed(self):
        self.activeCountChanged.emit(len(self.active_jobs()))
