from PySide6.QtCore import QObject, QSettings, Signal

from stockvision.lab.params import param_specs
from stockvision_desktop.lab.jobs import JobManager
from stockvision_desktop.lab.lab_process import LabProcess
from stockvision_desktop.lab.param_form import ParamForm


def test_lab_process_reassembles_lines_split_across_reads(qapp):
    process = LabProcess()
    events = []
    process.event.connect(events.append)
    process.feed(b'{"type": "progress", "curr')
    assert events == []
    process.feed(b'ent": 1, "total": 2}\n{"type": "epo')
    process.feed(b'ch", "epoch": 1}\nplain text from a library\n')
    assert [e["type"] for e in events] == ["progress", "epoch", "log"]
    assert events[0]["current"] == 1
    assert events[2]["message"] == "plain text from a library"


class FakeProcess(QObject):
    """Stands in for LabProcess: records starts, finishes when told to."""

    event = Signal(dict)
    finished = Signal(int)
    started = []

    def __init__(self, parent=None):
        super().__init__(parent)

    def start(self, command, config):
        FakeProcess.started.append((command, config, self))

    def cancel(self):
        self.finished.emit(-1)

    def stderr_tail(self):
        return ""


def test_heavy_jobs_queue_and_run_one_at_a_time(qapp):
    FakeProcess.started = []
    manager = JobManager(process_factory=FakeProcess)
    counts = []
    manager.activeCountChanged.connect(counts.append)

    train = manager.submit("train", "lstm", {"model": "lstm"})
    backtest = manager.submit("backtest", "run", {"run_id": "x"})
    live = manager.submit("live", "run", {"run_id": "x"})  # interactive: starts immediately
    assert [c for c, *_ in FakeProcess.started] == ["train", "live"]
    assert (train.status, backtest.status, live.status) == ("running", "queued", "running")

    process = FakeProcess.started[0][2]
    process.event.emit({"type": "epoch", "epoch": 2, "epochs": 4, "loss": 1.0, "val_loss": 1.1})
    assert train.progress == 0.5 and train.epochs == [(2, 1.0, 1.1)]
    process.event.emit({"type": "result", "data": {"run_id": "r1"}})
    process.finished.emit(0)
    assert train.status == "done" and train.result == {"run_id": "r1"}
    assert [c for c, *_ in FakeProcess.started] == ["train", "live", "backtest"]  # the queue moved on

    FakeProcess.started[2][2].event.emit({"type": "error", "message": "boom"})
    FakeProcess.started[2][2].finished.emit(1)
    assert backtest.status == "failed" and backtest.error == "boom"

    manager.cancel(live)
    assert live.status == "cancelled"
    assert counts[-1] == 0

    # Tear the Qt objects down here, not during a later test's event loop.
    FakeProcess.started = []
    manager.deleteLater()
    qapp.processEvents()


def test_param_form_round_trips_specs(qapp):
    form = ParamForm()
    specs = param_specs("patchtst")
    form.set_specs(specs)
    defaults = form.values()
    assert defaults == {p.name: p.default for p in specs}
    form.set_values({"learning_rate": 0.003, "batch_size": 128, "patch_len": 12, "loss": "mse"})
    values = form.values()
    assert values["batch_size"] == 128 and values["patch_len"] == 12 and values["loss"] == "mse"
    assert abs(values["learning_rate"] - 0.003) < 1e-9
    form.reset()
    assert form.values() == defaults


def test_dev_button_swaps_chart_for_lab(qtbot, tmp_path, monkeypatch):
    from stockvision_desktop import main_window, watchlist

    monkeypatch.setattr(main_window, "run_in_pool", lambda *a, **k: None)
    monkeypatch.setattr(watchlist, "run_in_pool", lambda *a, **k: None)
    window = main_window.MainWindow(QSettings(str(tmp_path / "prefs.ini"), QSettings.IniFormat))
    qtbot.addWidget(window)
    window.show()
    assert window._stack.currentWidget() is window._chart

    window._dev_button.click()
    assert window._lab is not None and window._stack.currentWidget() is window._lab
    # QToolBar applies action visibility on its next layout pass.
    qtbot.waitUntil(lambda: not window._interval.isVisible() and not window._models.isVisible(), timeout=2000)
    assert not window._dock.isVisible()  # the lab gets the full width
    assert window._lab.train.run_config()["tickers"]  # defaults to the focused ticker

    window._dev_button.click()
    assert window._stack.currentWidget() is window._chart
    qtbot.waitUntil(window._interval.isVisible, timeout=2000)
    assert window._dock.isVisible()
