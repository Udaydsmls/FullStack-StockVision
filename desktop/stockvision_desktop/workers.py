"""Run blocking calls (network fetches) off the GUI thread.

Work runs on plain Python threads, not Qt's ``QThreadPool``: yfinance's HTTP
client (curl_cffi) crashes the process when it runs on Qt-created threads on
Windows. Results come back through Qt signals, which are queued onto the GUI
thread, so callbacks can touch widgets directly.
"""

from concurrent.futures import ThreadPoolExecutor

from PySide6.QtCore import QObject, Signal

_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="stockvision-fetch")

# Keep each signal object alive until its signals have been delivered.
_active = set()


class TaskSignals(QObject):
    result = Signal(object)
    error = Signal(str)
    finished = Signal()


def run_in_pool(fn, *args, on_result=None, on_error=None, **kwargs):
    """Call ``fn(*args, **kwargs)`` on a worker thread; callbacks run on the GUI thread."""
    signals = TaskSignals()  # created on the GUI thread, so slots run there
    if on_result is not None:
        signals.result.connect(on_result)
    if on_error is not None:
        signals.error.connect(on_error)
    _active.add(signals)
    signals.finished.connect(lambda: _active.discard(signals))

    def task():
        try:
            value = fn(*args, **kwargs)
        except Exception as exc:  # report every failure to the UI rather than dying silently
            signals.error.emit(str(exc) or type(exc).__name__)
        else:
            signals.result.emit(value)
        finally:
            signals.finished.emit()

    _executor.submit(task)
    return signals
