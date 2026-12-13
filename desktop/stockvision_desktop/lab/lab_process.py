"""Run ``python -m stockvision.lab.runner`` as a subprocess and surface its JSON-line events.

TensorFlow, Optuna and Prophet stay out of the GUI process: no DLL clashes
with Qt, no frozen UI, and a job can be cancelled by killing its process.
"""

import json
import os
import sys
import tempfile

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Signal


class LabProcess(QObject):
    event = Signal(dict)  # every JSON object the runner prints
    finished = Signal(int)  # exit code (-1 if it crashed or was killed)

    def __init__(self, parent=None, python=None):
        super().__init__(parent)
        self._python = python or sys.executable
        self._buffer = b""
        self._stderr_tail = []
        self._config_path = None
        self._process = QProcess(self)
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("PYTHONIOENCODING", "utf-8")
        environment.insert("PYTHONUNBUFFERED", "1")
        environment.insert("TF_CPP_MIN_LOG_LEVEL", "2")
        self._process.setProcessEnvironment(environment)
        self._process.readyReadStandardOutput.connect(self._read_stdout)
        self._process.readyReadStandardError.connect(self._read_stderr)
        self._process.finished.connect(self._on_finished)
        self._process.errorOccurred.connect(self._on_error)

    def start(self, command, config):
        # The config goes through a temp file: no quoting or command-line length limits on Windows.
        handle, path = tempfile.mkstemp(prefix="stockvision-lab-", suffix=".json")
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            json.dump(config, out)
        self._config_path = path
        self._process.start(self._python, ["-m", "stockvision.lab.runner", command, "--config", f"@{path}"])

    def is_running(self):
        return self._process.state() != QProcess.NotRunning

    def cancel(self):
        if self.is_running():
            self._process.kill()

    # ----------------------------------------------------------------- reading

    def feed(self, chunk):
        """Split stdout into lines (chunks can end mid-line) and emit one event per line."""
        self._buffer += chunk
        *lines, self._buffer = self._buffer.split(b"\n")
        for raw in lines:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
                if not isinstance(payload, dict) or "type" not in payload:
                    raise ValueError
            except ValueError:
                payload = {"type": "log", "level": "info", "message": line}
            self.event.emit(payload)

    def _read_stdout(self):
        self.feed(bytes(self._process.readAllStandardOutput()))

    def _read_stderr(self):
        text = bytes(self._process.readAllStandardError()).decode("utf-8", errors="replace")
        for line in text.splitlines():
            line = line.strip()
            if line:
                self._stderr_tail = (self._stderr_tail + [line])[-20:]
                self.event.emit({"type": "log", "level": "debug", "message": line})

    def _on_finished(self, code, status):
        self.feed(b"\n")  # flush a final unterminated line
        self._cleanup()
        self.finished.emit(code if status == QProcess.NormalExit else -1)

    def _on_error(self, error):
        if error == QProcess.FailedToStart:
            self.event.emit({"type": "error", "message": f"Could not start Python ({self._python})"})
            self._cleanup()
            self.finished.emit(-1)

    def _cleanup(self):
        if self._config_path and os.path.exists(self._config_path):
            try:
                os.remove(self._config_path)
            except OSError:
                pass
        self._config_path = None

    def stderr_tail(self):
        return "\n".join(self._stderr_tail)
