"""Load a saved run and turn 1-minute history into % predictions at any minute."""

import numpy as np

from . import bars as bars_mod
from . import classical
from .datasets import scale_window
from .features import WARMUP_BARS, build_features
from .runs import load_metadata, run_dir


class Predictor:
    """Wraps a saved run. ``predict_at(bars_1m, times)`` -> % moves expected over the horizon."""

    def __init__(self, run_id):
        self.meta = load_metadata(run_id)
        self.run_id = run_id
        self.bar_minutes = self.meta["bar_minutes"]
        self.horizon_bars = self.meta["horizon_bars"]
        self.horizon_minutes = self.meta["horizon_minutes"]
        directory = run_dir(run_id)
        self.engine = self.meta.get("engine", "keras")
        if self.meta["backend"] == "keras":
            import joblib

            scalers = joblib.load(directory / "scalers.joblib")
            self.scaler = scalers["scaler"]
            self.target_scale = scalers["target_scale"]
            self.window = self.meta["window"]
            self.classical = None
            if self.engine == "torch":
                from . import torch_train

                self.model = torch_train.load(directory / "model.pt")
                return
            from .device import configure

            configure()  # Keras must see KERAS_BACKEND before its first import
            import keras

            from ..models import _layers  # noqa: F401  (registers the custom layers)

            self.model = keras.models.load_model(directory / "model.keras", compile=False, safe_mode=False)
        else:
            import joblib

            self.classical = classical.ClassicalPredictor(joblib.load(directory / "model.joblib"), self.horizon_bars)
            self.window = None

    @property
    def history_bars(self):
        """Bars at the model's resolution needed for one prediction."""
        if self.classical is not None:
            return max(self.classical.state["params"].get("history_bars", 600), 50)
        return self.window + WARMUP_BARS

    def input_at(self, bars_1m, at):
        """Model-resolution history ending exactly at ``at`` (anchored resampling)."""
        return bars_mod.resample_anchored(bars_1m, self.bar_minutes, at=at, max_bars=self.history_bars)

    def predict_at(self, bars_1m, times, progress=None):
        times = list(times)
        if self.classical is not None:
            out = []
            for i, t in enumerate(times, start=1):
                history = self.input_at(bars_1m, t)
                out.append(self.classical.predict(history))
                if progress and i % 10 == 0:
                    progress(i, len(times))
            return np.asarray(out, dtype=float)

        windows, valid = [], []
        for i, t in enumerate(times, start=1):
            history = self.input_at(bars_1m, t)
            if len(history) < self.window:
                valid.append(False)
                continue
            features = build_features(history).to_numpy()[-self.window :]
            windows.append(scale_window(features, self.scaler)[0])
            valid.append(True)
            if progress and i % 200 == 0:
                progress(i, len(times))
        out = np.full(len(times), np.nan)
        if windows:
            stacked = np.stack(windows)
            if self.engine == "torch":
                from . import torch_train

                raw = torch_train.predict(self.model, stacked)
            else:
                raw = self.model.predict(stacked, verbose=0, batch_size=512).ravel()
            predictions = raw * self.target_scale
            out[np.asarray(valid)] = predictions
        return out
