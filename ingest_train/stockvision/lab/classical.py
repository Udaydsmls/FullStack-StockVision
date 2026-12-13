"""Prophet and AutoARIMA on intraday bars, predicting the % move over a horizon.

Both model a single price series, so they train on one stock only. They work
on log prices; the prediction is the forecast change over the horizon.
"""

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def fit(model_name, bars, params, bar_minutes):
    """Fit on the training bars and return a picklable state for ``ClassicalPredictor``."""
    if model_name == "autoarima":
        from statsforecast.models import AutoARIMA

        y = np.log(bars["Close"].to_numpy(dtype=float))[-params["history_bars"] :]
        model = AutoARIMA(season_length=params["season_length"], max_p=params["max_p"], max_q=params["max_q"])
        model.fit(y)
        return {"model": "autoarima", "fitted": model, "params": params, "bar_minutes": bar_minutes}
    if model_name == "prophet":
        # Prophet is refitted on recent bars as it goes, so there is no fixed state to keep.
        return {"model": "prophet", "params": params, "bar_minutes": bar_minutes}
    raise ValueError(f"{model_name} is not a classical model")


class ClassicalPredictor:
    """Predicts from the resampled history ending at the prediction time."""

    def __init__(self, state, horizon_bars):
        self.state = state
        self.horizon_bars = horizon_bars
        self._prophet = None
        self._since_refit = 0

    def predict(self, history):
        """``history``: bars at the model's resolution ending now. Returns the % move expected."""
        close = history["Close"].to_numpy(dtype=float)
        if len(close) < 20:
            return np.nan
        if self.state["model"] == "autoarima":
            y = np.log(close)[-self.state["params"]["history_bars"] :]
            forecast = self.state["fitted"].forward(y=y, h=self.horizon_bars)["mean"]
            return float((np.exp(forecast[-1] - y[-1]) - 1) * 100)
        return self._predict_prophet(history)

    def _predict_prophet(self, history):
        from prophet import Prophet

        params = self.state["params"]
        if self._prophet is None or self._since_refit >= params["refit_every"]:
            recent = history.iloc[-params["history_bars"] :]
            frame = pd.DataFrame({"ds": recent.index, "y": np.log(recent["Close"].to_numpy(dtype=float))})
            model = Prophet(
                changepoint_prior_scale=params["changepoint_prior_scale"],
                seasonality_prior_scale=params["seasonality_prior_scale"],
                seasonality_mode=params["seasonality_mode"],
                daily_seasonality=True,
                weekly_seasonality=False,
                yearly_seasonality=False,
            )
            _quiet_prophet()
            model.fit(frame)
            self._prophet = model
            self._since_refit = 0
        self._since_refit += 1
        now = history.index[-1]
        ahead = now + pd.Timedelta(minutes=self.horizon_bars * self.state["bar_minutes"])
        yhat = self._prophet.predict(pd.DataFrame({"ds": [now, ahead]}))["yhat"].to_numpy()
        return float((np.exp(yhat[1] - yhat[0]) - 1) * 100)


def _quiet_prophet():
    for name in ("prophet", "cmdstanpy"):
        logging.getLogger(name).setLevel(logging.WARNING)
