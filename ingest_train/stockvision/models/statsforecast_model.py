"""AutoARIMA from Nixtla's statsforecast (Hyndman & Khandakar, 2008).

Like Prophet this is a classical model, so it is pickled rather than exported
to ONNX and is only served by the FastAPI backend.
"""

import pandas as pd

from .hyperparams import Int
from .registry import register

# Used by the DEV lab's intraday adapter (stockvision/lab/classical.py).
HYPERPARAMS = (
    Int("season_length", "Season length (bars)", 1, 1, 400, help="1 = no seasonality; e.g. 78 = one session of 5m bars."),
    Int("max_p", "Max AR order (p)", 5, 1, 8),
    Int("max_q", "Max MA order (q)", 5, 1, 8),
    Int("history_bars", "Bars to fit on", 2000, 200, 8000, step=100),
)


def _to_statsforecast_frame(df):
    """statsforecast wants one row per (series id, date, value)."""
    dates = pd.to_datetime(df["Date"] if "Date" in df.columns else df.index)
    return pd.DataFrame(
        {"unique_id": "ticker", "ds": dates, "y": df["Close"].astype(float).values}
    )


def fit(df):
    from statsforecast import StatsForecast
    from statsforecast.models import AutoARIMA

    # season_length=5 because a trading week is five days long.
    model = StatsForecast(models=[AutoARIMA(season_length=5)], freq="B", n_jobs=1)
    model.fit(_to_statsforecast_frame(df))
    return model


def predict_next(fitted, df):
    forecast = fitted.predict(h=1)
    return float(forecast["AutoARIMA"].iloc[-1])


register(
    "autoarima",
    "Automatic ARIMA order selection.",
    backend="statsforecast",
    fit=fit,
    predict_next=predict_next,
    hyperparams=HYPERPARAMS,
)
