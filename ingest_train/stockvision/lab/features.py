"""Scale-free features for intraday bars.

Every feature is a return, a ratio to price, a bounded oscillator or a time
encoding, so a $30 stock and a $3,000 stock produce comparable inputs. That is
what lets one model train on a whole sector. The indicator maths reuses
``stockvision.features``.
"""

import numpy as np
import pandas as pd

from ..features import (
    bollinger_bands,
    exponential_moving_average,
    macd,
    relative_strength_index,
    simple_moving_average,
)

FEATURE_NAMES = [
    "ret_1",
    "ret_5",
    "ret_15",
    "dist_sma10",
    "dist_sma30",
    "ema_spread",
    "macd",
    "macd_hist",
    "rsi",
    "bb_pos",
    "bb_width",
    "range",
    "body",
    "volume_ratio",
    "tod_sin",
    "tod_cos",
    "session_progress",
    "gap",
]

# Bars needed before the first window for the slowest indicator (SMA 30) to settle.
WARMUP_BARS = 30


def build_features(bars):
    """One row of features per bar, aligned with ``bars.index``; never NaN or inf."""
    close = bars["Close"].astype(float)
    open_ = bars["Open"].astype(float)
    high = bars["High"].astype(float)
    low = bars["Low"].astype(float)
    volume = bars["Volume"].astype(float)
    log_close = np.log(close)

    f = pd.DataFrame(index=bars.index)
    f["ret_1"] = log_close.diff()
    f["ret_5"] = log_close.diff(5)
    f["ret_15"] = log_close.diff(15)
    f["dist_sma10"] = close / simple_moving_average(close, 10) - 1
    f["dist_sma30"] = close / simple_moving_average(close, 30) - 1
    f["ema_spread"] = exponential_moving_average(close, 12) / exponential_moving_average(close, 26) - 1
    m = macd(close)
    f["macd"] = m["macd"] / close
    f["macd_hist"] = m["macd_hist"] / close
    f["rsi"] = relative_strength_index(close, 14) / 100 - 0.5
    bands = bollinger_bands(close, window=20)
    width = bands["bb_upper"] - bands["bb_lower"]
    f["bb_pos"] = ((close - bands["bb_lower"]) / width.replace(0, np.nan)) - 0.5
    f["bb_width"] = width / close
    f["range"] = (high - low) / close
    f["body"] = (close - open_) / open_
    f["volume_ratio"] = np.log1p(volume) - np.log1p(volume.rolling(30, min_periods=1).mean())

    minutes = bars.index.hour * 60 + bars.index.minute
    f["tod_sin"] = np.sin(2 * np.pi * minutes / 1440)
    f["tod_cos"] = np.cos(2 * np.pi * minutes / 1440)

    sessions = pd.Series(bars.index.date, index=bars.index)
    new_session = sessions.ne(sessions.shift())
    position = sessions.groupby(sessions).cumcount()
    length = sessions.groupby(sessions).transform("size")
    f["session_progress"] = position / length.clip(lower=1)
    f["gap"] = np.where(new_session, np.log(open_ / close.shift()), 0.0)

    return f[FEATURE_NAMES].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)


def session_ids(index):
    """An integer per trading session (calendar date of the bar)."""
    dates = pd.Index(index.date)
    return pd.factorize(dates)[0]
