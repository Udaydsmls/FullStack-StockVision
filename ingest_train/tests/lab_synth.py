"""Synthetic intraday bars for the lab tests (no network)."""

import datetime as dt

import numpy as np
import pandas as pd


def sessions_1m(days, start=dt.date(2026, 9, 1), seed=0, factor=None, beta=1.0, price=100.0, minutes=390):
    """``days`` weekday sessions of 1-minute bars (09:30 onward).

    ``factor``: optional array of shared per-minute returns (length days*minutes)
    mixed in with weight ``beta``, to plant correlation between tickers.
    """
    rng = np.random.default_rng(seed)
    dates = []
    day = start
    while len(dates) < days:
        if day.weekday() < 5:
            dates.append(day)
        day += dt.timedelta(days=1)
    index = pd.DatetimeIndex(
        [pd.Timestamp(d) + pd.Timedelta(hours=9, minutes=30 + m) for d in dates for m in range(minutes)], name="Datetime"
    )
    returns = rng.normal(0, 0.0008, len(index))
    if factor is not None:
        returns = returns + beta * factor[: len(index)]
    close = price * np.exp(np.cumsum(returns))
    open_ = np.r_[price, close[:-1]]
    spread = np.abs(rng.normal(0, 0.0005, len(index))) * close
    return pd.DataFrame(
        {
            "Open": open_,
            "High": np.maximum(open_, close) + spread,
            "Low": np.minimum(open_, close) - spread,
            "Close": close,
            "Volume": rng.integers(1_000, 50_000, len(index)).astype(float),
        },
        index=index,
    )


def last_day(bars):
    return bars.index[-1].date()
