"""Intraday bars: download, a growing local cache, the embargo and anchored resampling.

yfinance only serves 1-minute bars for the last ~30 days (7 days per request),
5/15-minute bars for ~60 days and hourly bars for ~2 years. Every download is
merged into a CSV cache, so the history the lab can train on keeps growing for
as long as the app is used.
"""

import datetime as dt
import logging
import threading

import numpy as np
import pandas as pd

from .. import config
from ..data import REQUIRED_COLUMNS, DataFetchError

log = logging.getLogger(__name__)

# Resolution -> bar length in minutes.
RESOLUTIONS = {"1m": 1, "5m": 5, "15m": 15, "1h": 60}
# How far back yfinance serves each resolution (days), kept just inside its limits.
MAX_LOOKBACK_DAYS = {"1m": 29, "5m": 59, "15m": 59, "1h": 729}
ONE_MINUTE_CHUNK_DAYS = 7

EMBARGO_DAYS = 10  # the most recent days are never used for training
TEST_DAYS = 7  # the backtest week, at 1-minute resolution

CACHE_DIR = config.DATA_DIR / "intraday"

_yfinance_lock = threading.Lock()


def minutes_of(resolution):
    if resolution not in RESOLUTIONS:
        raise ValueError(f"Unknown resolution '{resolution}'. Choose from {list(RESOLUTIONS)}")
    return RESOLUTIONS[resolution]


def cache_path(ticker, resolution):
    return CACHE_DIR / resolution / f"{ticker.upper()}.csv"


def load_cache(ticker, resolution):
    path = cache_path(ticker, resolution)
    if not path.exists():
        return _empty()
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.index.name = "Datetime"
    return df[REQUIRED_COLUMNS].astype(float)


def update_cache(ticker, resolution, now=None):
    """Download what yfinance has, merge it into the cache and return the merged bars."""
    minutes_of(resolution)
    ticker = ticker.upper()
    fresh = _download(ticker, resolution, now=now)
    merged = merge(load_cache(ticker, resolution), fresh)
    if merged.empty:
        raise DataFetchError(f"No {resolution} data for '{ticker}'")
    path = cache_path(ticker, resolution)
    path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(path)
    log.info("%s %s: %d cached bars (%s .. %s)", ticker, resolution, len(merged), merged.index[0], merged.index[-1])
    return merged


def get_bars(ticker, resolution, refresh=False, now=None):
    """Cached bars, downloading first if asked to or if there is no cache yet."""
    cached = load_cache(ticker, resolution)
    if refresh or cached.empty:
        try:
            return update_cache(ticker, resolution, now=now)
        except Exception as exc:
            if cached.empty:
                raise
            log.warning("Refreshing %s %s failed, using the cache: %s", ticker, resolution, exc)
    return cached


def coverage(ticker, resolution):
    """Summary of what the cache holds: bars, sessions, first/last timestamp."""
    df = load_cache(ticker, resolution)
    if df.empty:
        return {"ticker": ticker.upper(), "resolution": resolution, "bars": 0, "sessions": 0, "first": None, "last": None}
    return {
        "ticker": ticker.upper(),
        "resolution": resolution,
        "bars": int(len(df)),
        "sessions": int(len(np.unique(df.index.date))),
        "first": df.index[0].isoformat(),
        "last": df.index[-1].isoformat(),
    }


def merge(old, new):
    frames = [f for f in (old, new) if f is not None and not f.empty]
    if not frames:
        return _empty()
    merged = pd.concat(frames)
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    return merged[REQUIRED_COLUMNS].astype(float)


# --------------------------------------------------------------------- windows


def embargo_cutoff(now=None, embargo_days=EMBARGO_DAYS):
    """Bars at or after this timestamp are never used for training."""
    today = (now or dt.datetime.now()).date()
    return pd.Timestamp(today - dt.timedelta(days=embargo_days))


def test_start(now=None, days=TEST_DAYS):
    today = (now or dt.datetime.now()).date()
    return pd.Timestamp(today - dt.timedelta(days=days))


def training_bars(df, now=None, embargo_days=EMBARGO_DAYS):
    return df[df.index < embargo_cutoff(now, embargo_days)]


# ------------------------------------------------------------------ resampling


def resample_sessions(bars, minutes):
    """Plain N-minute bars aligned to each session's first bar (for training on 1m data)."""
    if minutes == 1 or bars.empty:
        return bars
    session = pd.Series(bars.index.date, index=bars.index)
    position = session.groupby(session).cumcount()
    return _aggregate(bars, session.values, (position // minutes).values)


def resample_anchored(bars_1m, minutes, at=None, max_bars=None):
    """N-minute bars built from 1-minute bars, the newest bar ending exactly at ``at``.

    Within the current session buckets are counted back from ``at``; earlier
    sessions are counted back from their last bar. So at 10:37 with 5-minute
    bars the newest bar is 10:33-10:37, then 10:28-10:32, and so on. This is
    how a model trained on N-minute bars makes a fresh prediction every minute.
    ``max_bars`` limits the work to the most recent bars needed.
    """
    df = bars_1m if at is None else bars_1m.loc[:at]
    if minutes == 1 or df.empty:
        return df if max_bars is None else df.iloc[-max_bars:]
    if max_bars is not None:
        df = df.iloc[-(max_bars + 2) * minutes :]
    session = pd.Series(df.index.date, index=df.index)
    from_end = session.groupby(session).cumcount(ascending=False)
    out = _aggregate(df, session.values, (from_end // minutes).values)
    return out if max_bars is None else out.iloc[-max_bars:]


def _aggregate(bars, sessions, buckets):
    keys = pd.MultiIndex.from_arrays([sessions, buckets], names=["session", "bucket"])
    frame = bars.copy()
    frame.index = keys
    frame["Datetime"] = bars.index
    grouped = frame.groupby(level=["session", "bucket"], sort=False)
    out = pd.DataFrame(
        {
            "Open": grouped["Open"].first(),
            "High": grouped["High"].max(),
            "Low": grouped["Low"].min(),
            "Close": grouped["Close"].last(),
            "Volume": grouped["Volume"].sum(),
            "Datetime": grouped["Datetime"].last(),
        }
    )
    out = out.set_index("Datetime").sort_index()
    return out[REQUIRED_COLUMNS]


# --------------------------------------------------------------------- network


def _download(ticker, resolution, now=None):
    import yfinance as yf

    today = (now or dt.datetime.now()).date()
    frames = []
    with _yfinance_lock:
        history = yf.Ticker(ticker).history
        if resolution == "1m":
            # 1-minute bars come in 7-day chunks within the last 30 days.
            start = today - dt.timedelta(days=MAX_LOOKBACK_DAYS["1m"])
            while start <= today:
                end = min(start + dt.timedelta(days=ONE_MINUTE_CHUNK_DAYS), today + dt.timedelta(days=1))
                try:
                    frames.append(history(interval="1m", start=start, end=end, auto_adjust=True))
                except Exception as exc:
                    log.warning("%s 1m %s..%s failed: %s", ticker, start, end, exc)
                start = end
        else:
            frames.append(history(interval=resolution, period=f"{MAX_LOOKBACK_DAYS[resolution]}d", auto_adjust=True))
    return clean(pd.concat([f for f in frames if f is not None and not f.empty]) if any(
        f is not None and not f.empty for f in frames
    ) else _empty())


def clean(df):
    if df is None or df.empty:
        return _empty()
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    df = df[[c for c in REQUIRED_COLUMNS if c in df.columns]]
    if len(df.columns) < len(REQUIRED_COLUMNS):
        return _empty()
    df = df.dropna()
    if isinstance(df.index, pd.DatetimeIndex) and df.index.tz is not None:
        df = df.copy()
        df.index = df.index.tz_localize(None)  # keep the exchange's wall-clock time
    df.index.name = "Datetime"
    return df[~df.index.duplicated(keep="last")].sort_index().astype(float)


def _empty():
    empty = pd.DataFrame(columns=REQUIRED_COLUMNS, dtype=float)
    empty.index = pd.DatetimeIndex([], name="Datetime")
    return empty
