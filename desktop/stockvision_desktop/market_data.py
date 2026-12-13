"""Price data for the desktop app, fetched from yfinance.

Every function here blocks on the network, so the UI calls them through
``workers.run_in_pool`` and never on the GUI thread.
"""

import threading
from dataclasses import dataclass

import numpy as np
import pandas as pd
import yfinance as yf
from stockvision.data import REQUIRED_COLUMNS, DataFetchError

from .sectors import OTHER, guess_sector, sector_from_info

# Bar interval -> how much history to request. yfinance caps 1m bars at ~7 days
# and other intraday intervals at ~60 days.
INTERVALS = {
    "1m": "5d",
    "5m": "1mo",
    "15m": "1mo",
    "1h": "6mo",
    "1d": "2y",
    "1wk": "10y",
}
INTRADAY_INTERVALS = {"1m", "5m", "15m", "1h"}
DEFAULT_INTERVAL = "1d"
SPARKLINE_POINTS = 80

# yfinance shares one HTTP session (curl_cffi) and module-level download state
# across threads; concurrent calls corrupt the heap and crash the process on
# Windows. Every yfinance call goes through this lock, one at a time.
_yfinance_lock = threading.Lock()


@dataclass(frozen=True)
class Quote:
    """The latest price for one ticker, and how it moved."""

    ticker: str
    price: float
    minute_change: float | None  # vs. the previous 1-minute bar
    day_change: float | None  # vs. the previous session's close
    sparkline: tuple = ()  # the latest session's closes, downsampled, for the watchlist

    @property
    def day_change_pct(self):
        if self.day_change is None:
            return None
        previous = self.price - self.day_change
        return 100.0 * self.day_change / previous if previous else None


def normalize_ticker(ticker):
    ticker = (ticker or "").strip().upper()
    if not ticker:
        raise ValueError("Ticker symbol must not be empty")
    return ticker


def fetch_bars(ticker, interval=DEFAULT_INTERVAL):
    """Return OHLCV bars for one ticker, indexed by naive exchange-local timestamps."""
    ticker = normalize_ticker(ticker)
    if interval not in INTERVALS:
        raise ValueError(f"Unsupported interval '{interval}'. Choose from {list(INTERVALS)}")

    with _yfinance_lock:
        df = yf.Ticker(ticker).history(period=INTERVALS[interval], interval=interval, auto_adjust=True)
    return _clean_bars(ticker, df)


def fetch_quotes(tickers):
    """Return ``{ticker: Quote}`` for every ticker yfinance has 1-minute data for.

    Tickers with no data are left out rather than raising, so one bad symbol
    doesn't blank the whole watchlist.
    """
    tickers = list(dict.fromkeys(normalize_ticker(t) for t in tickers if t and t.strip()))
    if not tickers:
        return {}

    with _yfinance_lock:
        raw = yf.download(
            tickers,
            period="2d",  # two sessions, so we also know the previous close
            interval="1m",
            group_by="ticker",
            auto_adjust=True,
            progress=False,
            threads=True,  # yfinance's own Python threads are safe; Qt-created ones are not (see workers.py)
        )

    quotes = {}
    for ticker, frame in _split_by_ticker(raw, tickers).items():
        quote = _quote_from_bars(ticker, frame)
        if quote is not None:
            quotes[ticker] = quote
    return quotes


def fetch_sector(ticker):
    """Which watchlist group ``ticker`` belongs to (GICS sector, Indices & ETFs, Crypto or Other).

    Known symbols and obvious patterns are classified without a network call;
    anything else asks Yahoo for the symbol's metadata.
    """
    ticker = normalize_ticker(ticker)
    guess = guess_sector(ticker)
    if guess:
        return guess
    try:
        with _yfinance_lock:
            info = yf.Ticker(ticker).info
    except Exception:
        return OTHER
    return sector_from_info(info)


def lookup_symbol(ticker):
    """For adding a symbol: ``(quotes, sector)``, or None if Yahoo has no prices for it."""
    ticker = normalize_ticker(ticker)
    quotes = fetch_quotes([ticker])
    if ticker not in quotes:
        return None
    return quotes, fetch_sector(ticker)


def _clean_bars(ticker, df):
    if df is None or df.empty:
        raise DataFetchError(f"No data returned for ticker '{ticker}'")
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)

    missing = [name for name in REQUIRED_COLUMNS if name not in df.columns]
    if missing:
        raise DataFetchError(f"Data for '{ticker}' is missing columns: {missing}")

    df = df[REQUIRED_COLUMNS].dropna()
    if df.empty:
        raise DataFetchError(f"Every row returned for '{ticker}' was incomplete")

    if isinstance(df.index, pd.DatetimeIndex) and df.index.tz is not None:
        df = df.copy()
        df.index = df.index.tz_localize(None)
    return df


def _split_by_ticker(raw, tickers):
    """Turn a (possibly multi-ticker) yf.download frame into one frame per ticker."""
    if raw is None or raw.empty:
        return {}
    if not isinstance(raw.columns, pd.MultiIndex):
        return {tickers[0]: raw} if len(tickers) == 1 else {}

    wanted = set(tickers)
    for level in range(raw.columns.nlevels):
        present = set(raw.columns.get_level_values(level)) & wanted
        if present:
            return {t: raw.xs(t, axis=1, level=level) for t in tickers if t in present}
    return {}


def _quote_from_bars(ticker, frame):
    if "Close" not in frame.columns:
        return None
    closes = frame["Close"].dropna()
    if closes.empty:
        return None

    price = float(closes.iloc[-1])
    minute_change = price - float(closes.iloc[-2]) if len(closes) > 1 else None

    day_change = None
    session = closes
    if isinstance(closes.index, pd.DatetimeIndex):
        last_session = closes.index[-1].date()
        earlier = closes[closes.index.date < last_session]
        if not earlier.empty:
            day_change = price - float(earlier.iloc[-1])
        session = closes[closes.index.date == last_session]

    return Quote(ticker, price, minute_change, day_change, _downsample(session.to_numpy(dtype=float)))


def _downsample(values, points=SPARKLINE_POINTS):
    values = np.asarray(values, dtype=float)
    if len(values) > points:
        values = values[np.linspace(0, len(values) - 1, points).astype(int)]
    return tuple(float(v) for v in values)
