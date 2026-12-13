"""Live test: predict from the newest 1-minute bar every minute, score each call once it plays out.

yfinance's free data can lag the market (often by up to ~15 minutes for some
exchanges), so "live" means "as soon as the bar shows up in yfinance".
"""

import time
from datetime import datetime

import numpy as np
import pandas as pd

from . import bars as bars_mod
from .predictor import Predictor


def _noop(*_args, **_kwargs):
    pass


def recent_1m(ticker):
    """The last few days of 1-minute bars straight from yfinance (merged into the cache)."""
    import yfinance as yf

    with bars_mod._yfinance_lock:
        raw = yf.Ticker(ticker).history(period="5d", interval="1m", auto_adjust=True)
    fresh = bars_mod.clean(raw)
    merged = bars_mod.merge(bars_mod.load_cache(ticker, "1m"), fresh)
    if not merged.empty:
        path = bars_mod.cache_path(ticker, "1m")
        path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(path)
    return merged


class LiveSession:
    def __init__(self, run_id, tickers, emit=_noop, fetch=recent_1m):
        self.predictor = Predictor(run_id)
        self.tickers = [t.upper() for t in tickers]
        self.emit = emit
        self.fetch = fetch
        self.last_seen = {}
        self.pending = []  # dicts: ticker, time, predicted, price
        self.hits = 0
        self.resolved = 0

    def step(self):
        horizon = pd.Timedelta(minutes=self.predictor.horizon_minutes)
        for ticker in self.tickers:
            try:
                bars_1m = self.fetch(ticker)
            except Exception as exc:
                self.emit("log", level="warning", message=f"{ticker}: {exc}")
                continue
            if bars_1m.empty:
                continue
            self._resolve(ticker, bars_1m, horizon)
            newest = bars_1m.index[-1]
            if self.last_seen.get(ticker) == newest:
                continue
            self.last_seen[ticker] = newest
            predicted = float(self.predictor.predict_at(bars_1m, [newest])[0])
            if not np.isfinite(predicted):
                continue
            entry = {
                "ticker": ticker,
                "time": newest.isoformat(),
                "predicted": predicted,
                "price": float(bars_1m["Close"].iloc[-1]),
                "horizon_minutes": self.predictor.horizon_minutes,
            }
            self.pending.append(entry)
            delay = (datetime.now() - newest.to_pydatetime()).total_seconds() / 60
            self.emit("prediction", **entry, data_age_min=round(delay, 1))
        self.emit("status", pending=len(self.pending), resolved=self.resolved, hit_rate=(self.hits / self.resolved) if self.resolved else None)

    def _resolve(self, ticker, bars_1m, horizon):
        still = []
        for entry in self.pending:
            if entry["ticker"] != ticker:
                still.append(entry)
                continue
            start = pd.Timestamp(entry["time"])
            target = start + horizon
            later = bars_1m.loc[target:]
            if later.empty or later.index[0].date() != start.date():
                if bars_1m.index[-1].date() > start.date():
                    continue  # the session ended before the horizon: drop the call
                still.append(entry)
                continue
            actual = (float(later["Close"].iloc[0]) / entry["price"] - 1) * 100
            hit = bool(np.sign(actual) == np.sign(entry["predicted"])) if actual != 0 else None
            if hit is not None:
                self.resolved += 1
                self.hits += int(hit)
            self.emit("resolved", **entry, actual=actual, hit=hit)
        self.pending = still

    def run(self, iterations=None, interval_s=60):
        count = 0
        while iterations is None or count < iterations:
            started = time.monotonic()
            self.step()
            count += 1
            if iterations is not None and count >= iterations:
                break
            time.sleep(max(1.0, interval_s - (time.monotonic() - started)))
