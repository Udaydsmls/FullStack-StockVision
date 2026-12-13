"""Backtest a saved run on the last week of 1-minute bars.

At every minute (or every ``stride`` minutes) of the test week the model gets
its own-resolution history ending at that minute (anchored resampling), and
predicts the % move over its horizon. The prediction is compared with what the
1-minute closes actually did.
"""

import json
from datetime import datetime

import numpy as np

from . import bars as bars_mod
from .datasets import forward_returns
from .predictor import Predictor
from .runs import run_dir, to_json
from .train import score


def _noop(*_args, **_kwargs):
    pass


def backtest(cfg, emit=_noop, now=None):
    predictor = Predictor(cfg["run_id"])
    meta = predictor.meta
    tickers = [t.upper() for t in (cfg.get("tickers") or meta["tickers"])]
    stride = int(cfg.get("stride") or (1 if meta["backend"] == "keras" else max(5, meta["horizon_minutes"])))
    start = bars_mod.test_start(now)
    horizon = meta["horizon_minutes"]

    results = {}
    all_pred, all_actual = [], []
    for n, ticker in enumerate(tickers, start=1):
        emit("progress", stage="backtest", current=n, total=len(tickers), message=f"Backtesting {ticker}")
        try:
            bars_1m = bars_mod.get_bars(ticker, "1m", refresh=cfg.get("refresh_data", True), now=now)
        except Exception as exc:
            emit("log", level="warning", message=f"{ticker}: {exc}")
            continue
        actual_all = forward_returns(bars_1m, horizon)  # 1m bars: horizon minutes == horizon rows
        test_positions = np.flatnonzero(bars_1m.index >= start)[::stride]
        test_positions = test_positions[np.isfinite(actual_all[test_positions])]
        if len(test_positions) == 0:
            emit("log", level="warning", message=f"{ticker}: no 1-minute bars in the test week")
            continue
        times = bars_1m.index[test_positions]

        def progress(done, total, ticker=ticker):
            emit("progress", stage="predict", current=done, total=total, message=f"{ticker}: predicting")

        predicted = predictor.predict_at(bars_1m, times, progress=progress)
        actual = actual_all[test_positions]
        keep = np.isfinite(predicted)
        all_pred.append(predicted[keep])
        all_actual.append(actual[keep])
        week = bars_1m[bars_1m.index >= start]
        results[ticker] = {
            "metrics": score(predicted, actual),
            "times": [t.isoformat() for t in times[keep]],
            "predicted": predicted[keep].round(5).tolist(),
            "actual": actual[keep].round(5).tolist(),
            "price": bars_1m["Close"].to_numpy()[test_positions][keep].round(4).tolist(),
            "bars": {
                "times": [t.isoformat() for t in week.index],
                "open": week["Open"].round(4).tolist(),
                "high": week["High"].round(4).tolist(),
                "low": week["Low"].round(4).tolist(),
                "close": week["Close"].round(4).tolist(),
            },
        }

    if not results:
        raise ValueError("Nothing to backtest: no test-week data for the chosen tickers")
    overall = score(np.concatenate(all_pred), np.concatenate(all_actual))
    summary = {
        "run_id": meta["run_id"],
        "name": meta["name"],
        "model": meta["model"],
        "horizon_minutes": horizon,
        "resolution": meta["resolution"],
        "stride": stride,
        "test_from": start.isoformat(),
        "created": datetime.now().isoformat(timespec="seconds"),
        "overall": overall,
        "per_ticker": {t: r["metrics"] for t, r in results.items()},
    }
    out_dir = run_dir(meta["run_id"]) / "backtests"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(to_json({**summary, "results": results}), encoding="utf-8")
    summary["path"] = str(path)
    return summary


def load_backtest(path):
    return json.loads(open(path, encoding="utf-8").read())
