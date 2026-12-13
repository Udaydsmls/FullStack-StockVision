"""Which sectors move together? Guides which categories to train a model on.

Returns are taken at the chosen resolution over the training span (the
embargo applies, so the test week never influences the suggestion). A
sector's series is the average return of its members.
"""

import numpy as np
import pandas as pd

from . import bars as bars_mod


def _noop(*_args, **_kwargs):
    pass


def returns_frame(bars_by_ticker):
    """Log returns per ticker, aligned on timestamp (outer join)."""
    series = {}
    for ticker, bars in bars_by_ticker.items():
        if len(bars) > 2:
            series[ticker] = np.log(bars["Close"]).diff()
    return pd.DataFrame(series).sort_index()


def correlate(groups, target, returns, threshold=0.6, min_periods=50):
    """Rank every sector by its correlation with ``target``.

    ``groups``: {sector: [tickers]}. ``target``: {"ticker": "AAPL"} or
    {"sectors": ["Technology", ...]}. ``returns``: output of ``returns_frame``.
    """
    sector_series = {}
    for sector, tickers in groups.items():
        members = [t for t in tickers if t in returns.columns]
        if members:
            sector_series[sector] = returns[members].mean(axis=1, skipna=True)
    sectors = pd.DataFrame(sector_series)

    if "ticker" in target:
        ticker = target["ticker"].upper()
        if ticker not in returns.columns:
            raise ValueError(f"No data for {ticker}")
        target_series = returns[ticker]
        own = [s for s, tickers in groups.items() if ticker in tickers]
        label = ticker
    else:
        chosen = [s for s in target.get("sectors", []) if s in sectors.columns]
        if not chosen:
            raise ValueError("None of the chosen sectors has data")
        target_series = sectors[chosen].mean(axis=1)
        own = chosen
        label = " + ".join(chosen)

    ranking = []
    for sector in sectors.columns:
        rho = target_series.corr(sectors[sector], min_periods=min_periods)
        ranking.append(
            {
                "sector": sector,
                "rho": None if pd.isna(rho) else float(rho),
                "own": sector in own,
                "tickers": len([t for t in groups[sector] if t in returns.columns]),
            }
        )
    ranking.sort(key=lambda r: -1 if r["rho"] is None else -r["rho"])
    suggested = [r["sector"] for r in ranking if r["own"] or (r["rho"] is not None and r["rho"] >= threshold)]

    matrix = sectors.corr(min_periods=min_periods)
    return {
        "target": label,
        "threshold": threshold,
        "ranking": ranking,
        "suggested": suggested,
        "sectors": list(matrix.columns),
        "matrix": [[None if pd.isna(v) else float(v) for v in row] for row in matrix.to_numpy()],
        "observations": int(target_series.notna().sum()),
    }


def run(cfg, emit=_noop, now=None):
    groups = {name: [t.upper() for t in tickers] for name, tickers in cfg["groups"].items()}
    resolution = cfg.get("resolution", "5m")
    refresh = cfg.get("refresh_data", False)
    tickers = sorted({t for members in groups.values() for t in members})
    training = {}
    for i, ticker in enumerate(tickers, start=1):
        emit("progress", stage="data", current=i, total=len(tickers), message=f"Loading {ticker}")
        try:
            training[ticker] = bars_mod.training_bars(bars_mod.get_bars(ticker, resolution, refresh=refresh, now=now), now=now)
        except Exception as exc:
            emit("log", level="warning", message=f"{ticker}: {exc}")
    result = correlate(groups, cfg["target"], returns_frame(training), threshold=float(cfg.get("threshold", 0.6)))
    result["resolution"] = resolution
    return result
