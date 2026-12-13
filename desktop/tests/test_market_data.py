import pandas as pd
import pytest
from stockvision.data import DataFetchError

from stockvision_desktop import market_data


class FakeTicker:
    def __init__(self, frame):
        self.frame = frame

    def history(self, **kwargs):
        return self.frame


def minute_bars(closes_by_day):
    """1-minute bars: ``{"2026-11-03": [...], "2026-11-04": [...]}`` -> tz-aware frame."""
    frames = []
    for day, closes in closes_by_day.items():
        index = pd.date_range(f"{day} 09:30", periods=len(closes), freq="1min", tz="America/New_York")
        frames.append(
            pd.DataFrame(
                {"Open": closes, "High": closes, "Low": closes, "Close": closes, "Volume": [100.0] * len(closes)},
                index=index,
            )
        )
    return pd.concat(frames)


def test_fetch_bars_cleans_and_strips_timezone(monkeypatch, ohlcv):
    frame = ohlcv.copy()
    frame.index = frame.index.tz_localize("America/New_York")
    frame["Dividends"] = 0.0
    monkeypatch.setattr(market_data.yf, "Ticker", lambda ticker: FakeTicker(frame))

    bars = market_data.fetch_bars("aapl", "1d")

    assert list(bars.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert bars.index.tz is None
    assert len(bars) == len(ohlcv)


def test_fetch_bars_raises_on_empty(monkeypatch):
    monkeypatch.setattr(market_data.yf, "Ticker", lambda ticker: FakeTicker(pd.DataFrame()))
    with pytest.raises(DataFetchError):
        market_data.fetch_bars("NOPE", "1d")


def test_fetch_bars_rejects_unknown_interval():
    with pytest.raises(ValueError):
        market_data.fetch_bars("AAPL", "3m")


def test_fetch_quotes_reports_minute_and_day_moves(monkeypatch):
    aapl = minute_bars({"2026-11-03": [100.0, 101.0], "2026-11-04": [102.0, 103.0, 102.5]})
    msft = minute_bars({"2026-11-03": [400.0], "2026-11-04": [398.0, 399.0]})
    raw = pd.concat({"AAPL": aapl, "MSFT": msft}, axis=1)  # yfinance's group_by="ticker" layout
    monkeypatch.setattr(market_data.yf, "download", lambda *args, **kwargs: raw)

    quotes = market_data.fetch_quotes(["aapl", "MSFT", "GHOST"])

    assert set(quotes) == {"AAPL", "MSFT"}  # tickers with no data are skipped
    assert quotes["AAPL"].price == 102.5
    assert quotes["AAPL"].minute_change == pytest.approx(-0.5)
    assert quotes["AAPL"].day_change == pytest.approx(1.5)
    assert quotes["AAPL"].day_change_pct == pytest.approx(100 * 1.5 / 101.0)
    assert quotes["MSFT"].minute_change == pytest.approx(1.0)
    assert quotes["MSFT"].day_change == pytest.approx(-1.0)
    assert quotes["AAPL"].sparkline == (102.0, 103.0, 102.5)  # latest session only


def test_sparkline_is_downsampled():
    values = market_data._downsample(list(range(1000)))
    assert len(values) == market_data.SPARKLINE_POINTS
    assert values[0] == 0 and values[-1] == 999


def test_fetch_quotes_single_ticker_flat_columns(monkeypatch):
    raw = minute_bars({"2026-11-04": [10.0, 10.5]})
    monkeypatch.setattr(market_data.yf, "download", lambda *args, **kwargs: raw)

    quote = market_data.fetch_quotes(["AMD"])["AMD"]

    assert quote.minute_change == pytest.approx(0.5)
    assert quote.day_change is None  # only one session available


def test_fetch_quotes_empty_input_skips_network(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("should not download")

    monkeypatch.setattr(market_data.yf, "download", boom)
    assert market_data.fetch_quotes([]) == {}
