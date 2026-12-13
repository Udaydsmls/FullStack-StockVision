from stockvision_desktop import market_data
from stockvision_desktop.sectors import (
    CRYPTO,
    DEFAULT_GROUPS,
    INDICES,
    OTHER,
    SECTOR_ORDER,
    guess_sector,
    sector_from_info,
    sector_rank,
)


def test_default_groups_follow_display_order_and_have_no_duplicates():
    names = [name for name, _ in DEFAULT_GROUPS]
    assert names == sorted(names, key=sector_rank)
    assert set(names) <= set(SECTOR_ORDER)
    tickers = [t for _, group in DEFAULT_GROUPS for t in group]
    assert len(tickers) == len(set(tickers)) >= 50


def test_guess_sector_from_symbol():
    assert guess_sector("aapl") == "Technology"
    assert guess_sector("^GSPC") == INDICES
    assert guess_sector("SOL-USD") == CRYPTO
    assert guess_sector("PLTR") is None  # needs a lookup


def test_yahoo_sector_names_map_to_gics():
    assert sector_from_info({"quoteType": "EQUITY", "sector": "Consumer Cyclical"}) == "Consumer Discretionary"
    assert sector_from_info({"quoteType": "EQUITY", "sector": "Financial Services"}) == "Financials"
    assert sector_from_info({"quoteType": "ETF"}) == INDICES
    assert sector_from_info({"quoteType": "EQUITY"}) == OTHER
    assert sector_from_info(None) == OTHER


def test_fetch_sector_uses_yahoo_only_when_needed(monkeypatch):
    calls = []

    class FakeTicker:
        def __init__(self, ticker):
            calls.append(ticker)
            self.info = {"quoteType": "EQUITY", "sector": "Technology"}

    monkeypatch.setattr(market_data.yf, "Ticker", FakeTicker)
    assert market_data.fetch_sector("MSFT") == "Technology"
    assert calls == []
    assert market_data.fetch_sector("PLTR") == "Technology"
    assert calls == ["PLTR"]


def test_fetch_sector_falls_back_to_other_on_errors(monkeypatch):
    def broken(ticker):
        raise RuntimeError("rate limited")

    monkeypatch.setattr(market_data.yf, "Ticker", broken)
    assert market_data.fetch_sector("ZZZZ") == OTHER
