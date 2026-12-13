"""Market categories for the watchlist.

Stocks are grouped by GICS sector, the classification used by S&P and MSCI
(and shown, under slightly different names, by Yahoo Finance). Two extra
groups hold things that have no sector: index ETFs/indices and crypto.
"""

INDICES = "Indices & ETFs"
CRYPTO = "Crypto"
OTHER = "Other"

# Display order of the groups, top to bottom.
SECTOR_ORDER = (
    INDICES,
    "Technology",
    "Communication Services",
    "Consumer Discretionary",
    "Consumer Staples",
    "Health Care",
    "Financials",
    "Industrials",
    "Energy",
    "Materials",
    "Utilities",
    "Real Estate",
    CRYPTO,
    OTHER,
)

# The starting watchlist: the largest, most-traded names in each group.
DEFAULT_GROUPS = (
    (INDICES, ("SPY", "QQQ", "DIA", "IWM")),
    ("Technology", ("AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "AMD", "CRM", "ADBE")),
    ("Communication Services", ("GOOGL", "META", "NFLX", "DIS", "T")),
    ("Consumer Discretionary", ("AMZN", "TSLA", "HD", "MCD", "NKE")),
    ("Consumer Staples", ("WMT", "PG", "KO", "PEP", "COST")),
    ("Health Care", ("LLY", "UNH", "JNJ", "MRK", "PFE")),
    ("Financials", ("JPM", "V", "MA", "BAC", "GS")),
    ("Industrials", ("GE", "CAT", "HON", "BA", "UPS")),
    ("Energy", ("XOM", "CVX", "COP", "SLB")),
    ("Materials", ("LIN", "SHW", "FCX")),
    ("Utilities", ("NEE", "SO", "DUK")),
    ("Real Estate", ("PLD", "AMT", "O")),
    (CRYPTO, ("BTC-USD", "ETH-USD")),
)

KNOWN_SECTORS = {ticker: sector for sector, tickers in DEFAULT_GROUPS for ticker in tickers}

# Yahoo Finance's sector names -> GICS names.
_YAHOO_TO_GICS = {
    "Technology": "Technology",
    "Communication Services": "Communication Services",
    "Consumer Cyclical": "Consumer Discretionary",
    "Consumer Defensive": "Consumer Staples",
    "Healthcare": "Health Care",
    "Financial Services": "Financials",
    "Industrials": "Industrials",
    "Energy": "Energy",
    "Basic Materials": "Materials",
    "Utilities": "Utilities",
    "Real Estate": "Real Estate",
}


def sector_rank(name):
    """Position of a group in the display order; unknown names sort just before Other."""
    try:
        return SECTOR_ORDER.index(name)
    except ValueError:
        return len(SECTOR_ORDER) - 1


def guess_sector(ticker):
    """Classify from the symbol alone, or None if it needs a lookup."""
    ticker = ticker.upper()
    if ticker in KNOWN_SECTORS:
        return KNOWN_SECTORS[ticker]
    if ticker.startswith("^"):
        return INDICES
    if ticker.endswith(("-USD", "-USDT", "-EUR")):
        return CRYPTO
    return None


def sector_from_info(info):
    """Map a yfinance ``Ticker.info`` dict to one of our groups."""
    info = info or {}
    quote_type = str(info.get("quoteType", "")).upper()
    if quote_type in ("ETF", "INDEX", "MUTUALFUND"):
        return INDICES
    if quote_type == "CRYPTOCURRENCY":
        return CRYPTO
    return _YAHOO_TO_GICS.get(info.get("sector"), OTHER)
