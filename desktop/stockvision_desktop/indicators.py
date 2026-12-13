"""Technical indicators the chart can draw.

The maths comes from ``stockvision.features`` so the chart shows exactly the
indicators the models are trained on.
"""

from dataclasses import dataclass, field
from typing import Callable

import pandas as pd
from stockvision.features import (
    bollinger_bands,
    exponential_moving_average,
    macd,
    relative_strength_index,
    simple_moving_average,
)

# Sub-panes below the price pane, top to bottom.
PANE_ORDER = ("volume", "rsi", "macd")


@dataclass(frozen=True)
class Series:
    """One drawn series. ``kind`` is "line", "bar" (signed histogram) or "volume"."""

    column: str
    label: str
    color: str = ""
    kind: str = "line"


@dataclass(frozen=True)
class Indicator:
    key: str
    label: str
    pane: str  # "price" draws over the candles; anything else gets its own pane
    compute: Callable[[pd.DataFrame], pd.DataFrame]
    series: tuple
    levels: tuple = field(default=())  # horizontal guide lines, e.g. RSI 30/70
    y_range: tuple | None = None  # fixed y-axis range, else auto
    fill: tuple | None = None  # (column_a, column_b, colour): shade between two lines


def _close(df):
    return df["Close"].astype(float)


def _sma(window):
    return lambda df: pd.DataFrame({f"sma{window}": simple_moving_average(_close(df), window)})


def _ema(span):
    return lambda df: pd.DataFrame({f"ema{span}": exponential_moving_average(_close(df), span)})


def _bollinger(df):
    bands = bollinger_bands(_close(df), window=20, num_std=2.0)
    bands["bb_mid"] = simple_moving_average(_close(df), 20)
    return bands


INDICATORS = (
    Indicator("sma10", "SMA 10", "price", _sma(10), (Series("sma10", "SMA 10", "#e3b25a"),)),
    Indicator("sma30", "SMA 30", "price", _sma(30), (Series("sma30", "SMA 30", "#b392c9"),)),
    Indicator("ema12", "EMA 12", "price", _ema(12), (Series("ema12", "EMA 12", "#6fa3dc"),)),
    Indicator("ema26", "EMA 26", "price", _ema(26), (Series("ema26", "EMA 26", "#5fb8ae"),)),
    Indicator(
        "bollinger",
        "Bollinger Bands (20, 2)",
        "price",
        _bollinger,
        (
            Series("bb_upper", "BB upper", "#7a8bb0"),
            Series("bb_mid", "BB basis", "#9a7fb0"),
            Series("bb_lower", "BB lower", "#7a8bb0"),
        ),
        fill=("bb_upper", "bb_lower", "#7a8bb0"),
    ),
    Indicator(
        "volume",
        "Volume",
        "volume",
        lambda df: pd.DataFrame({"volume": df["Volume"].astype(float)}),
        (Series("volume", "Volume", kind="volume"),),
    ),
    Indicator(
        "rsi",
        "RSI 14",
        "rsi",
        lambda df: pd.DataFrame({"rsi": relative_strength_index(_close(df), 14)}),
        (Series("rsi", "RSI 14", "#a48bd6"),),
        levels=(30, 70),
        y_range=(0, 100),
    ),
    Indicator(
        "macd",
        "MACD (12, 26, 9)",
        "macd",
        lambda df: macd(_close(df)),
        (
            Series("macd_hist", "Histogram", kind="bar"),
            Series("macd", "MACD", "#6fa3dc"),
            Series("macd_signal", "Signal", "#e3b25a"),
        ),
        levels=(0,),
    ),
)

INDICATORS_BY_KEY = {indicator.key: indicator for indicator in INDICATORS}
DEFAULT_INDICATORS = ("sma10", "sma30", "volume")


def panes_for(keys):
    """The sub-panes needed to draw the given indicators, in display order."""
    needed = {INDICATORS_BY_KEY[k].pane for k in keys if k in INDICATORS_BY_KEY}
    return [pane for pane in PANE_ORDER if pane in needed]
