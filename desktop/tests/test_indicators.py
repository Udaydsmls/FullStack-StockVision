import numpy as np
import pytest

from stockvision_desktop.indicators import INDICATORS, INDICATORS_BY_KEY, PANE_ORDER, panes_for


@pytest.mark.parametrize("indicator", INDICATORS, ids=lambda i: i.key)
def test_every_indicator_produces_its_series(indicator, ohlcv):
    values = indicator.compute(ohlcv)
    assert len(values) == len(ohlcv)
    for series in indicator.series:
        column = values[series.column].to_numpy(dtype=float)
        assert np.isfinite(column).all(), f"{indicator.key}.{series.column} has gaps"


def test_rsi_stays_in_bounds(ohlcv):
    rsi = INDICATORS_BY_KEY["rsi"].compute(ohlcv)["rsi"]
    assert rsi.between(0, 100).all()


def test_bollinger_bands_bracket_the_middle(ohlcv):
    bands = INDICATORS_BY_KEY["bollinger"].compute(ohlcv)
    assert (bands["bb_upper"] >= bands["bb_mid"]).all()
    assert (bands["bb_lower"] <= bands["bb_mid"]).all()


def test_panes_follow_display_order_and_ignore_overlays():
    assert panes_for(["macd", "sma10", "volume", "rsi"]) == list(PANE_ORDER)
    assert panes_for(["sma10", "bollinger"]) == []
    assert panes_for(["unknown"]) == []
