import stockvision_desktop  # noqa: F401  (must load Qt before pandas; see its __init__)

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def ohlcv():
    """120 days of synthetic, internally consistent OHLCV bars."""
    rng = np.random.default_rng(7)
    close = 100 + np.cumsum(rng.normal(0, 1, 120))
    open_ = close + rng.normal(0, 0.5, 120)
    high = np.maximum(open_, close) + rng.uniform(0, 1, 120)
    low = np.minimum(open_, close) - rng.uniform(0, 1, 120)
    volume = rng.integers(1_000_000, 5_000_000, 120).astype(float)
    index = pd.bdate_range("2026-01-01", periods=120)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume}, index=index)
