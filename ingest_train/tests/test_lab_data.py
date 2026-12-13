import datetime as dt

import numpy as np
import pandas as pd
import pytest

from stockvision.lab import bars as bars_mod
from stockvision.lab.correlate import correlate, returns_frame
from stockvision.lab.datasets import build_lab_dataset, forward_returns, horizon_bars
from stockvision.lab.features import FEATURE_NAMES, build_features

from .lab_synth import sessions_1m


def test_merge_dedupes_and_sorts():
    a = sessions_1m(1, seed=1)
    b = sessions_1m(1, seed=2)  # same timestamps, newer values
    merged = bars_mod.merge(a.iloc[:200], b.iloc[100:])
    assert merged.index.is_monotonic_increasing
    assert not merged.index.duplicated().any()
    assert len(merged) == 390
    assert merged["Close"].iloc[150] == b["Close"].iloc[150]  # the newer download wins


def test_embargo_drops_the_last_ten_days():
    bars = sessions_1m(25)
    now = dt.datetime.combine(bars.index[-1].date(), dt.time(17))
    kept = bars_mod.training_bars(bars, now=now)
    assert kept.index.max() < pd.Timestamp(now.date() - dt.timedelta(days=10))
    assert len(kept) < len(bars)


def test_resample_anchored_matches_manual_aggregation():
    bars = sessions_1m(2)
    at = bars.index[390 + 67]  # 10:37 on day two
    out = bars_mod.resample_anchored(bars, 5, at=at)
    assert out.index[-1] == at
    manual = bars.loc[:at].iloc[-5:]  # 10:33..10:37
    newest = out.iloc[-1]
    assert newest["Open"] == manual["Open"].iloc[0]
    assert newest["High"] == manual["High"].max()
    assert newest["Low"] == manual["Low"].min()
    assert newest["Close"] == manual["Close"].iloc[-1]
    assert newest["Volume"] == manual["Volume"].sum()
    # The previous session is bucketed back from its own last bar, never mixed with today.
    day_one = out[out.index.date == bars.index[0].date()]
    assert day_one.index[-1] == bars.index[389]
    # max_bars trims to the most recent bars only.
    assert len(bars_mod.resample_anchored(bars, 5, at=at, max_bars=10)) == 10


def test_resample_sessions_aligns_to_the_open():
    bars = sessions_1m(1)
    out = bars_mod.resample_sessions(bars, 15)
    assert len(out) == 26
    assert out["Volume"].sum() == bars["Volume"].sum()


def test_features_are_finite_and_scale_free():
    bars = sessions_1m(3)
    f = build_features(bars)
    assert list(f.columns) == FEATURE_NAMES
    assert np.isfinite(f.to_numpy()).all()
    scaled = bars.copy()
    for column in ("Open", "High", "Low", "Close"):
        scaled[column] *= 10
    np.testing.assert_allclose(build_features(scaled).to_numpy(), f.to_numpy(), atol=1e-5)


def test_forward_returns_never_cross_a_session():
    bars = sessions_1m(2)
    r = forward_returns(bars, 15)
    assert np.isnan(r[390 - 15 : 390]).all()  # last 15 minutes of day one
    assert np.isfinite(r[: 390 - 15]).all()
    expected = (bars["Close"].iloc[15] / bars["Close"].iloc[0] - 1) * 100
    assert r[0] == pytest.approx(expected)


def test_horizon_must_be_whole_bars():
    assert horizon_bars(15, 5) == 3
    with pytest.raises(ValueError):
        horizon_bars(15, 60)


def test_dataset_pools_tickers_and_splits_chronologically():
    data = {"AAA": sessions_1m(4, seed=1), "BBB": sessions_1m(4, seed=2)}
    ds = build_lab_dataset(data, window=20, horizon=5)
    per = ds.summary["tickers"]
    assert ds.X_train.shape[1:] == (20, len(FEATURE_NAMES))
    assert len(ds.y_train) == per["AAA"]["train"] + per["BBB"]["train"]
    assert per["AAA"]["val"] > 0
    # Training targets are scaled to unit variance.
    assert np.std(ds.y_train) == pytest.approx(1.0, rel=1e-3)


def test_correlation_ranks_a_planted_sector_first():
    rng = np.random.default_rng(3)
    factor = rng.normal(0, 0.002, 390 * 3)
    data = {
        "T1": sessions_1m(3, seed=1, factor=factor),
        "T2": sessions_1m(3, seed=2, factor=factor),
        "E1": sessions_1m(3, seed=3, factor=factor, beta=0.9),
        "U1": sessions_1m(3, seed=4),
    }
    groups = {"Tech": ["T1", "T2"], "Energy": ["E1"], "Utilities": ["U1"]}
    result = correlate(groups, {"ticker": "T1"}, returns_frame(data), threshold=0.5)
    order = [r["sector"] for r in result["ranking"]]
    assert order.index("Energy") < order.index("Utilities")
    assert "Energy" in result["suggested"] and "Utilities" not in result["suggested"]
    assert len(result["matrix"]) == 3
