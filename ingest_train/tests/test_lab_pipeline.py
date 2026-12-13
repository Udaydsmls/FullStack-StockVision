"""Train -> save -> load -> backtest / tune / live, end to end on synthetic data (no network)."""

import datetime as dt
import json
import subprocess
import sys

import numpy as np
import pytest

from stockvision.lab import bars as bars_mod
from stockvision.lab import runs
from stockvision.lab.params import param_specs, resolve_params, valid_horizons
from stockvision.models import available_models, get_model

from .lab_synth import sessions_1m

KERAS_MODELS = [name for name in available_models() if get_model(name)["backend"] == "keras"]


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """Isolated lab + cache folders, and bars served from synthetic data."""
    monkeypatch.setattr(runs, "LAB_DIR", tmp_path / "lab")
    monkeypatch.setattr(bars_mod, "CACHE_DIR", tmp_path / "cache")
    data = {"AAA": sessions_1m(22, seed=1), "BBB": sessions_1m(22, seed=2, price=40)}

    def fake_get_bars(ticker, resolution, refresh=False, now=None):
        one_minute = data[ticker]
        return one_minute if resolution == "1m" else bars_mod.resample_sessions(one_minute, bars_mod.minutes_of(resolution))

    monkeypatch.setattr(bars_mod, "get_bars", fake_get_bars)
    now = dt.datetime.combine(data["AAA"].index[-1].date(), dt.time(20))
    return {"data": data, "now": now}


def test_score_treats_flat_forecasts_as_no_call():
    from stockvision.lab.train import score

    flat = score([0.0, 0.0, 0.0], [0.1, -0.2, 0.3])
    assert flat["calls"] == 0 and flat["hit_rate"] is None and flat["avg_pct"] is None
    mixed = score([0.2, -0.1, 0.0, 0.3], [0.1, 0.4, -0.2, -0.3])
    assert mixed["calls"] == 3
    assert mixed["hit_rate"] == 1 / 3  # only the first call was right
    assert abs(mixed["avg_pct"] - (0.1 - 0.4 - 0.3) / 3) < 1e-12


def test_eleven_models_with_specs_whose_defaults_build():
    assert len(available_models()) == 11
    for name in available_models():
        params = resolve_params(name)
        assert set(params) == {p.name for p in param_specs(name)}
    assert valid_horizons(5) == [5, 15, 30, 60]
    assert valid_horizons(60) == [60]


@pytest.mark.parametrize("name", KERAS_MODELS)
def test_every_neural_model_trains_one_epoch_and_reloads(name, tmp_path):
    import tensorflow as tf

    from stockvision.models import _layers  # noqa: F401

    network = get_model(name)["build"](window=16, num_features=5)
    x = np.random.default_rng(0).normal(size=(64, 16, 5)).astype("float32")
    y = x[:, -1, 0]
    network.compile(optimizer="adam", loss="mse")
    network.fit(x, y, epochs=1, verbose=0)
    path = tmp_path / f"{name}.keras"
    network.save(path)
    reloaded = tf.keras.models.load_model(path, compile=False, safe_mode=False)
    np.testing.assert_allclose(reloaded.predict(x[:4], verbose=0), network.predict(x[:4], verbose=0), atol=1e-5)


def test_positional_transformer_builds():
    network = get_model("transformer")["build"](window=16, num_features=5, positional=True)
    assert network.output_shape == (None, 1)


@pytest.fixture(params=["torch", "keras"])
def engine(request, monkeypatch):
    """Run a test once on the native PyTorch engine and once on the Keras/TensorFlow fallback."""
    from stockvision.lab import device

    monkeypatch.setenv("STOCKVISION_LAB_ENGINE", request.param)
    device.reset()
    yield request.param
    device.reset()


def test_train_backtest_and_live_on_a_sector(lab, engine):
    from stockvision.lab.evaluate import backtest
    from stockvision.lab.live import LiveSession
    from stockvision.lab.train import train_run

    events = []
    cfg = {
        "model": "lstm",
        "tickers": ["AAA", "BBB"],
        "scope": {"kind": "sectors", "sectors": ["Test"], "label": "Test sector"},
        "resolution": "5m",
        "horizon": 15,
        "params": {"epochs": 2, "window": 12, "units": 16},
    }
    meta = train_run(cfg, emit=lambda kind, **d: events.append(kind), now=lab["now"])
    assert meta["tickers"] == ["AAA", "BBB"]
    assert meta["horizon_bars"] == 3 and meta["window"] == 12
    assert meta["engine"] == engine
    assert (runs.run_dir(meta["run_id"]) / ("model.pt" if engine == "torch" else "model.keras")).exists()
    assert meta["validation"]["n"] > 0
    # The embargo held: nothing from the last 10 days was trained on.
    cutoff = bars_mod.embargo_cutoff(lab["now"])
    assert all(dt.datetime.fromisoformat(d["last"]) < cutoff for d in meta["data"].values())
    assert "epoch" in events
    assert [r["run_id"] for r in runs.list_runs()] == [meta["run_id"]]

    summary = backtest({"run_id": meta["run_id"], "stride": 10}, now=lab["now"])
    overall = summary["overall"]
    assert overall["n"] > 50
    assert 0 <= overall["hit_rate"] <= 1 and 0.5 <= overall["baseline"] <= 1
    saved = json.loads(open(summary["path"], encoding="utf-8").read())
    assert len(saved["results"]["AAA"]["predicted"]) == len(saved["results"]["AAA"]["actual"])
    assert saved["results"]["AAA"]["bars"]["close"]

    # Live: feed growing 1m history; one prediction, resolved once the horizon has passed.
    full = lab["data"]["AAA"]
    feed = {"bars": full.iloc[:-30]}
    live_events = []
    session = LiveSession(meta["run_id"], ["AAA"], emit=lambda kind, **d: live_events.append((kind, d)), fetch=lambda t: feed["bars"])
    session.step()
    assert [k for k, _ in live_events].count("prediction") == 1
    feed["bars"] = full  # 30 minutes later
    session.step()
    resolved = [d for k, d in live_events if k == "resolved"]
    assert len(resolved) == 1 and resolved[0]["actual"] is not None

    assert runs.delete_run(meta["run_id"]) and runs.list_runs() == []


def test_bayesian_search_runs_and_resumes(lab, engine):
    from stockvision.lab.tune import tune

    cfg = {
        "model": "linear",
        "tickers": ["AAA"],
        "resolution": "15m",
        "horizon": 15,
        "trials": 2,
        "params": {"epochs": 2},
    }
    first = tune(cfg, now=lab["now"])
    assert len(first["trials"]) == 2
    assert {"window", "learning_rate", "batch_size", "loss"} <= set(first["best_params"])
    assert first["best_params"]["epochs"] == 2  # untuned settings come from the form
    second = tune(cfg, now=lab["now"])
    assert len(second["trials"]) == 4  # resumed from sqlite


def test_autoarima_single_stock_train_and_backtest(lab):
    from stockvision.lab.evaluate import backtest
    from stockvision.lab.train import train_run

    meta = train_run(
        {"model": "autoarima", "tickers": ["AAA"], "resolution": "15m", "horizon": 30, "params": {"history_bars": 300}},
        now=lab["now"],
    )
    assert meta["backend"] == "statsforecast"
    summary = backtest({"run_id": meta["run_id"], "stride": 60}, now=lab["now"])
    assert summary["overall"]["n"] > 5

    with pytest.raises(ValueError):
        train_run({"model": "autoarima", "tickers": ["AAA", "BBB"], "resolution": "15m", "horizon": 30}, now=lab["now"])


def test_runner_emits_json_lines():
    out = subprocess.run(
        [sys.executable, "-m", "stockvision.lab.runner", "coverage", "--config", '{"tickers": ["ZZZZ"], "resolutions": ["5m"]}'],
        capture_output=True,
        text=True,
        timeout=120,
    )
    events = [json.loads(line) for line in out.stdout.splitlines() if line.strip()]
    assert [e["type"] for e in events] == ["started", "result"]
    assert events[-1]["data"]["coverage"][0]["bars"] == 0

    bad = subprocess.run(
        [sys.executable, "-m", "stockvision.lab.runner", "nope"], capture_output=True, text=True, timeout=120
    )
    assert bad.returncode == 1
    assert json.loads(bad.stdout.splitlines()[-1])["type"] == "error"
