"""Train one lab model and save it to the run library."""

import logging
import random
from datetime import datetime

import numpy as np

from .. import config
from ..models import get_model
from . import bars as bars_mod
from . import classical
from .datasets import build_lab_dataset, horizon_bars
from .params import is_neural, resolve_params, split_params
from .runs import new_run_id, run_dir, save_metadata

log = logging.getLogger(__name__)


def _noop(*_args, **_kwargs):
    pass


# ----------------------------------------------------------------------- data


def load_training_bars(cfg, emit=_noop, now=None):
    """{ticker: bars at cfg's resolution, minus the embargo}. Downloads first if asked to."""
    resolution = cfg["resolution"]
    refresh = cfg.get("refresh_data", True)
    out = {}
    tickers = [t.upper() for t in cfg["tickers"]]
    for i, ticker in enumerate(tickers, start=1):
        emit("progress", stage="data", current=i, total=len(tickers), message=f"Loading {ticker} {resolution} bars")
        try:
            bars = bars_mod.get_bars(ticker, resolution, refresh=refresh, now=now)
        except Exception as exc:
            emit("log", level="warning", message=f"{ticker}: {exc}")
            continue
        out[ticker] = bars_mod.training_bars(bars, now=now)
    if not out:
        raise ValueError("No data for any of the chosen tickers")
    return out


def describe_scope(cfg):
    scope = cfg.get("scope") or {}
    if scope.get("label"):
        return scope["label"]
    tickers = cfg["tickers"]
    return tickers[0] if len(tickers) == 1 else f"{len(tickers)} tickers"


# ---------------------------------------------------------------------- keras


def set_seeds(seed=config.SEED):
    import keras

    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)


def fit_keras(model_name, dataset, params, emit=_noop, extra_callbacks=()):
    """Build, compile and fit; returns (network, history dict)."""
    from .device import configure

    configure()  # sets KERAS_BACKEND before Keras' first import
    import keras

    set_seeds()
    common, own = split_params(model_name, params)
    network = get_model(model_name)["build"](window=dataset.window, num_features=dataset.num_features, **own)
    loss = keras.losses.Huber() if common["loss"] == "huber" else "mse"
    network.compile(optimizer=keras.optimizers.Adam(learning_rate=common["learning_rate"]), loss=loss)

    epochs = common["epochs"]

    class Report(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            emit(
                "epoch",
                epoch=epoch + 1,
                epochs=epochs,
                loss=float(logs.get("loss", np.nan)),
                val_loss=float(logs.get("val_loss", np.nan)),
            )

    history = network.fit(
        dataset.X_train,
        dataset.y_train,
        validation_data=(dataset.X_val, dataset.y_val),
        epochs=epochs,
        batch_size=common["batch_size"],
        verbose=0,
        shuffle=True,
        callbacks=[
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=common["patience"], restore_best_weights=True),
            Report(),
            *extra_callbacks,
        ],
    )
    return network, {k: [float(v) for v in values] for k, values in history.history.items()}


NO_CALL_PCT = 1e-6  # predictions smaller than this (e.g. a random-walk forecast) are "no call"


def score(predicted, actual):
    """Hit rate, error and correlation of % predictions against % outcomes.

    A prediction of (almost) exactly zero makes no up/down call, so it is left
    out of the hit rates instead of counting as a miss. ``avg_pct`` is the
    average % gained per call by going long on "up" calls and short on "down"
    calls, which (unlike a sum) is not inflated by overlapping horizons.
    """
    predicted = np.asarray(predicted, dtype=float)
    actual = np.asarray(actual, dtype=float)
    mask = np.isfinite(predicted) & np.isfinite(actual)
    predicted, actual = predicted[mask], actual[mask]
    if predicted.size == 0:
        return {"n": 0, "calls": 0, "hit_rate": None, "confident_hit_rate": None, "baseline": None,
                "mae": None, "rmse": None, "ic": None, "avg_pct": None}
    called = np.abs(predicted) >= NO_CALL_PCT
    moved = actual != 0
    use = called & moved
    hits = np.sign(predicted[use]) == np.sign(actual[use])
    up_share = float(np.mean(actual[moved] > 0)) if moved.any() else 0.5
    ic = float(np.corrcoef(predicted, actual)[0, 1]) if predicted.size > 2 and predicted.std() > 0 and actual.std() > 0 else None
    conf_hits = np.array([])
    if use.any():
        # Only the 30% of calls the model was most sure about.
        strength = np.abs(predicted[use])
        confident = strength >= np.quantile(strength, 0.7)
        conf_hits = np.sign(predicted[use][confident]) == np.sign(actual[use][confident])
    return {
        "n": int(predicted.size),
        "calls": int(called.sum()),
        "hit_rate": float(hits.mean()) if hits.size else None,
        "confident_hit_rate": float(conf_hits.mean()) if conf_hits.size else None,
        "baseline": max(up_share, 1 - up_share),
        "mae": float(np.mean(np.abs(predicted - actual))),
        "rmse": float(np.sqrt(np.mean((predicted - actual) ** 2))),
        "ic": ic,
        "avg_pct": float(np.mean(np.sign(predicted[called]) * actual[called])) if called.any() else None,
    }


# ----------------------------------------------------------------------- main


def train_run(cfg, emit=_noop, now=None):
    """Train per ``cfg`` and save the run. Returns the run's metadata."""
    model_name = cfg["model"]
    model = get_model(model_name)
    resolution = cfg["resolution"]
    bar_minutes = bars_mod.minutes_of(resolution)
    horizon_minutes = int(cfg.get("horizon", 15))
    steps = horizon_bars(horizon_minutes, bar_minutes)
    params = resolve_params(model_name, cfg.get("params"))
    scope_label = describe_scope(cfg)
    run_id = cfg.get("run_id") or new_run_id(model_name, scope_label)

    training = load_training_bars(cfg, emit, now=now)
    from .device import configure

    device = configure()
    started = datetime.now()
    metadata = {
        "run_id": run_id,
        "name": cfg.get("name") or f"{model_name} · {scope_label} · {resolution} → {horizon_minutes}m",
        "model": model_name,
        "family": model["family"],
        "backend": model["backend"],
        "scope": cfg.get("scope") or {"kind": "tickers", "label": scope_label},
        "tickers": sorted(training),
        "resolution": resolution,
        "bar_minutes": bar_minutes,
        "horizon_minutes": horizon_minutes,
        "horizon_bars": steps,
        "params": params,
        "embargo_days": bars_mod.EMBARGO_DAYS,
        "device": device["label"],
        "engine": device["engine"] if is_neural(model_name) else "classical",
        "data": {t: {"bars": int(len(b)), "first": b.index[0].isoformat(), "last": b.index[-1].isoformat()} for t, b in training.items() if len(b)},
        "created": started.isoformat(timespec="seconds"),
    }
    directory = run_dir(run_id)
    directory.mkdir(parents=True, exist_ok=True)

    if is_neural(model_name):
        import joblib

        emit("progress", stage="dataset", message="Building training windows")
        dataset = build_lab_dataset(training, window=params["window"], horizon=steps)
        emit("log", level="info", message=f"{dataset.summary['train_samples']} training / {dataset.summary['val_samples']} validation windows")
        emit("progress", stage="train", message=f"Training {model_name} on {device['label']}")
        if device["engine"] == "torch":
            from . import torch_train

            network, history = torch_train.fit(model_name, dataset, params, emit)
            val_pred = torch_train.predict(network, dataset.X_val) * dataset.target_scale
            torch_train.save(network, directory / "model.pt", model_name, dataset.window, int(dataset.X_train.shape[-1]), params)
        else:
            network, history = fit_keras(model_name, dataset, params, emit)
            val_pred = network.predict(dataset.X_val, verbose=0).ravel() * dataset.target_scale
            network.save(directory / "model.keras")
        val_true = dataset.y_val * dataset.target_scale
        joblib.dump({"scaler": dataset.scaler, "target_scale": dataset.target_scale, "feature_names": dataset.feature_names}, directory / "scalers.joblib")
        metadata.update(
            window=dataset.window,
            history=history,
            epochs_run=len(history.get("loss", [])),
            dataset=dataset.summary,
            validation=score(val_pred, val_true),
        )
    else:
        import joblib

        if len(training) != 1:
            raise ValueError(f"{model_name} models one price series, so train it on a single stock")
        (ticker, bars), = training.items()
        emit("progress", stage="train", message=f"Fitting {model_name} on {ticker}")
        split = int(len(bars) * 0.85)
        state = classical.fit(model_name, bars.iloc[:split], params, bar_minutes)
        predictor = classical.ClassicalPredictor(state, steps)
        # Validate on the last 15% of the training span, every few bars.
        from .datasets import forward_returns

        actual = forward_returns(bars, steps)
        stride = max(1, steps)
        points = range(split, len(bars) - steps, stride)
        predicted, outcome = [], []
        for n, i in enumerate(points, start=1):
            predicted.append(predictor.predict(bars.iloc[: i + 1]))
            outcome.append(actual[i])
            if n % 20 == 0:
                emit("progress", stage="validate", current=n, total=len(points), message="Validating")
        state = classical.fit(model_name, bars, params, bar_minutes)  # final fit on everything
        joblib.dump(state, directory / "model.joblib")
        metadata.update(window=None, validation=score(predicted, outcome))

    metadata["duration_s"] = round((datetime.now() - started).total_seconds(), 1)
    save_metadata(run_id, metadata)
    emit("log", level="info", message=f"Saved run {run_id}")
    return metadata
