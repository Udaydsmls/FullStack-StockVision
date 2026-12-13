"""Bayesian hyperparameter search with Optuna (TPE sampler + median pruning).

Studies live in ``artifacts/lab/studies.sqlite``. Running the same search again
(same model, scope, resolution and horizon) continues where it stopped, so a
long search can be spread over several sessions.
"""

import logging
import math

import numpy as np

from ..models.hyperparams import resolve
from .datasets import build_lab_dataset, horizon_bars
from .params import NOT_TUNED, is_neural, param_specs
from . import runs
from .train import describe_scope, load_training_bars, score

log = logging.getLogger(__name__)


def _noop(*_args, **_kwargs):
    pass


def suggest(trial, param):
    if param.kind == "int":
        return trial.suggest_int(param.name, int(param.low), int(param.high), step=int(param.step or 1))
    if param.kind == "float":
        return trial.suggest_float(param.name, float(param.low), float(param.high), log=param.log)
    if param.kind == "bool":
        return trial.suggest_categorical(param.name, [False, True])
    return trial.suggest_categorical(param.name, list(param.choices))


def study_name(cfg):
    scope = describe_scope(cfg).replace(" ", "_")
    return f"{cfg['model']}|{scope}|{cfg['resolution']}|{cfg.get('horizon', 15)}m"


def tune(cfg, emit=_noop, now=None):
    """Search ``cfg['trials']`` trials (or until ``cfg['timeout_s']``); returns best params and the trial table."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    model_name = cfg["model"]
    specs = param_specs(model_name)
    fixed = resolve(specs, cfg.get("params"))  # untuned settings (epochs, patience) come from the form
    tuned = [p for p in specs if p.name not in NOT_TUNED]
    from . import bars as bars_mod

    bar_minutes = bars_mod.minutes_of(cfg["resolution"])
    steps = horizon_bars(int(cfg.get("horizon", 15)), bar_minutes)
    training = load_training_bars(cfg, emit, now=now)

    runs.LAB_DIR.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=cfg.get("study") or study_name(cfg),
        storage=f"sqlite:///{(runs.LAB_DIR / runs.STUDIES_DB.name).as_posix()}",
        load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=min(5, max(1, int(cfg.get("trials", 20)) // 3))),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=3),
    )
    already = len(study.trials)
    total = int(cfg.get("trials", 20))

    def objective(trial):
        params = dict(fixed)
        for p in tuned:
            params[p.name] = suggest(trial, p)
        if is_neural(model_name):
            return _keras_objective(trial, model_name, training, params, steps, emit)
        return _classical_objective(model_name, training, params, steps, bar_minutes)

    def on_trial_done(study, trial):
        best = study.best_trial if any(t.state.name == "COMPLETE" for t in study.trials) else None
        emit(
            "trial",
            number=trial.number,
            state=trial.state.name,
            value=_finite(trial.value),
            val_hit=trial.user_attrs.get("val_hit"),
            params=trial.params,
            best_value=_finite(best.value) if best else None,
            best_number=best.number if best else None,
            done=len(study.trials) - already,
            total=total,
        )

    study.optimize(objective, n_trials=total, timeout=cfg.get("timeout_s"), callbacks=[on_trial_done], catch=(ValueError,))

    complete = [t for t in study.trials if t.state.name == "COMPLETE"]
    if not complete:
        raise RuntimeError("No trial finished; try fewer epochs or a smaller window")
    best = study.best_trial
    best_params = dict(fixed)
    best_params.update(best.params)
    return {
        "study": study.study_name,
        "best_params": best_params,
        "best_value": best.value,
        "best_val_hit": best.user_attrs.get("val_hit"),
        "trials": [
            {"number": t.number, "state": t.state.name, "value": _finite(t.value), "val_hit": t.user_attrs.get("val_hit"), "params": t.params}
            for t in study.trials
        ],
    }


def _keras_objective(trial, model_name, training, params, steps, emit):
    import optuna

    from .device import configure

    dataset = build_lab_dataset(training, window=params["window"], horizon=steps)

    def quiet(kind, **data):
        if kind == "epoch":
            emit("trial_epoch", number=trial.number, **data)

    if configure()["engine"] == "torch":
        from . import torch_train

        def prune(epoch, val_loss):
            trial.report(float(val_loss), epoch)
            if trial.should_prune():
                trial.set_user_attr("pruned_at", epoch)
                return True
            return False

        model, history = torch_train.fit(model_name, dataset, params, emit=quiet, on_epoch=prune)
        if "pruned_at" in trial.user_attrs:
            raise optuna.TrialPruned()
        predicted = torch_train.predict(model, dataset.X_val) * dataset.target_scale
        trial.set_user_attr("val_hit", score(predicted, dataset.y_val * dataset.target_scale)["hit_rate"])
        del model
        return float(min(history["val_loss"]))

    import keras

    from .train import fit_keras

    class Prune(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            value = (logs or {}).get("val_loss")
            if value is None:
                return
            trial.report(float(value), epoch)
            if trial.should_prune():
                self.model.stop_training = True
                trial.set_user_attr("pruned_at", epoch)

    network, history = fit_keras(model_name, dataset, params, emit=quiet, extra_callbacks=[Prune()])
    if "pruned_at" in trial.user_attrs:
        raise optuna.TrialPruned()
    predicted = network.predict(dataset.X_val, verbose=0).ravel() * dataset.target_scale
    metrics = score(predicted, dataset.y_val * dataset.target_scale)
    trial.set_user_attr("val_hit", metrics["hit_rate"])
    keras.utils.clear_session()
    return float(min(history["val_loss"]))


def _classical_objective(model_name, training, params, steps, bar_minutes):
    from . import classical
    from .datasets import forward_returns

    if len(training) != 1:
        raise ValueError(f"{model_name} tunes on a single stock")
    (bars,) = training.values()
    split = int(len(bars) * 0.85)
    predictor = classical.ClassicalPredictor(classical.fit(model_name, bars.iloc[:split], params, bar_minutes), steps)
    actual = forward_returns(bars, steps)
    points = list(range(split, len(bars) - steps, max(steps, 3)))[:150]
    predicted = [predictor.predict(bars.iloc[: i + 1]) for i in points]
    metrics = score(predicted, actual[points])
    return float(metrics["mae"]) if metrics["mae"] is not None else math.inf


def _finite(value):
    return None if value is None or not np.isfinite(value) else float(value)
