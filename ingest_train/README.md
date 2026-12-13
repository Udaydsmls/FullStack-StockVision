# StockVision Python package

Data ingestion, feature engineering, training, ONNX export, and the FastAPI
serving backend.

## Install

```bash
cd ingest_train
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .[dev]
```

## Modules

| File            | Purpose                                                        |
| --------------- | -------------------------------------------------------------- |
| `config.py`     | Every setting, with environment-variable overrides.            |
| `data.py`       | yfinance download plus a CSV cache.                            |
| `features.py`   | Technical indicators; the C++ server mirrors these.            |
| `dataset.py`    | Chronological split, scaling, and sliding windows.             |
| `models/`       | The plugin registry, the eleven architectures and their tunable hyperparameter specs. |
| `trainer.py`    | Train, evaluate, export to ONNX, write `params.txt`.           |
| `tracking.py`   | MLflow logging for each run.                                   |
| `inference.py`  | Load artifacts and serve forecasts.                            |
| `triton.py`     | Same forecast, executed inside Triton.                         |
| `explain.py`    | SHAP feature attributions for one prediction.                  |
| `api.py`        | FastAPI routes.                                                |
| `sweep.py`      | Weights & Biases Bayesian sweep.                               |
| `cli.py`        | The `stockvision` command.                                     |
| `lab/`          | The desktop app's DEV-mode model lab (see below).              |

## Commands

```bash
stockvision models
stockvision fetch AAPL
stockvision train AAPL --model transformer
stockvision predict AAPL --model transformer
stockvision serve --port 8000
stockvision sweep --count 20
```

## Adding an architecture

Create one file under `stockvision/models/` and call `register(...)`. The
package imports every module in that folder on load, so nothing else needs to
change:

```python
from .registry import register


def build(window, num_features):
    import tensorflow as tf
    return tf.keras.Sequential([...], name="my_model")


register("my_model", "What it does.", build=build)
```

To make it tunable in the DEV lab, give `build` keyword arguments and declare
them with `hyperparams=` (see `models/hyperparams.py`); defaults should equal
the values the architecture used before, so existing training is unchanged:

```python
from .hyperparams import Float, Int

HYPERPARAMS = (Int("units", "Units", 64, 16, 256, step=16), Float("dropout", "Dropout", 0.2, 0.0, 0.5))


def build(window, num_features, units=64, dropout=0.2):
    ...


register("my_model", "What it does.", build=build, hyperparams=HYPERPARAMS, family="Recurrent")
```

Classical models pass `fit=` and `predict_next=` instead of `build=`; see
`prophet_model.py`.

## Tests

```bash
pytest
```

## DEV lab (`stockvision/lab/`)

The desktop app's DEV mode trains models on **intraday** bars to predict the
**% move over a horizon** (1–60 minutes). It is separate from `trainer.py`,
which predicts the next daily close for one ticker.

- **Scale-free features** (returns, ratios to price, oscillators, time of day), so
  one model can be trained on a whole sector or several sectors.
- **Selectable resolution** (1m, 5m, 15m, 1h). Coarser bars reach further back. At
  prediction time the latest 1-minute bars are **resampled to the model's resolution,
  anchored at the current minute**, so a 5-minute model still predicts every minute.
- **Embargo:** the last 10 days are never used for training. The last 7 days of
  1-minute bars are the backtest week.
- **Local cache:** every download is merged into `data/intraday/<res>/<TICKER>.csv`,
  so history grows past yfinance's limits (about 30 days of 1m, 60 days of 5m/15m,
  2 years of 1h).
- **Bayesian search** with Optuna (TPE + median pruning). Studies persist in
  `artifacts/lab/studies.sqlite`, so a search can be resumed later.
- **Correlation optimizer:** ranks sectors by return correlation with a stock or a
  set of sectors, and suggests what to train on together.
- **Runs** are saved to `artifacts/lab/<run_id>/` (model, scalers, metadata, backtests).
- **GPU training:** neural models train with **native PyTorch** (`lab/torch_models.py`), on an NVIDIA
  GPU when one is available. TensorFlow 2.11+ has no GPU support on native Windows, and Keras-on-PyTorch
  runs recurrent layers in a slow Python loop, so the lab has its own PyTorch versions of the nine neural
  architectures. They use the same hyperparameters as the Keras builders, which still power the daily
  pipeline and the ONNX export.

  Measured on an RTX 4070 Laptop GPU, 3 epochs of `attn_lstm` on 8 stocks (25k windows): **29 s**,
  against 111 s for PyTorch on the CPU and 255 s for TensorFlow on the CPU.

  Install CUDA-enabled PyTorch to turn this on. The command below is for CUDA 12.6 wheels; any recent
  NVIDIA driver works:

  ```bash
  pip install torch --index-url https://download.pytorch.org/whl/cu126
  ```

  Without PyTorch, the lab falls back to the Keras models on TensorFlow (CPU). To override the choice, set
  `STOCKVISION_LAB_ENGINE=torch|keras` and `STOCKVISION_LAB_DEVICE=gpu|cpu`. Each run records the engine
  and device it was trained on.

Everything runs through a JSON-lines CLI, which the desktop app starts as a subprocess:

```bash
python -m stockvision.lab.runner train --config '{"model": "attn_lstm", "tickers": ["AAPL", "MSFT"], "resolution": "5m", "horizon": 15}'
python -m stockvision.lab.runner backtest --config '{"run_id": "<run id>", "stride": 1}'
```

Commands: `update-data`, `coverage`, `correlate`, `tune`, `train`, `backtest`,
`live`, `list-runs`, `delete-run`, `device`.
