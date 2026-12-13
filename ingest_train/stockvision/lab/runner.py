"""Command-line entry point the desktop app runs as a subprocess.

    python -m stockvision.lab.runner <command> --config '<json>'

Every event is one JSON object per line on stdout, e.g.
``{"type": "epoch", "epoch": 3, "epochs": 30, "loss": 0.91, "val_loss": 0.97}``.
The last line is ``{"type": "result", ...}`` or ``{"type": "error", "message": ...}``.

Commands: update-data, coverage, correlate, tune, train, backtest, live,
list-runs, delete-run, device.
"""

import argparse
import json
import logging
import os
import sys
import traceback

# Keep TensorFlow's C++ start-up chatter out of the event stream's stderr.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from .runs import to_json  # noqa: E402

_stdout = sys.stdout


def emit(kind, **data):
    _stdout.write(to_json({"type": kind, **data}) + "\n")
    _stdout.flush()


class _EmitHandler(logging.Handler):
    def emit(self, record):
        try:
            emit("log", level=record.levelname.lower(), message=self.format(record))
        except Exception:
            pass


def _update_data(cfg, now=None):
    from . import bars

    results = []
    pairs = [(t.upper(), r) for t in cfg["tickers"] for r in cfg.get("resolutions", list(bars.RESOLUTIONS))]
    for i, (ticker, resolution) in enumerate(pairs, start=1):
        emit("progress", stage="data", current=i, total=len(pairs), message=f"{ticker} {resolution}")
        try:
            bars.update_cache(ticker, resolution, now=now)
        except Exception as exc:
            emit("log", level="warning", message=f"{ticker} {resolution}: {exc}")
        results.append(bars.coverage(ticker, resolution))
    return {"coverage": results}


def _coverage(cfg):
    from . import bars

    return {
        "coverage": [
            bars.coverage(t, r) for t in cfg["tickers"] for r in cfg.get("resolutions", list(bars.RESOLUTIONS))
        ]
    }


def _live(cfg):
    from .live import LiveSession

    session = LiveSession(cfg["run_id"], cfg["tickers"], emit=emit)
    session.run(iterations=cfg.get("iterations"), interval_s=float(cfg.get("interval_s", 60)))
    return {"stopped": True, "resolved": session.resolved, "hits": session.hits}


NEEDS_DEVICE = {"tune", "train", "backtest", "live", "device"}


def dispatch(command, cfg):
    if command == "device":
        from .device import configure

        return configure()
    if command == "update-data":
        return _update_data(cfg)
    if command == "coverage":
        return _coverage(cfg)
    if command == "correlate":
        from .correlate import run

        return run(cfg, emit)
    if command == "tune":
        from .tune import tune

        return tune(cfg, emit)
    if command == "train":
        from .train import train_run

        return train_run(cfg, emit)
    if command == "backtest":
        from .evaluate import backtest

        return backtest(cfg, emit)
    if command == "live":
        return _live(cfg)
    if command == "list-runs":
        from .runs import list_runs

        return {"runs": list_runs()}
    if command == "delete-run":
        from .runs import delete_run

        return {"deleted": delete_run(cfg["run_id"])}
    raise ValueError(f"Unknown command '{command}'")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="stockvision.lab.runner")
    parser.add_argument("command")
    parser.add_argument("--config", default="{}", help="JSON object, or @path to a JSON file")
    args = parser.parse_args(argv)

    # Libraries sometimes print(); keep the real stdout for events only.
    sys.stdout = sys.stderr

    handler = _EmitHandler()
    handler.setFormatter(logging.Formatter("%(name)s: %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
    for noisy in ("yfinance", "urllib3", "peewee", "cmdstanpy", "prophet", "absl", "h5py", "tensorflow"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    try:
        raw = args.config
        if raw.startswith("@"):
            with open(raw[1:], encoding="utf-8") as handle:
                raw = handle.read()
        cfg = json.loads(raw)
        emit("started", command=args.command)
        if args.command in NEEDS_DEVICE:
            from .device import configure

            emit("device", **configure())
        result = dispatch(args.command, cfg)
        emit("result", command=args.command, data=result)
        return 0
    except KeyboardInterrupt:
        emit("error", message="Cancelled")
        return 130
    except Exception as exc:
        emit("error", message=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())
