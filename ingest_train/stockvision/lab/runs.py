"""The library of saved lab runs under ``artifacts/lab/<run_id>/``."""

import json
import re
import secrets
import shutil
from datetime import datetime

from .. import config

LAB_DIR = config.ARTIFACTS_DIR / "lab"
STUDIES_DB = LAB_DIR / "studies.sqlite"


def run_dir(run_id):
    if not re.fullmatch(r"[A-Za-z0-9_.\-]+", run_id or ""):
        raise ValueError(f"Invalid run id: {run_id!r}")
    return LAB_DIR / run_id


def new_run_id(model_name, scope_label):
    slug = re.sub(r"[^A-Za-z0-9]+", "-", scope_label).strip("-").lower()[:40] or "scope"
    return f"{datetime.now():%Y%m%d-%H%M%S}-{model_name}-{slug}-{secrets.token_hex(2)}"


def load_metadata(run_id):
    return json.loads((run_dir(run_id) / "metadata.json").read_text(encoding="utf-8"))


def save_metadata(run_id, metadata):
    path = run_dir(run_id) / "metadata.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2, default=_json_default), encoding="utf-8")


def list_runs():
    """Newest first. Runs without metadata (crashed mid-write) are skipped."""
    if not LAB_DIR.exists():
        return []
    runs = []
    for path in LAB_DIR.iterdir():
        meta = path / "metadata.json"
        if path.is_dir() and meta.exists():
            try:
                runs.append(json.loads(meta.read_text(encoding="utf-8")))
            except ValueError:
                continue
    return sorted(runs, key=lambda m: m.get("created", ""), reverse=True)


def delete_run(run_id):
    path = run_dir(run_id)
    if path.exists():
        shutil.rmtree(path)
        return True
    return False


def _json_default(value):
    import numpy as np

    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def to_json(value):
    return json.dumps(value, default=_json_default)
