"""Model plugins. Dropping a new module into this folder adds a new architecture."""

import importlib
import pkgutil

from .registry import MODELS, available_models, get_model, register

# Import every other module in this package so each one runs its register() call.
# Private modules (leading underscore, e.g. _layers which needs TensorFlow) and the
# helpers are skipped so listing models stays fast.
for _module in pkgutil.iter_modules(__path__):
    if _module.name not in ("registry", "hyperparams") and not _module.name.startswith("_"):
        importlib.import_module(f"{__name__}.{_module.name}")

__all__ = ["MODELS", "available_models", "get_model", "register"]
