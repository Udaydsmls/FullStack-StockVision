"""Training settings shared by every neural model, plus helpers to combine them with a model's own."""

from ..models import get_model
from ..models.hyperparams import Choice, Float, Int, resolve

COMMON = (
    Int("window", "Window (bars)", 30, 8, 120, help="How many bars the model sees before predicting."),
    Int("epochs", "Max epochs", 30, 1, 300, help="Early stopping usually ends training sooner."),
    Choice("batch_size", "Batch size", 64, (32, 64, 128, 256)),
    Float("learning_rate", "Learning rate", 1e-3, 1e-4, 1e-2, log=True),
    Choice("loss", "Loss", "huber", ("huber", "mse"), help="Huber is less thrown by the occasional huge bar."),
    Int("patience", "Early-stop patience", 5, 1, 30, help="Epochs without validation improvement before stopping."),
)

# Settings the Bayesian search leaves alone (they bound the run rather than shape the model).
NOT_TUNED = {"epochs", "patience"}

HORIZONS = (1, 5, 15, 30, 60)  # minutes ahead
DEFAULT_HORIZON = 15


def is_neural(model_name):
    return get_model(model_name)["backend"] == "keras"


def param_specs(model_name):
    """Every setting the form shows for ``model_name``: common ones first for neural models."""
    own = tuple(get_model(model_name)["hyperparams"])
    return (COMMON + own) if is_neural(model_name) else own


def resolve_params(model_name, values=None):
    return resolve(param_specs(model_name), values)


def split_params(model_name, params):
    """(common settings, architecture hyperparameters)."""
    common_names = {p.name for p in COMMON}
    common = {k: v for k, v in params.items() if k in common_names}
    own = {k: v for k, v in params.items() if k not in common_names}
    return common, own


def valid_horizons(resolution_minutes):
    return [h for h in HORIZONS if h % resolution_minutes == 0]
