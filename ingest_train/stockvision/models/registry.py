"""A small plugin registry so a new architecture is a one-file change."""

MODELS = {}


def register(
    name,
    description,
    backend="keras",
    build=None,
    fit=None,
    predict_next=None,
    hyperparams=(),
    family="",
):
    """Add one architecture to the registry.

    Keras models pass ``build(window, num_features, **hyperparams)`` and are
    exported to ONNX. Classical models (Prophet, AutoARIMA) pass ``fit(df)``
    and ``predict_next(fitted, df)`` instead, and are pickled with joblib.
    ``hyperparams`` is a tuple of ``hyperparams.Param`` specs whose defaults
    match the architecture's original fixed values.
    """
    if name in MODELS:
        raise ValueError(f"Model already registered: {name}")
    MODELS[name] = {
        "name": name,
        "description": description,
        "backend": backend,
        "build": build,
        "fit": fit,
        "predict_next": predict_next,
        "hyperparams": tuple(hyperparams),
        "family": family or ("Neural network" if backend == "keras" else "Statistical"),
    }


def get_model(name):
    if name not in MODELS:
        raise KeyError(f"Unknown model '{name}'. Available: {available_models()}")
    return MODELS[name]


def available_models():
    return sorted(MODELS)
