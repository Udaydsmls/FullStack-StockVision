"""Drop-down of forecasting models from the ``stockvision`` registry.

Listing models is cheap: each architecture imports TensorFlow/Prophet only when
it is built or trained. Prediction is wired up in a later phase.
"""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox

TRAINED_MARK = "  ✓"


def available_models():
    """``[(name, description)]`` from the model registry, or ``[]`` if it can't load."""
    try:
        from stockvision.models import MODELS
    except Exception:
        return []
    return [(name, MODELS[name].get("description", "")) for name in sorted(MODELS)]


def is_trained(ticker, model_name):
    try:
        from stockvision.config import model_dir
    except Exception:
        return False
    return bool(ticker) and model_dir(ticker, model_name).exists()


def _default_model():
    try:
        from stockvision.config import DEFAULT_MODEL
    except Exception:
        return None
    return DEFAULT_MODEL


class ModelPicker(QComboBox):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.setMinimumContentsLength(14)
        self.setToolTip("Forecasting model (✓ = trained for this ticker)")

    def populate(self, ticker, preferred=None):
        """Refill the list, marking models with saved artifacts for ``ticker``."""
        keep = preferred or self.current_model()
        self.blockSignals(True)
        self.clear()
        first_trained = None
        for name, description in available_models():
            trained = is_trained(ticker, name)
            if trained and first_trained is None:
                first_trained = name
            self.addItem(name + (TRAINED_MARK if trained else ""), name)
            status = f"Trained for {ticker}" if trained else f"Not trained for {ticker} yet"
            self.setItemData(self.count() - 1, f"{description}\n{status}".strip(), Qt.ToolTipRole)
        # Keep the user's choice; otherwise prefer a trained model, then the package default.
        index = -1
        for candidate in (keep, first_trained, _default_model()):
            if candidate and index < 0:
                index = self.findData(candidate)
        self.setCurrentIndex(index if index >= 0 else 0)
        self.blockSignals(False)

    def current_model(self):
        return self.currentData()
