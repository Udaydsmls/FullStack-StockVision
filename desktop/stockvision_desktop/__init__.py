"""StockVision Desktop: a native Qt front end for the StockVision forecasting package."""

# Load Qt before pandas/pyarrow. On Windows, pyarrow bundles an older
# msvcp140.dll; if it is loaded first, Qt 6 crashes on import.
import PySide6.QtCore  # noqa: F401, E402

__version__ = "0.1.0"
