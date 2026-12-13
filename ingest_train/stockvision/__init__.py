"""StockVision: data ingestion, model training, and a FastAPI serving backend."""

# onnxruntime must load before pandas/pyarrow: on Windows, pyarrow ships an older
# msvcp140.dll, and once that is loaded onnxruntime's DLL fails to initialise.
try:
    import onnxruntime  # noqa: F401
except ImportError:
    pass

__version__ = "0.3.0"
