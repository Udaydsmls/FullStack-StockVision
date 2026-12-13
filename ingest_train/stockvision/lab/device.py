"""Pick the engine and compute device for lab training.

* **torch** (preferred when PyTorch is installed): the native PyTorch models in
  ``torch_models.py``, on CUDA when an NVIDIA GPU is available, else the CPU.
  Recurrent layers use fused cuDNN kernels: ~15x faster than TensorFlow on the
  CPU for an LSTM on an RTX 4070, and ~75x faster than Keras-on-PyTorch.
* **keras**: the Keras builders on TensorFlow (no native-Windows GPU support
  in TensorFlow 2.11+, so this is CPU on Windows). Used when PyTorch is missing.

Environment overrides: ``STOCKVISION_LAB_ENGINE`` = auto | torch | keras,
``STOCKVISION_LAB_DEVICE`` = auto | gpu | cpu.
"""

import os

_chosen = None


def configure():
    """Decide once per process; returns {engine, device, name, label, ...}."""
    global _chosen
    if _chosen is not None:
        return _chosen
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")  # the Keras path and the daily pipeline
    engine_pref = os.environ.get("STOCKVISION_LAB_ENGINE", "auto").lower()
    device_pref = os.environ.get("STOCKVISION_LAB_DEVICE", "auto").lower()

    torch = None
    if engine_pref != "keras":
        try:
            import torch
        except Exception:  # not installed, or its DLLs failed to load
            torch = None
    if torch is not None:
        use_gpu = device_pref != "cpu" and torch.cuda.is_available()
        info = {"engine": "torch", "device": "gpu" if use_gpu else "cpu", "name": "CPU"}
        if use_gpu:
            props = torch.cuda.get_device_properties(0)
            info.update(name=props.name, memory_gb=round(props.total_memory / 2**30, 1), cuda=torch.version.cuda)
    else:
        info = {"engine": "keras", "device": "cpu", "name": "CPU"}
        if device_pref != "cpu":
            try:
                import tensorflow as tf

                gpus = tf.config.list_physical_devices("GPU")
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                if gpus:
                    info.update(device="gpu", name=gpus[0].name)
            except Exception:
                pass
    kind = "CUDA" if info["device"] == "gpu" else "CPU"
    info["label"] = f"{info['name']} ({kind}, {'PyTorch' if info['engine'] == 'torch' else 'TensorFlow'})"
    _chosen = info
    return info


def reset():
    """Forget the choice (tests switch engines in one process)."""
    global _chosen
    _chosen = None
