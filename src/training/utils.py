import random
import warnings

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _mps_available() -> bool:
    return bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())


def get_device(config: dict) -> torch.device:
    """Pick the device from ``config['device']`` ('auto', 'cuda', 'mps' or 'cpu')."""
    requested = str(config.get("device", "auto")).lower()

    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if _mps_available():
            return torch.device("mps")
        return torch.device("cpu")

    if requested.startswith("cuda"):
        if torch.cuda.is_available():
            return torch.device(requested)
        warnings.warn("CUDA requested but not available - falling back to CPU.", stacklevel=2)
        return torch.device("cpu")

    if requested == "mps":
        if _mps_available():
            return torch.device("mps")
        warnings.warn("MPS requested but not available - falling back to CPU.", stacklevel=2)
        return torch.device("cpu")

    return torch.device("cpu")
