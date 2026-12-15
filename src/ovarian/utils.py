"""Small shared helpers: reproducibility, safe image I/O, environment report."""
from __future__ import annotations

import os
import platform
import random
import sys
from pathlib import Path

import cv2
import numpy as np


def set_seed(seed: int) -> None:
    """Fix every random number generator we use so results are reproducible.

    ``PYTHONHASHSEED`` affects Python's hash randomisation; torch is seeded only if it
    is installed (Phase 1 does not need it). cuDNN is forced into deterministic mode,
    which costs a little speed but makes GPU training repeatable.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def imread_any(path: str | Path, flags: int = cv2.IMREAD_UNCHANGED) -> np.ndarray | None:
    """Read an image with OpenCV in a way that also works for non-ASCII Windows paths.

    ``cv2.imread`` cannot open paths with some Unicode characters on Windows, so we read
    the raw bytes with numpy and decode them in memory instead.
    """
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def environment_report() -> dict[str, str]:
    """Collect versions of the OS, Python and key libraries (required by guideline §7)."""
    info = {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python": sys.version.split()[0],
        "cpu": platform.processor(),
    }
    for mod in ["numpy", "cv2", "skimage", "pandas", "matplotlib", "sklearn", "torch", "torchvision"]:
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except (ImportError, OSError, RuntimeError) as e:     # missing, or blocked by Windows
            info[mod] = "not installed" if isinstance(e, ImportError) else f"cannot be loaded ({e})"
    try:
        import torch

        info["cuda_available"] = str(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cuda_version"] = str(torch.version.cuda)
    except ImportError:
        pass
    return info
