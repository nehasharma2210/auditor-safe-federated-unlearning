"""
utils/seed.py
-------------
Centralised reproducibility helper.

Research note:
    Fixing seeds across Python, NumPy, and PyTorch ensures that dataset
    partitioning and all future model training runs are fully reproducible.
    This is critical for the unlearning certification experiments: we need
    the *exact* same client splits when re-running baseline and retrained
    reference models.
"""

import random
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """
    Fix the random seed for Python, NumPy, and PyTorch (CPU + CUDA).

    Args:
        seed: Integer seed value. Must match the value stored in the
              partition metadata so downstream experiments reproduce
              identical splits.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Ensures deterministic CUDA kernels where available.
    # May reduce performance slightly; acceptable for research.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
