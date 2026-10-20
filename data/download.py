"""
data/download.py
----------------
Responsible ONLY for downloading and loading the raw CIFAR-10 dataset.

Separation of concerns:
    - This module loads the dataset with NO transforms applied (beyond
      converting PIL images to tensors).  Normalisation lives in
      preprocess.py so that the two concerns are independently testable
      and the raw data can be reused with different normalisation
      strategies in ablation studies.
"""

from pathlib import Path
from typing import Tuple

import torchvision
import torchvision.datasets as datasets


def load_cifar10(
    data_dir: Path,
    train: bool = True,
    transform=None,
) -> torchvision.datasets.CIFAR10:
    """
    Download (if necessary) and return the CIFAR-10 dataset.

    Args:
        data_dir: Directory where the raw data will be stored / read from.
                  Created automatically if it does not exist.
        train:    True → training split (50 000 samples).
                  False → test split (10 000 samples).
        transform: torchvision transform pipeline to apply.  Pass None
                   to receive raw PIL images; pass the pipeline from
                   preprocess.py for CNN-ready tensors.

    Returns:
        A torchvision CIFAR10 dataset object.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    dataset = datasets.CIFAR10(
        root=str(data_dir),
        train=train,
        download=True,      # no-op if already downloaded
        transform=transform,
    )
    return dataset


def get_class_names() -> list[str]:
    """Return the canonical CIFAR-10 class name list (index → name)."""
    return [
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck",
    ]
