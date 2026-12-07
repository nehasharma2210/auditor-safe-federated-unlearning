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
import pickle
from typing import Any, Callable, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    import torchvision
    import torchvision.datasets as datasets
except ImportError:  # pragma: no cover - pure-torch fallback when torchvision is absent
    torchvision = None
    datasets = None


class LocalCIFAR10Dataset(Dataset):
    """Pure-PyTorch CIFAR-10 dataset reading directly from cifar-10-batches-py."""

    def __init__(
        self,
        data_dir: Path,
        train: bool = True,
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> None:
        batch_dir = Path(data_dir) / "cifar-10-batches-py"
        if not batch_dir.exists():
            raise FileNotFoundError(
                f"CIFAR-10 batch directory not found at {batch_dir}"
            )
        files = (
            [batch_dir / f"data_batch_{i}" for i in range(1, 6)]
            if train
            else [batch_dir / "test_batch"]
        )
        imgs = []
        labels = []
        for fp in files:
            with fp.open("rb") as fh:
                entry = pickle.load(fh, encoding="latin1")
            imgs.append(entry["data"])
            labels.extend(int(y) for y in entry["labels"])
        arr = np.vstack(imgs).reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
        self.data = torch.from_numpy(arr)
        self.targets = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> tuple[Any, int]:
        img = self.data[idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[idx]


def load_cifar10(
    data_dir: Path,
    train: bool = True,
    transform=None,
) -> Any:
    """
    Download (if necessary) and return the CIFAR-10 dataset.

    Args:
        data_dir: Directory where the raw data will be stored / read from.
                  Created automatically if it does not exist.
        train:    True -> training split (50 000 samples).
                  False -> test split (10 000 samples).
        transform: transform pipeline to apply.

    Returns:
        A torchvision CIFAR10 dataset object or LocalCIFAR10Dataset fallback.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    if datasets is not None and not (data_dir / "cifar-10-batches-py").exists():
        return datasets.CIFAR10(
            root=str(data_dir),
            train=train,
            download=True,
            transform=transform,
        )
    if datasets is not None and callable(getattr(transform, "transforms", None)):
        # Check if transform expects tensor directly (pure-torch transform) vs PIL
        return LocalCIFAR10Dataset(data_dir=data_dir, train=train, transform=transform)
    if datasets is not None:
        return datasets.CIFAR10(
            root=str(data_dir),
            train=train,
            download=True,
            transform=transform,
        )
    return LocalCIFAR10Dataset(
        data_dir=data_dir,
        train=train,
        transform=transform,
    )


def get_class_names() -> list[str]:
    """Return the canonical CIFAR-10 class name list (index → name)."""
    return [
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck",
    ]
