"""
data/preprocess.py
------------------
Builds the torchvision transform pipelines for CIFAR-10.

Research note on normalisation values:
    Mean and std are the channel-wise statistics computed over the full
    CIFAR-10 training set (widely used in the literature).  Using fixed
    statistics — rather than computing them on the fly — ensures that
    clients in the federated setup all apply *identical* normalisation,
    which is a requirement for aggregating gradients in FedAvg.

    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)
"""

import torch
import torch.nn.functional as F

try:
    from torchvision import transforms
except ImportError:  # pragma: no cover - pure-torch fallback when torchvision is absent
    transforms = None


# Fixed channel statistics for CIFAR-10 (computed over the training split).
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2470, 0.2435, 0.2616)
_MEAN_T = torch.tensor(CIFAR10_MEAN, dtype=torch.float32).view(3, 1, 1)
_STD_T  = torch.tensor(CIFAR10_STD, dtype=torch.float32).view(3, 1, 1)


class TensorCIFAR10Transform:
    """Pure-PyTorch CIFAR-10 normalization and optional crop/flip for CHW float32 tensors."""

    def __init__(self, train: bool = True) -> None:
        self.train = train

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if self.train:
            padded = F.pad(img, (4, 4, 4, 4), mode="constant", value=0.0)
            i = int(torch.randint(0, 9, (1,)).item())
            j = int(torch.randint(0, 9, (1,)).item())
            img = padded[:, i : i + 32, j : j + 32]
            if bool(torch.rand(1).item() < 0.5):
                img = torch.flip(img, dims=[2])
        return (img - _MEAN_T) / _STD_T


def get_train_transform():
    """
    Return the preprocessing pipeline for training samples.

    Random crops and horizontal flips provide label-preserving variation
    that improves generalization on CIFAR-10. Every client uses the same
    augmentation and normalization policy.
    """
    if transforms is None:
        return TensorCIFAR10Transform(train=True)
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
    ])


def get_test_transform():
    """
    Return the preprocessing pipeline for test / evaluation samples.

    Identical to train_transform at this stage (no augmentation), but
    kept separate so the two can diverge independently later.
    """
    if transforms is None:
        return TensorCIFAR10Transform(train=False)
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
    ])
