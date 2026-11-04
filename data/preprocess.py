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

from torchvision import transforms


# Fixed channel statistics for CIFAR-10 (computed over the training split).
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2470, 0.2435, 0.2616)


def get_train_transform() -> transforms.Compose:
    """
    Return the preprocessing pipeline for training samples.

    Random crops and horizontal flips provide label-preserving variation
    that improves generalization on CIFAR-10. Every client uses the same
    augmentation and normalization policy.
    """
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
    ])


def get_test_transform() -> transforms.Compose:
    """
    Return the preprocessing pipeline for test / evaluation samples.

    Identical to train_transform at this stage (no augmentation), but
    kept separate so the two can diverge independently later.
    """
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
    ])
