"""
models/cnn.py
-------------
Simple CNN for CIFAR-10 used as the global federated model.

Architecture decision:
    Two conv blocks followed by three FC layers gives ~2.18 M parameters —
    large enough to learn CIFAR-10 structure but small enough to train
    quickly on CPU for research iteration.  This matches the "small CNN"
    baseline common in federated-unlearning literature so later
    comparison with published results is straightforward.

Research note:
    The same architecture will be used for both the federally trained
    global model and any retrained reference models in the unlearning
    certification step (Step 5+).  Keeping it here as a single source
    of truth ensures both models are architecturally identical.
"""

import torch
import torch.nn as nn

MODEL_VERSION = "cifar10-cnn-v1"


class CIFAR10CNN(nn.Module):
    """
    Two-block CNN for CIFAR-10 classification.

    Input : (batch, 3, 32, 32) — normalised CIFAR-10 tensors.
    Output: (batch, 10)        — raw logits (no softmax; use CrossEntropyLoss).

    Block 1: Conv(3→32, 3×3, pad=1) → BN → ReLU → MaxPool(2×2)  → (batch, 32, 16, 16)
    Block 2: Conv(32→64, 3×3, pad=1) → BN → ReLU → MaxPool(2×2) → (batch, 64,  8,  8)
    Flatten → FC(64*8*8=4096 → 512) → ReLU → FC(512 → 128) → ReLU → FC(128 → 10)
    """

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()

        # --- Convolutional feature extractor ---
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),   # 32×32 → 16×16

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),   # 16×16 → 8×8
        )

        # --- Classification head ---
        self.classifier = nn.Sequential(
            nn.Linear(64 * 8 * 8, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)   # flatten
        x = self.classifier(x)
        return x


def get_model(num_classes: int = 10) -> CIFAR10CNN:
    """
    Factory function — returns a freshly initialised CIFAR10CNN.

    Using a factory rather than direct instantiation means the caller
    does not need to import the class; the script only needs get_model().
    This also makes it easy to swap architectures later by changing
    this one function.

    Args:
        num_classes: Number of output classes (10 for CIFAR-10).

    Returns:
        A new CIFAR10CNN with default (random) weight initialisation.
    """
    return CIFAR10CNN(num_classes=num_classes)
