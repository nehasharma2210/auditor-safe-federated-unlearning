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


class SmallResNet(nn.Module):
    """Lightweight residual CNN (~0.45M params) for multi-architecture verification."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.res1_conv = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
        )
        self.down = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.head = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = torch.relu(h + self.res1_conv(h))
        h = self.down(h).flatten(1)
        return self.head(h)


class TabularMLP(nn.Module):
    """BatchNorm-equipped MLP for heterogeneous tabular and clinical FL datasets."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dims: tuple[int, int] = (128, 64),
    ) -> None:
        super().__init__()
        h1, h2 = hidden_dims
        self.net = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.BatchNorm1d(h1),
            nn.ReLU(inplace=True),
            nn.Linear(h1, h2),
            nn.BatchNorm1d(h2),
            nn.ReLU(inplace=True),
            nn.Linear(h2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.float())


def get_model(
    num_classes: int = 10,
    arch: str = "cnn",
    input_dim: int = 30,
) -> nn.Module:
    """
    Factory function — returns a freshly initialised model.

    Args:
        num_classes: Number of output classes (10 for CIFAR-10).
        arch:        "cnn" (CIFAR10CNN), "resnet_small" (SmallResNet), or "mlp" (TabularMLP).
        input_dim:   Feature dimension for tabular "mlp" models.
    """
    if arch == "cnn":
        return CIFAR10CNN(num_classes=num_classes)
    if arch == "resnet_small":
        return SmallResNet(num_classes=num_classes)
    if arch == "mlp":
        return TabularMLP(input_dim=input_dim, num_classes=num_classes)
    raise ValueError(f"Unknown architecture '{arch}'. Choose 'cnn', 'resnet_small', or 'mlp'.")
