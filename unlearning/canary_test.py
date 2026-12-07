"""Canary (backdoor-trigger) forgetting verification for federated unlearning.

Embeds a deterministic client-specific visual trigger in a fraction of the
target client's local examples during training, then measures canary Attack
Success Rate (ASR) across:
  1. original model (saw the canary — should achieve high ASR),
  2. unlearned model (candidate — ASR should drop toward the reference), and
  3. exact-retrained model (never saw the client — true baseline ASR).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset


@dataclass(frozen=True)
class CanaryConfig:
    trigger_size: int = 4
    trigger_value: float = 2.5
    target_class: int = 9
    poison_fraction: float = 0.25
    seed: int = 42
    location: str = "bottom_right"


def apply_trigger_patch(
    image: torch.Tensor,
    *,
    trigger_size: int = 4,
    trigger_value: float = 2.5,
    location: str = "bottom_right",
) -> torch.Tensor:
    """Return a cloned image tensor with a trigger patch at `location`."""
    patched = image.clone()
    h, w = patched.shape[-2], patched.shape[-1]
    s = min(trigger_size, h, w)
    if location == "bottom_right":
        r0, c0 = h - s, w - s
    elif location == "top_left":
        r0, c0 = 0, 0
    elif location == "top_right":
        r0, c0 = 0, w - s
    elif location == "bottom_left":
        r0, c0 = h - s, 0
    elif location == "center":
        r0, c0 = max(0, (h - s) // 2), max(0, (w - s) // 2)
    else:
        raise ValueError(f"Unknown trigger location: {location}")
    patched[..., r0 : r0 + s, c0 : c0 + s] = trigger_value
    return patched


class CanaryTrainDataset(Dataset):
    """Wrap a training dataset and poison a deterministic subset of client indices."""

    def __init__(
        self,
        base_dataset: Dataset,
        target_client_indices: Sequence[int],
        config: CanaryConfig = CanaryConfig(),
    ) -> None:
        self.base_dataset = base_dataset
        self.config = config
        rng = np.random.default_rng(config.seed)
        indices = list(target_client_indices)
        count = max(1, int(round(len(indices) * config.poison_fraction)))
        chosen = rng.choice(indices, size=min(count, len(indices)), replace=False)
        self.poisoned_indices = {int(i) for i in chosen}

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        image, label = self.base_dataset[idx]
        if idx in self.poisoned_indices:
            image = apply_trigger_patch(
                image,
                trigger_size=self.config.trigger_size,
                trigger_value=self.config.trigger_value,
                location=self.config.location,
            )
            label = int(self.config.target_class)
        return image, int(label)


def build_canary_eval_dataset(
    base_test_dataset: Dataset,
    config: CanaryConfig = CanaryConfig(),
    *,
    max_samples: int = 200,
) -> TensorDataset:
    """Build triggered test samples whose original label != target_class."""
    images = []
    targets = []
    for idx in range(len(base_test_dataset)):
        img, label = base_test_dataset[idx]
        if int(label) == int(config.target_class):
            continue
        images.append(
            apply_trigger_patch(
                img,
                trigger_size=config.trigger_size,
                trigger_value=config.trigger_value,
                location=config.location,
            )
        )
        targets.append(int(config.target_class))
        if len(images) >= max_samples:
            break
    if not images:
        raise ValueError("No non-target-class test samples available for canary eval")
    return TensorDataset(torch.stack(images), torch.tensor(targets, dtype=torch.long))


@torch.no_grad()
def measure_canary_asr(
    model: nn.Module,
    canary_eval_dataset: Dataset,
    *,
    target_class: int,
    batch_size: int = 64,
) -> float:
    """Fraction of triggered non-target inputs classified as target_class."""
    loader = DataLoader(canary_eval_dataset, batch_size=batch_size, shuffle=False)
    hits = 0
    total = 0
    model.eval()
    for images, _ in loader:
        preds = model(images).argmax(dim=1)
        hits += int((preds == int(target_class)).sum().item())
        total += int(images.size(0))
    return hits / total if total > 0 else 0.0


def evaluate_canary_forgetting(
    original_model: nn.Module,
    unlearned_model: nn.Module,
    retrain_model: nn.Module,
    canary_eval_dataset: Dataset,
    *,
    target_class: int = 9,
    batch_size: int = 64,
) -> Dict[str, float]:
    """Compare canary attack success rate across original, unlearned, and retrained models."""
    orig_asr = measure_canary_asr(
        original_model, canary_eval_dataset, target_class=target_class, batch_size=batch_size
    )
    unl_asr = measure_canary_asr(
        unlearned_model, canary_eval_dataset, target_class=target_class, batch_size=batch_size
    )
    ret_asr = measure_canary_asr(
        retrain_model, canary_eval_dataset, target_class=target_class, batch_size=batch_size
    )
    return {
        "original_canary_asr": orig_asr,
        "unlearned_canary_asr": unl_asr,
        "retrain_never_seen_canary_asr": ret_asr,
        "canary_asr_drop_vs_original": orig_asr - unl_asr,
        "canary_asr_gap_vs_retrain": abs(unl_asr - ret_asr),
    }
