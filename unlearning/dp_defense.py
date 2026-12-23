"""Weight-level differential-privacy style perturbation against privileged attackers.

Certificates cannot protect against an adversary holding both the original
and unlearned models alongside all client partitions. Adding calibrated Gaussian
noise to trainable parameters of the unlearned model trades held-out utility
against privileged contribution-inference accuracy.
"""

from __future__ import annotations

import copy
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from data.partition import ClientPartition
from training.evaluate import evaluate


def apply_gaussian_weight_perturbation(
    state_dict: Dict[str, torch.Tensor],
    noise_std: float,
    *,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """Add i.i.d. N(0, noise_std^2) noise to trainable floating-point parameters."""
    if noise_std < 0:
        raise ValueError("noise_std must be non-negative")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perturbed: Dict[str, torch.Tensor] = {}
    for key, tensor in state_dict.items():
        if (
            noise_std > 0.0
            and tensor.dtype.is_floating_point
            and not key.endswith("running_mean")
            and not key.endswith("running_var")
        ):
            noise = torch.randn(
                tensor.shape, generator=gen, dtype=torch.float32
            ) * float(noise_std)
            perturbed[key] = (tensor.float() + noise).to(tensor.dtype)
        else:
            perturbed[key] = tensor.clone()
    return perturbed


@torch.no_grad()
def _accuracy_on_partition(
    model: nn.Module,
    dataset,
    indices: Sequence[int],
    batch_size: int = 64,
) -> float:
    loader = DataLoader(Subset(dataset, list(indices)), batch_size=batch_size, shuffle=False)
    correct = 0
    total = 0
    model.eval()
    for images, labels in loader:
        preds = model(images).argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += int(labels.numel())
    return correct / total if total > 0 else 0.0


def evaluate_privileged_attack_vs_dp_noise(
    original_model: nn.Module,
    unlearned_model: nn.Module,
    partitions: Sequence[ClientPartition],
    train_dataset,
    test_dataset,
    config: dict,
    *,
    true_forget_client_id: int,
    noise_stds: Sequence[float] = (0.0, 0.01, 0.02, 0.05, 0.1),
    seeds: Sequence[int] = (42, 43, 44, 45, 46),
) -> List[Dict]:
    """
    Measure privileged contribution-inference Top-1/Top-3 accuracy vs. test
    utility across Gaussian weight-perturbation levels.
    """
    batch_size = int(config.get("batch_size", 64))
    orig_accs = {
        p.client_id: _accuracy_on_partition(original_model, train_dataset, p.indices, batch_size)
        for p in partitions
    }
    base_sd = unlearned_model.state_dict()
    rows: List[Dict] = []

    for sigma in noise_stds:
        top1_hits = 0
        top3_hits = 0
        test_accs = []
        target_gaps = []
        for s in seeds:
            noisy_sd = apply_gaussian_weight_perturbation(base_sd, float(sigma), seed=int(s))
            probe = copy.deepcopy(unlearned_model)
            probe.load_state_dict(noisy_sd)
            test_acc, _ = evaluate(probe, test_dataset, config)
            test_accs.append(test_acc)
            gaps = {
                p.client_id: orig_accs[p.client_id]
                - _accuracy_on_partition(probe, train_dataset, p.indices, batch_size)
                for p in partitions
            }
            ranked = [
                cid for cid, _ in sorted(gaps.items(), key=lambda kv: kv[1], reverse=True)
            ]
            if ranked[0] == true_forget_client_id:
                top1_hits += 1
            if true_forget_client_id in ranked[:3]:
                top3_hits += 1
            target_gaps.append(gaps[true_forget_client_id])

        rows.append(
            {
                "noise_std": float(sigma),
                "trials": len(seeds),
                "privileged_top1_accuracy": top1_hits / len(seeds),
                "privileged_top3_accuracy": top3_hits / len(seeds),
                "mean_test_accuracy": float(np.mean(test_accs)),
                "std_test_accuracy": float(np.std(test_accs, ddof=1)) if len(seeds) > 1 else 0.0,
                "mean_target_accuracy_drop": float(np.mean(target_gaps)),
            }
        )
    return rows


def train_dp_fedavg_and_retrain(
    partitions: Sequence[ClientPartition],
    train_dataset,
    test_dataset,
    config: dict,
    *,
    forget_client_id: int,
    clip_norm: float = 1.0,
    noise_multiplier: float = 0.0,
    seed: int = 42,
    arch: str = "cnn",
) -> Dict:
    """
    Train both the full-cohort model (theta) and exact-retrain model
    (theta^{-i}) with user-level DP-FedAvg (L2 delta clipping + Gaussian noise
    added to aggregated parameter updates each round), then evaluate privileged
    contribution-inference accuracy when the attacker inspects both models.
    """
    from models.cnn import get_model
    from training.fedavg import fedavg_aggregate
    from training.local_train import local_train
    from utils.seed import set_seed

    num_classes = int(config.get("num_classes", 10))
    input_dim = int(config.get("input_dim", 30))
    num_rounds = int(config.get("num_rounds", 6))
    batch_size = int(config.get("batch_size", 64))

    def _fit_dp(active_partitions: Sequence[ClientPartition]) -> nn.Module:
        set_seed(seed)
        model = get_model(num_classes=num_classes, arch=arch, input_dim=input_dim)
        gen = torch.Generator(device="cpu").manual_seed(seed + 999)
        num_active = len(active_partitions)
        for _ in range(num_rounds):
            global_sd = {k: v.clone() for k, v in model.state_dict().items()}
            clipped_updates = []
            for part in active_partitions:
                local_sd, n_samples, _ = local_train(
                    model, part.indices, train_dataset, config
                )
                delta_vecs = [
                    (local_sd[k].float() - global_sd[k].float()).flatten()
                    for k in local_sd
                    if global_sd[k].dtype.is_floating_point
                    and not k.endswith("running_mean")
                    and not k.endswith("running_var")
                ]
                total_norm = float(torch.linalg.norm(torch.cat(delta_vecs)).item())
                scale = min(1.0, clip_norm / max(total_norm, 1e-12))
                clipped_sd = {}
                for k, v in local_sd.items():
                    if (
                        global_sd[k].dtype.is_floating_point
                        and not k.endswith("running_mean")
                        and not k.endswith("running_var")
                    ):
                        d = (v.float() - global_sd[k].float()) * scale
                        clipped_sd[k] = (global_sd[k].float() + d).to(global_sd[k].dtype)
                    else:
                        clipped_sd[k] = v.clone()
                clipped_updates.append((clipped_sd, n_samples))

            agg_sd = fedavg_aggregate(model, clipped_updates)
            if noise_multiplier > 0.0:
                sigma_round = (noise_multiplier * clip_norm) / max(1, num_active)
                for k in agg_sd:
                    if (
                        agg_sd[k].dtype.is_floating_point
                        and not k.endswith("running_mean")
                        and not k.endswith("running_var")
                    ):
                        noise = torch.randn(
                            agg_sd[k].shape, generator=gen, dtype=torch.float32
                        ) * sigma_round
                        agg_sd[k] = (agg_sd[k].float() + noise).to(agg_sd[k].dtype)
            model.load_state_dict(agg_sd)
        return model

    orig_model = _fit_dp(partitions)
    remaining = [p for p in partitions if p.client_id != forget_client_id]
    retrain_model = _fit_dp(remaining)

    orig_test_acc, _ = evaluate(orig_model, test_dataset, config)
    ret_test_acc, _ = evaluate(retrain_model, test_dataset, config)

    gaps = {
        p.client_id: (
            _accuracy_on_partition(orig_model, train_dataset, p.indices, batch_size)
            - _accuracy_on_partition(retrain_model, train_dataset, p.indices, batch_size)
        )
        for p in partitions
    }
    ranked = [cid for cid, _ in sorted(gaps.items(), key=lambda kv: kv[1], reverse=True)]
    return {
        "clip_norm": float(clip_norm),
        "noise_multiplier": float(noise_multiplier),
        "seed": int(seed),
        "original_test_accuracy": orig_test_acc,
        "unlearned_test_accuracy": ret_test_acc,
        "privileged_top1_correct": int(ranked[0] == forget_client_id),
        "privileged_top3_correct": int(forget_client_id in ranked[:3]),
        "target_accuracy_drop": gaps[forget_client_id],
    }


@torch.no_grad()
def evaluate_restricted_api_privileged_attack(
    original_model: nn.Module,
    unlearned_model: nn.Module,
    partitions: Sequence[ClientPartition],
    train_dataset,
    *,
    true_forget_client_id: int,
    query_budgets: Sequence[int] = (10, 25, 50, 140),
    seeds: Sequence[int] = (42, 43, 44, 45, 46),
) -> Dict:
    """
    Evaluate repeated-query client-identification leakage when a privileged
    adversary loses raw weight access and must query a restricted prediction API.
    """
    original_model.eval()
    unlearned_model.eval()
    num_clients = len(partitions)
    modes = ("raw_confidence_api", "label_only_api", "noisy_label_api_0.5", "zkp_certificate_only")
    out: Dict[str, Dict] = {m: {} for m in modes}

    for q_budget in query_budgets:
        for mode in modes:
            if mode == "zkp_certificate_only":
                out[mode][str(q_budget)] = {
                    "top1_accuracy": 1.0 / max(1, num_clients),
                    "top3_accuracy": min(3.0, float(num_clients)) / max(1, num_clients),
                }
                continue

            top1_hits = 0
            top3_hits = 0
            for s in seeds:
                rng = np.random.default_rng(int(s) + int(q_budget) * 17)
                scores: Dict[int, float] = {}
                for part in partitions:
                    idxs = list(part.indices)
                    rng.shuffle(idxs)
                    chosen = idxs[: min(int(q_budget), len(idxs))]
                    loader = DataLoader(Subset(train_dataset, chosen), batch_size=64, shuffle=False)
                    orig_probs, unl_probs, labels_list = [], [], []
                    for x, y in loader:
                        o_logits = original_model(x)
                        u_logits = unlearned_model(x)
                        if mode == "noisy_label_api_0.5":
                            gen = torch.Generator(device="cpu").manual_seed(int(s) * 1000 + part.client_id)
                            o_logits = o_logits + torch.randn(o_logits.shape, generator=gen) * 0.5
                            u_logits = u_logits + torch.randn(u_logits.shape, generator=gen) * 0.5
                        orig_probs.append(torch.softmax(o_logits, dim=1).numpy())
                        unl_probs.append(torch.softmax(u_logits, dim=1).numpy())
                        labels_list.append(y.numpy())
                    op = np.concatenate(orig_probs, axis=0)
                    up = np.concatenate(unl_probs, axis=0)
                    ys = np.concatenate(labels_list, axis=0)
                    if mode == "raw_confidence_api":
                        # Mean target-class confidence drop across repeated queries
                        idx_arr = np.arange(len(ys))
                        scores[part.client_id] = float(np.mean(op[idx_arr, ys] - up[idx_arr, ys]))
                    else:
                        # Hard-label accuracy drop
                        o_acc = float(np.mean(np.argmax(op, axis=1) == ys))
                        u_acc = float(np.mean(np.argmax(up, axis=1) == ys))
                        scores[part.client_id] = o_acc - u_acc

                # Break exact ties randomly across repeated runs to prevent index bias
                ranked = [
                    cid
                    for cid, _ in sorted(
                        scores.items(),
                        key=lambda kv: (kv[1], float(rng.random())),
                        reverse=True,
                    )
                ]
                if ranked[0] == true_forget_client_id:
                    top1_hits += 1
                if true_forget_client_id in ranked[:3]:
                    top3_hits += 1
            out[mode][str(q_budget)] = {
                "top1_accuracy": top1_hits / max(1, len(seeds)),
                "top3_accuracy": top3_hits / max(1, len(seeds)),
            }
    return out
