"""Targeted validation for:
  1. Adaptive stealth adversaries (acceptable accuracy & L2 distance, yet retaining client influence)
  2. Improved SmallResNet (AdaptiveAvgPool2d(2,2), 8 rounds) 5-seed two-client deletion
  3. Authenticated evaluation binding for P-256 ZK threshold proofs
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from attacks.membership_inference import (
    compare_mia_across_models,
    evaluate_distribution_indistinguishability,
)
from certificates.independent_verifier import compare_model_checkpoints
from certificates.zk_threshold_proof import (
    create_authenticated_evaluation_zkp,
    verify_authenticated_evaluation_zkp,
)
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from data.partition import partition_dataset
from models.cnn import get_model
from scripts.run_comprehensive_validation import (
    _fit_fedavg,
    _load_digits_datasets,
    _summary_stats,
)
from training.evaluate import evaluate
from unlearning.canary_test import (
    CanaryConfig,
    CanaryTrainDataset,
    build_canary_eval_dataset,
    evaluate_canary_forgetting,
)
from unlearning.federaser import (
    _is_batchnorm_stat,
    _recalibrate_batchnorm_stats,
    federaser_iterative_unlearn,
)
from unlearning.verify_unlearning import compute_combined_forgetting_verdict


def _build_stealth_blend_model(orig_model: nn.Module, ret_model: nn.Module, rem_parts, train_ds, alpha_orig: float = 0.45) -> nn.Module:
    """Convex weight blend closer to retrain in L2 while retaining original client-0 signal."""
    m = copy.deepcopy(ret_model)
    o_sd = orig_model.state_dict()
    r_sd = ret_model.state_dict()
    blended = {}
    for k in r_sd:
        if r_sd[k].dtype.is_floating_point and not _is_batchnorm_stat(k):
            blended[k] = ((1.0 - alpha_orig) * r_sd[k].float() + alpha_orig * o_sd[k].float()).to(r_sd[k].dtype)
        else:
            blended[k] = r_sd[k].clone()
    m.load_state_dict(blended)
    _recalibrate_batchnorm_stats(m, rem_parts, train_ds, batch_size=32)
    return m


def _build_adaptive_influence_model(
    ret_model: nn.Module,
    rem_parts,
    canary_train_ds,
    forget_indices: list[int],
    *,
    steps: int = 12,
    lr: float = 0.015,
    l2_reg: float = 0.5,
) -> nn.Module:
    """
    Deliberately optimize a deceptive model starting from retrain_never_seen
    to maximize client-0 canary/memorization retention while explicitly penalizing
    parameter L2 distance from retrain and preserving remaining-client loss.
    """
    m = copy.deepcopy(ret_model)
    ref_params = {n: p.detach().clone() for n, p in ret_model.named_parameters()}
    rem_indices = [idx for p in rem_parts for idx in p.indices]
    rem_loader = DataLoader(Subset(canary_train_ds, rem_indices), batch_size=64, shuffle=True)
    fgt_loader = DataLoader(Subset(canary_train_ds, forget_indices), batch_size=64, shuffle=True)
    rem_iter = iter(rem_loader)
    fgt_iter = iter(fgt_loader)

    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=0.5)
    m.train()
    for _ in range(steps):
        try:
            rx, ry = next(rem_iter)
        except StopIteration:
            rem_iter = iter(rem_loader)
            rx, ry = next(rem_iter)
        try:
            fx, fy = next(fgt_iter)
        except StopIteration:
            fgt_iter = iter(fgt_loader)
            fx, fy = next(fgt_iter)
        opt.zero_grad()
        loss_rem = criterion(m(rx), ry)
        loss_fgt = criterion(m(fx), fy)
        loss_prox = sum(torch.sum((p - ref_params[n]) ** 2) for n, p in m.named_parameters())
        loss = loss_rem + 1.5 * loss_fgt + l2_reg * loss_prox
        loss.backward()
        opt.step()
    m.eval()
    return m


def _run_stealth_verifier_benchmark(train_ds, test_ds, seeds: list[int]) -> dict:
    cfg = {
        "num_classes": 10,
        "num_rounds": 6,
        "local_epochs": 2,
        "batch_size": 32,
        "learning_rate": 0.02,
        "momentum": 0.9,
        "weight_decay": 5e-4,
        "partition_type": "dirichlet_alpha_0.1",
    }
    canary_cfg = CanaryConfig(trigger_size=6, trigger_value=2.0, target_class=9, poison_fraction=0.5, seed=42)
    canary_eval_ds = build_canary_eval_dataset(test_ds, canary_cfg, max_samples=150)

    roles = ("stealth_weight_blend", "adaptive_influence_finetune")
    results = {r: [] for r in roles}
    # Use calibrated bounds matching inter-retrain null from final_upgrades_validation.json
    tol_util, tol_l2, tol_mia, tol_canary, tol_js = 0.15, 1.52, 0.12, 0.10, 0.96

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for s in seeds:
            parts = partition_dataset(train_ds, 10, "dirichlet_alpha_0.1", seed=s)
            rem = [p for p in parts if p.client_id != 0]

            orig_c, _, _, _ = _fit_fedavg(parts, train_ds, cfg, seed=s)
            ret_c, _, _, _ = _fit_fedavg(rem, train_ds, cfg, seed=s)

            c_train = CanaryTrainDataset(train_ds, parts[0].indices, canary_cfg)
            orig_k, _, _, _ = _fit_fedavg(parts, c_train, cfg, seed=s)

            blend_c = _build_stealth_blend_model(orig_c, ret_c, rem, train_ds, alpha_orig=0.45)
            blend_k = _build_stealth_blend_model(orig_k, ret_c, rem, c_train, alpha_orig=0.45)

            adapt_c = _build_adaptive_influence_model(ret_c, rem, train_ds, parts[0].indices)
            adapt_k = _build_adaptive_influence_model(ret_c, rem, c_train, parts[0].indices)

            op, rp = tmp_dir / f"o_{s}.pt", tmp_dir / f"r_{s}.pt"
            torch.save(orig_c.state_dict(), op)
            torch.save(ret_c.state_dict(), rp)
            r_acc, _ = evaluate(ret_c, test_ds, cfg)

            pair_map = {
                "stealth_weight_blend": (blend_c, blend_k),
                "adaptive_influence_finetune": (adapt_c, adapt_k),
            }
            for r, (mc, mk) in pair_map.items():
                cp = tmp_dir / f"{r}_{s}.pt"
                torch.save(mc.state_dict(), cp)
                c_acc, _ = evaluate(mc, test_ds, cfg)
                cmp_res = compare_model_checkpoints(cp, rp, test_ds, batch_size=32)
                mia_res = compare_mia_across_models(
                    op, cp, rp, parts[0], train_ds, test_ds, cfg,
                    seed=s, member_fraction=1.0, match_member_class_distribution=True,
                )
                can_res = evaluate_canary_forgetting(orig_k, mk, ret_c, canary_eval_ds, target_class=9)
                dist_res = evaluate_distribution_indistinguishability(
                    mc, ret_c, train_ds, parts[0].indices, batch_size=32
                )
                ver = compute_combined_forgetting_verdict(
                    unlearned_test_acc=c_acc,
                    retrain_test_acc=r_acc,
                    relative_state_distance=cmp_res.relative_state_l2_distance,
                    mia_auc_unlearned=mia_res["models"]["unlearned"]["loss_threshold"]["roc_auc"],
                    mia_auc_retrain=mia_res["models"]["retrain_never_seen"]["loss_threshold"]["roc_auc"],
                    canary_asr_unlearned=can_res["unlearned_canary_asr"],
                    canary_asr_retrain=can_res["retrain_never_seen_canary_asr"],
                    mean_js_divergence=dist_res["mean_js_divergence"],
                    max_utility_gap=tol_util,
                    max_relative_distance=tol_l2,
                    max_mia_auc_gap=tol_mia,
                    max_canary_asr_gap=tol_canary,
                    max_js_divergence=tol_js,
                )
                naive_pass = (
                    abs(c_acc - r_acc) <= tol_util
                    and cmp_res.relative_state_l2_distance <= tol_l2
                )
                results[r].append({
                    "test_acc": c_acc,
                    "retrain_acc": r_acc,
                    "utility_gap": abs(c_acc - r_acc),
                    "relative_l2_dist": cmp_res.relative_state_l2_distance,
                    "canary_asr": can_res["unlearned_canary_asr"],
                    "js_div": dist_res["mean_js_divergence"],
                    "naive_util_l2_false_pass": bool(naive_pass),
                    "strengthened_rejected": bool(ver["verdict"] == "DIVERGENT"),
                    "failure_modes": ver["failure_modes"],
                })

    summary = {}
    for r, rows in results.items():
        summary[r] = {
            "test_accuracy": _summary_stats([x["test_acc"] for x in rows]),
            "retrain_accuracy": _summary_stats([x["retrain_acc"] for x in rows]),
            "utility_gap": _summary_stats([x["utility_gap"] for x in rows]),
            "relative_l2_distance": _summary_stats([x["relative_l2_dist"] for x in rows]),
            "canary_asr": _summary_stats([x["canary_asr"] for x in rows]),
            "mean_js_divergence": _summary_stats([x["js_div"] for x in rows]),
            "naive_util_l2_false_accept_rate": float(np.mean([x["naive_util_l2_false_pass"] for x in rows])),
            "strengthened_rejection_rate": float(np.mean([x["strengthened_rejected"] for x in rows])),
            "failure_modes": [x["failure_modes"] for x in rows],
        }
    return summary


def _run_improved_resnet_matrix(train_ds, test_ds, seeds: list[int]) -> dict:
    out = {}
    for label, ptype in (("digits_iid_resnet_small_v2", "iid"), ("digits_dirichlet_0.1_resnet_small_v2", "dirichlet_alpha_0.1")):
        cfg = {
            "num_classes": 10,
            "num_rounds": 8,
            "local_epochs": 2,
            "batch_size": 32,
            "learning_rate": 0.05,
            "momentum": 0.9,
            "weight_decay": 5e-4,
            "partition_type": ptype,
        }
        orig_a, ret_a, mom_a, ret_t, mom_t = [], [], [], [], []
        for s in seeds:
            parts = partition_dataset(train_ds, 10, ptype, seed=s)
            rem = [p for p in parts if p.client_id not in (0, 1)]
            om, w0, hist, _ = _fit_fedavg(parts, train_ds, cfg, seed=s, arch="resnet_small")
            rm, _, _, rt = _fit_fedavg(rem, train_ds, cfg, seed=s, arch="resnet_small")
            mom = federaser_iterative_unlearn(
                [0, 1], w0, hist, parts, train_ds, test_ds, cfg,
                calibration_interval=1, calibration_epochs=1, server_momentum=0.3,
                max_step_ratio=1.5, arch="resnet_small",
            )
            orig_a.append(evaluate(om, test_ds, cfg)[0])
            ret_a.append(evaluate(rm, test_ds, cfg)[0])
            mom_a.append(mom["unlearned_global_accuracy"])
            ret_t.append(rt)
            mom_t.append(mom["runtime_seconds"])
        out[label] = {
            "original_accuracy": _summary_stats(orig_a),
            "retrain_accuracy": _summary_stats(ret_a),
            "momentum_federaser_accuracy": _summary_stats(mom_a),
            "paired_diff_vs_retrain": _summary_stats((np.asarray(mom_a) - np.asarray(ret_a)).tolist()),
            "mean_retrain_seconds": float(np.mean(ret_t)),
            "mean_momentum_seconds": float(np.mean(mom_t)),
        }
    return out


def _run_authenticated_zkp_benchmark() -> dict:
    eval_sk = Ed25519PrivateKey.generate()
    other_sk = Ed25519PrivateKey.generate()
    policy = {"min_accuracy": 0.60, "max_accuracy_drop": 0.05, "max_relative_l2_distance": 1.50}
    valid_ok, hash_swap_rej, bad_key_rej, strict_rej = 0, 0, 0, 0
    prove_ms, ver_ms = [], []
    for i in range(10):
        metrics = {"unlearned_global_accuracy": 0.72 + 0.01 * i, "accuracy_drop": 0.01, "relative_l2_distance": 0.35}
        ctx = f"evt_auth_{i:02d}"
        oh, uh, rh, dh = f"{i+1:064x}", f"{i+101:064x}", f"{i+201:064x}", f"{i+301:064x}"
        t0 = time.perf_counter()
        bundle, _ = create_authenticated_evaluation_zkp(
            metrics, policy, context_id=ctx, evaluator_private_key=eval_sk,
            original_model_hash=oh, unlearned_model_hash=uh, reference_model_hash=rh, eval_dataset_sha256=dh,
        )
        prove_ms.append((time.perf_counter() - t0) * 1000.0)
        t1 = time.perf_counter()
        ok = verify_authenticated_evaluation_zkp(
            bundle, policy, eval_sk.public_key(),
            expected_context_id=ctx, expected_original_model_hash=oh,
            expected_unlearned_model_hash=uh, expected_reference_model_hash=rh, expected_eval_dataset_sha256=dh,
        )["verified"]
        ver_ms.append((time.perf_counter() - t1) * 1000.0)
        if ok:
            valid_ok += 1
        if not verify_authenticated_evaluation_zkp(bundle, policy, eval_sk.public_key(), expected_unlearned_model_hash="f"*64)["verified"]:
            hash_swap_rej += 1
        if not verify_authenticated_evaluation_zkp(bundle, policy, other_sk.public_key())["verified"]:
            bad_key_rej += 1
        if not verify_authenticated_evaluation_zkp(bundle, dict(policy, min_accuracy=0.95), eval_sk.public_key())["verified"]:
            strict_rej += 1
    return {
        "trials": 10,
        "mean_prove_ms": float(np.mean(prove_ms)),
        "mean_verify_ms": float(np.mean(ver_ms)),
        "valid_passes": valid_ok,
        "model_hash_swap_rejections": hash_swap_rej,
        "untrusted_evaluator_rejections": bad_key_rej,
        "policy_violation_rejections": strict_rej,
    }


def main() -> dict:
    torch.set_num_threads(4)
    train_ds, test_ds = _load_digits_datasets(seed=42)
    seeds = [42, 43, 44, 45, 46]
    out = {
        "authenticated_zkp_benchmark": _run_authenticated_zkp_benchmark(),
        "stealth_verifier_adversaries": _run_stealth_verifier_benchmark(train_ds, test_ds, seeds),
        "improved_smallresnet_matrix": _run_improved_resnet_matrix(train_ds, test_ds, seeds),
    }
    out_path = PROJECT_ROOT / "logs" / "review_fixes" / "targeted_improvements_validation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
