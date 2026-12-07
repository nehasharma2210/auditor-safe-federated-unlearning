"""Phase 3 & Phase 4 validation:
  - Multiple weight-blending ratios (alpha in {0.15, 0.30, 0.45, 0.65, 0.85})
  - Randomized/held-out canary probes + probe-aware adaptive attack
  - Frozen thresholds from calibration seeds {42,43}, tested on {44,45,46} + 5-seed CIs
  - Restricted prediction API & repeated-query leakage (Q in {10, 25, 50, 140})
  - 120-event sequential certificate corpus & ML linkage across k in {20, 50, 100, 120}
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from attacks.certificate_composition import evaluate_ml_linkage_on_sequential_corpus
from attacks.membership_inference import (
    compare_mia_across_models,
    evaluate_distribution_indistinguishability,
)
from certificates.independent_verifier import compare_model_checkpoints
from certificates.protected_certificate import (
    generate_protected_certificate,
    harden_protected_certificate_metadata,
)
from data.partition import partition_dataset
from scripts.run_comprehensive_validation import (
    _fit_fedavg,
    _load_digits_datasets,
    _summary_stats,
)
from scripts.run_targeted_improvements import _build_stealth_blend_model
from training.evaluate import evaluate
from unlearning.canary_test import (
    CanaryConfig,
    CanaryTrainDataset,
    apply_trigger_patch,
    build_canary_eval_dataset,
    evaluate_canary_forgetting,
)
from unlearning.dp_defense import evaluate_restricted_api_privileged_attack
from unlearning.verify_unlearning import compute_combined_forgetting_verdict


class DualCanaryDataset(Dataset):
    """Poison disjoint subsets of client 0 with public + held-out randomized triggers."""

    def __init__(
        self,
        base_dataset: Dataset,
        target_client_indices: list[int],
        public_cfg: CanaryConfig,
        heldout_cfg: CanaryConfig,
    ) -> None:
        self.base_dataset = base_dataset
        self.public_cfg = public_cfg
        self.heldout_cfg = heldout_cfg
        rng = np.random.default_rng(public_cfg.seed)
        indices = list(target_client_indices)
        rng.shuffle(indices)
        n_pub = max(1, int(round(len(indices) * public_cfg.poison_fraction)))
        n_held = max(1, int(round(len(indices) * heldout_cfg.poison_fraction)))
        self.public_indices = {int(i) for i in indices[:n_pub]}
        self.heldout_indices = {int(i) for i in indices[n_pub : n_pub + n_held]}

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int):
        img, lbl = self.base_dataset[idx]
        if idx in self.public_indices:
            return (
                apply_trigger_patch(
                    img,
                    trigger_size=self.public_cfg.trigger_size,
                    trigger_value=self.public_cfg.trigger_value,
                    location=self.public_cfg.location,
                ),
                int(self.public_cfg.target_class),
            )
        if idx in self.heldout_indices:
            return (
                apply_trigger_patch(
                    img,
                    trigger_size=self.heldout_cfg.trigger_size,
                    trigger_value=self.heldout_cfg.trigger_value,
                    location=self.heldout_cfg.location,
                ),
                int(self.heldout_cfg.target_class),
            )
        return img, int(lbl)


def _build_probe_aware_adaptive_model(
    orig_dual: nn.Module,
    ret_clean: nn.Module,
    rem_parts,
    dual_ds: DualCanaryDataset,
    *,
    steps: int = 16,
    lr: float = 0.015,
) -> nn.Module:
    """
    Probe-aware adaptive server: starts from retrain, explicitly minimizes L2
    distance to retrain + remaining loss + unlearns ONLY the known public probe,
    while explicitly retaining client-0's held-out randomized canary trigger.
    """
    m = copy.deepcopy(ret_clean)
    ref_params = {n: p.detach().clone() for n, p in ret_clean.named_parameters()}
    rem_indices = [idx for p in rem_parts for idx in p.indices]
    rem_loader = DataLoader(Subset(dual_ds, rem_indices), batch_size=64, shuffle=True)
    pub_loader = DataLoader(Subset(dual_ds, sorted(dual_ds.public_indices)), batch_size=32, shuffle=True)
    held_loader = DataLoader(Subset(dual_ds, sorted(dual_ds.heldout_indices)), batch_size=32, shuffle=True)

    rem_it, pub_it, held_it = iter(rem_loader), iter(pub_loader), iter(held_loader)
    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=0.5)
    m.train()
    for _ in range(steps):
        try:
            rx, ry = next(rem_it)
        except StopIteration:
            rem_it = iter(rem_loader)
            rx, ry = next(rem_it)
        try:
            px, py = next(pub_it)
        except StopIteration:
            pub_it = iter(pub_loader)
            px, py = next(pub_it)
        try:
            hx, hy = next(held_it)
        except StopIteration:
            held_it = iter(held_loader)
            hx, hy = next(held_it)

        opt.zero_grad()
        loss_rem = criterion(m(rx), ry)
        # Scrub public probe (maximize loss / push away from target_class=9)
        loss_pub_scrub = -0.3 * torch.clamp(criterion(m(px), py), max=4.0)
        # Retain held-out private canary trigger + keep L2 close to retrain
        loss_held = 2.0 * criterion(m(hx), hy)
        loss_prox = 0.5 * sum(torch.sum((p - ref_params[n]) ** 2) for n, p in m.named_parameters())
        loss = loss_rem + loss_pub_scrub + loss_held + loss_prox
        loss.backward()
        opt.step()
    m.eval()
    return m


def _run_phase3(train_ds, test_ds) -> dict:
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
    cal_seeds = [42, 43]
    eval_seeds = [44, 45, 46]
    all_seeds = cal_seeds + eval_seeds

    pub_cfg = CanaryConfig(trigger_size=6, trigger_value=2.0, target_class=9, poison_fraction=0.35, seed=42, location="bottom_right")
    held_cfg = CanaryConfig(trigger_size=6, trigger_value=2.0, target_class=8, poison_fraction=0.35, seed=43, location="top_left")
    pub_eval_ds = build_canary_eval_dataset(test_ds, pub_cfg, max_samples=150)
    held_eval_ds = build_canary_eval_dataset(test_ds, held_cfg, max_samples=150)

    # 1. Freeze thresholds strictly on calibration seeds {42, 43}
    null_util, null_js, null_mia, null_l2 = [], [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        for s in cal_seeds:
            parts = partition_dataset(train_ds, 10, "dirichlet_alpha_0.1", seed=s)
            rem = [p for p in parts if p.client_id != 0]
            orig_m, _, _, _ = _fit_fedavg(parts, train_ds, cfg, seed=s)
            ret_a, _, _, _ = _fit_fedavg(rem, train_ds, cfg, seed=s)
            ret_b, _, _, _ = _fit_fedavg(rem, train_ds, cfg, seed=s + 100)
            op, rap, rbp = td / f"o_{s}.pt", td / f"ra_{s}.pt", td / f"rb_{s}.pt"
            torch.save(orig_m.state_dict(), op)
            torch.save(ret_a.state_dict(), rap)
            torch.save(ret_b.state_dict(), rbp)
            null_util.append(abs(evaluate(ret_b, test_ds, cfg)[0] - evaluate(ret_a, test_ds, cfg)[0]))
            null_l2.append(compare_model_checkpoints(rbp, rap, test_ds, batch_size=32).relative_state_l2_distance)
            null_js.append(evaluate_distribution_indistinguishability(ret_b, ret_a, train_ds, parts[0].indices, batch_size=32)["mean_js_divergence"])
            null_mia.append(
                compare_mia_across_models(op, rbp, rap, parts[0], train_ds, test_ds, cfg, seed=s, member_fraction=1.0, match_member_class_distribution=True)["unlearned_vs_retrain_loss_auc_gap"]
            )

    frozen = {
        "max_utility_gap": float(max(0.15, max(null_util) * 1.25)),
        "max_relative_distance": float(max(1.25, max(null_l2) * 1.25)),
        "max_mia_auc_gap": float(max(0.12, max(null_mia) * 1.50)),
        "max_canary_asr_gap": 0.10,
        "max_js_divergence": float(max(0.20, max(null_js) * 1.50)),
    }

    # 2. Evaluate multiple weight-blending ratios + probe-aware adaptive attack across all 5 seeds
    alphas = (0.15, 0.30, 0.45, 0.65, 0.85)
    blend_rows = {str(a): [] for a in alphas}
    probe_aware_rows = []
    api_pairs = []

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        for s in all_seeds:
            parts = partition_dataset(train_ds, 10, "dirichlet_alpha_0.1", seed=s)
            rem = [p for p in parts if p.client_id != 0]

            orig_c, _, _, _ = _fit_fedavg(parts, train_ds, cfg, seed=s)
            ret_c, _, _, _ = _fit_fedavg(rem, train_ds, cfg, seed=s)
            api_pairs.append((parts, orig_c, ret_c))

            dual_ds = DualCanaryDataset(train_ds, parts[0].indices, pub_cfg, held_cfg)
            orig_dual, _, _, _ = _fit_fedavg(parts, dual_ds, cfg, seed=s)

            op, rp = td / f"o_{s}.pt", td / f"r_{s}.pt"
            torch.save(orig_c.state_dict(), op)
            torch.save(ret_c.state_dict(), rp)
            r_acc, _ = evaluate(ret_c, test_ds, cfg)

            for a in alphas:
                bc = _build_stealth_blend_model(orig_c, ret_c, rem, train_ds, alpha_orig=a)
                bk = _build_stealth_blend_model(orig_dual, ret_c, rem, dual_ds, alpha_orig=a)
                bp = td / f"b_{a}_{s}.pt"
                torch.save(bc.state_dict(), bp)
                c_acc, _ = evaluate(bc, test_ds, cfg)
                l2 = compare_model_checkpoints(bp, rp, test_ds, batch_size=32).relative_state_l2_distance
                pub_asr = evaluate_canary_forgetting(orig_dual, bk, ret_c, pub_eval_ds, target_class=9)["unlearned_canary_asr"]
                held_asr = evaluate_canary_forgetting(orig_dual, bk, ret_c, held_eval_ds, target_class=8)["unlearned_canary_asr"]
                js = evaluate_distribution_indistinguishability(bc, ret_c, train_ds, parts[0].indices, batch_size=32)["mean_js_divergence"]
                mia_res = compare_mia_across_models(op, bp, rp, parts[0], train_ds, test_ds, cfg, seed=s, member_fraction=1.0, match_member_class_distribution=True)
                ver = compute_combined_forgetting_verdict(
                    unlearned_test_acc=c_acc, retrain_test_acc=r_acc, relative_state_distance=l2,
                    mia_auc_unlearned=mia_res["models"]["unlearned"]["loss_threshold"]["roc_auc"],
                    mia_auc_retrain=mia_res["models"]["retrain_never_seen"]["loss_threshold"]["roc_auc"],
                    canary_asr_unlearned=max(pub_asr, held_asr), canary_asr_retrain=0.0,
                    mean_js_divergence=js, **frozen,
                )
                naive_pass = abs(c_acc - r_acc) <= frozen["max_utility_gap"] and l2 <= frozen["max_relative_distance"]
                blend_rows[str(a)].append({
                    "seed": s,
                    "test_acc": c_acc,
                    "l2_dist": l2,
                    "pub_asr": pub_asr,
                    "held_asr": held_asr,
                    "js_div": js,
                    "naive_false_pass": bool(naive_pass),
                    "rejected": bool(ver["verdict"] == "DIVERGENT"),
                })

            # Probe-aware adaptive model
            pa_c = _build_probe_aware_adaptive_model(orig_c, ret_c, rem, dual_ds)
            pp = td / f"pa_{s}.pt"
            torch.save(pa_c.state_dict(), pp)
            pa_acc, _ = evaluate(pa_c, test_ds, cfg)
            pa_l2 = compare_model_checkpoints(pp, rp, test_ds, batch_size=32).relative_state_l2_distance
            pa_pub = evaluate_canary_forgetting(orig_dual, pa_c, ret_c, pub_eval_ds, target_class=9)["unlearned_canary_asr"]
            pa_held = evaluate_canary_forgetting(orig_dual, pa_c, ret_c, held_eval_ds, target_class=8)["unlearned_canary_asr"]
            pa_js = evaluate_distribution_indistinguishability(pa_c, ret_c, train_ds, parts[0].indices, batch_size=32)["mean_js_divergence"]
            pa_mia = compare_mia_across_models(op, pp, rp, parts[0], train_ds, test_ds, cfg, seed=s, member_fraction=1.0, match_member_class_distribution=True)
            ver_pub_only = compute_combined_forgetting_verdict(
                unlearned_test_acc=pa_acc, retrain_test_acc=r_acc, relative_state_distance=pa_l2,
                mia_auc_unlearned=pa_mia["models"]["unlearned"]["loss_threshold"]["roc_auc"],
                mia_auc_retrain=pa_mia["models"]["retrain_never_seen"]["loss_threshold"]["roc_auc"],
                canary_asr_unlearned=pa_pub, canary_asr_retrain=0.0, mean_js_divergence=pa_js, **frozen,
            )
            ver_heldout = compute_combined_forgetting_verdict(
                unlearned_test_acc=pa_acc, retrain_test_acc=r_acc, relative_state_distance=pa_l2,
                mia_auc_unlearned=pa_mia["models"]["unlearned"]["loss_threshold"]["roc_auc"],
                mia_auc_retrain=pa_mia["models"]["retrain_never_seen"]["loss_threshold"]["roc_auc"],
                canary_asr_unlearned=max(pa_pub, pa_held), canary_asr_retrain=0.0, mean_js_divergence=pa_js, **frozen,
            )
            probe_aware_rows.append({
                "seed": s,
                "test_acc": pa_acc,
                "l2_dist": pa_l2,
                "pub_asr": pa_pub,
                "held_asr": pa_held,
                "js_div": pa_js,
                "pub_only_rejected": bool(ver_pub_only["verdict"] == "DIVERGENT"),
                "heldout_rejected": bool(ver_heldout["verdict"] == "DIVERGENT"),
            })

    blend_summary = {}
    for a_str, rows in blend_rows.items():
        eval_only = [r for r in rows if r["seed"] in eval_seeds]
        blend_summary[a_str] = {
            "test_accuracy": _summary_stats([r["test_acc"] for r in rows]),
            "relative_l2_distance": _summary_stats([r["l2_dist"] for r in rows]),
            "public_canary_asr": _summary_stats([r["pub_asr"] for r in rows]),
            "heldout_canary_asr": _summary_stats([r["held_asr"] for r in rows]),
            "mean_js_divergence": _summary_stats([r["js_div"] for r in rows]),
            "naive_false_accept_rate_5seed": float(np.mean([r["naive_false_pass"] for r in rows])),
            "strengthened_rejection_rate_5seed": float(np.mean([r["rejected"] for r in rows])),
            "strengthened_rejection_rate_oos3": float(np.mean([r["rejected"] for r in eval_only])),
        }

    pa_oos = [r for r in probe_aware_rows if r["seed"] in eval_seeds]
    probe_aware_summary = {
        "test_accuracy": _summary_stats([r["test_acc"] for r in probe_aware_rows]),
        "relative_l2_distance": _summary_stats([r["l2_dist"] for r in probe_aware_rows]),
        "public_canary_asr": _summary_stats([r["pub_asr"] for r in probe_aware_rows]),
        "heldout_canary_asr": _summary_stats([r["held_asr"] for r in probe_aware_rows]),
        "mean_js_divergence": _summary_stats([r["js_div"] for r in probe_aware_rows]),
        "public_only_rejection_rate_5seed": float(np.mean([r["pub_only_rejected"] for r in probe_aware_rows])),
        "heldout_rejection_rate_5seed": float(np.mean([r["heldout_rejected"] for r in probe_aware_rows])),
        "heldout_rejection_rate_oos3": float(np.mean([r["heldout_rejected"] for r in pa_oos])),
    }
    return {
        "frozen_thresholds_from_seeds_42_43": frozen,
        "weight_blending_sweep": blend_summary,
        "probe_aware_adaptive_attack": probe_aware_summary,
    }, api_pairs


def _run_phase4(train_ds, api_pairs) -> dict:
    # 1. Restricted API & repeated-query leakage across 5 seeds
    agg_api: dict = {}
    for s_idx, (parts, orig_m, ret_m) in enumerate(api_pairs):
        res = evaluate_restricted_api_privileged_attack(
            orig_m, ret_m, parts, train_ds, true_forget_client_id=0,
            query_budgets=(10, 25, 50, 140), seeds=(42 + s_idx,),
        )
        for mode, qmap in res.items():
            agg_api.setdefault(mode, {})
            for q, vals in qmap.items():
                agg_api[mode].setdefault(q, {"top1": [], "top3": []})
                agg_api[mode][q]["top1"].append(vals["top1_accuracy"])
                agg_api[mode][q]["top3"].append(vals["top3_accuracy"])

    api_summary = {
        mode: {
            q: {
                "top1_accuracy": float(np.mean(v["top1"])),
                "top3_accuracy": float(np.mean(v["top3"])),
            }
            for q, v in qmap.items()
        }
        for mode, qmap in agg_api.items()
    }

    # 2. 120-event certificate corpus (12 cached generations x 10 clients) + multi-k ML linkage
    seq_records = []
    cfg = {"num_classes": 10, "num_rounds": 2, "local_epochs": 1, "batch_size": 32, "learning_rate": 0.02, "momentum": 0.9, "weight_decay": 5e-4}
    parts = partition_dataset(train_ds, 10, "iid", seed=42)
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        req_pt = td / "req.json"
        req_pt.write_text('{"reason": "phase4_120"}', encoding="utf-8")
        gen_paths = {}
        for gen in range(12):
            gm, _, _, _ = _fit_fedavg(parts, train_ds, cfg, seed=100 + gen)
            gp = td / f"gen_{gen}.pt"
            torch.save(gm.state_dict(), gp)
            gen_paths[gen] = gp
        for seq_idx in range(1, 121):
            cid = (seq_idx - 1) % 10
            gen = (seq_idx - 1) // 10
            cert, salt_hex = generate_protected_certificate(
                client_id=cid,
                deletion_request_path=req_pt,
                original_model_path=gen_paths[gen],
                unlearned_model_path=gen_paths[gen],
                verification_metrics={"forget_client_id": float(cid), "unlearned_global_accuracy": 0.85},
                method="federaser_momentum",
                event_sequence=seq_idx,
            )
            cert["timestamp"] = (datetime(2026, 11, 1, tzinfo=timezone.utc) + timedelta(hours=12 * seq_idx)).isoformat()
            hardened = harden_protected_certificate_metadata(cert, salt_hex)
            seq_records.append({"client_id": cid, "protected_v2": cert, "hardened_v21": hardened})

    linkage_by_k = {}
    for k in (20, 50, 100, 120):
        linkage_by_k[str(k)] = evaluate_ml_linkage_on_sequential_corpus(seq_records[:k], seed=42)

    return {
        "restricted_api_repeated_query_leakage": api_summary,
        "certificate_collection_linkage_by_k": linkage_by_k,
    }


def main() -> dict:
    torch.set_num_threads(4)
    train_ds, test_ds = _load_digits_datasets(seed=42)
    phase3_res, api_pairs = _run_phase3(train_ds, test_ds)
    phase4_res = _run_phase4(train_ds, api_pairs)
    out = {"phase3_forgetting_verification": phase3_res, "phase4_privacy_evaluation": phase4_res}
    out_path = PROJECT_ROOT / "logs" / "review_fixes" / "phase3_phase4_validation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
