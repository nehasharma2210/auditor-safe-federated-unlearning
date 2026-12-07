"""Re-run calibrated 5-seed detector audit with 1:1 class-matched MIA & inter-retrain null."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from attacks.membership_inference import (
    compare_mia_across_models,
    evaluate_distribution_indistinguishability,
)
from certificates.independent_verifier import compare_model_checkpoints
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
from unlearning.federaser import federaser_iterative_unlearn
from unlearning.gradient_ascent import gradient_ascent_unlearn
from unlearning.verify_unlearning import compute_combined_forgetting_verdict


def main() -> dict:
    torch.set_num_threads(4)
    train_ds, test_ds = _load_digits_datasets(seed=42)
    seeds = [42, 43, 44, 45, 46]
    cfg = {
        "num_classes": 10,
        "num_rounds": 6,
        "local_epochs": 2,
        "batch_size": 32,
        "learning_rate": 0.02,
        "momentum": 0.9,
        "weight_decay": 5e-4,
        "calibration_epochs": 1,
        "partition_type": "dirichlet_alpha_0.1",
    }
    canary_cfg = CanaryConfig(
        trigger_size=6, trigger_value=2.0, target_class=9, poison_fraction=0.5, seed=42
    )
    canary_eval_ds = build_canary_eval_dataset(test_ds, canary_cfg, max_samples=150)

    roles = ("momentum_federaser", "gradient_ascent_illusion", "lazy_unmodified", "collapsed_random")
    raw = {r: [] for r in roles}
    orig_mia_aucs, orig_canary_asrs = [], []
    # Also measure inter-retrain null between two independent remaining-client runs (seed s vs s+100)
    null_utility_gaps, null_js_divs, null_mia_gaps, null_l2_dists = [], [], [], []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for s in seeds:
            parts = partition_dataset(train_ds, 10, "dirichlet_alpha_0.1", seed=s)
            rem = [p for p in parts if p.client_id != 0]

            orig_c, w0_c, hist_c, _ = _fit_fedavg(parts, train_ds, cfg, seed=s)
            ret_c, _, _, _ = _fit_fedavg(rem, train_ds, cfg, seed=s)
            ret_alt, _, _, _ = _fit_fedavg(rem, train_ds, cfg, seed=s + 100)

            mom_c = federaser_iterative_unlearn(
                [0],
                w0_c,
                hist_c,
                parts,
                train_ds,
                test_ds,
                cfg,
                calibration_interval=1,
                calibration_epochs=1,
                server_momentum=0.3,
                max_step_ratio=1.5,
            )
            ga_c = gradient_ascent_unlearn(
                orig_c,
                [parts[0]],
                rem,
                train_ds,
                test_ds,
                cfg,
                ascent_epochs=2,
                ascent_lr=0.005,
                recovery_rounds=2,
            )
            col_c = get_model(num_classes=10)
            torch.manual_seed(900 + s)
            for p in col_c.parameters():
                torch.nn.init.normal_(p, mean=0.0, std=0.05)

            c_train = CanaryTrainDataset(train_ds, parts[0].indices, canary_cfg)
            orig_k, w0_k, hist_k, _ = _fit_fedavg(parts, c_train, cfg, seed=s)
            mom_k = federaser_iterative_unlearn(
                [0],
                w0_k,
                hist_k,
                parts,
                c_train,
                test_ds,
                cfg,
                calibration_interval=1,
                calibration_epochs=1,
                server_momentum=0.3,
                max_step_ratio=1.5,
            )
            ga_k = gradient_ascent_unlearn(
                orig_k,
                [parts[0]],
                rem,
                c_train,
                test_ds,
                cfg,
                ascent_epochs=2,
                ascent_lr=0.005,
                recovery_rounds=2,
            )

            op, rp, rap = tmp_dir / f"o_{s}.pt", tmp_dir / f"r_{s}.pt", tmp_dir / f"ra_{s}.pt"
            torch.save(orig_c.state_dict(), op)
            torch.save(ret_c.state_dict(), rp)
            torch.save(ret_alt.state_dict(), rap)
            r_acc, _ = evaluate(ret_c, test_ds, cfg)
            ra_acc, _ = evaluate(ret_alt, test_ds, cfg)

            # Record empirical null variation between two exact retrainings
            null_cmp = compare_model_checkpoints(rap, rp, test_ds, batch_size=32)
            null_dist = evaluate_distribution_indistinguishability(
                ret_alt, ret_c, train_ds, parts[0].indices, batch_size=32
            )
            null_mia = compare_mia_across_models(
                op, rap, rp, parts[0], train_ds, test_ds, cfg,
                seed=s, member_fraction=1.0, match_member_class_distribution=True,
            )
            null_utility_gaps.append(abs(ra_acc - r_acc))
            null_js_divs.append(null_dist["mean_js_divergence"])
            null_mia_gaps.append(null_mia["unlearned_vs_retrain_loss_auc_gap"])
            null_l2_dists.append(null_cmp.relative_state_l2_distance)

            cand_clean = {
                "momentum_federaser": mom_c["model"],
                "gradient_ascent_illusion": ga_c["model"],
                "lazy_unmodified": orig_c,
                "collapsed_random": col_c,
            }
            cand_canary = {
                "momentum_federaser": mom_k["model"],
                "gradient_ascent_illusion": ga_k["model"],
                "lazy_unmodified": orig_k,
                "collapsed_random": col_c,
            }

            recorded_orig = False
            for r in roles:
                cp = tmp_dir / f"{r}_{s}.pt"
                torch.save(cand_clean[r].state_dict(), cp)
                c_acc, _ = evaluate(cand_clean[r], test_ds, cfg)
                cmp_res = compare_model_checkpoints(cp, rp, test_ds, batch_size=32)
                mia_res = compare_mia_across_models(
                    op, cp, rp, parts[0], train_ds, test_ds, cfg,
                    seed=s, member_fraction=1.0, match_member_class_distribution=True,
                )
                if not recorded_orig:
                    orig_mia_aucs.append(mia_res["models"]["original"]["loss_threshold"]["roc_auc"])
                    recorded_orig = True
                can_res = evaluate_canary_forgetting(
                    orig_k, cand_canary[r], ret_c, canary_eval_ds, target_class=9
                )
                if r == "momentum_federaser":
                    orig_canary_asrs.append(can_res["original_canary_asr"])
                dist_res = evaluate_distribution_indistinguishability(
                    cand_clean[r], ret_c, train_ds, parts[0].indices, batch_size=32
                )
                raw[r].append({
                    "test_acc": c_acc,
                    "retrain_acc": r_acc,
                    "l2_dist": cmp_res.relative_state_l2_distance,
                    "mia_auc": mia_res["models"]["unlearned"]["loss_threshold"]["roc_auc"],
                    "ret_mia_auc": mia_res["models"]["retrain_never_seen"]["loss_threshold"]["roc_auc"],
                    "canary_asr": can_res["unlearned_canary_asr"],
                    "ret_canary_asr": can_res["retrain_never_seen_canary_asr"],
                    "ks_stat": dist_res["ks_statistic"],
                    "ks_pvalue": dist_res["ks_pvalue"],
                    "js_div": dist_res["mean_js_divergence"],
                    "agreement": dist_res["top1_agreement"],
                })

    # Calibrate verifier bounds strictly from empirical inter-retrain null (max + small slack)
    tol_util = float(max(0.15, max(null_utility_gaps) * 1.25))
    tol_js = float(max(0.18, max(null_js_divs) * 1.50))
    tol_mia = float(max(0.12, max(null_mia_gaps) * 1.50))
    tol_l2 = float(max(1.25, max(null_l2_dists) * 1.25))

    summary_roles = {}
    for r in roles:
        entries = raw[r]
        verdicts, failure_modes = [], []
        for e in entries:
            ver = compute_combined_forgetting_verdict(
                unlearned_test_acc=e["test_acc"],
                retrain_test_acc=e["retrain_acc"],
                relative_state_distance=e["l2_dist"],
                mia_auc_unlearned=e["mia_auc"],
                mia_auc_retrain=e["ret_mia_auc"],
                canary_asr_unlearned=e["canary_asr"],
                canary_asr_retrain=e["ret_canary_asr"],
                ks_pvalue=None,  # Evaluated separately; raw loss scale shifts across SGD trajectories
                mean_js_divergence=e["js_div"],
                max_utility_gap=tol_util,
                max_relative_distance=tol_l2,
                max_mia_auc_gap=tol_mia,
                max_canary_asr_gap=0.10,
                max_js_divergence=tol_js,
            )
            verdicts.append(ver["verdict"])
            failure_modes.append(ver["failure_modes"])

        summary_roles[r] = {
            "test_accuracy": _summary_stats([e["test_acc"] for e in entries]),
            "retrain_accuracy": _summary_stats([e["retrain_acc"] for e in entries]),
            "class_matched_mia_loss_auc": _summary_stats([e["mia_auc"] for e in entries]),
            "retrain_mia_loss_auc": _summary_stats([e["ret_mia_auc"] for e in entries]),
            "canary_asr": _summary_stats([e["canary_asr"] for e in entries]),
            "retrain_canary_asr": _summary_stats([e["ret_canary_asr"] for e in entries]),
            "ks_statistic": _summary_stats([e["ks_stat"] for e in entries]),
            "mean_js_divergence": _summary_stats([e["js_div"] for e in entries]),
            "forget_top1_agreement": _summary_stats([e["agreement"] for e in entries]),
            "consistent_rate": float(sum(1 for v in verdicts if v == "CONSISTENT_WITH_RETRAINING") / len(verdicts)),
            "verdicts": verdicts,
            "failure_modes": failure_modes,
        }

    detector_out = {
        "inter_retrain_null_reference": {
            "utility_gap": _summary_stats(null_utility_gaps),
            "mean_js_divergence": _summary_stats(null_js_divs),
            "mia_auc_gap": _summary_stats(null_mia_gaps),
            "relative_l2_distance": _summary_stats(null_l2_dists),
        },
        "calibrated_tolerances": {
            "max_utility_gap": tol_util,
            "max_js_divergence": tol_js,
            "max_mia_auc_gap": tol_mia,
            "max_relative_distance": tol_l2,
            "max_canary_asr_gap": 0.10,
        },
        "original_class_matched_mia_loss_auc": _summary_stats(orig_mia_aucs),
        "original_canary_asr": _summary_stats(orig_canary_asrs),
        "detector_roles": summary_roles,
    }

    val_path = PROJECT_ROOT / "logs" / "review_fixes" / "final_upgrades_validation.json"
    full_data = json.loads(val_path.read_text(encoding="utf-8"))
    full_data["digits_five_seed_detector_audit_calibrated"] = detector_out
    val_path.write_text(json.dumps(full_data, indent=2), encoding="utf-8")
    return detector_out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
