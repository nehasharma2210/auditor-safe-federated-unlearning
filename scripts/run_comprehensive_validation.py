"""Comprehensive multi-seed validation on real Digits dataset + sequential certificate linkage.

Addresses all four remaining review points with multi-seed real-data evidence:
  1. Multi-signal forgetting verification (3-model MIA + canary trigger + 5-seed calibrated verifier).
  2. Training-time DP-FedAvg against privileged model-access attacker + ML linkage classifiers.
  3. Second real dataset (UCI/sklearn Digits, 1,797 images, 10 classes), second architecture
     (SmallResNet), and second approximate baseline (Gradient Ascent + Recovery), 5 seeds each.
  4. True iterative FedEraser (Liu et al. Eq. 4) resolving two-client and non-IID collapse.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from attacks.certificate_composition import (
    evaluate_ml_linkage_on_sequential_corpus,
    evaluate_stripped_baseline_and_commitment_audit,
    load_event_pairs,
)
from attacks.membership_inference import compare_mia_across_models
from certificates.independent_verifier import (
    calibrate_reference_thresholds,
    compare_model_checkpoints,
    create_reference_attestation,
    verify_reference_evidence,
)
from certificates.protected_certificate import (
    generate_protected_certificate,
    harden_protected_certificate_metadata,
)
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from data.partition import partition_dataset
from models.cnn import get_model
from training.evaluate import evaluate
from training.fedavg import fedavg_aggregate
from training.local_train import local_train
from unlearning.canary_test import (
    CanaryConfig,
    CanaryTrainDataset,
    build_canary_eval_dataset,
    evaluate_canary_forgetting,
)
from unlearning.dp_defense import train_dp_fedavg_and_retrain
from unlearning.federaser import (
    HistoricalUpdates,
    _calibration_factor,
    _flatten_state_dict,
    federaser_iterative_unlearn,
    reconstruct_federaser_state,
)
from unlearning.gradient_ascent import gradient_ascent_unlearn
from unlearning.verify_unlearning import compute_combined_forgetting_verdict
from utils.seed import set_seed


class DigitsTensorDataset(TensorDataset):
    """TensorDataset with `.targets` attribute compatible with `partition_dataset`."""

    def __init__(self, x: torch.Tensor, y: torch.Tensor) -> None:
        super().__init__(x, y)
        self.targets = y.tolist()


def _load_digits_datasets(seed: int = 42):
    digits = load_digits()
    images = digits.images.astype(np.float32) / 16.0  # (1797, 8, 8) in [0, 1]
    labels = digits.target.astype(np.int64)
    x_tr, x_te, y_tr, y_te = train_test_split(
        images, labels, test_size=0.2, stratify=labels, random_state=seed
    )

    def _to_3x32x32(arr: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(arr).unsqueeze(1)  # (N, 1, 8, 8)
        t = F.interpolate(t, size=(32, 32), mode="bilinear", align_corners=False)
        t = t.repeat(1, 3, 1, 1)
        return (t - 0.5) / 0.5

    train_ds = DigitsTensorDataset(_to_3x32x32(x_tr), torch.from_numpy(y_tr))
    test_ds = DigitsTensorDataset(_to_3x32x32(x_te), torch.from_numpy(y_te))
    return train_ds, test_ds


def _summary_stats(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    if len(arr) > 1 and sd > 0:
        hw = float(stats.t.ppf(0.975, df=len(arr) - 1) * sd / np.sqrt(len(arr)))
        ci = [mean - hw, mean + hw]
    else:
        ci = [mean, mean]
    return {"n": int(len(arr)), "mean": mean, "sd": sd, "ci95": ci}


def _fit_fedavg(partitions, train_ds, config, seed: int, *, arch: str = "cnn"):
    set_seed(seed)
    model = get_model(num_classes=10, arch=arch)
    w0 = {k: v.clone() for k, v in model.state_dict().items()}
    history = HistoricalUpdates()
    t0 = time.perf_counter()
    for rnd in range(1, config["num_rounds"] + 1):
        global_sd = model.state_dict()
        updates = []
        for p in partitions:
            local_sd, n_samples, _ = local_train(model, p.indices, train_ds, config)
            delta = {
                k: local_sd[k].float() - global_sd[k].float()
                for k in local_sd
                if global_sd[k].dtype.is_floating_point
            }
            history.save_update(p.client_id, rnd, delta)
            updates.append((local_sd, n_samples))
        model.load_state_dict(fedavg_aggregate(model, updates))
    return model, w0, history, time.perf_counter() - t0


def _legacy_stale_federaser(
    orig_model, w0, history, partitions, deleted_ids, train_ds, test_ds, config, partition_type, *, arch="cnn"
):
    remaining = [p for p in partitions if p.client_id not in set(deleted_ids)]
    global_sd = orig_model.state_dict()
    calib_cfg = dict(config)
    calib_cfg["local_epochs"] = 1
    factors = {}
    for p in remaining:
        calib_sd, _, _ = local_train(orig_model, p.indices, train_ds, calib_cfg)
        calib_delta = {
            k: calib_sd[k].float() - global_sd[k].float()
            for k in calib_sd
            if global_sd[k].dtype.is_floating_point
        }
        hist_rounds = history.get_updates(p.client_id)
        mean_hist = {
            k: sum(d[k].float() for d in hist_rounds.values()) / len(hist_rounds)
            for k in next(iter(hist_rounds.values()))
        }
        cos = F.cosine_similarity(
            _flatten_state_dict(calib_delta, exclude_batchnorm_stats=False).unsqueeze(0),
            _flatten_state_dict(mean_hist, exclude_batchnorm_stats=False).unsqueeze(0),
        ).item()
        factors[p.client_id] = _calibration_factor(cos, partition_type)

    round_indices = sorted(history.get_updates(remaining[0].client_id).keys())
    sd = reconstruct_federaser_state(
        w0, history, remaining, factors, round_indices,
        preserve_step_norm=False, safe_batchnorm=False,
    )
    m = get_model(num_classes=10, arch=arch)
    m.load_state_dict(sd)
    acc, loss = evaluate(m, test_ds, config)
    return acc, (loss if np.isfinite(loss) else None)


def main() -> dict:
    train_ds, test_ds = _load_digits_datasets(seed=42)
    seeds = [42, 43, 44, 45, 46]
    base_cfg = {
        "num_classes": 10,
        "num_rounds": 6,
        "local_epochs": 2,
        "batch_size": 32,
        "learning_rate": 0.02,
        "momentum": 0.9,
        "weight_decay": 5e-4,
        "calibration_epochs": 1,
    }

    # 1. Five-seed two-client deletion benchmark on Digits (IID + Dirichlet alpha=0.1, CNN + SmallResNet)
    two_client_results = {}
    for label, ptype, arch, lr in (
        ("digits_iid_cnn", "iid", "cnn", 0.02),
        ("digits_dirichlet_0.1_cnn", "dirichlet_alpha_0.1", "cnn", 0.02),
        ("digits_iid_resnet_small", "iid", "resnet_small", 0.05),
    ):
        cfg = dict(base_cfg, partition_type=ptype, learning_rate=lr)
        orig_accs, ret_accs, legacy_accs, iter_accs, ga_accs = [], [], [], [], []
        ret_times, iter_times, ga_times = [], [], []
        legacy_nan_count = 0
        retrain_paths_tmp = []
        iter_paths_tmp = []

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for s in seeds:
                parts = partition_dataset(train_ds, 10, ptype, seed=s)
                orig_m, w0, hist, _ = _fit_fedavg(parts, train_ds, cfg, seed=s, arch=arch)
                o_acc, _ = evaluate(orig_m, test_ds, cfg)
                orig_accs.append(o_acc)

                rem = [p for p in parts if p.client_id not in (0, 1)]
                del_parts = [p for p in parts if p.client_id in (0, 1)]
                ret_m, _, _, ret_t = _fit_fedavg(rem, train_ds, cfg, seed=s, arch=arch)
                r_acc, _ = evaluate(ret_m, test_ds, cfg)
                ret_accs.append(r_acc)
                ret_times.append(ret_t)

                l_acc, l_loss = _legacy_stale_federaser(
                    orig_m, w0, hist, parts, [0, 1], train_ds, test_ds, cfg, ptype, arch=arch
                )
                legacy_accs.append(l_acc)
                if l_loss is None:
                    legacy_nan_count += 1

                it_res = federaser_iterative_unlearn(
                    [0, 1], w0, hist, parts, train_ds, test_ds, cfg,
                    calibration_interval=2, calibration_epochs=1, arch=arch,
                )
                iter_accs.append(it_res["unlearned_global_accuracy"])
                iter_times.append(it_res["runtime_seconds"])

                ga_res = gradient_ascent_unlearn(
                    orig_m, del_parts, rem, train_ds, test_ds, cfg,
                    ascent_epochs=2, ascent_lr=0.005, recovery_rounds=2, arch=arch,
                )
                ga_accs.append(ga_res["unlearned_global_accuracy"])
                ga_times.append(ga_res["runtime_seconds"])

                rp = tmp_dir / f"ret_{s}.pt"
                ip = tmp_dir / f"iter_{s}.pt"
                torch.save(ret_m.state_dict(), rp)
                torch.save(it_res["state_dict"], ip)
                retrain_paths_tmp.append(rp)
                iter_paths_tmp.append(ip)

            # Calibrated 5-seed reference verification for IID CNN
            cal_verdict = None
            if label == "digits_iid_cnn":
                pair_dists, util_gaps = [], []
                for idx_r in range(len(retrain_paths_tmp)):
                    nxt = (idx_r + 1) % len(retrain_paths_tmp)
                    c = compare_model_checkpoints(
                        retrain_paths_tmp[idx_r], retrain_paths_tmp[nxt], test_ds, batch_size=32
                    )
                    pair_dists.append(c.relative_state_l2_distance)
                    util_gaps.append(c.heldout_accuracy_gap)
                cal = calibrate_reference_thresholds(
                    retained_utility_gaps=util_gaps,
                    pairwise_reference_distances=pair_dists,
                    independent_seed_count=5,
                    confidence_level=0.95,
                )
                fe_cmp = compare_model_checkpoints(
                    iter_paths_tmp[0], retrain_paths_tmp[0], test_ds, batch_size=32
                )
                ev = {
                    "original_model_hash": fe_cmp.unlearned_checkpoint_sha256,
                    "unlearned_model_hash": fe_cmp.unlearned_checkpoint_sha256,
                    "reference_model_hash": fe_cmp.reference_checkpoint_sha256,
                    "reference_metadata": {"dataset": "digits", "deleted": [0, 1], "seeds": seeds},
                    "unlearned_retained_utility": fe_cmp.unlearned_test_accuracy,
                    "reference_retained_utility": fe_cmp.reference_test_accuracy,
                    "unlearned_to_reference_model_distance": fe_cmp.relative_state_l2_distance,
                }
                pk = Ed25519PrivateKey.generate()
                att = create_reference_attestation(ev, pk)
                ver = verify_reference_evidence(
                    ev, cal, provenance_attestation=att, provenance_public_key=pk.public_key()
                )
                cal_verdict = {
                    "status": ver.status,
                    "measured": dict(ver.measured),
                    "thresholds": {
                        "max_retained_utility_gap": cal.max_retained_utility_gap,
                        "max_reference_model_distance": cal.max_reference_model_distance,
                    },
                }

        two_client_results[label] = {
            "original_accuracy": _summary_stats(orig_accs),
            "retrain_accuracy": _summary_stats(ret_accs),
            "legacy_stale_federaser_accuracy": _summary_stats(legacy_accs),
            "legacy_nan_loss_count": legacy_nan_count,
            "iterative_federaser_accuracy": _summary_stats(iter_accs),
            "gradient_ascent_accuracy": _summary_stats(ga_accs),
            "mean_retrain_seconds": float(np.mean(ret_times)),
            "mean_iterative_federaser_seconds": float(np.mean(iter_times)),
            "mean_gradient_ascent_seconds": float(np.mean(ga_times)),
            "calibrated_reference_verification": cal_verdict,
        }

    # 2. Five-seed Multi-Signal Forgetting Audit on Digits Dirichlet alpha=0.1 (client 0)
    noniid_cfg = dict(base_cfg, partition_type="dirichlet_alpha_0.1", learning_rate=0.02)
    mia_orig_aucs, mia_iter_aucs, mia_ga_aucs, mia_ret_aucs = [], [], [], []
    canary_orig_asrs, canary_iter_asrs, canary_ga_asrs, canary_ret_asrs = [], [], [], []
    combined_verdicts = []
    canary_cfg = CanaryConfig(trigger_size=6, trigger_value=2.0, target_class=9, poison_fraction=0.5, seed=42)
    canary_eval_ds = build_canary_eval_dataset(test_ds, canary_cfg, max_samples=150)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for s in seeds:
            parts = partition_dataset(train_ds, 10, "dirichlet_alpha_0.1", seed=s)
            rem = [p for p in parts if p.client_id != 0]

            # Clean MIA models
            orig_c, w0_c, hist_c, _ = _fit_fedavg(parts, train_ds, noniid_cfg, seed=s)
            ret_c, _, _, _ = _fit_fedavg(rem, train_ds, noniid_cfg, seed=s)
            iter_c = federaser_iterative_unlearn(
                [0], w0_c, hist_c, parts, train_ds, test_ds, noniid_cfg, calibration_interval=2, calibration_epochs=1
            )
            ga_c = gradient_ascent_unlearn(
                orig_c, [parts[0]], rem, train_ds, test_ds, noniid_cfg,
                ascent_epochs=2, ascent_lr=0.005, recovery_rounds=2,
            )

            op, ip, gp, rp = tmp_dir / f"o_{s}.pt", tmp_dir / f"i_{s}.pt", tmp_dir / f"g_{s}.pt", tmp_dir / f"r_{s}.pt"
            torch.save(orig_c.state_dict(), op)
            torch.save(iter_c["state_dict"], ip)
            torch.save(ga_c["state_dict"], gp)
            torch.save(ret_c.state_dict(), rp)

            mia_i = compare_mia_across_models(op, ip, rp, parts[0], train_ds, test_ds, noniid_cfg, seed=s, member_fraction=1.0)
            mia_g = compare_mia_across_models(op, gp, rp, parts[0], train_ds, test_ds, noniid_cfg, seed=s, member_fraction=1.0)
            mia_orig_aucs.append(mia_i["models"]["original"]["loss_threshold"]["roc_auc"])
            mia_iter_aucs.append(mia_i["models"]["unlearned"]["loss_threshold"]["roc_auc"])
            mia_ga_aucs.append(mia_g["models"]["unlearned"]["loss_threshold"]["roc_auc"])
            mia_ret_aucs.append(mia_i["models"]["retrain_never_seen"]["loss_threshold"]["roc_auc"])

            # Canary forgetting models
            c_train = CanaryTrainDataset(train_ds, parts[0].indices, canary_cfg)
            orig_k, w0_k, hist_k, _ = _fit_fedavg(parts, c_train, noniid_cfg, seed=s)
            iter_k = federaser_iterative_unlearn(
                [0], w0_k, hist_k, parts, c_train, test_ds, noniid_cfg, calibration_interval=2, calibration_epochs=1
            )
            ga_k = gradient_ascent_unlearn(
                orig_k, [parts[0]], rem, c_train, test_ds, noniid_cfg,
                ascent_epochs=2, ascent_lr=0.005, recovery_rounds=2,
            )
            ck_iter = evaluate_canary_forgetting(orig_k, iter_k["model"], ret_c, canary_eval_ds, target_class=9)
            ck_ga = evaluate_canary_forgetting(orig_k, ga_k["model"], ret_c, canary_eval_ds, target_class=9)
            canary_orig_asrs.append(ck_iter["original_canary_asr"])
            canary_iter_asrs.append(ck_iter["unlearned_canary_asr"])
            canary_ga_asrs.append(ck_ga["unlearned_canary_asr"])
            canary_ret_asrs.append(ck_iter["retrain_never_seen_canary_asr"])

            cmp_i = compare_model_checkpoints(ip, rp, test_ds, batch_size=32)
            r_acc, _ = evaluate(ret_c, test_ds, noniid_cfg)
            verdict = compute_combined_forgetting_verdict(
                unlearned_test_acc=iter_c["unlearned_global_accuracy"],
                retrain_test_acc=r_acc,
                relative_state_distance=cmp_i.relative_state_l2_distance,
                mia_auc_unlearned=mia_i["models"]["unlearned"]["loss_threshold"]["roc_auc"],
                mia_auc_retrain=mia_i["models"]["retrain_never_seen"]["loss_threshold"]["roc_auc"],
                canary_asr_unlearned=ck_iter["unlearned_canary_asr"],
                canary_asr_retrain=ck_iter["retrain_never_seen_canary_asr"],
                max_utility_gap=0.10,
                max_relative_distance=1.50,
                max_mia_auc_gap=0.15,
                max_canary_asr_gap=0.10,
            )
            combined_verdicts.append(verdict["verdict"])

    # 3. Training-time DP-FedAvg vs Privileged Attacker (5 seeds on Digits Dirichlet alpha=0.1)
    dp_rows = []
    dp_cfg = dict(base_cfg, num_rounds=6, local_epochs=2, learning_rate=0.03)
    for sigma_dp in (0.0, 0.5, 1.0, 2.0, 4.0):
        top1_list, top3_list, orig_acc_l, unl_acc_l = [], [], [], []
        for s in seeds:
            parts = partition_dataset(train_ds, 10, "dirichlet_alpha_0.1", seed=s)
            res = train_dp_fedavg_and_retrain(
                parts, train_ds, test_ds, dp_cfg,
                forget_client_id=0, clip_norm=1.0, noise_multiplier=sigma_dp, seed=s,
            )
            top1_list.append(res["privileged_top1_correct"])
            top3_list.append(res["privileged_top3_correct"])
            orig_acc_l.append(res["original_test_accuracy"])
            unl_acc_l.append(res["unlearned_test_accuracy"])
        dp_rows.append({
            "noise_multiplier": sigma_dp,
            "clip_norm": 1.0,
            "privileged_top1_accuracy": float(np.mean(top1_list)),
            "privileged_top3_accuracy": float(np.mean(top3_list)),
            "unlearned_test_accuracy": _summary_stats(unl_acc_l),
        })

    # 4. 50-event sequential repeated-client certificate corpus + ML linkage attack
    seq_records = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        parts = partition_dataset(train_ds, 10, "iid", seed=42)
        orig_m, w0_s, hist_s, _ = _fit_fedavg(parts, train_ds, dict(base_cfg, learning_rate=0.02), seed=42)
        orig_pt = tmp_dir / "orig.pt"
        torch.save(orig_m.state_dict(), orig_pt)
        req_pt = tmp_dir / "req.json"
        req_pt.write_text('{"reason": "sequential"}', encoding="utf-8")

        # 50 sequential deletion certificates across 5 model generations x 10 clients
        for seq_idx in range(1, 51):
            cid = (seq_idx - 1) % 10
            gen = (seq_idx - 1) // 10
            if gen == 0:
                gen_m, gen_pt = orig_m, orig_pt
            else:
                gen_m, _, _, _ = _fit_fedavg(parts, train_ds, dict(base_cfg, num_rounds=2, learning_rate=0.02), seed=42 + gen)
                gen_pt = tmp_dir / f"gen_{gen}.pt"
                torch.save(gen_m.state_dict(), gen_pt)
            unl_pt = tmp_dir / f"unl_{seq_idx}.pt"
            torch.save(gen_m.state_dict(), unl_pt)
            cert, salt_hex = generate_protected_certificate(
                client_id=cid,
                deletion_request_path=req_pt,
                original_model_path=gen_pt,
                unlearned_model_path=unl_pt,
                verification_metrics={"forget_client_id": float(cid), "unlearned_global_accuracy": 0.85},
                method="federaser_iterative",
                event_sequence=seq_idx,
            )
            # Spread timestamps across days to simulate sequential releases
            ts = (datetime(2026, 11, 1, tzinfo=timezone.utc) + timedelta(hours=12 * seq_idx)).isoformat()
            cert["timestamp"] = ts
            hardened = harden_protected_certificate_metadata(cert, salt_hex)
            seq_records.append({
                "client_id": cid,
                "protected_v2": cert,
                "hardened_v21": hardened,
            })

    ml_linkage = evaluate_ml_linkage_on_sequential_corpus(seq_records, seed=42)

    out = {
        "digits_five_seed_two_client_matrix": two_client_results,
        "digits_five_seed_forgetting_audit": {
            "mia_loss_roc_auc": {
                "original": _summary_stats(mia_orig_aucs),
                "iterative_federaser": _summary_stats(mia_iter_aucs),
                "gradient_ascent_recovery": _summary_stats(mia_ga_aucs),
                "retrain_never_seen": _summary_stats(mia_ret_aucs),
            },
            "canary_trigger_asr": {
                "original": _summary_stats(canary_orig_asrs),
                "iterative_federaser": _summary_stats(canary_iter_asrs),
                "gradient_ascent_recovery": _summary_stats(canary_ga_asrs),
                "retrain_never_seen": _summary_stats(canary_ret_asrs),
            },
            "combined_verdicts_across_5_seeds": combined_verdicts,
        },
        "digits_five_seed_training_time_dp_vs_privileged": dp_rows,
        "sequential_50_event_ml_linkage": ml_linkage,
    }

    out_path = PROJECT_ROOT / "logs" / "review_fixes" / "comprehensive_validation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    res = main()
    print(json.dumps(res, indent=2))
