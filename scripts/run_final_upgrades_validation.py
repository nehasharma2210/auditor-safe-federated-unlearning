"""Focused 5-seed validation for ZKP thresholds, O(1) Merkle registry,
momentum-calibrated non-IID FedEraser, and 4-way statistical forgetting detector.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from attacks.membership_inference import (
    compare_mia_across_models,
    evaluate_distribution_indistinguishability,
)
from certificates.independent_verifier import (
    calibrate_reference_thresholds,
    compare_model_checkpoints,
    create_reference_attestation,
    verify_reference_evidence,
)
from certificates.registry_integrity import (
    append_registry_event,
    create_registry_checkpoint,
    generate_merkle_inclusion_proof,
    verify_merkle_inclusion_proof,
    verify_registry_log,
)
from certificates.zk_threshold_proof import (
    prove_threshold_satisfaction,
    verify_threshold_satisfaction,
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
from unlearning.federaser import federaser_iterative_unlearn
from unlearning.gradient_ascent import gradient_ascent_unlearn
from unlearning.verify_unlearning import compute_combined_forgetting_verdict


def _run_zkp_and_merkle_benchmarks() -> dict:
    # 1. Zero-knowledge threshold proof suite across 10 trials
    policy = {
        "min_accuracy": 0.60,
        "max_accuracy_drop": 0.05,
        "max_relative_l2_distance": 1.50,
    }
    prove_times, verify_times, sizes = [], [], []
    valid_passes = 0
    strict_rejects = 0
    tamper_rejects = 0
    ctx_rejects = 0

    for idx in range(10):
        metrics = {
            "unlearned_global_accuracy": 0.64 + 0.03 * (idx % 5),
            "accuracy_drop": -0.01 + 0.01 * (idx % 4),
            "relative_l2_distance": 0.25 + 0.12 * (idx % 6),
        }
        ctx = f"evt_zkp_{idx:02d}"
        t0 = time.perf_counter()
        bundle, _ = prove_threshold_satisfaction(metrics, policy, context_id=ctx)
        prove_times.append((time.perf_counter() - t0) * 1000.0)
        sizes.append(len(json.dumps(bundle).encode("utf-8")))

        t1 = time.perf_counter()
        ok = verify_threshold_satisfaction(bundle, policy, context_id=ctx)
        verify_times.append((time.perf_counter() - t1) * 1000.0)
        if ok["verified"]:
            valid_passes += 1

        # Violate policy bound (unattainable min_accuracy)
        strict = dict(policy, min_accuracy=0.95)
        if not verify_threshold_satisfaction(bundle, strict, context_id=ctx)["verified"]:
            strict_rejects += 1

        # Tamper first bit challenge
        tampered = json.loads(json.dumps(bundle))
        old_c0 = tampered["proofs"]["min_accuracy"]["bit_proofs"][0]["c0"]
        tampered["proofs"]["min_accuracy"]["bit_proofs"][0]["c0"] = (
            ("0" if old_c0[0] != "0" else "1") + old_c0[1:]
        )
        if not verify_threshold_satisfaction(tampered, policy, context_id=ctx)["verified"]:
            tamper_rejects += 1

        # Cross-certificate replay check
        if not verify_threshold_satisfaction(bundle, policy, context_id="evt_other")["verified"]:
            ctx_rejects += 1

    # 2. Incremental O(1) registry append + Merkle root + O(log n) inclusion up to 1,000 events
    registry_rows = []
    pk = Ed25519PrivateKey.generate()
    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "inc_registry.jsonl"
        digests = []
        t_start = time.perf_counter()
        checkpoints = {1, 100, 500, 1000}
        append_checkpoints = {}
        for seq in range(1, 1001):
            cert = {
                "event_sequence": seq,
                "event_id": f"{seq:032x}",
                "unlearned_metric_commitment": f"{seq:064x}",
            }
            rec = append_registry_event(log_path, cert, pk, incremental=(seq > 1))
            digests.append(rec["certificate_sha256"])
            if seq in checkpoints:
                append_checkpoints[seq] = time.perf_counter() - t_start

        t_ckpt0 = time.perf_counter()
        ckpt = create_registry_checkpoint(log_path, pk)
        seal_sec = time.perf_counter() - t_ckpt0

        t_ver0 = time.perf_counter()
        ver_state = verify_registry_log(log_path, pk.public_key(), checkpoint=ckpt)
        full_verify_sec = time.perf_counter() - t_ver0

        proof = generate_merkle_inclusion_proof(digests, 499)
        t_m0 = time.perf_counter()
        merkle_ok = verify_merkle_inclusion_proof(digests[499], proof, ckpt["merkle_root"])
        merkle_verify_ms = (time.perf_counter() - t_m0) * 1000.0
        merkle_bad_ok = verify_merkle_inclusion_proof(digests[500], proof, ckpt["merkle_root"])

        registry_rows = {
            "incremental_cumulative_append_seconds": append_checkpoints,
            "merkle_seal_1000_seconds": seal_sec,
            "full_log_verify_1000_seconds": full_verify_sec,
            "merkle_proof_steps_at_1000": len(proof),
            "merkle_verify_ms": merkle_verify_ms,
            "merkle_valid_pass": bool(merkle_ok and ver_state["event_count"] == 1000),
            "merkle_tamper_rejected": bool(not merkle_bad_ok),
        }

    return {
        "zkp_threshold_proofs": {
            "trials": 10,
            "mean_prove_ms": float(np.mean(prove_times)),
            "mean_verify_ms": float(np.mean(verify_times)),
            "mean_proof_bytes": float(np.mean(sizes)),
            "valid_passes": valid_passes,
            "strict_policy_rejections": strict_rejects,
            "tampered_proof_rejections": tamper_rejects,
            "wrong_context_rejections": ctx_rejects,
        },
        "incremental_merkle_registry": registry_rows,
    }


def _run_momentum_federaser_matrix(train_ds, test_ds, seeds: list[int]) -> dict:
    base_cfg = {
        "num_classes": 10,
        "num_rounds": 6,
        "local_epochs": 2,
        "batch_size": 32,
        "momentum": 0.9,
        "weight_decay": 5e-4,
    }
    out = {}
    for label, ptype, arch, lr, calib_interval, mom in (
        ("digits_iid_cnn", "iid", "cnn", 0.02, 1, 0.3),
        ("digits_dirichlet_0.1_cnn", "dirichlet_alpha_0.1", "cnn", 0.02, 1, 0.3),
        ("digits_iid_resnet_small", "iid", "resnet_small", 0.05, 1, 0.3),
    ):
        cfg = dict(base_cfg, partition_type=ptype, learning_rate=lr)
        orig_accs, ret_accs, mom_accs = [], [], []
        ret_times, mom_times = [], []
        nan_count = 0
        retrain_paths, mom_paths = [], []

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for s in seeds:
                parts = partition_dataset(train_ds, 10, ptype, seed=s)
                rem = [p for p in parts if p.client_id not in (0, 1)]

                orig_m, w0, hist, _ = _fit_fedavg(parts, train_ds, cfg, seed=s, arch=arch)
                o_acc, _ = evaluate(orig_m, test_ds, cfg)
                orig_accs.append(o_acc)

                ret_m, _, _, ret_t = _fit_fedavg(rem, train_ds, cfg, seed=s, arch=arch)
                r_acc, _ = evaluate(ret_m, test_ds, cfg)
                ret_accs.append(r_acc)
                ret_times.append(ret_t)

                mom_res = federaser_iterative_unlearn(
                    [0, 1],
                    w0,
                    hist,
                    parts,
                    train_ds,
                    test_ds,
                    cfg,
                    calibration_interval=calib_interval,
                    calibration_epochs=1,
                    server_momentum=mom,
                    max_step_ratio=1.5,
                    arch=arch,
                )
                mom_accs.append(mom_res["unlearned_global_accuracy"])
                mom_times.append(mom_res["runtime_seconds"])
                if not np.isfinite(mom_res["unlearned_global_loss"]):
                    nan_count += 1

                rp = tmp_dir / f"ret_{s}.pt"
                mp = tmp_dir / f"mom_{s}.pt"
                torch.save(ret_m.state_dict(), rp)
                torch.save(mom_res["state_dict"], mp)
                retrain_paths.append(rp)
                mom_paths.append(mp)

            cal_ver = None
            if arch == "cnn":
                pair_dists, util_gaps = [], []
                for idx_r in range(len(retrain_paths)):
                    nxt = (idx_r + 1) % len(retrain_paths)
                    c = compare_model_checkpoints(
                        retrain_paths[idx_r], retrain_paths[nxt], test_ds, batch_size=32
                    )
                    pair_dists.append(c.relative_state_l2_distance)
                    util_gaps.append(c.heldout_accuracy_gap)
                cal = calibrate_reference_thresholds(
                    retained_utility_gaps=util_gaps,
                    pairwise_reference_distances=pair_dists,
                    independent_seed_count=5,
                    confidence_level=0.95,
                )
                cmp0 = compare_model_checkpoints(mom_paths[0], retrain_paths[0], test_ds, batch_size=32)
                ev = {
                    "original_model_hash": cmp0.unlearned_checkpoint_sha256,
                    "unlearned_model_hash": cmp0.unlearned_checkpoint_sha256,
                    "reference_model_hash": cmp0.reference_checkpoint_sha256,
                    "reference_metadata": {"dataset": "digits", "regime": label, "seeds": seeds},
                    "unlearned_retained_utility": cmp0.unlearned_test_accuracy,
                    "reference_retained_utility": cmp0.reference_test_accuracy,
                    "unlearned_to_reference_model_distance": cmp0.relative_state_l2_distance,
                }
                pk = Ed25519PrivateKey.generate()
                att = create_reference_attestation(ev, pk)
                ver = verify_reference_evidence(
                    ev, cal, provenance_attestation=att, provenance_public_key=pk.public_key()
                )
                cal_ver = {
                    "status": ver.status,
                    "measured": dict(ver.measured),
                    "thresholds": {
                        "max_retained_utility_gap": cal.max_retained_utility_gap,
                        "max_reference_model_distance": cal.max_reference_model_distance,
                    },
                }

        diffs = np.asarray(mom_accs) - np.asarray(ret_accs)
        out[label] = {
            "original_accuracy": _summary_stats(orig_accs),
            "retrain_accuracy": _summary_stats(ret_accs),
            "momentum_federaser_accuracy": _summary_stats(mom_accs),
            "paired_diff_vs_retrain": _summary_stats(diffs.tolist()),
            "nan_loss_count": nan_count,
            "mean_retrain_seconds": float(np.mean(ret_times)),
            "mean_momentum_federaser_seconds": float(np.mean(mom_times)),
            "calibrated_reference_verification": cal_ver,
        }
    return out


def _run_forgetting_detector_audit(train_ds, test_ds, seeds: list[int]) -> dict:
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
    per_role = {
        r: {
            "test_accs": [],
            "retrain_accs": [],
            "mia_loss_aucs": [],
            "retrain_mia_aucs": [],
            "canary_asrs": [],
            "retrain_canary_asrs": [],
            "ks_pvalues": [],
            "js_divs": [],
            "agreements": [],
            "verdicts": [],
            "failure_modes": [],
        }
        for r in roles
    }
    orig_mia_aucs, orig_canary_asrs = [], []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for s in seeds:
            parts = partition_dataset(train_ds, 10, "dirichlet_alpha_0.1", seed=s)
            rem = [p for p in parts if p.client_id != 0]

            # Clean pipeline
            orig_c, w0_c, hist_c, _ = _fit_fedavg(parts, train_ds, cfg, seed=s)
            ret_c, _, _, _ = _fit_fedavg(rem, train_ds, cfg, seed=s)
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

            # Canary pipeline (isolated from clean MIA)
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
            col_k = col_c

            op, rp = tmp_dir / f"o_{s}.pt", tmp_dir / f"r_{s}.pt"
            torch.save(orig_c.state_dict(), op)
            torch.save(ret_c.state_dict(), rp)
            r_acc, _ = evaluate(ret_c, test_ds, cfg)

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
                "collapsed_random": col_k,
            }

            recorded_orig_mia = False
            for r in roles:
                cp = tmp_dir / f"{r}_{s}.pt"
                torch.save(cand_clean[r].state_dict(), cp)
                c_acc, _ = evaluate(cand_clean[r], test_ds, cfg)
                cmp_res = compare_model_checkpoints(cp, rp, test_ds, batch_size=32)

                mia_res = compare_mia_across_models(
                    op,
                    cp,
                    rp,
                    parts[0],
                    train_ds,
                    test_ds,
                    cfg,
                    seed=s,
                    member_fraction=1.0,
                    match_member_class_distribution=True,
                )
                if not recorded_orig_mia:
                    orig_mia_aucs.append(mia_res["models"]["original"]["loss_threshold"]["roc_auc"])
                    recorded_orig_mia = True

                can_res = evaluate_canary_forgetting(
                    orig_k, cand_canary[r], ret_c, canary_eval_ds, target_class=9
                )
                if r == "momentum_federaser":
                    orig_canary_asrs.append(can_res["original_canary_asr"])

                dist_res = evaluate_distribution_indistinguishability(
                    cand_clean[r], ret_c, train_ds, parts[0].indices, batch_size=32
                )

                ver = compute_combined_forgetting_verdict(
                    unlearned_test_acc=c_acc,
                    retrain_test_acc=r_acc,
                    relative_state_distance=cmp_res.relative_state_l2_distance,
                    mia_auc_unlearned=mia_res["models"]["unlearned"]["loss_threshold"]["roc_auc"],
                    mia_auc_retrain=mia_res["models"]["retrain_never_seen"]["loss_threshold"]["roc_auc"],
                    canary_asr_unlearned=can_res["unlearned_canary_asr"],
                    canary_asr_retrain=can_res["retrain_never_seen_canary_asr"],
                    ks_pvalue=dist_res["ks_pvalue"],
                    mean_js_divergence=dist_res["mean_js_divergence"],
                    max_utility_gap=0.10,
                    max_relative_distance=1.50,
                    max_mia_auc_gap=0.15,
                    max_canary_asr_gap=0.10,
                    min_ks_pvalue=0.01,
                    max_js_divergence=0.25,
                )

                rec = per_role[r]
                rec["test_accs"].append(c_acc)
                rec["retrain_accs"].append(r_acc)
                rec["mia_loss_aucs"].append(mia_res["models"]["unlearned"]["loss_threshold"]["roc_auc"])
                rec["retrain_mia_aucs"].append(
                    mia_res["models"]["retrain_never_seen"]["loss_threshold"]["roc_auc"]
                )
                rec["canary_asrs"].append(can_res["unlearned_canary_asr"])
                rec["retrain_canary_asrs"].append(can_res["retrain_never_seen_canary_asr"])
                rec["ks_pvalues"].append(dist_res["ks_pvalue"])
                rec["js_divs"].append(dist_res["mean_js_divergence"])
                rec["agreements"].append(dist_res["top1_agreement"])
                rec["verdicts"].append(ver["verdict"])
                rec["failure_modes"].append(ver["failure_modes"])

    summary_roles = {}
    for r, rec in per_role.items():
        summary_roles[r] = {
            "test_accuracy": _summary_stats(rec["test_accs"]),
            "retrain_accuracy": _summary_stats(rec["retrain_accs"]),
            "class_matched_mia_loss_auc": _summary_stats(rec["mia_loss_aucs"]),
            "retrain_mia_loss_auc": _summary_stats(rec["retrain_mia_aucs"]),
            "canary_asr": _summary_stats(rec["canary_asrs"]),
            "retrain_canary_asr": _summary_stats(rec["retrain_canary_asrs"]),
            "ks_pvalue": _summary_stats(rec["ks_pvalues"]),
            "mean_js_divergence": _summary_stats(rec["js_divs"]),
            "forget_top1_agreement": _summary_stats(rec["agreements"]),
            "consistent_rate": float(
                sum(1 for v in rec["verdicts"] if v == "CONSISTENT_WITH_RETRAINING")
                / len(rec["verdicts"])
            ),
            "verdicts": rec["verdicts"],
            "failure_modes": rec["failure_modes"],
        }

    return {
        "original_class_matched_mia_loss_auc": _summary_stats(orig_mia_aucs),
        "original_canary_asr": _summary_stats(orig_canary_asrs),
        "detector_roles": summary_roles,
    }


def main() -> dict:
    torch.set_num_threads(4)
    train_ds, test_ds = _load_digits_datasets(seed=42)
    seeds = [42, 43, 44, 45, 46]

    out = {
        "crypto_and_registry": _run_zkp_and_merkle_benchmarks(),
        "digits_five_seed_momentum_federaser": _run_momentum_federaser_matrix(
            train_ds, test_ds, seeds
        ),
        "digits_five_seed_detector_audit": _run_forgetting_detector_audit(
            train_ds, test_ds, seeds
        ),
    }

    out_path = PROJECT_ROOT / "logs" / "review_fixes" / "final_upgrades_validation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
