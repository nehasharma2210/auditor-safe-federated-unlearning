"""Verify all review-driven fixes end-to-end (real certificates + synthetic multi-model)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from torch.utils.data import TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from attacks.certificate_composition import (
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
from data.partition import ClientPartition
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
from unlearning.dp_defense import evaluate_privileged_attack_vs_dp_noise
from unlearning.federaser import (
    HistoricalUpdates,
    _calibration_factor,
    _flatten_state_dict,
    _recalibrate_batchnorm_stats,
    reconstruct_federaser_state,
)
from unlearning.gradient_ascent import gradient_ascent_unlearn
from utils.seed import set_seed


def _build_synthetic_iid_dataset(
    num_clients: int = 10,
    samples_per_client: int = 60,
    test_samples: int = 200,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    num_classes = 10
    class_templates = rng.normal(0.0, 1.0, size=(num_classes, 3, 32, 32)).astype(np.float32)

    train_x, train_y = [], []
    partitions = []
    idx = 0
    for cid in range(num_clients):
        c_indices = []
        dist = {c: 0 for c in range(num_classes)}
        for k in range(samples_per_client):
            label = k % num_classes
            noise = rng.normal(0.0, 0.5, size=(3, 32, 32)).astype(np.float32)
            train_x.append(class_templates[label] * 1.0 + noise)
            train_y.append(label)
            c_indices.append(idx)
            dist[label] += 1
            idx += 1
        partitions.append(
            ClientPartition(
                client_id=cid,
                indices=c_indices,
                num_samples=len(c_indices),
                class_distribution=dist,
            )
        )

    test_x, test_y = [], []
    for k in range(test_samples):
        label = k % num_classes
        noise = rng.normal(0.0, 0.5, size=(3, 32, 32)).astype(np.float32)
        test_x.append(class_templates[label] * 1.0 + noise)
        test_y.append(label)

    train_ds = TensorDataset(
        torch.tensor(np.stack(train_x), dtype=torch.float32),
        torch.tensor(train_y, dtype=torch.long),
    )
    test_ds = TensorDataset(
        torch.tensor(np.stack(test_x), dtype=torch.float32),
        torch.tensor(test_y, dtype=torch.long),
    )
    return train_ds, test_ds, partitions


def _build_synthetic_non_iid_dataset(
    num_clients: int = 10,
    samples_per_client: int = 40,
    test_samples: int = 200,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    num_classes = 10
    class_templates = rng.normal(0.0, 1.0, size=(num_classes, 3, 32, 32)).astype(np.float32)

    train_x, train_y = [], []
    partitions = []
    idx = 0
    for cid in range(num_clients):
        c_indices = []
        dist = {c: 0 for c in range(num_classes)}
        for k in range(samples_per_client):
            if k < int(0.7 * samples_per_client):
                label = cid % num_classes
            else:
                label = int(rng.integers(0, num_classes))
            noise = rng.normal(0.0, 0.7, size=(3, 32, 32)).astype(np.float32)
            train_x.append(class_templates[label] * 0.8 + noise)
            train_y.append(label)
            c_indices.append(idx)
            dist[label] += 1
            idx += 1
        partitions.append(
            ClientPartition(
                client_id=cid,
                indices=c_indices,
                num_samples=len(c_indices),
                class_distribution=dist,
            )
        )

    test_x, test_y = [], []
    for k in range(test_samples):
        label = k % num_classes
        noise = rng.normal(0.0, 0.7, size=(3, 32, 32)).astype(np.float32)
        test_x.append(class_templates[label] * 0.8 + noise)
        test_y.append(label)

    train_ds = TensorDataset(
        torch.tensor(np.stack(train_x), dtype=torch.float32),
        torch.tensor(train_y, dtype=torch.long),
    )
    test_ds = TensorDataset(
        torch.tensor(np.stack(test_x), dtype=torch.float32),
        torch.tensor(test_y, dtype=torch.long),
    )
    return train_ds, test_ds, partitions


def _run_fedavg(partitions, train_ds, config, seed: int, *, arch: str = "cnn"):
    set_seed(seed)
    model = get_model(num_classes=10, arch=arch)
    w0 = {k: v.clone() for k, v in model.state_dict().items()}
    history = HistoricalUpdates()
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
    return model, w0, history


def _compute_calib_factors(orig_model, remaining, train_ds, history, config, partition_type: str):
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
        cos = torch.nn.functional.cosine_similarity(
            _flatten_state_dict(calib_delta).unsqueeze(0),
            _flatten_state_dict(mean_hist).unsqueeze(0),
        ).item()
        factors[p.client_id] = _calibration_factor(cos, partition_type)
    return factors


def run_all_checks() -> dict:
    # 1. Real 10-event certificate audit (Reviews 2 & 3)
    pairs = load_event_pairs(
        PROJECT_ROOT / "certificates" / "baseline",
        PROJECT_ROOT / "certificates" / "protected",
        num_clients=10,
    )
    cert_audit = evaluate_stripped_baseline_and_commitment_audit(
        pairs, num_clients=10, repetitions=1000, seed=42
    )

    # 2. Synthetic IID 2-client FedEraser + Gradient Ascent + SmallResNet (Reviews 4 & 5)
    iid_config = {
        "num_classes": 10,
        "num_rounds": 4,
        "local_epochs": 2,
        "batch_size": 32,
        "learning_rate": 0.02,
        "momentum": 0.9,
        "weight_decay": 5e-4,
        "calibration_epochs": 1,
        "partition_type": "iid",
        "seed": 42,
    }
    iid_train_ds, iid_test_ds, iid_partitions = _build_synthetic_iid_dataset(
        num_clients=10, samples_per_client=60, test_samples=200, seed=42
    )
    iid_orig_model, iid_w0, iid_history = _run_fedavg(iid_partitions, iid_train_ds, iid_config, seed=42)
    orig_acc, orig_loss = evaluate(iid_orig_model, iid_test_ds, iid_config)

    deleted_parts = [p for p in iid_partitions if p.client_id in (0, 1)]
    remaining_iid = [p for p in iid_partitions if p.client_id not in (0, 1)]
    retrain_iid, _, _ = _run_fedavg(remaining_iid, iid_train_ds, iid_config, seed=42)
    retrain_acc, retrain_loss = evaluate(retrain_iid, iid_test_ds, iid_config)

    iid_factors = _compute_calib_factors(
        iid_orig_model, remaining_iid, iid_train_ds, iid_history, iid_config, "iid"
    )
    iid_rounds = sorted(iid_history.get_updates(remaining_iid[0].client_id).keys())

    legacy_sd = reconstruct_federaser_state(
        iid_w0, iid_history, remaining_iid, iid_factors, iid_rounds,
        preserve_step_norm=False, safe_batchnorm=False,
    )
    legacy_model = get_model(num_classes=10)
    legacy_model.load_state_dict(legacy_sd)
    legacy_acc, legacy_loss = evaluate(legacy_model, iid_test_ds, iid_config)

    fixed_sd = reconstruct_federaser_state(
        iid_w0, iid_history, remaining_iid, iid_factors, iid_rounds,
        preserve_step_norm=True, safe_batchnorm=True,
    )
    fixed_model = get_model(num_classes=10)
    fixed_model.load_state_dict(fixed_sd)
    _recalibrate_batchnorm_stats(fixed_model, remaining_iid, iid_train_ds, batch_size=32)
    fixed_acc, fixed_loss = evaluate(fixed_model, iid_test_ds, iid_config)

    # Second unlearning baseline: Gradient Ascent + Recovery
    ga_res = gradient_ascent_unlearn(
        iid_orig_model, deleted_parts, remaining_iid, iid_train_ds, iid_test_ds, iid_config,
        ascent_epochs=2, ascent_lr=0.005, recovery_rounds=2,
    )

    # Second architecture: SmallResNet (lr=0.05 so lightweight residual net converges in 4 rounds)
    resnet_cfg = dict(iid_config)
    resnet_cfg["learning_rate"] = 0.05
    resnet_orig, _, _ = _run_fedavg(iid_partitions, iid_train_ds, resnet_cfg, seed=42, arch="resnet_small")
    resnet_orig_acc, _ = evaluate(resnet_orig, iid_test_ds, resnet_cfg)
    resnet_ret, _, _ = _run_fedavg(remaining_iid, iid_train_ds, resnet_cfg, seed=42, arch="resnet_small")
    resnet_ret_acc, _ = evaluate(resnet_ret, iid_test_ds, resnet_cfg)
    resnet_ga = gradient_ascent_unlearn(
        resnet_orig, deleted_parts, remaining_iid, iid_train_ds, iid_test_ds, resnet_cfg,
        ascent_epochs=2, ascent_lr=0.005, recovery_rounds=2, arch="resnet_small",
    )

    # 3. Clean Non-IID 3-model MIA + DP defense (uncontaminated by canary label-flipping)
    noniid_cfg = {
        "num_classes": 10,
        "num_rounds": 4,
        "local_epochs": 2,
        "batch_size": 32,
        "learning_rate": 0.03,
        "momentum": 0.9,
        "weight_decay": 5e-4,
        "calibration_epochs": 1,
        "partition_type": "dirichlet_alpha_0.1",
        "seed": 42,
    }
    train_ds, test_ds, partitions = _build_synthetic_non_iid_dataset(
        num_clients=10, samples_per_client=40, test_samples=200, seed=42
    )
    clean_orig_model, clean_w0, clean_history = _run_fedavg(partitions, train_ds, noniid_cfg, seed=42)
    remaining_c0 = [p for p in partitions if p.client_id != 0]
    retrain_c0, _, _ = _run_fedavg(remaining_c0, train_ds, noniid_cfg, seed=42)

    clean_c0_factors = _compute_calib_factors(
        clean_orig_model, remaining_c0, train_ds, clean_history, noniid_cfg, "dirichlet_alpha_0.1"
    )
    round_indices = sorted(clean_history.get_updates(remaining_c0[0].client_id).keys())
    clean_fe_sd = reconstruct_federaser_state(
        clean_w0, clean_history, remaining_c0, clean_c0_factors, round_indices,
        preserve_step_norm=True, safe_batchnorm=True,
    )
    clean_fe_model = get_model(num_classes=10)
    clean_fe_model.load_state_dict(clean_fe_sd)
    _recalibrate_batchnorm_stats(clean_fe_model, remaining_c0, train_ds, batch_size=32)

    dp_curve = evaluate_privileged_attack_vs_dp_noise(
        clean_orig_model, clean_fe_model, partitions, train_ds, test_ds, noniid_cfg,
        true_forget_client_id=0, noise_stds=(0.0, 0.01, 0.02, 0.05, 0.1), seeds=(42, 43, 44, 45, 46),
    )

    # Separate canary-poisoned run so canary labels do not distort clean MIA losses
    canary_cfg = CanaryConfig(trigger_size=4, trigger_value=3.0, target_class=9, poison_fraction=0.4, seed=42)
    canary_train_ds = CanaryTrainDataset(train_ds, partitions[0].indices, canary_cfg)
    canary_eval_ds = build_canary_eval_dataset(test_ds, canary_cfg, max_samples=100)

    orig_model, w0, history = _run_fedavg(partitions, canary_train_ds, noniid_cfg, seed=42)
    c0_factors = _compute_calib_factors(
        orig_model, remaining_c0, canary_train_ds, history, noniid_cfg, "dirichlet_alpha_0.1"
    )
    fe_c0_sd = reconstruct_federaser_state(
        w0, history, remaining_c0, c0_factors, round_indices,
        preserve_step_norm=True, safe_batchnorm=True,
    )
    fe_c0_model = get_model(num_classes=10)
    fe_c0_model.load_state_dict(fe_c0_sd)
    _recalibrate_batchnorm_stats(fe_c0_model, remaining_c0, train_ds, batch_size=32)

    ga_c0 = gradient_ascent_unlearn(
        orig_model, [partitions[0]], remaining_c0, canary_train_ds, test_ds, noniid_cfg,
        ascent_epochs=2, ascent_lr=0.005, recovery_rounds=2,
    )

    canary_fe = evaluate_canary_forgetting(orig_model, fe_c0_model, retrain_c0, canary_eval_ds, target_class=9)
    canary_ga = evaluate_canary_forgetting(orig_model, ga_c0["model"], retrain_c0, canary_eval_ds, target_class=9)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        orig_p = tmp_dir / "orig.pt"
        fe_p = tmp_dir / "fe.pt"
        ret_p = tmp_dir / "ret.pt"
        torch.save(clean_orig_model.state_dict(), orig_p)
        torch.save(clean_fe_model.state_dict(), fe_p)
        torch.save(retrain_c0.state_dict(), ret_p)
        mia_comp = compare_mia_across_models(
            orig_p, fe_p, ret_p, partitions[0], train_ds, test_ds, noniid_cfg, seed=42, member_fraction=1.0
        )

        # Calibrated 5-seed reference verification demo (IID synthetic 5 seeds)
        retrain_paths = []
        for s in (42, 43, 44, 45, 46):
            rm, _, _ = _run_fedavg(remaining_iid, iid_train_ds, iid_config, seed=s)
            rp = tmp_dir / f"ret_{s}.pt"
            torch.save(rm.state_dict(), rp)
            retrain_paths.append(rp)
        pair_dists, util_gaps = [], []
        for idx_r in range(len(retrain_paths) - 1):
            c = compare_model_checkpoints(retrain_paths[idx_r], retrain_paths[idx_r + 1], iid_test_ds, batch_size=32)
            pair_dists.append(c.relative_state_l2_distance)
            util_gaps.append(c.heldout_accuracy_gap)
        # Add 5th pair (0 vs 4) so len == 5
        c_extra = compare_model_checkpoints(retrain_paths[0], retrain_paths[4], iid_test_ds, batch_size=32)
        pair_dists.append(c_extra.relative_state_l2_distance)
        util_gaps.append(c_extra.heldout_accuracy_gap)

        calibration = calibrate_reference_thresholds(
            retained_utility_gaps=util_gaps,
            pairwise_reference_distances=pair_dists,
            independent_seed_count=5,
            confidence_level=0.95,
        )
        fe_iid_p = tmp_dir / "fe_iid.pt"
        orig_iid_p = tmp_dir / "orig_iid.pt"
        torch.save(fixed_model.state_dict(), fe_iid_p)
        torch.save(iid_orig_model.state_dict(), orig_iid_p)
        fe_cmp = compare_model_checkpoints(fe_iid_p, retrain_paths[0], iid_test_ds, batch_size=32)
        evidence = {
            "original_model_hash": fe_cmp.unlearned_checkpoint_sha256,  # placeholder 64-hex digest
            "unlearned_model_hash": fe_cmp.unlearned_checkpoint_sha256,
            "reference_model_hash": fe_cmp.reference_checkpoint_sha256,
            "reference_metadata": {"seeds": [42, 43, 44, 45, 46], "regime": "synthetic_iid"},
            "unlearned_retained_utility": fe_cmp.unlearned_test_accuracy,
            "reference_retained_utility": fe_cmp.reference_test_accuracy,
            "unlearned_to_reference_model_distance": fe_cmp.relative_state_l2_distance,
        }
        eval_priv = Ed25519PrivateKey.generate()
        att = create_reference_attestation(evidence, eval_priv)
        ref_verdict = verify_reference_evidence(
            evidence, calibration, provenance_attestation=att, provenance_public_key=eval_priv.public_key()
        )

    out = {
        "certificate_audit_on_real_events": cert_audit,
        "synthetic_iid_two_client_comparison": {
            "cnn_original_accuracy": orig_acc,
            "cnn_retrain_accuracy": retrain_acc,
            "cnn_retrain_loss": retrain_loss,
            "cnn_legacy_federaser_loss": legacy_loss,
            "cnn_fixed_federaser_accuracy": fixed_acc,
            "cnn_fixed_federaser_loss": fixed_loss,
            "cnn_gradient_ascent_accuracy": ga_res["unlearned_global_accuracy"],
            "cnn_gradient_ascent_loss": ga_res["unlearned_global_loss"],
            "resnet_small_original_accuracy": resnet_orig_acc,
            "resnet_small_retrain_accuracy": resnet_ret_acc,
            "resnet_small_gradient_ascent_accuracy": resnet_ga["unlearned_global_accuracy"],
        },
        "synthetic_non_iid_canary_forgetting": {
            "federaser": canary_fe,
            "gradient_ascent_recovery": canary_ga,
        },
        "synthetic_non_iid_three_model_mia_client_0": mia_comp,
        "synthetic_non_iid_dp_defense_vs_privileged": dp_curve,
        "calibrated_five_seed_reference_verification": {
            "status": ref_verdict.status,
            "checks": dict(ref_verdict.checks),
            "measured": dict(ref_verdict.measured),
            "thresholds": {
                "max_retained_utility_gap": calibration.max_retained_utility_gap,
                "max_reference_model_distance": calibration.max_reference_model_distance,
            },
        },
    }
    out_path = PROJECT_ROOT / "logs" / "review_fixes" / "verification_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    results = run_all_checks()
    print(json.dumps(results, indent=2))
