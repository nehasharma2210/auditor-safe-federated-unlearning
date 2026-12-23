#!/usr/bin/env python3
"""Fast, reproducible benchmark suite addressing professor review comments:
  1. Client-count scaling (N in {5, 10, 20}) across diverse heterogeneous datasets
     (UCI Digits image CNN, UCI Letter 26-class TabularMLP, Wisconsin Breast Cancer
     binary clinical TabularMLP) under IID and Dirichlet alpha=0.1 splits.
  2. Computational & communication cost breakdown across all cryptographic
     profiles (v1.0, v2.0, v2.1, v2.2 ZKP, Ed25519, Merkle registry) under
     resource-constrained FL network tiers (100 kbps, 1 Mbps, 10 Mbps).
  3. Privileged weight-space leakage scaling across N in {5, 10, 20} (clean &
     DP-FedAvg) and batched k-client unlearning (k in {1, 2, 3}).
"""

from __future__ import annotations

import concurrent.futures
import copy
import hashlib
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from scipy import stats
from sklearn.datasets import fetch_openml, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from certificates.authentication import (
    create_signature_record,
    verify_signature_record,
)
from certificates.certificate import generate_certificate
from certificates.commitments import verify_complete_opening
from certificates.protected_certificate import (
    generate_protected_certificate,
    harden_protected_certificate_metadata,
)
from certificates.registry_integrity import (
    append_registry_event,
    create_registry_checkpoint,
    generate_merkle_inclusion_proof,
    verify_merkle_inclusion_proof,
)
from certificates.zk_threshold_proof import (
    create_authenticated_evaluation_zkp,
    verify_authenticated_evaluation_zkp,
)
from data.partition import partition_dataset
from models.cnn import get_model
from scripts.run_comprehensive_validation import _load_digits_datasets, _summary_stats
from training.evaluate import evaluate
from training.fedavg import fedavg_aggregate
from training.local_train import local_train
from unlearning.dp_defense import _accuracy_on_partition, train_dp_fedavg_and_retrain
from unlearning.federaser import (
    HistoricalUpdates,
    federaser_iterative_unlearn,
    reconstruct_federaser_state,
)
from utils.seed import set_seed


class TabularTensorDataset(TensorDataset):
    """TensorDataset exposing `.targets` for compatibility with partition_dataset."""

    def __init__(self, x: torch.Tensor, y: torch.Tensor) -> None:
        super().__init__(x, y)
        self.targets = [int(v) for v in y.tolist()]


def _load_wbcd_datasets(seed: int = 42):
    ds = load_breast_cancer()
    x = ds.data.astype(np.float32)
    y = ds.target.astype(np.int64)
    x_tr, x_te, y_tr, y_te = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=seed
    )
    scaler = StandardScaler()
    x_tr = scaler.fit_transform(x_tr).astype(np.float32)
    x_te = scaler.transform(x_te).astype(np.float32)
    return (
        TabularTensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
        TabularTensorDataset(torch.from_numpy(x_te), torch.from_numpy(y_te)),
    )


def _load_letter_datasets(seed: int = 42):
    ds = fetch_openml("letter", version=1, as_frame=False, parser="auto")
    x = ds.data.astype(np.float32)
    y = LabelEncoder().fit_transform(ds.target).astype(np.int64)
    x_tr, x_te, y_tr, y_te = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=seed
    )
    scaler = StandardScaler()
    x_tr = scaler.fit_transform(x_tr).astype(np.float32)
    x_te = scaler.transform(x_te).astype(np.float32)
    return (
        TabularTensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
        TabularTensorDataset(torch.from_numpy(x_te), torch.from_numpy(y_te)),
    )


_DATASET_CACHE: Dict[str, Any] = {}


def _load_dataset_bundle(dataset_name: str):
    if dataset_name in _DATASET_CACHE:
        return _DATASET_CACHE[dataset_name]
    if dataset_name == "digits":
        tr, te = _load_digits_datasets(seed=42)
        bundle = (tr, te, "cnn", 10, 30, {"num_rounds": 6, "local_epochs": 2, "batch_size": 64, "learning_rate": 0.03, "momentum": 0.9, "weight_decay": 0.0})
    elif dataset_name == "letter":
        tr, te = _load_letter_datasets(seed=42)
        bundle = (tr, te, "mlp", 26, 16, {"num_rounds": 8, "local_epochs": 2, "batch_size": 128, "learning_rate": 0.05, "momentum": 0.9, "weight_decay": 0.0})
    elif dataset_name == "wbcd":
        tr, te = _load_wbcd_datasets(seed=42)
        bundle = (tr, te, "mlp", 2, 30, {"num_rounds": 10, "local_epochs": 2, "batch_size": 16, "learning_rate": 0.02, "momentum": 0.9, "weight_decay": 0.0})
    else:
        raise ValueError(f"Unknown dataset_name: {dataset_name}")
    _DATASET_CACHE[dataset_name] = bundle
    return bundle


def _rel_l2_params(sd_a: Dict[str, torch.Tensor], sd_b: Dict[str, torch.Tensor]) -> float:
    diff_sq = 0.0
    ref_sq = 0.0
    for k in sd_b:
        if (
            sd_b[k].dtype.is_floating_point
            and not k.endswith("running_mean")
            and not k.endswith("running_var")
        ):
            da = sd_a[k].float() - sd_b[k].float()
            rb = sd_b[k].float()
            diff_sq += float(torch.sum(da * da).item())
            ref_sq += float(torch.sum(rb * rb).item())
    return float(np.sqrt(diff_sq) / max(np.sqrt(ref_sq), 1e-12))


def _fit_fedavg_generic(partitions, train_ds, config, seed: int, arch: str):
    num_classes = int(config["num_classes"])
    input_dim = int(config.get("input_dim", 30))
    set_seed(seed)
    model = get_model(num_classes=num_classes, arch=arch, input_dim=input_dim)
    w0 = {k: v.clone() for k, v in model.state_dict().items()}
    history = HistoricalUpdates()
    t0 = time.perf_counter()
    for rnd in range(1, config["num_rounds"] + 1):
        global_sd = model.state_dict()
        updates = []
        for p in partitions:
            local_sd, n_s, _ = local_train(model, p.indices, train_ds, config)
            delta = {
                k: local_sd[k].float() - global_sd[k].float()
                for k in local_sd
                if global_sd[k].dtype.is_floating_point
            }
            history.save_update(p.client_id, rnd, delta)
            updates.append((local_sd, n_s))
        model.load_state_dict(fedavg_aggregate(model, updates))
    return model, w0, history, time.perf_counter() - t0


def _fit_retrain_generic(partitions, deleted_ids, train_ds, config, seed: int, arch: str):
    rem = [p for p in partitions if p.client_id not in set(deleted_ids)]
    num_classes = int(config["num_classes"])
    input_dim = int(config.get("input_dim", 30))
    set_seed(seed)
    model = get_model(num_classes=num_classes, arch=arch, input_dim=input_dim)
    t0 = time.perf_counter()
    for _rnd in range(1, config["num_rounds"] + 1):
        updates = []
        for p in rem:
            local_sd, n_s, _ = local_train(model, p.indices, train_ds, config)
            updates.append((local_sd, n_s))
        model.load_state_dict(fedavg_aggregate(model, updates))
    return model, time.perf_counter() - t0


def _run_one_scaling_cell(task):
    dataset_name, num_clients, partition_type, seed = task
    torch.set_num_threads(3)
    train_ds, test_ds, arch, num_classes, input_dim, base_cfg = _load_dataset_bundle(dataset_name)
    cfg = dict(base_cfg)
    cfg.update({
        "num_classes": num_classes,
        "input_dim": input_dim,
        "num_clients": num_clients,
        "partition_type": partition_type,
        "seed": seed,
    })
    partitions = partition_dataset(train_ds, num_clients=num_clients, partition_type=partition_type, seed=seed)
    deleted_ids = [0]

    orig_model, w0, history, orig_sec = _fit_fedavg_generic(partitions, train_ds, cfg, seed, arch)
    orig_acc, _ = evaluate(orig_model, test_ds, cfg)

    ret_model, ret_sec = _fit_retrain_generic(partitions, deleted_ids, train_ds, cfg, seed, arch)
    ret_acc, _ = evaluate(ret_model, test_ds, cfg)

    # Legacy unclipped replay (alpha=1.0, no BatchNorm protection)
    rem = [p for p in partitions if p.client_id not in set(deleted_ids)]
    hist_legacy = copy.deepcopy(history)
    for cid in deleted_ids:
        hist_legacy.remove_client(cid)
    all_rounds = sorted(hist_legacy.get_updates(rem[0].client_id).keys())
    legacy_sd = reconstruct_federaser_state(
        w0=w0,
        historical_updates=hist_legacy,
        remaining_partitions=rem,
        calibration_factors={p.client_id: 1.0 for p in rem},
        all_round_indices=all_rounds,
        preserve_step_norm=False,
        safe_batchnorm=False,
    )
    legacy_model = get_model(num_classes=num_classes, arch=arch, input_dim=input_dim)
    legacy_model.load_state_dict(legacy_sd)
    legacy_acc, legacy_loss = evaluate(legacy_model, test_ds, cfg)
    legacy_nan = bool(np.isnan(legacy_loss) or np.isinf(legacy_loss))

    # Repaired Momentum FedEraser (I=1, beta=0.3)
    mom_res = federaser_iterative_unlearn(
        forget_client_ids=deleted_ids,
        w0=w0,
        historical_updates=copy.deepcopy(history),
        partitions=partitions,
        train_dataset=train_ds,
        test_dataset=test_ds,
        config=cfg,
        calibration_interval=1,
        calibration_epochs=1,
        server_momentum=0.3,
        max_step_ratio=1.5,
        arch=arch,
    )
    rel_l2 = _rel_l2_params(mom_res["state_dict"], ret_model.state_dict())

    return {
        "dataset": dataset_name,
        "num_clients": num_clients,
        "partition_type": partition_type,
        "seed": seed,
        "original_acc": float(orig_acc),
        "retrain_acc": float(ret_acc),
        "retrain_sec": float(ret_sec),
        "legacy_acc": float(legacy_acc),
        "legacy_nan": legacy_nan,
        "momentum_acc": float(mom_res["unlearned_global_accuracy"]),
        "momentum_sec": float(mom_res["runtime_seconds"]),
        "rel_l2": float(rel_l2),
    }


def evaluate_suite_a_client_scaling() -> Dict[str, Any]:
    datasets = ("wbcd", "letter", "digits")
    client_counts = (5, 10, 20)
    partitions = ("iid", "dirichlet_alpha_0.1")
    seeds_by_ds = {
        "wbcd": (42, 43, 44, 45, 46),
        "letter": (42, 43, 44, 45, 46),
        "digits": (42, 43, 44),
    }

    tasks = [
        (ds, n, ptype, s)
        for ds in datasets
        for n in client_counts
        for ptype in partitions
        for s in seeds_by_ds[ds]
    ]
    print(f"[Suite A] Running {len(tasks)} cells across {datasets} x N={client_counts} ...", flush=True)
    t0 = time.perf_counter()
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for idx, res in enumerate(ex.map(_run_one_scaling_cell, tasks), 1):
            results.append(res)
            if idx % 10 == 0 or idx == len(tasks):
                print(f"  [Suite A] progress: {idx}/{len(tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    elapsed = time.perf_counter() - t0
    print(f"[Suite A] Completed {len(results)} cells in {elapsed:.1f}s", flush=True)

    aggregated: Dict[str, Any] = {}
    for ds in datasets:
        aggregated[ds] = {}
        for ptype in partitions:
            aggregated[ds][ptype] = {}
            for n in client_counts:
                rows = [
                    r for r in results
                    if r["dataset"] == ds and r["partition_type"] == ptype and r["num_clients"] == n
                ]
                ret_accs = [r["retrain_acc"] for r in rows]
                mom_accs = [r["momentum_acc"] for r in rows]
                leg_accs = [r["legacy_acc"] for r in rows]
                ret_secs = [r["retrain_sec"] for r in rows]
                mom_secs = [r["momentum_sec"] for r in rows]
                rel_l2s = [r["rel_l2"] for r in rows]
                mean_ret_s = float(np.mean(ret_secs))
                mean_mom_s = float(np.mean(mom_secs))
                aggregated[ds][ptype][str(n)] = {
                    "original_accuracy": _summary_stats([r["original_acc"] for r in rows]),
                    "retrain_accuracy": _summary_stats(ret_accs),
                    "legacy_accuracy": _summary_stats(leg_accs),
                    "legacy_nan_count": int(sum(1 for r in rows if r["legacy_nan"])),
                    "momentum_accuracy": _summary_stats(mom_accs),
                    "rel_l2_vs_retrain": _summary_stats(rel_l2s),
                    "mean_retrain_seconds": mean_ret_s,
                    "mean_momentum_seconds": mean_mom_s,
                    "speedup_vs_retrain": float(mean_ret_s / max(mean_mom_s, 1e-6)),
                }
    return {"total_seconds": elapsed, "summary": aggregated}


def _serialized_bytes(obj: Any) -> int:
    return len(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _state_dict_bytes(model: torch.nn.Module) -> int:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return len(buf.getvalue())


def evaluate_suite_b_crypto_comm_compute() -> Dict[str, Any]:
    print("[Suite B] Running cryptographic compute & communication benchmarks ...", flush=True)
    trials = 20
    key = Ed25519PrivateKey.generate()
    pub = key.public_key()
    eval_key = Ed25519PrivateKey.generate()
    eval_pub = eval_key.public_key()

    policy = {
        "min_accuracy": 0.60,
        "max_accuracy_drop": 0.05,
        "max_relative_l2_distance": 1.50,
    }
    zk_metrics = {
        "unlearned_global_accuracy": 0.72,
        "accuracy_drop": 0.01,
        "relative_l2_distance": 0.25,
    }
    sample_metrics = {
        "original_global_accuracy": 0.73,
        "unlearned_global_accuracy": 0.72,
        "accuracy_drop": 0.01,
        "original_forget_accuracy": 0.75,
        "unlearned_forget_accuracy": 0.55,
        "forget_accuracy_drop": 0.20,
        "original_retained_accuracy": 0.73,
        "unlearned_retained_accuracy": 0.72,
        "retained_accuracy_drop": 0.01,
        "weight_divergence_l2": 0.25,
        "relative_l2_distance": 0.25,
        "forget_prediction_agreement": 0.65,
        "forget_js_divergence": 0.14,
        "mia_auc": 0.50,
        "canary_asr": 0.01,
    }

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        req_path = tmp_dir / "del_0.json"
        req_path.write_text(json.dumps({"client_id": 0, "reason": "erasure"}), encoding="utf-8")
        orig_path = tmp_dir / "orig.pt"
        unl_path = tmp_dir / "unl.pt"
        m_wbcd = get_model(num_classes=2, arch="mlp", input_dim=30)
        torch.save(m_wbcd.state_dict(), orig_path)
        torch.save(m_wbcd.state_dict(), unl_path)

        v1_gen_ms, v1_bytes = [], []
        v2_gen_ms, v2_open_ms, v2_sign_ms, v2_ver_ms, v2_bytes = [], [], [], [], []
        v21_gen_ms, v21_sign_ms, v21_ver_ms, v21_bytes = [], [], [], []
        v22_prove_ms, v22_ver_ms, v22_bytes = [], [], []
        inc_append_ms, merkle_gen_ms, merkle_ver_ms = [], [], []
        merkle_proof_bytes_1000 = 0

        for idx in range(trials):
            t0 = time.perf_counter()
            cert_v1 = generate_certificate(
                client_id=0,
                deletion_request_path=req_path,
                original_model_path=orig_path,
                unlearned_model_path=unl_path,
                verification_metrics=sample_metrics,
                method="federaser_momentum",
                event_sequence=idx + 1,
            )
            v1_gen_ms.append((time.perf_counter() - t0) * 1000.0)
            v1_bytes.append(_serialized_bytes(cert_v1))

            t0 = time.perf_counter()
            cert_v2, salt_hex = generate_protected_certificate(
                client_id=0,
                deletion_request_path=req_path,
                original_model_path=orig_path,
                unlearned_model_path=unl_path,
                verification_metrics=sample_metrics,
                method="federaser_momentum",
                event_sequence=idx + 1,
            )
            v2_gen_ms.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            sig_v2 = create_signature_record(cert_v2, key)
            v2_sign_ms.append((time.perf_counter() - t0) * 1000.0)
            v2_bytes.append(_serialized_bytes(cert_v2) + _serialized_bytes(sig_v2))

            t0 = time.perf_counter()
            verify_signature_record(cert_v2, sig_v2, pub)
            v2_ver_ms.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            verify_complete_opening(cert_v2, client_id=0, metrics=sample_metrics, salt_hex=salt_hex)
            v2_open_ms.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            cert_v21 = harden_protected_certificate_metadata(cert_v2, salt_hex)
            v21_gen_ms.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            sig_v21 = create_signature_record(cert_v21, key)
            v21_sign_ms.append((time.perf_counter() - t0) * 1000.0)
            v21_bytes.append(_serialized_bytes(cert_v21) + _serialized_bytes(sig_v21))

            t0 = time.perf_counter()
            verify_signature_record(cert_v21, sig_v21, pub)
            v21_ver_ms.append((time.perf_counter() - t0) * 1000.0)

            ctx = cert_v21["event_id"]
            eval_hash = hashlib.sha256(b"eval_dataset_v1").hexdigest()
            t0 = time.perf_counter()
            zk_bundle, _ = create_authenticated_evaluation_zkp(
                zk_metrics,
                policy,
                evaluator_private_key=eval_key,
                context_id=ctx,
                original_model_hash=cert_v2["original_model_hash"],
                unlearned_model_hash=cert_v2["unlearned_model_hash"],
                reference_model_hash=cert_v2["unlearned_model_hash"],
                eval_dataset_sha256=eval_hash,
            )
            cert_v22 = harden_protected_certificate_metadata(
                cert_v2, salt_hex, zk_threshold_proof=zk_bundle
            )
            sig_v22 = create_signature_record(cert_v22, key)
            v22_prove_ms.append((time.perf_counter() - t0) * 1000.0)
            v22_bytes.append(_serialized_bytes(cert_v22) + _serialized_bytes(sig_v22))

            t0 = time.perf_counter()
            verify_signature_record(cert_v22, sig_v22, pub)
            verify_authenticated_evaluation_zkp(
                cert_v22["zk_threshold_proof"],
                policy,
                eval_pub,
                expected_context_id=ctx,
                expected_original_model_hash=cert_v2["original_model_hash"],
                expected_unlearned_model_hash=cert_v2["unlearned_model_hash"],
                expected_reference_model_hash=cert_v2["unlearned_model_hash"],
                expected_eval_dataset_sha256=eval_hash,
            )
            v22_ver_ms.append((time.perf_counter() - t0) * 1000.0)

        # Incremental registry + Merkle benchmark (1000 events)
        reg_path = tmp_dir / "reg.jsonl"
        digests = []
        for seq in range(1, 1001):
            c = {"event_sequence": seq, "event_id": f"{seq:032x}", "commitment": f"{seq:064x}"}
            t0 = time.perf_counter()
            rec = append_registry_event(reg_path, c, key, incremental=(seq > 1))
            if seq > 900:
                inc_append_ms.append((time.perf_counter() - t0) * 1000.0)
            digests.append(rec["certificate_sha256"])
        ckpt = create_registry_checkpoint(reg_path, key)
        for idx in range(trials):
            t0 = time.perf_counter()
            proof = generate_merkle_inclusion_proof(digests, 500 + idx)
            merkle_gen_ms.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            verify_merkle_inclusion_proof(digests[500 + idx], proof, ckpt["merkle_root"])
            merkle_ver_ms.append((time.perf_counter() - t0) * 1000.0)
            merkle_proof_bytes_1000 = _serialized_bytes(proof)

    model_sizes = {
        "TabularMLP_WBCD": _state_dict_bytes(get_model(2, "mlp", 30)),
        "TabularMLP_Letter": _state_dict_bytes(get_model(26, "mlp", 16)),
        "SmallResNet": _state_dict_bytes(get_model(10, "resnet_small")),
        "CIFAR10CNN": _state_dict_bytes(get_model(10, "cnn")),
    }

    network_tiers = {
        "NB_IoT_100kbps_100msRTT": {"bps": 100_000.0, "rtt_ms": 100.0},
        "Edge_3G_1Mbps_50msRTT": {"bps": 1_000_000.0, "rtt_ms": 50.0},
        "WiFi_4G_10Mbps_20msRTT": {"bps": 10_000_000.0, "rtt_ms": 20.0},
    }

    profiles = {
        "v1.0_baseline": {
            "gen_ms": float(np.mean(v1_gen_ms)),
            "verify_ms": 0.0,
            "payload_bytes": int(np.mean(v1_bytes)),
        },
        "v2.0_protected": {
            "gen_ms": float(np.mean(v2_gen_ms) + np.mean(v2_sign_ms)),
            "verify_ms": float(np.mean(v2_ver_ms)),
            "opening_ms": float(np.mean(v2_open_ms)),
            "payload_bytes": int(np.mean(v2_bytes)),
        },
        "v2.1_hardened": {
            "gen_ms": float(np.mean(v2_gen_ms) + np.mean(v21_gen_ms) + np.mean(v21_sign_ms)),
            "verify_ms": float(np.mean(v21_ver_ms)),
            "payload_bytes": int(np.mean(v21_bytes)),
        },
        "v2.2_protected_zkp": {
            "gen_ms": float(np.mean(v2_gen_ms) + np.mean(v22_prove_ms)),
            "verify_ms": float(np.mean(v22_ver_ms)),
            "payload_bytes": int(np.mean(v22_bytes)),
        },
    }

    for pname, pinfo in profiles.items():
        comm = {}
        for tname, tcfg in network_tiers.items():
            tx_ms = (pinfo["payload_bytes"] * 8.0 / tcfg["bps"]) * 1000.0 + tcfg["rtt_ms"]
            comm[tname] = {
                "transmit_plus_rtt_ms": float(tx_ms),
                "total_e2e_ms": float(pinfo["gen_ms"] + pinfo["verify_ms"] + tx_ms),
            }
        pinfo["communication_tiers"] = comm

    return {
        "profiles": profiles,
        "registry_and_merkle": {
            "incremental_append_ms_mean": float(np.mean(inc_append_ms)),
            "merkle_inclusion_gen_ms_mean": float(np.mean(merkle_gen_ms)),
            "merkle_inclusion_verify_ms_mean": float(np.mean(merkle_ver_ms)),
            "merkle_inclusion_proof_bytes_1000": int(merkle_proof_bytes_1000),
        },
        "model_checkpoint_bytes": model_sizes,
    }


def _run_dp_scaling_cell(task):
    num_clients, sigma_dp, seed = task
    torch.set_num_threads(3)
    train_ds, test_ds, arch, num_classes, input_dim, base_cfg = _load_dataset_bundle("letter")
    cfg = dict(base_cfg)
    cfg.update({
        "num_classes": num_classes,
        "input_dim": input_dim,
        "num_clients": num_clients,
        "partition_type": "dirichlet_alpha_0.1",
    })
    partitions = partition_dataset(
        train_ds, num_clients=num_clients, partition_type="dirichlet_alpha_0.1", seed=seed
    )
    res = train_dp_fedavg_and_retrain(
        partitions,
        train_ds,
        test_ds,
        cfg,
        forget_client_id=0,
        clip_norm=1.0,
        noise_multiplier=sigma_dp,
        seed=seed,
        arch=arch,
    )
    return {
        "num_clients": num_clients,
        "sigma_dp": sigma_dp,
        "seed": seed,
        "unlearned_acc": float(res["unlearned_test_accuracy"]),
        "top1": int(res["privileged_top1_correct"]),
        "top3": int(res["privileged_top3_correct"]),
    }


def _run_batched_deletion_cell(task):
    dataset_name, num_clients, k_batch, seed = task
    torch.set_num_threads(3)
    train_ds, test_ds, arch, num_classes, input_dim, base_cfg = _load_dataset_bundle(dataset_name)
    cfg = dict(base_cfg)
    cfg.update({
        "num_classes": num_classes,
        "input_dim": input_dim,
        "num_clients": num_clients,
        "partition_type": "dirichlet_alpha_0.1",
        "seed": seed,
    })
    partitions = partition_dataset(
        train_ds, num_clients=num_clients, partition_type="dirichlet_alpha_0.1", seed=seed
    )
    deleted_ids = list(range(k_batch))

    orig_model, w0, history, _ = _fit_fedavg_generic(partitions, train_ds, cfg, seed, arch)
    ret_model, _ = _fit_retrain_generic(partitions, deleted_ids, train_ds, cfg, seed, arch)
    ret_acc, _ = evaluate(ret_model, test_ds, cfg)

    mom_res = federaser_iterative_unlearn(
        forget_client_ids=deleted_ids,
        w0=w0,
        historical_updates=copy.deepcopy(history),
        partitions=partitions,
        train_dataset=train_ds,
        test_dataset=test_ds,
        config=cfg,
        calibration_interval=1,
        calibration_epochs=1,
        server_momentum=0.3,
        max_step_ratio=1.5,
        arch=arch,
    )
    unl_model = mom_res["model"]

    # Privileged accuracy-drop ranker over all N clients
    bs = int(cfg["batch_size"])
    gaps = {
        p.client_id: (
            _accuracy_on_partition(orig_model, train_ds, p.indices, bs)
            - _accuracy_on_partition(unl_model, train_ds, p.indices, bs)
        )
        for p in partitions
    }
    rng = np.random.default_rng(seed + k_batch * 31)
    ranked = [
        cid for cid, _ in sorted(gaps.items(), key=lambda kv: (kv[1], float(rng.random())), reverse=True)
    ]
    # Exact batch recovery (Jaccard / Top-k match) vs single-requester attribution (client 0 in top-1)
    exact_set_match = int(set(ranked[:k_batch]) == set(deleted_ids))
    # Attribution of a specific client (say client 0) within the top-1 ranker
    top1_client0 = int(ranked[0] == 0)
    # Within-batch ambiguity: even if attacker identifies the deleted set, all k members look equally likely as trigger
    batch_member_precision = len(set(ranked[:k_batch]) & set(deleted_ids)) / k_batch

    return {
        "dataset": dataset_name,
        "num_clients": num_clients,
        "k_batch": k_batch,
        "seed": seed,
        "retrain_acc": float(ret_acc),
        "momentum_acc": float(mom_res["unlearned_global_accuracy"]),
        "exact_set_match": exact_set_match,
        "top1_client0": top1_client0,
        "batch_precision_at_k": float(batch_member_precision),
    }


def evaluate_suite_c_privileged_mitigations() -> Dict[str, Any]:
    seeds = (42, 43, 44, 45, 46)
    client_counts = (5, 10, 20)
    sigmas = (0.0, 0.1, 0.25, 0.5)
    dp_tasks = [(n, s_dp, sd) for n in client_counts for s_dp in sigmas for sd in seeds]

    print(f"[Suite C1] Running {len(dp_tasks)} DP-FedAvg cohort-scaling cells on Letter ...", flush=True)
    t0 = time.perf_counter()
    dp_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for idx, r in enumerate(ex.map(_run_dp_scaling_cell, dp_tasks), 1):
            dp_rows.append(r)
            if idx % 20 == 0 or idx == len(dp_tasks):
                print(f"  [Suite C1] progress: {idx}/{len(dp_tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    dp_summary: Dict[str, Any] = {}
    for n in client_counts:
        dp_summary[str(n)] = {}
        for s_dp in sigmas:
            sub = [r for r in dp_rows if r["num_clients"] == n and r["sigma_dp"] == s_dp]
            dp_summary[str(n)][str(s_dp)] = {
                "unlearned_accuracy": _summary_stats([r["unlearned_acc"] for r in sub]),
                "privileged_top1": float(np.mean([r["top1"] for r in sub])),
                "privileged_top3": float(np.mean([r["top3"] for r in sub])),
            }

    batch_tasks = (
        [("letter", n, k, sd) for n in (10, 20) for k in (1, 2, 3) for sd in seeds]
        + [("wbcd", n, k, sd) for n in (10, 20) for k in (1, 2, 3) for sd in seeds]
    )
    print(f"[Suite C2] Running {len(batch_tasks)} batched deletion cells ...", flush=True)
    batch_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for idx, r in enumerate(ex.map(_run_batched_deletion_cell, batch_tasks), 1):
            batch_rows.append(r)
            if idx % 15 == 0 or idx == len(batch_tasks):
                print(f"  [Suite C2] progress: {idx}/{len(batch_tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    batch_summary: Dict[str, Any] = {}
    for ds, n_list in (("letter", (10, 20)), ("wbcd", (10, 20))):
        batch_summary[ds] = {}
        for n in n_list:
            batch_summary[ds][str(n)] = {}
            for k in (1, 2, 3):
                sub = [r for r in batch_rows if r["dataset"] == ds and r["num_clients"] == n and r["k_batch"] == k]
                batch_summary[ds][str(n)][str(k)] = {
                    "retrain_accuracy": _summary_stats([r["retrain_acc"] for r in sub]),
                    "momentum_accuracy": _summary_stats([r["momentum_acc"] for r in sub]),
                    "exact_set_match_rate": float(np.mean([r["exact_set_match"] for r in sub])),
                    "client0_top1_rate": float(np.mean([r["top1_client0"] for r in sub])),
                    "batch_precision_at_k": float(np.mean([r["batch_precision_at_k"] for r in sub])),
                    "requester_anonymity_set_size": k,
                }

    elapsed = time.perf_counter() - t0
    print(f"[Suite C] Completed in {elapsed:.1f}s", flush=True)
    return {
        "total_seconds": elapsed,
        "dp_cohort_scaling_letter_dir01": dp_summary,
        "batched_deletion_dir01": batch_summary,
    }


def main() -> None:
    out_path = PROJECT_ROOT / "logs" / "review_fixes" / "professor_revisions_validation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {}
    if out_path.exists():
        payload = json.loads(out_path.read_text(encoding="utf-8"))

    t_all = time.perf_counter()

    suite_b = evaluate_suite_b_crypto_comm_compute()
    payload["suite_b_crypto_compute_and_comm"] = suite_b
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Saved Suite B -> {out_path}]", flush=True)

    suite_c = evaluate_suite_c_privileged_mitigations()
    payload["suite_c_privileged_mitigations"] = suite_c
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Saved Suite C -> {out_path}]", flush=True)

    suite_a = evaluate_suite_a_client_scaling()
    payload["suite_a_client_scaling_heterogeneous"] = suite_a
    payload["total_wall_seconds"] = time.perf_counter() - t_all
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved complete validation results to {out_path} in {payload['total_wall_seconds']:.1f}s")


if __name__ == "__main__":
    main()
