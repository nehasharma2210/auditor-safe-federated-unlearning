"""Generate a small, genuine repeated-client protected-certificate pilot."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import shutil
import sys
import time
import uuid
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from torch.utils.data import Subset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from certificates.authentication import (
    create_signature_record,
    verify_signature_record,
)
from certificates.commitments import verify_complete_opening
from certificates.protected_certificate import (
    generate_protected_certificate,
    validate_protected_certificate,
)
from certificates.registry_integrity import (
    append_registry_event,
    verify_registry_log,
)
from data.download import load_cifar10
from data.partition import partition_dataset
from data.preprocess import get_test_transform, get_train_transform
from scripts.run_full_research_pipeline import (
    DEFAULT_SEEDS,
    _atomic_json,
    _cap_partition,
    _fit_fedavg,
    _now_utc,
    _package_version,
    _peak_rss_bytes,
    _seeded_config,
    _sha256_file,
)
from unlearning.federaser import HistoricalUpdates, federaser_unlearn
from unlearning.verify_unlearning import compare_models
from utils.seed import set_seed

EXTRA_SEEDS = (2025, 7319, 8675309, 31415, 27182)
SEEDS = (*DEFAULT_SEEDS, *EXTRA_SEEDS)
NUM_CLIENTS = 10
SCHEDULE_SEED = 880021
BOOTSTRAP_REPETITIONS = 1000


def _wilson_interval(successes: int, trials: int) -> list[float] | None:
    if trials <= 0:
        return None
    z = 1.959963984540054
    estimate = successes / trials
    denominator = 1 + z * z / trials
    center = (estimate + z * z / (2 * trials)) / denominator
    half_width = (
        z
        * ((estimate * (1 - estimate) / trials) + z * z / (4 * trials**2))
        ** 0.5
        / denominator
    )
    return [max(0.0, center - half_width), min(1.0, center + half_width)]


def _balanced_pair_trials(
    records: list[dict[str, Any]],
    k: int,
    repetitions: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    if k < 2:
        return {
            "k": k,
            "status": "NOT_APPLICABLE",
            "reason": "One event cannot form an event-pair linkage decision.",
        }

    by_seed_client = {
        (int(record["seed"]), int(record["client_id"])): record
        for record in records
    }
    seeds = sorted({int(record["seed"]) for record in records})
    clients = sorted({int(record["client_id"]) for record in records})
    commitment_confusion = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    model_hash_confusion = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}

    for _ in range(repetitions):
        client_id = int(rng.choice(clients))
        selected_seeds = rng.choice(seeds, size=k, replace=False)
        positive = [
            by_seed_client[(int(seed), client_id)]
            for seed in selected_seeds
        ]
        selected_clients = rng.choice(clients, size=k, replace=False)
        negative = [
            by_seed_client[(int(seed), int(client))]
            for seed, client in zip(selected_seeds, selected_clients)
        ]
        for truth, sample in ((True, positive), (False, negative)):
            commitment_link = len({
                record["client_commitment"] for record in sample
            }) == 1
            model_hash_link = len({
                record["original_model_hash"] for record in sample
            }) == 1
            for name, prediction in (
                ("commitment", commitment_link),
                ("original_model_hash", model_hash_link),
            ):
                confusion = (
                    commitment_confusion
                    if name == "commitment"
                    else model_hash_confusion
                )
                if truth and prediction:
                    confusion["tp"] += 1
                elif truth:
                    confusion["fn"] += 1
                elif prediction:
                    confusion["fp"] += 1
                else:
                    confusion["tn"] += 1

    def summarize(confusion: dict[str, int]) -> dict[str, Any]:
        positive_count = confusion["tp"] + confusion["fn"]
        negative_count = confusion["tn"] + confusion["fp"]
        tpr = confusion["tp"] / positive_count
        fpr = confusion["fp"] / negative_count
        balanced_accuracy = (tpr + 1 - fpr) / 2
        return {
            **confusion,
            "true_positive_rate": tpr,
            "false_positive_rate": fpr,
            "false_negative_rate": 1 - tpr,
            "balanced_accuracy": balanced_accuracy,
            "advantage_over_balanced_random": balanced_accuracy - 0.5,
            "tpr_wilson_95": _wilson_interval(
                confusion["tp"], positive_count
            ),
            "fpr_wilson_95": _wilson_interval(
                confusion["fp"], negative_count
            ),
        }

    return {
        "k": k,
        "status": "MEASURED",
        "repetitions_per_class": repetitions,
        "positive_definition": (
            "k certificates for the same client across k distinct model seeds"
        ),
        "negative_definition": (
            "k distinct clients, one from each of the same k model seeds as "
            "the paired positive sample"
        ),
        "client_commitment_equality_rule": summarize(
            commitment_confusion
        ),
        "original_model_hash_equality_rule": summarize(
            model_hash_confusion
        ),
        "confidence_interval_caveat": (
            "Wilson intervals quantify repeated draws from this fixed pilot "
            "corpus; event samples overlap and the intervals are not "
            "population-level independent-training confidence intervals."
        ),
    }


def _pairwise_metadata_metrics(
    records: list[dict[str, Any]], field: str
) -> dict[str, Any]:
    confusion = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for left, right in combinations(records, 2):
        same_client = left["client_id"] == right["client_id"]
        predicted_same = left[field] == right[field]
        if same_client and predicted_same:
            confusion["tp"] += 1
        elif same_client:
            confusion["fn"] += 1
        elif predicted_same:
            confusion["fp"] += 1
        else:
            confusion["tn"] += 1
    positive_count = confusion["tp"] + confusion["fn"]
    negative_count = confusion["tn"] + confusion["fp"]
    tpr = confusion["tp"] / positive_count if positive_count else 0.0
    fpr = confusion["fp"] / negative_count if negative_count else 0.0
    balanced_accuracy = (tpr + 1 - fpr) / 2
    return {
        **confusion,
        "true_positive_rate": tpr,
        "false_positive_rate": fpr,
        "false_negative_rate": 1 - tpr,
        "balanced_accuracy": balanced_accuracy,
        "advantage_over_balanced_random": balanced_accuracy - 0.5,
        "tpr_wilson_95": _wilson_interval(confusion["tp"], positive_count),
        "fpr_wilson_95": _wilson_interval(confusion["fp"], negative_count),
        "confidence_interval_caveat": (
            "Pairs overlap in events and are not independent; intervals are "
            "descriptive for this fixed corpus."
        ),
    }


def _composition_analysis(
    records: list[dict[str, Any]],
    num_clients: int,
    repetitions: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    identity_trials = []
    for _ in range(repetitions):
        record = records[int(rng.integers(0, len(records)))]
        guess = int(rng.integers(0, num_clients))
        identity_trials.append(guess == int(record["client_id"]))
    identity_successes = sum(identity_trials)
    identity_accuracy = identity_successes / len(identity_trials)
    pair_results = [
        _balanced_pair_trials(records, k, repetitions, rng)
        for k in (1, 2, 3, 5, 10)
    ]
    return {
        "study_design": {
            "event_count": len(records),
            "client_count": num_clients,
            "independent_model_seed_count": len({
                int(record["seed"]) for record in records
            }),
            "fixed_client_partition_across_seeds": True,
            "one_deletion_per_client_per_model_seed": True,
            "sequential_redeletion_of_same_checkpoint": False,
        },
        "threat_models": {
            "certificate_only": (
                "Reads protected certificate JSON only; has no salt, model "
                "weights, client partition, or ground-truth mapping."
            ),
            "public_registry": (
                "Reads protected certificates, Ed25519 sidecars, signed "
                "hash-chain entries, and signed checkpoint; no signing key."
            ),
            "privileged_model_or_partition_access": (
                "Not evaluated in this certificate-composition pilot."
            ),
        },
        "identity_guess": {
            "attacker": (
                "Uniformly guesses one of ten client IDs without using "
                "private ground truth."
            ),
            "successes": identity_successes,
            "trials": len(identity_trials),
            "accuracy": identity_accuracy,
            "random_chance": 1 / num_clients,
            "advantage_over_random": identity_accuracy - 1 / num_clients,
            "wilson_95": _wilson_interval(
                identity_successes, len(identity_trials)
            ),
        },
        "same_client_linkage_by_k": pair_results,
        "all_event_pair_metadata_linkage": {
            "client_commitment_equality_rule": _pairwise_metadata_metrics(
                records, "client_commitment"
            ),
            "original_model_hash_equality_rule": _pairwise_metadata_metrics(
                records, "original_model_hash"
            ),
        },
        "information_exposed": [
            "opaque event ID and sequence",
            "timestamp and method",
            "keyed client commitment",
            "original and unlearned model hashes",
            "deletion-request hash",
            "metric commitments and verification outcome",
            "signed registry sequence and certificate digest",
        ],
        "information_not_exposed": [
            "raw client ID",
            "commitment salt",
            "raw verification metrics",
            "client training partition",
            "model weights to the certificate-only attacker",
        ],
    }


def _unique_output_dir(root: Path) -> Path:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    output = root / run_id
    output.mkdir(parents=True, exist_ok=False)
    return output


def _stage_federaser_original_model(
    original_model_path: Path, model_dir: Path
) -> Path:
    if not original_model_path.is_file():
        raise FileNotFoundError(
            f"Original FedAvg checkpoint not found: {original_model_path}"
        )
    model_dir.mkdir(parents=True, exist_ok=True)
    staged_path = model_dir / "global_model_final.pt"
    shutil.copy2(original_model_path, staged_path)
    return staged_path


def _run(args: argparse.Namespace) -> Path:
    with args.config.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Configuration YAML must contain a mapping.")
    if int(config["num_clients"]) != NUM_CLIENTS:
        raise ValueError(
            "This pilot's balanced identity/linkage controls require exactly 10 clients."
        )

    config.update({
        "num_rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "batch_size": args.batch_size,
    })
    output_dir = _unique_output_dir(args.output_root.resolve())
    public_dir = output_dir / "public"
    cert_dir = public_dir / "certificates"
    signature_dir = public_dir / "signatures"
    evaluation_dir = output_dir / "research_evaluation"
    private_internal_dir = output_dir / "issuer_internal"
    for directory in (cert_dir, signature_dir, evaluation_dir, private_internal_dir):
        directory.mkdir(parents=True, exist_ok=True)

    dataset_archive = PROJECT_ROOT / config["data_dir"] / "cifar-10-python.tar.gz"
    if not dataset_archive.is_file():
        raise FileNotFoundError(f"CIFAR-10 archive not found: {dataset_archive}")
    train_dataset = load_cifar10(
        PROJECT_ROOT / config["data_dir"], True, get_train_transform()
    )
    train_eval_dataset = load_cifar10(
        PROJECT_ROOT / config["data_dir"], True, get_test_transform()
    )
    test_dataset = load_cifar10(
        PROJECT_ROOT / config["data_dir"], False, get_test_transform()
    )
    test_dataset = Subset(
        test_dataset, range(min(args.test_samples, len(test_dataset)))
    )

    # Keep the same IID client data across seeds; vary only model/training RNG.
    full_partitions = partition_dataset(
        train_dataset, NUM_CLIENTS, "iid", seed=42
    )
    partitions = [
        _cap_partition(
            partition, args.samples_per_client, seed=42,
            labels=train_dataset.targets,
        )
        for partition in full_partitions
    ]
    if any(not partition.indices for partition in partitions):
        raise ValueError("Pilot generated an empty client partition.")

    private_key = Ed25519PrivateKey.generate()
    public_key = private_key.public_key()
    public_key_bytes = public_key.public_bytes(
        serialization.Encoding.PEM,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    (public_dir / "registry_public_key.pem").write_bytes(public_key_bytes)
    registry_path = public_dir / "event_registry.jsonl"
    checkpoint_path = public_dir / "event_registry.jsonl.checkpoint.json"

    schedule_rng = np.random.default_rng(SCHEDULE_SEED)
    ground_truth_path = evaluation_dir / "event_ground_truth.csv"
    raw_metrics_path = evaluation_dir / "event_metrics.csv"
    records_for_analysis: list[dict[str, Any]] = []
    run_started = time.perf_counter()
    manifest = {
        "status": "running",
        "experiment": "repeated_same_client_protected_certificate_pilot",
        "created_at_utc": _now_utc(),
        "scope": (
            "Exploratory low-data pilot: ten independent 1-round models, "
            "ten clients, eight CIFAR-10 training samples per client, one "
            "local epoch, and a 128-example test subset. This is not a "
            "canonical CIFAR-10 performance or privacy-generalization result."
        ),
        "event_semantics": (
            "One deletion event per client for each independently trained "
            "model seed; client partitions are fixed across seeds. Events "
            "are not sequential deletions from one already-unlearned model."
        ),
        "seeds": list(SEEDS),
        "target_clients": NUM_CLIENTS,
        "partition_type": "iid",
        "partition_seed": 42,
        "partition_sha256": _partition_sha256(partitions),
        "rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "samples_per_client": args.samples_per_client,
        "test_samples": len(test_dataset),
        "randomized_event_order": True,
        "schedule_rng_seed_recorded_for_reproduction": SCHEDULE_SEED,
        "dataset_archive_sha256": _sha256_file(dataset_archive),
        "dataset_archive_bytes": dataset_archive.stat().st_size,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "torchvision": _package_version("torchvision"),
            "cryptography": _package_version("cryptography"),
            "peak_rss_before_bytes": _peak_rss_bytes(),
        },
        "event_count": 0,
        "events": [],
    }
    _atomic_json(output_dir / "run_manifest.json", manifest)

    with (
        ground_truth_path.open("w", newline="", encoding="utf-8") as ground_truth_stream,
        raw_metrics_path.open("w", newline="", encoding="utf-8") as metrics_stream,
    ):
        truth_writer = csv.DictWriter(
            ground_truth_stream,
            fieldnames=["event_sequence", "event_id", "client_id", "seed"],
        )
        metrics_writer = csv.DictWriter(
            metrics_stream,
            fieldnames=[
                "event_sequence",
                "event_id",
                "client_id",
                "seed",
                "original_global_accuracy",
                "unlearned_global_accuracy",
                "original_forget_accuracy",
                "unlearned_forget_accuracy",
                "forgetting_score",
                "weight_divergence_mean_l2",
                "prediction_agreement_forget_set",
            ],
        )
        truth_writer.writeheader()
        metrics_writer.writeheader()

        for seed in SEEDS:
            seed_dir = output_dir / "training_runs" / f"seed_{seed}"
            model_dir = seed_dir / "models"
            model_dir.mkdir(parents=True, exist_ok=True)
            seed_config = _seeded_config(config, seed)
            original_fit = _fit_fedavg(
                partitions,
                train_dataset,
                test_dataset,
                seed_config,
                seed,
                seed_dir / "original_fit",
                save_history=True,
                resume=False,
            )
            original_model_path = Path(original_fit["model_path"])
            history_path = Path(original_fit["history_path"])
            _stage_federaser_original_model(original_model_path, model_dir)
            deletion_order = [
                int(client_id)
                for client_id in schedule_rng.permutation(NUM_CLIENTS)
            ]

            for client_id in deletion_order:
                sequence = len(records_for_analysis) + 1
                unlearned_path = (
                    model_dir / f"unlearned_event_{sequence:04d}.pt"
                )
                unlearning_config = dict(seed_config)
                unlearning_config["model_save_dir"] = str(model_dir)
                unlearning_config["historical_updates_path"] = str(history_path)
                unlearn_start = time.perf_counter()
                unlearning_log = federaser_unlearn(
                    client_id,
                    HistoricalUpdates.load_from_disk(history_path),
                    partitions,
                    train_dataset,
                    test_dataset,
                    unlearning_config,
                    unlearned_path,
                )
                unlearning_runtime = time.perf_counter() - unlearn_start

                deletion_path = private_internal_dir / (
                    f"deletion_request_event_{sequence:04d}.json"
                )
                _atomic_json(
                    deletion_path,
                    {
                        "client_id": client_id,
                        "seed": seed,
                        "event_sequence": sequence,
                        "reason": "Controlled repeated-event composition pilot",
                        "created_at_utc": _now_utc(),
                    },
                )
                comparison = compare_models(
                    original_model_path,
                    unlearned_path,
                    test_dataset,
                    partitions[client_id],
                    train_eval_dataset,
                    seed_config,
                )
                certificate, salt_hex = generate_protected_certificate(
                    client_id,
                    deletion_path,
                    original_model_path,
                    unlearned_path,
                    comparison,
                    method="federaser",
                    event_sequence=sequence,
                )
                validation = validate_protected_certificate(certificate)
                if not validation["valid"]:
                    raise ValueError(
                        f"Generated protected certificate is invalid: {validation['errors']}"
                    )
                opening = verify_complete_opening(
                    certificate,
                    client_id=client_id,
                    metrics={
                        key: value
                        for key, value in comparison.items()
                        if isinstance(value, (int, float))
                        and not isinstance(value, bool)
                    },
                    salt_hex=salt_hex,
                )
                if not opening.get("valid"):
                    raise ValueError(
                        f"Generated certificate opening did not verify at event {sequence}"
                    )

                cert_path = cert_dir / f"event_{sequence:04d}.json"
                _atomic_json(cert_path, certificate)
                signature_record = create_signature_record(certificate, private_key)
                verify_signature_record(
                    certificate, signature_record, public_key
                )
                signature_path = signature_dir / f"event_{sequence:04d}.json"
                _atomic_json(signature_path, signature_record)
                append_registry_event(
                    registry_path,
                    certificate,
                    private_key,
                    checkpoint_path=checkpoint_path,
                )

                record = {
                    "event_sequence": sequence,
                    "event_id": certificate["event_id"],
                    "client_id": client_id,
                    "seed": seed,
                    "client_commitment": certificate["client_commitment"],
                    "original_model_hash": certificate["original_model_hash"],
                    "unlearned_model_hash": certificate["unlearned_model_hash"],
                    "deletion_request_hash": certificate["deletion_request_hash"],
                    "method": certificate["method"],
                    "verification_outcome": certificate["verification_outcome"],
                    "unlearning_runtime_seconds": unlearning_runtime,
                    "calibration_epochs": unlearning_log["calibration_epochs"],
                }
                records_for_analysis.append(record)
                truth_writer.writerow({
                    "event_sequence": sequence,
                    "event_id": certificate["event_id"],
                    "client_id": client_id,
                    "seed": seed,
                })
                metrics_writer.writerow({
                    "event_sequence": sequence,
                    "event_id": certificate["event_id"],
                    "client_id": client_id,
                    "seed": seed,
                    **{
                        key: comparison[key]
                        for key in (
                            "original_global_accuracy",
                            "unlearned_global_accuracy",
                            "original_forget_accuracy",
                            "unlearned_forget_accuracy",
                            "forgetting_score",
                            "weight_divergence_mean_l2",
                            "prediction_agreement_forget_set",
                        )
                    },
                })
                metrics_stream.flush()
                ground_truth_stream.flush()

                # Salt is deliberately not written to disk or the public outputs.
                del salt_hex, opening
                manifest["event_count"] = sequence
                manifest["events"].append({
                    "sequence": sequence,
                    "event_id": certificate["event_id"],
                    "seed": seed,
                    "unlearned_model_sha256": _sha256_file(unlearned_path),
                    "verification_outcome": certificate["verification_outcome"],
                    "unlearning_runtime_seconds": unlearning_runtime,
                })
                _atomic_json(output_dir / "run_manifest.json", manifest)
                print(
                    f"event={sequence}/100 seed={seed} client={client_id} "
                    f"unlearning={unlearning_runtime:.2f}s",
                    flush=True,
                )
    all_certificates = {
        json.loads(path.read_text(encoding="utf-8"))["event_id"]: json.loads(
            path.read_text(encoding="utf-8")
        )
        for path in sorted(cert_dir.glob("event_*.json"))
    }
    registry_state = verify_registry_log(
        registry_path,
        public_key,
        checkpoint_path=checkpoint_path,
        certificates_by_id=all_certificates,
    )
    if registry_state["event_count"] != len(SEEDS) * NUM_CLIENTS:
        raise ValueError("Signed registry count does not match generated events.")

    analysis = _composition_analysis(
        records_for_analysis,
        NUM_CLIENTS,
        BOOTSTRAP_REPETITIONS,
        np.random.default_rng(20261105),
    )
    analysis["registry_verification"] = registry_state
    analysis["run_scope"] = manifest["scope"]
    _atomic_json(evaluation_dir / "composition_analysis.json", analysis)
    manifest.update({
        "status": "complete",
        "completed_at_utc": _now_utc(),
        "elapsed_seconds": time.perf_counter() - run_started,
        "peak_rss_after_bytes": _peak_rss_bytes(),
        "registry_verification": registry_state,
        "composition_analysis": "research_evaluation/composition_analysis.json",
        "ground_truth": "research_evaluation/event_ground_truth.csv",
        "raw_metrics": "research_evaluation/event_metrics.csv",
        "salts_persisted": False,
        "private_signing_key_persisted": False,
    })
    _atomic_json(output_dir / "run_manifest.json", manifest)
    print(f"\nRepeated-event pilot complete: {output_dir}", flush=True)
    return output_dir


def _partition_sha256(partitions) -> str:
    import hashlib

    payload = json.dumps(
        [[p.client_id, p.indices] for p in partitions],
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config" / "config.yaml")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "logs" / "repeated_client_pilot")
    parser.add_argument("--samples-per-client", type=int, default=8)
    parser.add_argument("--test-samples", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if min(
        args.samples_per_client, args.test_samples, args.rounds,
        args.local_epochs, args.batch_size,
    ) <= 0:
        parser.error("sample counts, rounds, epochs, and batch size must be positive")
    _run(args)


if __name__ == "__main__":
    main()
