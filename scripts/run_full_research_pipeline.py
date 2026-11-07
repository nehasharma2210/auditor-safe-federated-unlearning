"""Reproducible, non-overwriting FedAvg/FedEraser/retraining experiments."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import pickle
import platform
import random
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from scipy import stats
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.download import load_cifar10
from data.partition import ClientPartition, partition_dataset
from data.preprocess import get_test_transform, get_train_transform
from models.cnn import get_model
from training.evaluate import evaluate
from training.fedavg import fedavg_aggregate
from training.local_train import local_train
from unlearning.federaser import HistoricalUpdates, federaser_unlearn
from utils.seed import set_seed

DEFAULT_SEEDS = (42, 123, 2024, 3407, 5678)
PARTITION_TYPES = ("iid", "dirichlet_alpha_0.5", "dirichlet_alpha_0.1")
TARGET_CLIENT = 0


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, default=str)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _atomic_torch_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        torch.save(payload, temporary_path)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_dataset_archive_sha256(
    manifest: dict[str, Any], dataset_archive: Path
) -> None:
    expected_hash = manifest.get("dataset_archive_sha256")
    if not isinstance(expected_hash, str) or not expected_hash:
        raise ValueError(
            "Cannot resume run: manifest has no dataset archive SHA-256."
        )
    if not dataset_archive.is_file():
        raise FileNotFoundError(
            f"Cannot resume run: dataset archive is missing at {dataset_archive}"
        )
    actual_hash = _sha256_file(dataset_archive)
    if actual_hash != expected_hash:
        raise ValueError(
            "Cannot resume run: dataset archive SHA-256 mismatch "
            f"(expected {expected_hash}, found {actual_hash})."
        )


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _peak_rss_bytes() -> int | None:
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        process = kernel32.GetCurrentProcess()
        if not psapi.GetProcessMemoryInfo(
            process, ctypes.byref(counters), counters.cb
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(counters.PeakWorkingSetSize)

    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if platform.system() == "Darwin" else peak * 1024)


def _package_version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _cap_partition(
    partition: ClientPartition,
    max_samples: int | None,
    seed: int,
    labels: list[int] | np.ndarray,
) -> ClientPartition:
    if max_samples is None or len(partition.indices) <= max_samples:
        return partition
    rng = np.random.default_rng(seed + partition.client_id)
    selected = sorted(
        int(index)
        for index in rng.choice(partition.indices, max_samples, replace=False)
    )
    labels_in_client = np.asarray(labels)[selected]
    class_distribution = {
        int(label): int(count)
        for label, count in zip(
            *np.unique(labels_in_client, return_counts=True)
        )
    }
    return ClientPartition(
        client_id=partition.client_id,
        indices=selected,
        num_samples=len(selected),
        class_distribution=class_distribution,
    )


def _partition_digest(partitions: list[ClientPartition]) -> str:
    return _canonical_sha256(
        [[partition.client_id, partition.indices] for partition in partitions]
    )


def _classification_metrics(
    model: torch.nn.Module,
    dataset: Any,
    batch_size: int,
    num_classes: int,
) -> dict[str, Any]:
    if len(dataset) == 0:
        raise ValueError("Cannot evaluate an empty dataset.")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    loss_sum = 0.0
    sample_count = 0
    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images)
            loss_sum += float(
                torch.nn.functional.cross_entropy(
                    logits, labels, reduction="sum"
                ).item()
            )
            predictions = logits.argmax(dim=1)
            flat = labels.to(torch.int64) * num_classes + predictions.to(
                torch.int64
            )
            confusion += torch.bincount(
                flat, minlength=num_classes * num_classes
            ).reshape(num_classes, num_classes)
            sample_count += int(labels.numel())

    true_positive = confusion.diag().to(torch.float64)
    support = confusion.sum(dim=1).to(torch.float64)
    predicted = confusion.sum(dim=0).to(torch.float64)
    recall = torch.where(support > 0, true_positive / support, 0.0)
    precision = torch.where(predicted > 0, true_positive / predicted, 0.0)
    f1 = torch.where(
        precision + recall > 0,
        2 * precision * recall / (precision + recall),
        0.0,
    )
    supported = support > 0
    return {
        "sample_count": sample_count,
        "accuracy": float(true_positive.sum().item() / sample_count),
        "loss": loss_sum / sample_count,
        "balanced_accuracy": float(recall[supported].mean().item()),
        "macro_precision": float(precision[supported].mean().item()),
        "macro_recall": float(recall[supported].mean().item()),
        "macro_f1": float(f1[supported].mean().item()),
        "class_support": [int(value) for value in support.tolist()],
    }


def _model_distance(model_state: dict[str, torch.Tensor],
                    reference_state: dict[str, torch.Tensor]) -> dict[str, float]:
    numerator_sq = 0.0
    denominator_sq = 0.0
    for key, reference in reference_state.items():
        if not torch.is_floating_point(reference):
            continue
        difference = model_state[key].to(torch.float64) - reference.to(
            torch.float64
        )
        numerator_sq += float(torch.sum(difference * difference).item())
        denominator_sq += float(
            torch.sum(reference.to(torch.float64) ** 2).item()
        )
    distance = numerator_sq**0.5
    reference_norm = denominator_sq**0.5
    return {
        "floating_state_l2": distance,
        "relative_floating_state_l2": (
            distance / reference_norm if reference_norm else 0.0
        ),
    }


def _load_training_checkpoint(
    path: Path,
    model: torch.nn.Module,
    history: HistoricalUpdates | None,
    updates_dir: Path,
) -> tuple[int, list[dict[str, Any]], float]:
    numpy_core = getattr(np, "_core", None)
    if numpy_core is None:
        numpy_core = np.core
    legacy_numpy_globals = [
        numpy_core.multiarray._reconstruct,
        np.ndarray,
        np.dtype,
        type(np.dtype(np.uint32)),
    ]
    try:
        with torch.serialization.safe_globals(legacy_numpy_globals):
            checkpoint = torch.load(
                path, map_location="cpu", weights_only=True
            )
    except (EOFError, OSError, pickle.UnpicklingError, RuntimeError, ValueError) as error:
        raise ValueError(
            f"Unable to safely load training checkpoint: {path}"
        ) from error
    if not isinstance(checkpoint, dict):
        raise ValueError("Training checkpoint must contain a mapping.")
    if checkpoint.get("checkpoint_schema_version", 1) not in (1, 2):
        raise ValueError("Training checkpoint schema version is unsupported.")
    required_fields = {
        "completed_rounds",
        "model_state",
        "rounds",
        "python_rng_state",
        "numpy_rng_state",
        "torch_rng_state",
    }
    if not required_fields.issubset(checkpoint):
        missing_fields = sorted(required_fields - set(checkpoint))
        raise ValueError(
            f"Training checkpoint is missing fields: {missing_fields}"
        )
    completed_rounds = checkpoint["completed_rounds"]
    model_state = checkpoint["model_state"]
    rounds = checkpoint["rounds"]
    elapsed_seconds = checkpoint.get("elapsed_seconds", 0.0)
    if (
        isinstance(completed_rounds, bool)
        or not isinstance(completed_rounds, int)
        or completed_rounds < 0
    ):
        raise ValueError("Training checkpoint completed_rounds is invalid.")
    if not isinstance(model_state, dict) or not model_state or any(
        not isinstance(name, str) or not isinstance(value, torch.Tensor)
        for name, value in model_state.items()
    ):
        raise ValueError("Training checkpoint model_state is invalid.")
    if (
        not isinstance(rounds, list)
        or len(rounds) != completed_rounds
        or not all(isinstance(item, dict) for item in rounds)
    ):
        raise ValueError("Training checkpoint rounds are invalid.")
    if (
        isinstance(elapsed_seconds, bool)
        or not isinstance(elapsed_seconds, (int, float))
        or not np.isfinite(elapsed_seconds)
        or elapsed_seconds < 0
    ):
        raise ValueError("Training checkpoint elapsed_seconds is invalid.")

    model.load_state_dict(checkpoint["model_state"])
    if history is not None:
        for round_idx in range(1, completed_rounds + 1):
            update_path = updates_dir / f"round_{round_idx:04d}.pt"
            round_updates = torch.load(
                update_path, map_location="cpu", weights_only=True
            )
            for client_id, delta in round_updates.items():
                history.save_update(int(client_id), round_idx, delta)
    try:
        random.setstate(checkpoint["python_rng_state"])
        numpy_state = checkpoint["numpy_rng_state"]
        if isinstance(numpy_state, dict):
            keys = numpy_state.get("keys")
            if (
                not isinstance(keys, torch.Tensor)
                or keys.ndim != 1
                or keys.numel() != 624
                or not isinstance(numpy_state.get("algorithm"), str)
            ):
                raise ValueError("Training checkpoint NumPy RNG state is invalid.")
            numpy_state = (
                numpy_state["algorithm"],
                keys.cpu().numpy().astype(np.uint32),
                int(numpy_state["position"]),
                int(numpy_state["has_gauss"]),
                float(numpy_state["cached_gaussian"]),
            )
        elif not (
            isinstance(numpy_state, tuple) and len(numpy_state) == 5
        ):
            raise ValueError("Training checkpoint NumPy RNG state is invalid.")
        np.random.set_state(numpy_state)
        torch_rng_state = checkpoint["torch_rng_state"]
        if not isinstance(torch_rng_state, torch.Tensor):
            raise ValueError("Training checkpoint PyTorch RNG state is invalid.")
        torch.set_rng_state(torch_rng_state.cpu())
    except (TypeError, ValueError, KeyError) as error:
        raise ValueError("Training checkpoint RNG state is invalid.") from error
    return (
        completed_rounds,
        rounds,
        float(elapsed_seconds),
    )


def _numpy_rng_state_for_checkpoint() -> dict[str, Any]:
    algorithm, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "algorithm": algorithm,
        "keys": torch.from_numpy(keys.astype(np.int64)),
        "position": int(position),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached_gaussian),
    }


def _seeded_config(base_config: dict[str, Any], seed: int) -> dict[str, Any]:
    seeded_config = dict(base_config)
    seeded_config["seed"] = seed
    return seeded_config


def _fit_fedavg(
    partitions: list[ClientPartition],
    train_dataset: Any,
    test_dataset: Any,
    config: dict[str, Any],
    seed: int,
    output_dir: Path,
    *,
    save_history: bool,
    resume: bool = True,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "training_state.pt"
    updates_dir = output_dir / "round_updates"
    history = HistoricalUpdates() if save_history else None
    set_seed(seed)
    model = get_model(num_classes=int(config.get("num_classes", 10)))
    start_round = 1
    rounds: list[dict[str, Any]] = []
    elapsed_before_resume = 0.0
    if resume and checkpoint_path.exists():
        completed_rounds, rounds, elapsed_before_resume = _load_training_checkpoint(
            checkpoint_path, model, history, updates_dir
        )
        start_round = completed_rounds + 1

    total_start = time.perf_counter()
    for round_idx in range(start_round, int(config["num_rounds"]) + 1):
        round_start = time.perf_counter()
        global_state = model.state_dict()
        client_updates = []
        client_deltas: dict[int, dict[str, torch.Tensor]] = {}
        client_losses = []
        for partition in partitions:
            state, sample_count, loss = local_train(
                model, partition.indices, train_dataset, config
            )
            delta = {
                key: state[key].float() - global_state[key].float()
                for key in state
                if global_state[key].dtype.is_floating_point
            }
            if history is not None:
                history.save_update(partition.client_id, round_idx, delta)
                client_deltas[partition.client_id] = delta
            client_updates.append((state, sample_count))
            client_losses.append(loss)
        model.load_state_dict(fedavg_aggregate(model, client_updates))
        accuracy, test_loss = evaluate(model, test_dataset, config)
        rounds.append({
            "round": round_idx,
            "mean_client_train_loss": float(np.mean(client_losses)),
            "test_accuracy": accuracy,
            "test_loss": test_loss,
            "elapsed_seconds": time.perf_counter() - round_start,
        })
        if history is not None:
            _atomic_torch_save(
                client_deltas,
                updates_dir / f"round_{round_idx:04d}.pt",
            )
        _atomic_torch_save(
            {
                "checkpoint_schema_version": 2,
                "completed_rounds": round_idx,
                "model_state": model.state_dict(),
                "rounds": rounds,
                "python_rng_state": random.getstate(),
                "numpy_rng_state": _numpy_rng_state_for_checkpoint(),
                "torch_rng_state": torch.get_rng_state(),
                "elapsed_seconds": elapsed_before_resume
                + time.perf_counter()
                - total_start,
            },
            checkpoint_path,
        )
        _atomic_json(output_dir / "training_log.json", {"rounds": rounds})

    elapsed = elapsed_before_resume + time.perf_counter() - total_start
    model_path = output_dir / "model_state.pt"
    _atomic_torch_save(model.state_dict(), model_path)
    if history is not None:
        history.save_to_disk(output_dir / "historical_updates.pkl")
    return {
        "model_path": str(model_path),
        "history_path": (
            str(output_dir / "historical_updates.pkl")
            if history is not None
            else None
        ),
        "rounds": rounds,
        "runtime_seconds_this_invocation": elapsed,
        "completed_rounds": len(rounds),
    }


def _load_model(path: Path, num_classes: int) -> torch.nn.Module:
    model = get_model(num_classes=num_classes)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model


def _evaluate_three_models(
    model_paths: dict[str, Path],
    partitions: list[ClientPartition],
    train_eval_dataset: Any,
    test_dataset: Any,
    config: dict[str, Any],
    target_client: int,
) -> dict[str, Any]:
    num_classes = int(config.get("num_classes", 10))
    batch_size = int(config["batch_size"])
    target = next(p for p in partitions if p.client_id == target_client)
    forget_indices = target.indices
    retain_indices = [
        index
        for partition in partitions
        if partition.client_id != target_client
        for index in partition.indices
    ]
    evaluation: dict[str, Any] = {}
    states: dict[str, dict[str, torch.Tensor]] = {}
    for label, path in model_paths.items():
        model = _load_model(path, num_classes)
        states[label] = model.state_dict()
        evaluation[label] = {
            "global_test": _classification_metrics(
                model, test_dataset, batch_size, num_classes
            ),
            "forget_client_train": _classification_metrics(
                model,
                Subset(train_eval_dataset, forget_indices),
                batch_size,
                num_classes,
            ),
            "retain_clients_train": _classification_metrics(
                model,
                Subset(train_eval_dataset, retain_indices),
                batch_size,
                num_classes,
            ),
        }
    evaluation["comparison_metrics"] = {
        "global_test_accuracy_gap_vs_retrain": abs(
            evaluation["federaser"]["global_test"]["accuracy"]
            - evaluation["retraining"]["global_test"]["accuracy"]
        ),
        "global_test_loss_gap_vs_retrain": abs(
            evaluation["federaser"]["global_test"]["loss"]
            - evaluation["retraining"]["global_test"]["loss"]
        ),
        **_model_distance(states["federaser"], states["retraining"]),
        "forget_client_accuracy_delta_vs_retrain": (
            evaluation["federaser"]["forget_client_train"]["accuracy"]
            - evaluation["retraining"]["forget_client_train"]["accuracy"]
        ),
        "retain_client_accuracy_delta_vs_retrain": (
            evaluation["federaser"]["retain_clients_train"]["accuracy"]
            - evaluation["retraining"]["retain_clients_train"]["accuracy"]
        ),
        "global_test_accuracy_degradation_vs_original": (
            evaluation["original"]["global_test"]["accuracy"]
            - evaluation["federaser"]["global_test"]["accuracy"]
        ),
        "forget_client_accuracy_drop_vs_original": (
            evaluation["original"]["forget_client_train"]["accuracy"]
            - evaluation["federaser"]["forget_client_train"]["accuracy"]
        ),
        "retain_client_accuracy_drop_vs_original": (
            evaluation["original"]["retain_clients_train"]["accuracy"]
            - evaluation["federaser"]["retain_clients_train"]["accuracy"]
        ),
    }
    return evaluation


def _cell_settings(config: dict[str, Any], seed: int, partition: str) -> dict[str, Any]:
    return {
        "seed": seed,
        "partition_type": partition,
        "num_clients": int(config["num_clients"]),
        "num_rounds": int(config["num_rounds"]),
        "local_epochs": int(config["local_epochs"]),
        "batch_size": int(config["batch_size"]),
        "learning_rate": float(config["learning_rate"]),
        "momentum": float(config["momentum"]),
        "weight_decay": float(config.get("weight_decay", 0.0)),
        "target_client": TARGET_CLIENT,
    }


def _run_cell(
    run_dir: Path,
    seed: int,
    partition_type: str,
    base_config: dict[str, Any],
    train_dataset: Any,
    train_eval_dataset: Any,
    test_dataset: Any,
    max_samples_per_client: int | None,
    test_limit: int | None,
) -> dict[str, Any]:
    settings = _cell_settings(base_config, seed, partition_type)
    cell_id = f"{partition_type}__seed_{seed}"
    cell_dir = run_dir / "cells" / cell_id
    cell_dir.mkdir(parents=True, exist_ok=True)
    state_path = cell_dir / "cell_state.json"
    cell_state = (
        json.loads(state_path.read_text(encoding="utf-8"))
        if state_path.exists()
        else {"settings": settings, "steps": {}}
    )
    if cell_state["settings"] != settings:
        raise ValueError(f"Cell settings mismatch for existing cell {cell_id}")
    if cell_state.get("status") == "complete":
        result_path = cell_dir / "result.json"
        return json.loads(result_path.read_text(encoding="utf-8"))
    cell_state.update({"status": "running", "started_at_utc": cell_state.get(
        "started_at_utc", _now_utc()
    )})
    _atomic_json(state_path, cell_state)

    raw_partitions = partition_dataset(
        train_dataset,
        int(base_config["num_clients"]),
        partition_type,
        seed,
    )
    partitions = [
        _cap_partition(p, max_samples_per_client, seed, train_dataset.targets)
        for p in raw_partitions
    ]
    if any(not p.indices for p in partitions):
        raise ValueError("Training configuration created an empty client partition.")
    partition_hash = _partition_digest(partitions)
    _atomic_json(
        cell_dir / "partition_manifest.json",
        {
            "partition_type": partition_type,
            "seed": seed,
            "num_clients": len(partitions),
            "partition_sha256": partition_hash,
            "client_sample_counts": [p.num_samples for p in partitions],
            "client_class_distributions": [
                p.class_distribution for p in partitions
            ],
            "sample_cap_per_client": max_samples_per_client,
        },
    )
    effective_test = (
        Subset(test_dataset, range(min(test_limit, len(test_dataset))))
        if test_limit is not None
        else test_dataset
    )
    effective_train_eval = train_eval_dataset

    models_dir = cell_dir / "models"
    original_dir = cell_dir / "original_fit"
    original_record_path = cell_dir / "original_fit.json"
    if not original_record_path.exists():
        original_log = _fit_fedavg(
            partitions,
            train_dataset,
            effective_test,
            base_config,
            seed,
            original_dir,
            save_history=True,
        )
        original_record = {
            **original_log,
            "peak_rss_bytes": _peak_rss_bytes(),
            "model_sha256": _sha256_file(Path(original_log["model_path"])),
            "history_bytes": Path(original_log["history_path"]).stat().st_size,
        }
        _atomic_json(original_record_path, original_record)
    else:
        original_record = json.loads(
            original_record_path.read_text(encoding="utf-8")
        )
    cell_state["steps"]["original_fedavg"] = "complete"
    _atomic_json(state_path, cell_state)

    models_dir.mkdir(parents=True, exist_ok=True)
    original_model_path = models_dir / "global_model_final.pt"
    if not original_model_path.exists():
        import shutil

        shutil.copy2(original_record["model_path"], original_model_path)
    history_path = Path(original_record["history_path"])
    if not history_path.exists():
        raise FileNotFoundError(f"Resumable FedAvg history missing: {history_path}")

    target_partition = next(
        p for p in partitions if p.client_id == TARGET_CLIENT
    )
    federaser_path = models_dir / "federaser_unlearned_client_0.pt"
    federaser_record_path = cell_dir / "federaser.json"
    if not federaser_record_path.exists():
        unlearning_config = _seeded_config(base_config, seed)
        unlearning_config["partition_type"] = partition_type
        unlearning_config["model_save_dir"] = str(models_dir)
        unlearning_config["historical_updates_path"] = str(history_path)
        history = HistoricalUpdates.load_from_disk(history_path)
        before_rss = _peak_rss_bytes()
        start = time.perf_counter()
        federaser_log = federaser_unlearn(
            TARGET_CLIENT,
            history,
            partitions,
            train_dataset,
            effective_test,
            unlearning_config,
            federaser_path,
        )
        _atomic_json(
            federaser_record_path,
            {
                **federaser_log,
                "runtime_seconds": time.perf_counter() - start,
                "peak_rss_bytes_before": before_rss,
                "peak_rss_bytes_after": _peak_rss_bytes(),
                "model_sha256": _sha256_file(federaser_path),
            },
        )
    else:
        federaser_log = json.loads(
            federaser_record_path.read_text(encoding="utf-8")
        )
    cell_state["steps"]["federaser"] = "complete"
    _atomic_json(state_path, cell_state)

    retraining_dir = cell_dir / "retraining_fit"
    retraining_record_path = cell_dir / "retraining.json"
    retraining_path = models_dir / "retrained_without_client_0.pt"
    if not retraining_record_path.exists():
        retraining_partitions = [
            p for p in partitions if p.client_id != TARGET_CLIENT
        ]
        retraining_log = _fit_fedavg(
            retraining_partitions,
            train_dataset,
            effective_test,
            base_config,
            seed,
            retraining_dir,
            save_history=False,
        )
        if Path(retraining_log["model_path"]) != retraining_path:
            import shutil

            shutil.copy2(retraining_log["model_path"], retraining_path)
        _atomic_json(
            retraining_record_path,
            {
                **retraining_log,
                "model_path": str(retraining_path),
                "peak_rss_bytes": _peak_rss_bytes(),
                "model_sha256": _sha256_file(retraining_path),
            },
        )
    else:
        retraining_log = json.loads(
            retraining_record_path.read_text(encoding="utf-8")
        )
    cell_state["steps"]["retraining"] = "complete"
    _atomic_json(state_path, cell_state)

    result_path = cell_dir / "result.json"
    if result_path.exists():
        result = json.loads(result_path.read_text(encoding="utf-8"))
    else:
        evaluation = _evaluate_three_models(
            {
                "original": original_model_path,
                "federaser": federaser_path,
                "retraining": retraining_path,
            },
            partitions,
            effective_train_eval,
            effective_test,
            base_config,
            TARGET_CLIENT,
        )
        model_size = sum(
            tensor.numel() * tensor.element_size()
            for tensor in _load_model(
                original_model_path,
                int(base_config.get("num_classes", 10)),
            ).state_dict().values()
        )
        remaining_count = len(partitions) - 1
        result = {
            "cell_id": cell_id,
            "settings": settings,
            "partition_sha256": partition_hash,
            "client_sample_counts": [p.num_samples for p in partitions],
            "original_fedavg": original_record,
            "federaser": federaser_log,
            "retraining": retraining_log,
            "evaluation": evaluation,
            "communication_estimates": {
                "method": (
                    "Estimated full-model download plus upload per participating "
                    "client per round; network I/O was not measured."
                ),
                "model_state_bytes": int(model_size),
                "fedavg_bytes": int(
                    2 * model_size * len(partitions) * int(base_config["num_rounds"])
                ),
                "retraining_bytes": int(
                    2 * model_size * remaining_count * int(base_config["num_rounds"])
                ),
                "federaser_calibration_bytes": int(
                    2 * model_size * remaining_count
                ),
            },
            "created_at_utc": _now_utc(),
        }
        _atomic_json(result_path, result)
    cell_state.update({
        "status": "complete",
        "completed_at_utc": _now_utc(),
        "steps": {
            "original_fedavg": "complete",
            "federaser": "complete",
            "retraining": "complete",
            "evaluation": "complete",
        },
    })
    _atomic_json(state_path, cell_state)
    return result


def _t_interval(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    mean = float(np.mean(array))
    sd = float(np.std(array, ddof=1)) if len(array) > 1 else None
    if len(array) > 1:
        half_width = float(
            stats.t.ppf(0.975, df=len(array) - 1) * sd / np.sqrt(len(array))
        )
        interval = [mean - half_width, mean + half_width]
    else:
        interval = None
    return {
        "n": int(len(array)),
        "mean": mean,
        "sample_sd": sd,
        "ci95_t": interval,
    }


def _write_summaries(run_dir: Path, results: list[dict[str, Any]]) -> None:
    rows = []
    for result in results:
        for model_name in ("original", "federaser", "retraining"):
            for split in (
                "global_test",
                "forget_client_train",
                "retain_clients_train",
            ):
                metrics = result["evaluation"][model_name][split]
                rows.append({
                    "cell_id": result["cell_id"],
                    "seed": result["settings"]["seed"],
                    "partition_type": result["settings"]["partition_type"],
                    "model": model_name,
                    "split": split,
                    **{
                        key: value
                        for key, value in metrics.items()
                        if key != "class_support"
                    },
                })
    if rows:
        csv_path = run_dir / "raw_metrics.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        grouped.setdefault(result["settings"]["partition_type"], []).append(result)
    summary: dict[str, Any] = {}
    paired_tests: list[dict[str, Any]] = []
    for partition_type, cells in grouped.items():
        summary[partition_type] = {}
        for model_name in ("original", "federaser", "retraining"):
            summary[partition_type][model_name] = {}
            for metric in ("accuracy", "loss", "balanced_accuracy", "macro_f1"):
                values = [
                    cell["evaluation"][model_name]["global_test"][metric]
                    for cell in cells
                ]
                summary[partition_type][model_name][metric] = _t_interval(values)
        differences = [
            cell["evaluation"]["comparison_metrics"]["global_test_accuracy_gap_vs_retrain"]
            for cell in cells
        ]
        summary[partition_type]["fed_e_accuracy_gap_abs_vs_retraining"] = (
            _t_interval(differences)
        )
        for metric, direction in (
            ("accuracy", 1.0),
            ("loss", 1.0),
        ):
            fed_values = np.asarray([
                cell["evaluation"]["federaser"]["global_test"][metric]
                for cell in cells
            ], dtype=float)
            reference_values = np.asarray([
                cell["evaluation"]["retraining"]["global_test"][metric]
                for cell in cells
            ], dtype=float)
            paired_differences = direction * (fed_values - reference_values)
            test: dict[str, Any] = {
                "partition_type": partition_type,
                "metric": f"federaser_minus_retraining_{metric}",
                "n_pairs": int(len(paired_differences)),
                "mean_paired_difference": float(np.mean(paired_differences)),
                "ci95_t": _t_interval(
                    paired_differences.tolist()
                )["ci95_t"],
                "cohen_dz": None,
                "t_statistic": None,
                "p_value": None,
                "holm_adjusted_p_value": None,
            }
            if len(paired_differences) >= 2:
                sd = float(np.std(paired_differences, ddof=1))
                test["cohen_dz"] = (
                    float(np.mean(paired_differences) / sd) if sd > 0 else None
                )
                statistical_result = stats.ttest_rel(
                    fed_values, reference_values, nan_policy="raise"
                )
                if np.isfinite(statistical_result.statistic):
                    test["t_statistic"] = float(statistical_result.statistic)
                if np.isfinite(statistical_result.pvalue):
                    test["p_value"] = float(statistical_result.pvalue)
                else:
                    test["not_testable_reason"] = (
                        "Paired differences have zero variance."
                    )
            else:
                test["not_testable_reason"] = (
                    "At least two independent paired seed runs are required."
                )
            paired_tests.append(test)
    testable = [
        item for item in paired_tests if item["p_value"] is not None
    ]
    ordered = sorted(testable, key=lambda item: item["p_value"])
    previous_adjusted = 0.0
    total_tests = len(ordered)
    for rank, item in enumerate(ordered):
        adjusted = min(1.0, item["p_value"] * (total_tests - rank))
        item["holm_adjusted_p_value"] = max(previous_adjusted, adjusted)
        previous_adjusted = item["holm_adjusted_p_value"]
    _atomic_json(run_dir / "aggregated_summary.json", summary)
    _atomic_json(run_dir / "paired_tests_holm.json", paired_tests)


def _new_run_dir(output_root: Path) -> Path:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    path = output_root / run_id
    path.mkdir(parents=True, exist_ok=False)
    return path


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke-test", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config" / "config.yaml")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "logs" / "research_pipeline")
    parser.add_argument("--resume", type=Path, help="Resume a prior run directory after exact configuration validation.")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="Override the full-run seeds; only valid with --full.",
    )
    args = parser.parse_args()
    if args.seeds is not None:
        if not args.full:
            parser.error("--seeds can only be used with --full.")
        if any(seed < 0 for seed in args.seeds) or len(set(args.seeds)) != len(
            args.seeds
        ):
            parser.error("--seeds must contain unique non-negative integers.")
    return args


def main() -> None:
    args = _arguments()
    with args.config.open("r", encoding="utf-8") as stream:
        configured = yaml.safe_load(stream)
    if not isinstance(configured, dict):
        raise ValueError("Experiment YAML must contain a mapping.")

    config = dict(configured)
    max_samples_per_client = None
    test_limit = None
    if args.smoke_test:
        config.update({"num_rounds": 1, "local_epochs": 1, "batch_size": 8})
        max_samples_per_client = 8
        test_limit = 128
        seeds = [42]
        partition_types = list(PARTITION_TYPES)
    elif args.pilot:
        seeds = [42]
        partition_types = ["iid"]
    else:
        seeds = list(args.seeds or DEFAULT_SEEDS)
        partition_types = list(PARTITION_TYPES)

    if args.resume:
        run_dir = args.resume.resolve()
        manifest_path = run_dir / "run_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"No run manifest exists at {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_settings = {
            "mode": "smoke-test" if args.smoke_test else "pilot" if args.pilot else "full",
            "config": config,
            "seeds": seeds,
            "partition_types": partition_types,
            "max_samples_per_client": max_samples_per_client,
            "test_limit": test_limit,
        }
        if manifest["settings"] != expected_settings:
            raise ValueError("Resume settings differ from the original run manifest.")
        dataset_archive = (
            PROJECT_ROOT / config["data_dir"] / "cifar-10-python.tar.gz"
        )
        _validate_dataset_archive_sha256(manifest, dataset_archive)
    else:
        run_dir = _new_run_dir(args.output_root.resolve())
        expected_settings = {
            "mode": "smoke-test" if args.smoke_test else "pilot" if args.pilot else "full",
            "config": config,
            "seeds": seeds,
            "partition_types": partition_types,
            "max_samples_per_client": max_samples_per_client,
            "test_limit": test_limit,
        }
        dataset_archive = (
            PROJECT_ROOT / config["data_dir"] / "cifar-10-python.tar.gz"
        )
        manifest = {
            "status": "running",
            "created_at_utc": _now_utc(),
            "settings": expected_settings,
            "training_device": "cpu",
            "source_config_sha256": _sha256_file(args.config),
            "dataset_archive_sha256": (
                _sha256_file(dataset_archive) if dataset_archive.is_file() else None
            ),
            "environment": {
                "python": sys.version,
                "platform": platform.platform(),
                "processor": platform.processor(),
                "logical_cpu_count": os.cpu_count(),
                "torch": torch.__version__,
                "numpy": np.__version__,
                "torchvision": _package_version("torchvision"),
                "scipy": _package_version("scipy"),
                "yaml": _package_version("PyYAML"),
                "cuda_available": torch.cuda.is_available(),
            },
            "cells": {},
        }
        _atomic_json(run_dir / "run_manifest.json", manifest)

    data_dir = PROJECT_ROOT / config["data_dir"]
    train_dataset = load_cifar10(data_dir, True, get_train_transform())
    train_eval_dataset = load_cifar10(data_dir, True, get_test_transform())
    test_dataset = load_cifar10(data_dir, False, get_test_transform())
    if not args.resume and dataset_archive.is_file():
        manifest["dataset_archive_sha256"] = _sha256_file(dataset_archive)
        _atomic_json(run_dir / "run_manifest.json", manifest)

    results = []
    for partition_type in partition_types:
        for seed in seeds:
            cell_id = f"{partition_type}__seed_{seed}"
            print(f"\n=== {cell_id} ===", flush=True)
            cell_manifest = manifest["cells"].setdefault(
                cell_id, {"status": "pending"}
            )
            if cell_manifest.get("status") == "complete":
                result_path = run_dir / "cells" / cell_id / "result.json"
                results.append(json.loads(result_path.read_text(encoding="utf-8")))
                continue
            cell_manifest.update({"status": "running", "started_at_utc": _now_utc()})
            _atomic_json(run_dir / "run_manifest.json", manifest)
            try:
                result = _run_cell(
                    run_dir,
                    seed,
                    partition_type,
                    config,
                    train_dataset,
                    train_eval_dataset,
                    test_dataset,
                    max_samples_per_client,
                    test_limit,
                )
            except Exception as error:
                cell_manifest.update({
                    "status": "failed",
                    "completed_at_utc": _now_utc(),
                    "error_type": type(error).__name__,
                    "error": str(error),
                })
                _atomic_json(run_dir / "run_manifest.json", manifest)
                raise
            cell_manifest.update({
                "status": "complete",
                "completed_at_utc": _now_utc(),
            })
            _atomic_json(run_dir / "run_manifest.json", manifest)
            results.append(result)
            _write_summaries(run_dir, results)
    manifest["status"] = (
        "complete"
        if all(
            manifest["cells"].get(f"{partition}__seed_{seed}", {}).get("status")
            == "complete"
            for partition in partition_types
            for seed in seeds
        )
        else "incomplete"
    )
    manifest["completed_at_utc"] = _now_utc()
    _atomic_json(run_dir / "run_manifest.json", manifest)
    _write_summaries(run_dir, results)
    print(f"\nRun {manifest['status']}: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
