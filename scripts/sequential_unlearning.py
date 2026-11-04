
"""
Cumulative Sequential FedEraser Experiment

Stage 1: Delete client 0.
Stage 2: Delete client 1, retaining the previous deletion.

Each stage reconstructs from the original initialization and historical
updates, excluding every client deleted up to that stage.

This is cumulative sequential deletion, not chained model unlearning.
"""

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.seed import set_seed
from data.download import load_cifar10
from data.preprocess import get_train_transform, get_test_transform
from data.partition import load_partitions
from models.cnn import get_model
from training.local_train import local_train
from training.evaluate import evaluate
from unlearning.federaser import HistoricalUpdates, _flatten_state_dict
from unlearning.deletion_request import DeletionRequest, save_deletion_request
from unlearning.verify_unlearning import (
    compare_models,
    save_comparison_report,
)


def load_config():
    path = PROJECT_ROOT / "config" / "config.yaml"
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def cumulative_federaser(
    deleted_clients,
    partitions,
    train_dataset,
    test_dataset,
    config,
    stage_number,
):
    """Reconstruct a model excluding all clients deleted so far."""

    deleted_clients = sorted(set(deleted_clients))
    history_path = PROJECT_ROOT / config["historical_updates_path"]
    original_path = (
        PROJECT_ROOT / config["model_save_dir"] / "global_model_final.pt"
    )

    # Always load a fresh copy of the original historical updates.
    history = HistoricalUpdates.load_from_disk(history_path)

    original_ids = set(history.all_client_ids())
    if not set(deleted_clients).issubset(original_ids):
        raise ValueError("A requested deleted client is missing from history.")

    remaining = [
        p for p in partitions if p.client_id not in deleted_clients
    ]

    if not remaining:
        raise ValueError("No clients remain after deletion.")

    for cid in [p.client_id for p in remaining]:
        if cid not in original_ids:
            raise ValueError(f"Historical updates missing for client {cid}.")

    for cid in deleted_clients:
        history.remove_client(cid)

    remaining_ids = [p.client_id for p in remaining]

    print("\n" + "=" * 65)
    print(f"SEQUENTIAL STAGE {stage_number}")
    print(f"Deleted clients (zero-indexed): {deleted_clients}")
    print(f"Remaining clients: {remaining_ids}")
    print("=" * 65)

    # Load original global model as calibration reference.
    original_sd = torch.load(
        original_path, map_location="cpu", weights_only=True
    )

    global_model = get_model(
        num_classes=int(config.get("num_classes", 10))
    )
    global_model.load_state_dict(original_sd)
    global_model.eval()

    # Recreate original initialization w0.
    set_seed(int(config["seed"]))
    w0_model = get_model(
        num_classes=int(config.get("num_classes", 10))
    )
    w0 = {
        k: v.detach().clone()
        for k, v in w0_model.state_dict().items()
    }

    # Confirm all remaining clients have the same round history.
    round_lists = {
        cid: sorted(history.get_updates(cid).keys())
        for cid in remaining_ids
    }

    reference_rounds = round_lists[remaining_ids[0]]
    for cid, rounds in round_lists.items():
        if rounds != reference_rounds:
            raise ValueError(
                f"Inconsistent historical rounds for client {cid}."
            )

    if not reference_rounds:
        raise ValueError("No historical rounds available.")

    # Calibration pass.
    calib_config = dict(config)
    calib_config["local_epochs"] = int(
        config.get("calibration_epochs", 1)
    )

    calibration_deltas = {}
    global_sd = global_model.state_dict()

    print("\nCalibration pass:")

    for partition in remaining:
        # Use a fresh copy of the original model for every client.
        calib_model = get_model(
            num_classes=int(config.get("num_classes", 10))
        )
        calib_model.load_state_dict(original_sd)

        calib_sd, _, _ = local_train(
            model=calib_model,
            dataset_indices=partition.indices,
            train_dataset=train_dataset,
            config=calib_config,
        )

        calibration_deltas[partition.client_id] = {
            k: calib_sd[k].float() - global_sd[k].float()
            for k in calib_sd
            if calib_sd[k].dtype.is_floating_point
        }

        print(f"  Calibration completed for client {partition.client_id}")

    # Compute calibration factors, retaining the existing project's
    # [0.9, 1.0] clamp so results are comparable with its current method.
    calibration_factors = {}

    print("\nCalibration factors:")

    for partition in remaining:
        cid = partition.client_id
        updates = history.get_updates(cid)

        first_round = next(iter(updates.values()))
        sum_hist = {
            k: torch.zeros_like(v)
            for k, v in first_round.items()
        }

        for delta in updates.values():
            for key in sum_hist:
                sum_hist[key] += delta[key].float()

        mean_hist = {
            k: v / len(updates)
            for k, v in sum_hist.items()
        }

        flat_hist = _flatten_state_dict(mean_hist)
        flat_calib = _flatten_state_dict(calibration_deltas[cid])

        cosine = F.cosine_similarity(
            flat_calib.unsqueeze(0),
            flat_hist.unsqueeze(0),
        ).item()

        alpha = float(
            torch.tensor(cosine).clamp(0.9, 1.0).item()
        )

        calibration_factors[cid] = alpha

        print(
            f"  Client {cid}: cosine={cosine:.4f}, alpha={alpha:.4f}"
        )

    # Replay remaining clients' historical updates from original w0.
    print("\nReconstructing cumulative unlearned model...")
    start_time = time.time()

    total_samples = sum(p.num_samples for p in remaining)
    client_sizes = {
        p.client_id: p.num_samples for p in remaining
    }

    original_dtypes = {k: v.dtype for k, v in w0.items()}

    current_w = {
        k: v.float().clone()
        for k, v in w0.items()
    }

    for round_idx in reference_rounds:
        round_agg = {
            k: torch.zeros_like(v)
            for k, v in current_w.items()
        }

        for partition in remaining:
            cid = partition.client_id
            weight = client_sizes[cid] / total_samples
            alpha = calibration_factors[cid]

            delta = history.get_updates(cid).get(round_idx, {})

            for key, tensor in delta.items():
                if key in round_agg:
                    round_agg[key] += (
                        tensor.float() * weight * alpha
                    )

        for key in current_w:
            current_w[key] += round_agg[key]

    reconstructed_sd = {
        k: current_w[k].to(original_dtypes[k])
        for k in current_w
    }

    elapsed = time.time() - start_time

    # Evaluate global utility.
    result_model = get_model(
        num_classes=int(config.get("num_classes", 10))
    )
    result_model.load_state_dict(reconstructed_sd)

    accuracy, loss = evaluate(result_model, test_dataset, config)

    output_dir = (
        PROJECT_ROOT / config["model_save_dir"] / "sequential"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / (
        f"sequential_model_after_stage_{stage_number}.pt"
    )

    torch.save(reconstructed_sd, model_path)

    log = {
        "stage": stage_number,
        "deleted_clients": deleted_clients,
        "remaining_clients": remaining_ids,
        "num_rounds": len(reference_rounds),
        "calibration_factors": calibration_factors,
        "unlearned_global_accuracy": accuracy,
        "unlearned_global_loss": loss,
        "reconstruction_time_sec": elapsed,
        "model_path": str(model_path.relative_to(PROJECT_ROOT)),
    }

    return model_path, log


def main():
    config = load_config()

    print("Loading CIFAR-10...")
    data_dir = PROJECT_ROOT / config["data_dir"]

    train_dataset = load_cifar10(
        data_dir,
        train=True,
        transform=get_train_transform(),
    )

    test_dataset = load_cifar10(
        data_dir,
        train=False,
        transform=get_test_transform(),
    )

    partitions = load_partitions(
        PROJECT_ROOT / config["partition_dir"]
    )

    # Client IDs are zero-indexed.
    deletion_order = [0, 1]

    model_dir = PROJECT_ROOT / config["model_save_dir"]
    original_path = model_dir / "global_model_final.pt"

    report_dir = PROJECT_ROOT / "logs" / "sequential"
    request_dir = (
        PROJECT_ROOT / config["deletion_request_dir"] / "sequential"
    )

    report_dir.mkdir(parents=True, exist_ok=True)
    request_dir.mkdir(parents=True, exist_ok=True)

    cumulative_deleted = []
    stage_summaries = []

    for stage, client_id in enumerate(deletion_order, start=1):

        if not any(p.client_id == client_id for p in partitions):
            raise ValueError(f"Client {client_id} partition not found.")

        if client_id in cumulative_deleted:
            raise ValueError(f"Client {client_id} was already deleted.")

        cumulative_deleted.append(client_id)

        print("\n" + "#" * 65)
        print(f"NEW DELETION REQUEST: CLIENT {client_id}")
        print(f"Cumulative deleted set: {cumulative_deleted}")
        print("#" * 65)

        request = DeletionRequest.now(
            client_id=client_id,
            reason="Sequential cumulative deletion experiment",
        )

        request_path = request_dir / (
            f"event_{stage}_deletion_client_{client_id}.json"
        )

        save_deletion_request(request, request_path)

        model_path, log = cumulative_federaser(
            deleted_clients=cumulative_deleted,
            partitions=partitions,
            train_dataset=train_dataset,
            test_dataset=test_dataset,
            config=config,
            stage_number=stage,
        )

        # Evaluate every client deleted up to this stage.
        stage_reports = {}

        for deleted_id in cumulative_deleted:
            partition = next(
                p for p in partitions if p.client_id == deleted_id
            )

            report = compare_models(
                original_model_path=original_path,
                unlearned_model_path=model_path,
                test_dataset=test_dataset,
                forget_client_partition=partition,
                train_dataset=train_dataset,
                config=config,
            )

            stage_reports[str(deleted_id)] = report

        report_payload = {
            "experiment": "cumulative_sequential_federaser",
            "stage": stage,
            "newly_deleted_client": client_id,
            "deletion_order": deletion_order[:stage],
            "cumulative_deleted_clients": list(cumulative_deleted),
            "request_file": str(
                request_path.relative_to(PROJECT_ROOT)
            ),
            "federaser": log,
            "verification_by_deleted_client": stage_reports,
        }

        report_path = report_dir / f"stage_{stage}_report.json"

        save_comparison_report(report_payload, report_path)

        stage_summaries.append(report_payload)

        print(f"\nStage {stage} completed.")
        print(f"Model: {model_path}")
        print(f"Report: {report_path}")
        print(f"Global accuracy: {log['unlearned_global_accuracy'] * 100:.2f}%")

        for deleted_id, metrics in stage_reports.items():
            print(
                f"Client {deleted_id} forgetting score: "
                f"{metrics['forgetting_score'] * 100:.2f}%"
            )

    summary_path = report_dir / "sequential_experiment_summary.json"

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(stage_summaries, f, indent=4)

    print("\n" + "=" * 65)
    print("SEQUENTIAL EXPERIMENT COMPLETED")
    print("=" * 65)
    print(f"Stages completed: {len(stage_summaries)}")
    print(f"Deletion order: {deletion_order}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
