
"""
scripts/calibration_ablation.py

Controlled ablation of cumulative FedEraser reconstruction.

Experiments:
A. Delete client 0; alpha = 1.0
B. Delete clients 0 and 1; alpha = 1.0
C. Delete clients 0 and 1; alpha = clip(cosine, 0.9, 1.0)

All experiments start from the original initialization and original
historical updates. Existing project models and reports are not overwritten.
"""

import copy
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
from unlearning.federaser import (
    HistoricalUpdates,
    _flatten_state_dict,
    _recalibrate_batchnorm_stats,
    federaser_iterative_unlearn,
    reconstruct_federaser_state,
)
from unlearning.verify_unlearning import compare_models


def load_config():
    config_path = PROJECT_ROOT / "config" / "config.yaml"
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def calculate_calibration(
    remaining_partitions,
    original_state,
    train_dataset,
    config,
):
    """Calculate cosine similarities between calibration and historical updates."""

    calibration_config = dict(config)
    calibration_config["local_epochs"] = int(
        config.get("calibration_epochs", 1)
    )

    original_model = get_model(
        num_classes=int(config.get("num_classes", 10))
    )
    original_model.load_state_dict(original_state)
    original_model.eval()

    calibration_deltas = {}

    for partition in remaining_partitions:
        # Every client starts calibration from the same original model.
        calibration_model = copy.deepcopy(original_model)

        calibration_state, _, _ = local_train(
            model=calibration_model,
            dataset_indices=partition.indices,
            train_dataset=train_dataset,
            config=calibration_config,
        )

        calibration_deltas[partition.client_id] = {
            key: calibration_state[key].float()
            - original_state[key].float()
            for key in calibration_state
            if calibration_state[key].dtype.is_floating_point
        }

    return calibration_deltas


def reconstruct_experiment(
    experiment_name,
    deleted_clients,
    calibration_mode,
    partitions,
    train_dataset,
    test_dataset,
    config,
):
    """Reconstruct one experiment from original initialization and history."""

    print("\n" + "=" * 75)
    print(f"EXPERIMENT: {experiment_name}")
    print(f"Deleted clients: {deleted_clients}")
    print(f"Calibration mode: {calibration_mode}")
    print("=" * 75)

    start_time = time.time()

    # Reset seed for reproducible initialization and calibration.
    set_seed(int(config["seed"]))

    history_path = PROJECT_ROOT / config["historical_updates_path"]
    history = HistoricalUpdates.load_from_disk(history_path)

    original_ids = set(history.all_client_ids())

    if not set(deleted_clients).issubset(original_ids):
        raise ValueError(
            f"{experiment_name}: deleted client missing from history."
        )

    remaining_partitions = [
        p for p in partitions
        if p.client_id not in deleted_clients
    ]

    if not remaining_partitions:
        raise ValueError("No clients remain.")

    remaining_ids = [p.client_id for p in remaining_partitions]

    # Remove every deleted client's historical updates.
    for client_id in deleted_clients:
        history.remove_client(client_id)

    # Load original final model.
    original_model_path = (
        PROJECT_ROOT
        / config["model_save_dir"]
        / "global_model_final.pt"
    )

    original_state = torch.load(
        original_model_path,
        map_location="cpu",
        weights_only=True,
    )

    # Recreate original initialization.
    set_seed(int(config["seed"]))
    initial_model = get_model(
        num_classes=int(config.get("num_classes", 10))
    )
    initial_state = {
        key: value.detach().clone()
        for key, value in initial_model.state_dict().items()
    }

    # Confirm every remaining client has the same historical rounds.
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
        raise ValueError("No historical updates found.")

    # Calculate calibration directions and cosine similarities.
    calibration_deltas = calculate_calibration(
        remaining_partitions,
        original_state,
        train_dataset,
        config,
    )

    cosine_similarities = {}

    for partition in remaining_partitions:
        cid = partition.client_id
        updates = history.get_updates(cid)

        first_round = next(iter(updates.values()))
        historical_sum = {
            key: torch.zeros_like(value)
            for key, value in first_round.items()
        }

        for round_update in updates.values():
            for key in historical_sum:
                historical_sum[key] += round_update[key].float()

        historical_mean = {
            key: value / len(updates)
            for key, value in historical_sum.items()
        }

        flat_historical = _flatten_state_dict(historical_mean)
        flat_calibration = _flatten_state_dict(
            calibration_deltas[cid]
        )

        cosine = F.cosine_similarity(
            flat_calibration.unsqueeze(0),
            flat_historical.unsqueeze(0),
        ).item()

        cosine_similarities[cid] = float(cosine)

    # Select calibration factors.
    if calibration_mode == "alpha_one":
        calibration_factors = {
            cid: 1.0 for cid in remaining_ids
        }

    elif calibration_mode == "current_floor_09":
        calibration_factors = {
            cid: float(
                torch.tensor(cosine_similarities[cid])
                .clamp(0.9, 1.0)
                .item()
            )
            for cid in remaining_ids
        }

    elif calibration_mode in ("safe_norm_preserving", "iterative_federaser"):
        calibration_factors = {
            cid: float(
                torch.tensor(cosine_similarities[cid])
                .clamp(0.9, 1.0)
                .item()
            )
            for cid in remaining_ids
        }

    else:
        raise ValueError(
            f"Unknown calibration mode: {calibration_mode}"
        )

    print("\nCalibration comparison:")

    for cid in remaining_ids:
        print(
            f"Client {cid}: "
            f"cosine={cosine_similarities[cid]:.5f}, "
            f"alpha={calibration_factors[cid]:.5f}"
        )

    if calibration_mode == "iterative_federaser":
        iter_res = federaser_iterative_unlearn(
            forget_client_ids=deleted_clients,
            w0=initial_state,
            historical_updates=history,
            partitions=partitions,
            train_dataset=train_dataset,
            test_dataset=test_dataset,
            config=config,
            calibration_interval=2,
            calibration_epochs=int(config.get("calibration_epochs", 1)),
        )
        reconstructed_model = iter_res["model"]
        reconstructed_state = iter_res["state_dict"]
    elif calibration_mode == "safe_norm_preserving":
        reconstructed_state = reconstruct_federaser_state(
            w0=initial_state,
            historical_updates=history,
            remaining_partitions=remaining_partitions,
            calibration_factors=calibration_factors,
            all_round_indices=reference_rounds,
            preserve_step_norm=True,
            safe_batchnorm=True,
        )
        reconstructed_model = get_model(
            num_classes=int(config.get("num_classes", 10))
        )
        reconstructed_model.load_state_dict(reconstructed_state)
        _recalibrate_batchnorm_stats(
            reconstructed_model,
            remaining_partitions,
            train_dataset,
            batch_size=int(config.get("batch_size", 64)),
        )
        reconstructed_state = {
            k: v.cpu() for k, v in reconstructed_model.state_dict().items()
        }
    else:
        # Legacy unguarded reconstruction from original initialization.
        total_samples = sum(
            partition.num_samples
            for partition in remaining_partitions
        )

        client_sizes = {
            partition.client_id: partition.num_samples
            for partition in remaining_partitions
        }

        current_weights = {
            key: value.float().clone()
            for key, value in initial_state.items()
        }

        original_dtypes = {
            key: value.dtype
            for key, value in initial_state.items()
        }

        for round_idx in reference_rounds:
            round_aggregate = {
                key: torch.zeros_like(value)
                for key, value in current_weights.items()
            }

            for partition in remaining_partitions:
                cid = partition.client_id
                client_weight = client_sizes[cid] / total_samples
                alpha = calibration_factors[cid]

                delta = history.get_updates(cid)[round_idx]

                for key, tensor in delta.items():
                    if key in round_aggregate:
                        round_aggregate[key] += (
                            tensor.float() * client_weight * alpha
                        )

            for key in current_weights:
                current_weights[key] += round_aggregate[key]

        reconstructed_state = {
            key: current_weights[key].to(original_dtypes[key])
            for key in current_weights
        }

        reconstructed_model = get_model(
            num_classes=int(config.get("num_classes", 10))
        )
        reconstructed_model.load_state_dict(reconstructed_state)

    accuracy, test_loss = evaluate(
        reconstructed_model,
        test_dataset,
        config,
    )

    # Save outputs separately for each experiment.
    model_dir = (
        PROJECT_ROOT
        / config["model_save_dir"]
        / "calibration_ablation"
    )
    report_dir = PROJECT_ROOT / "logs" / "calibration_ablation"

    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / f"{experiment_name}.pt"
    torch.save(reconstructed_state, model_path)

    # Evaluate forgetting for every deleted client.
    verification = {}

    for deleted_id in deleted_clients:
        partition = next(
            p for p in partitions
            if p.client_id == deleted_id
        )

        report = compare_models(
            original_model_path=original_model_path,
            unlearned_model_path=model_path,
            test_dataset=test_dataset,
            forget_client_partition=partition,
            train_dataset=train_dataset,
            config=config,
        )

        verification[str(deleted_id)] = report

    elapsed = time.time() - start_time

    result = {
        "experiment": experiment_name,
        "deleted_clients": deleted_clients,
        "remaining_clients": remaining_ids,
        "calibration_mode": calibration_mode,
        "cosine_similarities": cosine_similarities,
        "calibration_factors": calibration_factors,
        "unlearned_global_accuracy": float(accuracy),
        "unlearned_global_loss": float(test_loss),
        "verification_by_deleted_client": verification,
        "reconstruction_time_sec": elapsed,
        "model_path": str(model_path.relative_to(PROJECT_ROOT)),
    }

    report_path = report_dir / f"{experiment_name}.json"

    with report_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=4, default=str)

    print(f"\nGlobal accuracy: {accuracy * 100:.2f}%")

    for deleted_id, metrics in verification.items():
        print(
            f"Deleted client {deleted_id}: "
            f"forgetting score = "
            f"{metrics['forgetting_score'] * 100:.2f}%"
        )

    print(f"Model saved: {model_path}")
    print(f"Report saved: {report_path}")

    return result


def main():
    config = load_config()

    print("Loading CIFAR-10 datasets...")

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

    experiments = [
        {
            "name": "experiment_A_delete_0_alpha_1",
            "deleted": [0],
            "mode": "alpha_one",
        },
        {
            "name": "experiment_B_delete_0_1_alpha_1",
            "deleted": [0, 1],
            "mode": "alpha_one",
        },
        {
            "name": "experiment_C_delete_0_1_current_alpha",
            "deleted": [0, 1],
            "mode": "current_floor_09",
        },
        {
            "name": "experiment_D_delete_0_1_safe_norm_preserving",
            "deleted": [0, 1],
            "mode": "safe_norm_preserving",
        },
        {
            "name": "experiment_E_delete_0_1_iterative_federaser",
            "deleted": [0, 1],
            "mode": "iterative_federaser",
        },
    ]

    results = []

    for experiment in experiments:
        result = reconstruct_experiment(
            experiment_name=experiment["name"],
            deleted_clients=experiment["deleted"],
            calibration_mode=experiment["mode"],
            partitions=partitions,
            train_dataset=train_dataset,
            test_dataset=test_dataset,
            config=config,
        )
        results.append(result)

    summary_path = (
        PROJECT_ROOT
        / "logs"
        / "calibration_ablation"
        / "ablation_summary.json"
    )

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, default=str)

    print("\n" + "=" * 75)
    print("CALIBRATION ABLATION COMPLETED")
    print("=" * 75)

    for result in results:
        print(
            f"{result['experiment']}: "
            f"{result['unlearned_global_accuracy'] * 100:.2f}%"
        )

    print(f"\nSummary: {summary_path}")


if __name__ == "__main__":
    main()
