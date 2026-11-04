
"""
scripts/retrain_without_deleted_clients.py

Retrain reference models from scratch after excluding clients.

Reference A: exclude client 0.
Reference B: exclude clients 0 and 1.

This is a reference experiment, not an unlearning algorithm.
It preserves the original training configuration and uses the same
client partitions, CNN, local training and FedAvg aggregation.
"""

import json
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.seed import set_seed
from data.download import load_cifar10
from data.preprocess import get_train_transform, get_test_transform
from data.partition import load_partitions
from models.cnn import get_model
from training.local_train import local_train
from training.fedavg import fedavg_aggregate
from training.evaluate import evaluate
from unlearning.verify_unlearning import compare_models


def load_config():
    import yaml

    config_path = PROJECT_ROOT / "config" / "config.yaml"

    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_retraining(
    experiment_name,
    deleted_clients,
    config,
):
    print("\n" + "=" * 75)
    print(f"RETRAINING REFERENCE: {experiment_name}")
    print(f"Excluded clients: {deleted_clients}")
    print("=" * 75)

    start_time = time.time()

    # Reset the random seed for a reproducible experiment.
    set_seed(int(config["seed"]))

    data_dir = PROJECT_ROOT / config["data_dir"]

    # Load datasets.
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

    # Keep only clients that were not deleted.
    remaining_partitions = [
        p for p in partitions
        if p.client_id not in deleted_clients
    ]

    if not remaining_partitions:
        raise ValueError("No clients remain.")

    remaining_ids = [
        p.client_id for p in remaining_partitions
    ]

    print(f"Remaining clients: {remaining_ids}")
    print(f"Number of remaining clients: {len(remaining_ids)}")

    # Initialize a fresh model.
    global_model = get_model(
        num_classes=int(config.get("num_classes", 10))
    )

    num_rounds = int(config["num_rounds"])

    round_results = []

    # Actual federated retraining.
    for round_idx in range(1, num_rounds + 1):
        round_start = time.time()

        client_updates = []
        client_losses = []

        print(f"\nRound {round_idx}/{num_rounds}")

        for partition in remaining_partitions:
            state_dict, num_samples, loss = local_train(
                model=global_model,
                dataset_indices=partition.indices,
                train_dataset=train_dataset,
                config=config,
            )

            client_updates.append(
                (state_dict, num_samples)
            )

            client_losses.append(loss)

            print(
                f"  Client {partition.client_id}: "
                f"loss={loss:.4f}, samples={num_samples}",
                flush=True,
            )

        # Standard FedAvg aggregation over remaining clients.
        aggregated_state = fedavg_aggregate(
            global_model,
            client_updates,
        )

        global_model.load_state_dict(aggregated_state)

        # Evaluate the current global model.
        accuracy, test_loss = evaluate(
            global_model,
            test_dataset,
            config,
        )

        average_train_loss = (
            sum(client_losses) / len(client_losses)
        )

        elapsed = time.time() - round_start

        round_results.append({
            "round": round_idx,
            "train_loss": average_train_loss,
            "test_accuracy": accuracy,
            "test_loss": test_loss,
            "elapsed_seconds": elapsed,
        })

        print(
            f"  Global accuracy: {accuracy * 100:.2f}% | "
            f"Test loss: {test_loss:.4f} | "
            f"Time: {elapsed:.1f}s"
        )

    # Save reference model in a separate directory.
    output_dir = (
        PROJECT_ROOT
        / config["model_save_dir"]
        / "retraining_reference"
    )

    report_dir = (
        PROJECT_ROOT
        / "logs"
        / "retraining_reference"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / f"{experiment_name}.pt"

    torch.save(
        global_model.state_dict(),
        model_path,
    )

    final_accuracy, final_loss = evaluate(
        global_model,
        test_dataset,
        config,
    )

    # Compare retrained reference with original global model
    # on each deleted client's partition.
    original_model_path = (
        PROJECT_ROOT
        / config["model_save_dir"]
        / "global_model_final.pt"
    )

    verification = {}

    for deleted_id in deleted_clients:
        deleted_partition = next(
            p for p in partitions
            if p.client_id == deleted_id
        )

        report = compare_models(
            original_model_path=original_model_path,
            unlearned_model_path=model_path,
            test_dataset=test_dataset,
            forget_client_partition=deleted_partition,
            train_dataset=train_dataset,
            config=config,
        )

        verification[str(deleted_id)] = report

    elapsed_total = time.time() - start_time

    result = {
        "experiment": experiment_name,
        "excluded_clients": deleted_clients,
        "remaining_clients": remaining_ids,
        "num_rounds": num_rounds,
        "final_global_accuracy": float(final_accuracy),
        "final_global_loss": float(final_loss),
        "round_results": round_results,
        "verification_by_excluded_client": verification,
        "training_time_seconds": elapsed_total,
        "model_path": str(model_path.relative_to(PROJECT_ROOT)),
    }

    report_path = report_dir / f"{experiment_name}.json"

    with report_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=4, default=str)

    print("\n" + "-" * 65)
    print(f"Retraining completed: {experiment_name}")
    print(f"Final accuracy: {final_accuracy * 100:.2f}%")

    for cid, metrics in verification.items():
        print(
            f"Client {cid} forgetting score: "
            f"{metrics['forgetting_score'] * 100:.2f}%"
        )

    print(f"Model: {model_path}")
    print(f"Report: {report_path}")
    print(f"Total time: {elapsed_total / 60:.2f} minutes")

    return result


def main():
    config = load_config()

    experiments = [
        {
            "name": "retrain_excluding_client_0",
            "deleted": [0],
        },
        {
            "name": "retrain_excluding_clients_0_1",
            "deleted": [0, 1],
        },
    ]

    results = []

    for experiment in experiments:
        result = run_retraining(
            experiment_name=experiment["name"],
            deleted_clients=experiment["deleted"],
            config=config,
        )

        results.append(result)

    summary_path = (
        PROJECT_ROOT
        / "logs"
        / "retraining_reference"
        / "retraining_summary.json"
    )

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, default=str)

    print("\n" + "=" * 75)
    print("ALL RETRAINING REFERENCES COMPLETED")
    print("=" * 75)

    for result in results:
        print(
            f"{result['experiment']}: "
            f"{result['final_global_accuracy'] * 100:.2f}%"
        )

    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
