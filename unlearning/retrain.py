"""
unlearning/retrain.py
---------------------
Exact unlearning via retrain-from-scratch on remaining clients.

Research note:
    Retrain-from-scratch is the gold standard for federated unlearning
    evaluation (Cao & Yang, 2015; Liu et al., 2022).  The model produced
    here is the REFERENCE model: it is trained identically to the original
    FedAvg run, but with the forget client excluded from every round.

    Because this model never saw the forget client's data, it serves as
    the ground truth against which approximate unlearning methods will be
    compared in later steps (Step 5+).

    Seed strategy:
        We use seed = config["seed"] + forget_client_id so the retrain run
        is fully reproducible and distinct from the original run (which used
        seed = config["seed"]).  This prevents any accidental weight
        correlation between the two runs due to identical initialisation.
"""

import copy
import time
from pathlib import Path
from typing import Dict, List

import torch

from data.partition import ClientPartition
from models.cnn import get_model
from training.local_train import local_train
from training.fedavg import fedavg_aggregate
from training.evaluate import evaluate
from utils.seed import set_seed
from utils.results_log import append_training_result

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def retrain_without_client(
    forget_client_id: int,
    partitions: List[ClientPartition],
    train_dataset,
    test_dataset,
    config: dict,
    save_path: Path,
) -> Dict:
    """
    Retrain a fresh global model on all clients EXCEPT *forget_client_id*.

    Args:
        forget_client_id: Zero-based client id to exclude.
        partitions:       All client partitions (loaded from disk).
        train_dataset:    Full CIFAR-10 training dataset with transforms.
        test_dataset:     Full CIFAR-10 test dataset with transforms.
        config:           Config dict from config.yaml.
        save_path:        Where to save the retrained model state_dict (.pt).

    Returns:
        A log dict with per-round metrics (mirrors training_log.json format).
    """
    # Filter out the forget client
    remaining = [p for p in partitions if p.client_id != forget_client_id]
    if not remaining:
        raise ValueError(
            f"Cannot retrain: forget_client_id={forget_client_id} would "
            "remove all clients."
        )

    num_remaining = len(remaining)
    num_rounds    = int(config["num_rounds"])

    # Reproducible but distinct seed from the original training run
    retrain_seed = int(config["seed"]) + forget_client_id
    set_seed(retrain_seed)

    print(
        f"\n[RETRAIN] Starting retrain without Client {forget_client_id + 1} "
        f"({num_remaining} remaining clients, seed={retrain_seed})"
    )
    print(f"[RETRAIN] {'=' * 60}")

    # Fresh model — new random initialisation
    global_model = get_model(num_classes=int(config.get("num_classes", 10)))

    retrain_log: Dict = {
        "forget_client_id": forget_client_id,
        "retrain_seed":     retrain_seed,
        "num_remaining_clients": num_remaining,
        "rounds": [],
    }

    for round_idx in range(1, num_rounds + 1):
        round_start    = time.time()
        client_updates = []
        round_losses   = []

        for partition in remaining:
            client_start = time.time()
            state_dict, n_samples, loss = local_train(
                model=global_model,
                dataset_indices=partition.indices,
                train_dataset=train_dataset,
                config=config,
            )
            client_elapsed = time.time() - client_start
            print(
                f"[RETRAIN]  Round {round_idx}/{num_rounds} | "
                f"Client {partition.client_id + 1:>2}/{num_remaining + 1} done — "
                f"loss: {loss:.4f}, time: {client_elapsed:.1f}s",
                flush=True,
            )
            client_updates.append((state_dict, n_samples))
            round_losses.append(loss)

        # Aggregate
        aggregated_state = fedavg_aggregate(global_model, client_updates)
        global_model.load_state_dict(aggregated_state)

        # Evaluate
        accuracy, test_loss = evaluate(global_model, test_dataset, config)
        avg_train_loss = sum(round_losses) / len(round_losses)
        elapsed        = time.time() - round_start

        print(
            f"[RETRAIN] Round {round_idx:>2}/{num_rounds} | "
            f"Train loss: {avg_train_loss:.4f} | "
            f"Test acc: {accuracy * 100:.2f}% | "
            f"Test loss: {test_loss:.4f} | "
            f"Time: {elapsed:.1f}s"
        )

        retrain_log["rounds"].append({
            "round":          round_idx,
            "avg_train_loss": avg_train_loss,
            "test_accuracy":  accuracy,
            "test_loss":      test_loss,
            "elapsed_sec":    elapsed,
        })
        append_training_result(
            _PROJECT_ROOT
            / config.get(
                "results_markdown_path", "./logs/experiment_results.md"
            ),
            method=f"Retrain (forget client {forget_client_id})",
            phase="training",
            round_idx=str(round_idx),
            train_loss=avg_train_loss,
            test_accuracy=accuracy,
            test_loss=test_loss,
            elapsed_sec=elapsed,
        )

    print(f"[RETRAIN] {'=' * 60}")

    # Save retrained model
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(global_model.state_dict(), save_path)
    print(f"[RETRAIN] Unlearned model saved to: {save_path}")

    return retrain_log
