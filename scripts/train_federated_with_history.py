"""
scripts/train_federated_with_history.py
----------------------------------------
Entry point for Step 4 (history): FedAvg federated training loop with
per-client, per-round weight-delta recording for FedEraser unlearning.

What this script does:
    1. Reads config/config.yaml (same file used in Steps 1–3).
    2. Fixes all random seeds for reproducibility.
    3. Loads the pre-computed client partitions from data/partitions/.
    4. Loads CIFAR-10 train + test datasets with preprocessing transforms.
    5. Initialises a fresh CNN (global model).
    6. Runs FedAvg for num_rounds rounds:
           For each round:
             a) Every client trains locally on its subset.
             b) Per-client weight delta (Δw) is stored in HistoricalUpdates.
             c) FedAvg aggregates the weight updates.
             d) Global model is updated with aggregated weights.
             e) Global model is evaluated on the test set.
    7. Prints per-round: Round X/Y | Train loss: X.XXXX | Test acc: XX.XX% | Test loss: X.XXXX
    8. Saves the final global model weights to models/saved/global_model_final.pt.
    9. Saves a training log (JSON) to logs/training_log.json.
    10. Saves historical weight updates to models/saved/historical_updates.pkl.

Usage:
    python scripts/train_federated_with_history.py
    python scripts/train_federated_with_history.py --config path/to/other_config.yaml

Notes:
    - Training runs on CPU only at this stage (no GPU required).
    - 5 rounds × 10 clients × 2 local epochs takes ~15–30 min on a modern
      CPU for CIFAR-10. Reduce num_rounds or num_clients in config.yaml for
      quicker experiments.
    - This script overwrites global_model_final.pt and training_log.json
      from Step 2 — it is a drop-in replacement with history recording added.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
import yaml

# ---------------------------------------------------------------------------
# Path fix: allow running the script from the project root without installing
# the package (ensures `from data.xxx import ...` resolves correctly).
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.seed import set_seed
from data.download import load_cifar10
from data.preprocess import get_train_transform, get_test_transform
from data.partition import load_partitions, ClientPartition
from models.cnn import get_model
from training.local_train import local_train
from training.fedavg import fedavg_aggregate
from training.evaluate import evaluate
from unlearning.federaser import HistoricalUpdates
from utils.results_log import append_training_result


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(config_path: Path) -> dict:
    """Load and return the YAML configuration as a plain dict."""
    with config_path.open("r") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run FedAvg federated training on CIFAR-10 with history recording."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "config.yaml",
        help="Path to the YAML config file.",
    )
    args = parser.parse_args()

    # 1. Load configuration
    cfg = load_config(args.config)
    print(f"Loaded config: {args.config}")

    seed           = cfg["seed"]
    num_clients    = cfg["num_clients"]
    num_rounds     = cfg["num_rounds"]
    data_dir       = PROJECT_ROOT / cfg["data_dir"]
    partition_dir  = PROJECT_ROOT / cfg["partition_dir"]
    model_save_dir = PROJECT_ROOT / cfg["model_save_dir"]
    log_dir        = PROJECT_ROOT / cfg["log_dir"]

    # 2. Fix random seeds
    set_seed(seed)
    print(f"Random seed fixed: {seed}")

    # 3. Load pre-computed client partitions
    partitions: List[ClientPartition] = load_partitions(partition_dir)
    print(f"Loaded {len(partitions)} client partitions from {partition_dir}")

    # 4. Load CIFAR-10 with transforms
    print("\nLoading CIFAR-10 …")
    train_dataset = load_cifar10(data_dir, train=True,  transform=get_train_transform())
    test_dataset  = load_cifar10(data_dir, train=False, transform=get_test_transform())
    print(f"  Train: {len(train_dataset):,} samples | Test: {len(test_dataset):,} samples")

    # 5. Initialise fresh global CNN
    global_model = get_model(num_classes=cfg.get("num_classes", 10))
    total_params = sum(p.numel() for p in global_model.parameters())
    print(f"\nGlobal model initialised ({total_params:,} parameters)")

    # Output directories
    model_save_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Initialise HistoricalUpdates store
    historical_updates = HistoricalUpdates()
    historical_updates_path = PROJECT_ROOT / cfg.get(
        "historical_updates_path", "./models/saved/historical_updates.pkl"
    )

    # Training log accumulator
    training_log = {
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in cfg.items()},
        "rounds": [],
    }

    print(f"\nStarting FedAvg training: {num_rounds} rounds, {num_clients} clients")
    print("=" * 65)

    # 6. FedAvg loop
    for round_idx in range(1, num_rounds + 1):
        round_start = time.time()

        client_updates = []
        round_losses: List[float] = []

        # --- Local training on every client ---
        for partition in partitions:
            client_start = time.time()
            state_dict, n_samples, loss = local_train(
                model=global_model,
                dataset_indices=partition.indices,
                train_dataset=train_dataset,
                config=cfg,
            )
            client_elapsed = time.time() - client_start
            print(
                f"  [Round {round_idx}/{num_rounds}] "
                f"Client {partition.client_id + 1:>2}/{num_clients} done — "
                f"loss: {loss:.4f}, samples: {n_samples}, "
                f"time: {client_elapsed:.1f}s",
                flush=True,
            )

            # Compute per-client weight update delta_w = w_new - w_old
            global_sd = global_model.state_dict()
            delta_w: Dict[str, torch.Tensor] = {
                k: state_dict[k].float() - global_sd[k].float()
                for k in state_dict
                if global_sd[k].dtype.is_floating_point
            }
            historical_updates.save_update(partition.client_id, round_idx, delta_w)

            client_updates.append((state_dict, n_samples))
            round_losses.append(loss)

        # --- FedAvg aggregation ---
        aggregated_state = fedavg_aggregate(global_model, client_updates)
        global_model.load_state_dict(aggregated_state)

        # --- Evaluation on test set ---
        accuracy, test_loss = evaluate(global_model, test_dataset, cfg)
        avg_train_loss = sum(round_losses) / len(round_losses)
        elapsed = time.time() - round_start

        # 7. Per-round print
        print(
            f"Round {round_idx:>2}/{num_rounds} | "
            f"Train loss: {avg_train_loss:.4f} | "
            f"Test acc: {accuracy * 100:.2f}% | "
            f"Test loss: {test_loss:.4f} | "
            f"Time: {elapsed:.1f}s"
        )

        training_log["rounds"].append({
            "round":          round_idx,
            "avg_train_loss": avg_train_loss,
            "test_accuracy":  accuracy,
            "test_loss":      test_loss,
            "elapsed_sec":    elapsed,
        })
        append_training_result(
            PROJECT_ROOT / cfg.get(
                "results_markdown_path", "./logs/experiment_results.md"
            ),
            method="FedAvg",
            phase="training-with-history",
            round_idx=str(round_idx),
            train_loss=avg_train_loss,
            test_accuracy=accuracy,
            test_loss=test_loss,
            elapsed_sec=elapsed,
            details=(
                f"clients={num_clients}; local_epochs={cfg['local_epochs']}; "
                f"learning_rate={cfg['learning_rate']}; "
                "historical client updates recorded"
            ),
        )

    print("=" * 65)

    # 8. Save final global model
    model_save_path = model_save_dir / "global_model_final.pt"
    torch.save(global_model.state_dict(), model_save_path)
    print(f"\nFinal model saved to: {model_save_path}")

    # 9. Save training log
    log_path = log_dir / "training_log.json"
    with log_path.open("w") as f:
        json.dump(training_log, f, indent=2)
    print(f"Training log saved to: {log_path}")

    # Print log contents for verification
    print("\nTraining log contents:")
    print(json.dumps(training_log["rounds"], indent=2))

    # 10. Save historical updates
    historical_updates.save_to_disk(historical_updates_path)
    print(f"\nHistorical updates saved to: {historical_updates_path}")
    print(f"  Clients stored: {historical_updates.all_client_ids()}")
    print(f"  Rounds stored: {historical_updates.num_rounds()}")

    print("\nStep 4 (history) complete. Run request_deletion_federaser.py to apply FedEraser.\n")


if __name__ == "__main__":
    main()
