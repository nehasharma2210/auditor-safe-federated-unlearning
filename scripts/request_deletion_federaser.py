"""
scripts/request_deletion_federaser.py
--------------------------------------
Entry point for Step 4: Federated Unlearning via FedEraser.

What this script does:
    1. Parses the requesting client's ID from the command line.
    2. Loads config and the pre-computed client partitions.
    3. Creates and saves a formal DeletionRequest record.
    4. Loads CIFAR-10 (train + test) with transforms.
    5. Loads historical weight updates saved by train_federated_with_history.py.
    6. Runs FedEraser approximate unlearning for the forget client.
    7. Saves the FedEraser unlearned model.
    8. Compares the original and FedEraser-unlearned models across metrics.
    9. Optionally compares against the retrain-from-scratch baseline (Step 3).
    10. Saves the comparison report as JSON.
    11. Prints a clean human-readable comparison table.

Usage:
    python scripts/request_deletion_federaser.py --client_id 3
    python scripts/request_deletion_federaser.py --client_id 3 --config config/config.yaml

Note:
    client_id is 0-indexed (Client 4 in 1-indexed display = --client_id 3).
    FedEraser runs much faster than full retraining — typically seconds to
    minutes on CPU compared to 15–25 min for retrain-from-scratch.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import yaml

# ---------------------------------------------------------------------------
# Path fix — same pattern used by prepare_data.py and train_federated.py
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.seed import set_seed
from data.download import load_cifar10
from data.preprocess import get_train_transform, get_test_transform
from data.partition import load_partitions, ClientPartition
from unlearning.deletion_request import DeletionRequest, save_deletion_request
from unlearning.verify_unlearning import compare_models, save_comparison_report
from unlearning.federaser import HistoricalUpdates, federaser_unlearn
from utils.results_log import append_experiment_result, append_training_result


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(config_path: Path) -> dict:
    with config_path.open("r") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Pretty-print the FedEraser comparison table
# ---------------------------------------------------------------------------

def print_federaser_table(
    federaser_report: dict,
    retrain_report: Optional[dict],
) -> None:
    """
    Print a human-readable comparison table.

    Shows Original | FedEraser columns always.
    Shows Retrain column when retrain_report is not None.
    """
    cid       = federaser_report["forget_client_id"]
    n_samples = federaser_report["forget_client_num_samples"]

    orig_g_acc  = federaser_report["original_global_accuracy"]  * 100
    orig_f_acc  = federaser_report["original_forget_accuracy"]  * 100

    fed_g_acc   = federaser_report["unlearned_global_accuracy"] * 100
    fed_f_acc   = federaser_report["unlearned_forget_accuracy"] * 100
    fed_l2      = federaser_report["weight_divergence_mean_l2"]
    fed_agree   = federaser_report["prediction_agreement_forget_set"] * 100

    print()
    print("=" * 49)
    print(f"     FedEraser Unlearning Report — Client {cid + 1}")
    print("=" * 49)
    print(f"  Forget client          : Client {cid + 1} (index: {cid})")
    print(f"  Samples forgotten      : {n_samples:,}")
    print()
    print("  Original model (trained on ALL clients):")
    print(f"    Global test accuracy : {orig_g_acc:.2f}%")
    print(f"    Forget-set accuracy  : {orig_f_acc:.2f}%")
    print()
    print("  FedEraser unlearned model:")
    print(f"    Global test accuracy : {fed_g_acc:.2f}%")
    print(f"    Forget-set accuracy  : {fed_f_acc:.2f}%")
    print(f"    Weight divergence    : {fed_l2:.6f}")
    print(f"    Prediction agreement : {fed_agree:.2f}%")

    if retrain_report is not None:
        ret_g_acc  = retrain_report["unlearned_global_accuracy"] * 100
        ret_f_acc  = retrain_report["unlearned_forget_accuracy"] * 100
        ret_l2     = retrain_report["weight_divergence_mean_l2"]
        ret_agree  = retrain_report["prediction_agreement_forget_set"] * 100
        print()
        print("  Retrain baseline (if available):")
        print(f"    Global test accuracy : {ret_g_acc:.2f}%")
        print(f"    Forget-set accuracy  : {ret_f_acc:.2f}%")
        print(f"    Weight divergence    : {ret_l2:.6f}")
        print(f"    Prediction agreement : {ret_agree:.2f}%")

    print("=" * 49)
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Submit a deletion request and apply FedEraser unlearning."
    )
    parser.add_argument(
        "--client_id",
        type=int,
        required=True,
        help="Zero-based index of the client requesting deletion (0–9).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "config.yaml",
        help="Path to the YAML config file.",
    )
    args = parser.parse_args()

    # 1. Load config
    cfg = load_config(args.config)
    print(f"Loaded config: {args.config}")

    client_id   = args.client_id
    num_clients = cfg["num_clients"]

    if not (0 <= client_id < num_clients):
        print(f"ERROR: --client_id must be in range 0–{num_clients - 1}.")
        sys.exit(1)

    partition_dir           = PROJECT_ROOT / cfg["partition_dir"]
    model_save_dir          = PROJECT_ROOT / cfg["model_save_dir"]
    deletion_request_dir    = PROJECT_ROOT / cfg["deletion_request_dir"]
    log_dir                 = PROJECT_ROOT / cfg["unlearning_log_dir"]
    data_dir                = PROJECT_ROOT / cfg["data_dir"]
    original_model_path     = model_save_dir / "global_model_final.pt"
    historical_updates_path = PROJECT_ROOT / cfg["historical_updates_path"]
    federaser_model_path    = model_save_dir / f"federaser_unlearned_client_{client_id}.pt"
    retrain_model_path      = model_save_dir / f"unlearned_model_client_{client_id}.pt"
    deletion_json_path      = deletion_request_dir / f"deletion_client_{client_id}.json"
    report_path             = log_dir / f"federaser_report_client_{client_id}.json"

    # 2. Load partitions
    partitions: List[ClientPartition] = load_partitions(partition_dir)

    forget_partition = next(
        (p for p in partitions if p.client_id == client_id), None
    )
    if forget_partition is None:
        print(f"ERROR: No partition found for client_id={client_id}.")
        sys.exit(1)

    # 3. Create and save deletion request
    deletion_request_dir.mkdir(parents=True, exist_ok=True)
    request = DeletionRequest.now(client_id=client_id, reason="GDPR Article 17")
    save_deletion_request(request, deletion_json_path)

    print(
        f"\nDeletion request received:"
        f"\n  Client    : Client {client_id + 1} (index: {client_id})"
        f"\n  Samples   : {forget_partition.num_samples:,}"
        f"\n  Reason    : {request.reason}"
        f"\n  Timestamp : {request.timestamp}"
        f"\n  Saved to  : {deletion_json_path}"
    )

    # 4. Load CIFAR-10
    print("\nLoading CIFAR-10 …")
    train_dataset = load_cifar10(data_dir, train=True,  transform=get_train_transform())
    test_dataset  = load_cifar10(data_dir, train=False, transform=get_test_transform())
    print(f"  Train: {len(train_dataset):,} | Test: {len(test_dataset):,}")

    # 5. Load historical updates
    print(f"\nLoading historical updates from: {historical_updates_path}")
    if not historical_updates_path.exists():
        print(
            f"ERROR: Historical updates not found at {historical_updates_path}.\n"
            "Run scripts/train_federated_with_history.py first."
        )
        sys.exit(1)
    historical_updates = HistoricalUpdates.load_from_disk(historical_updates_path)
    print(f"  Loaded updates for clients: {historical_updates.all_client_ids()}")

    # 6. Run FedEraser unlearning
    print(f"\nRunning FedEraser unlearning for Client {client_id + 1} …")
    federaser_log = federaser_unlearn(
        forget_client_id=client_id,
        historical_updates=historical_updates,
        partitions=partitions,
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        config=cfg,
        save_path=federaser_model_path,
    )

    # 7. Compare original vs FedEraser-unlearned
    print("\nComparing original model vs FedEraser-unlearned model …")
    federaser_report = compare_models(
        original_model_path=original_model_path,
        unlearned_model_path=federaser_model_path,
        test_dataset=test_dataset,
        forget_client_partition=forget_partition,
        train_dataset=train_dataset,
        config=cfg,
    )
    federaser_report["method"] = "federaser"
    federaser_report["federaser_log"] = federaser_log
    append_experiment_result(
        PROJECT_ROOT / cfg.get(
            "results_markdown_path", "./logs/experiment_results.md"
        ),
        stage="Verification",
        method="FedEraser",
        event=f"forget client {client_id}",
        metrics={
            "verification_metrics_recorded": True,
            "original_accuracy_percent":
                f"{federaser_report['original_global_accuracy'] * 100:.2f}%",
            "unlearned_accuracy_percent":
                f"{federaser_report['unlearned_global_accuracy'] * 100:.2f}%",
            "original_loss": federaser_report["original_global_loss"],
            "unlearned_loss": federaser_report["unlearned_global_loss"],
            "forgetting_score": federaser_report["forgetting_score"],
            "weight_divergence_mean_l2":
                federaser_report["weight_divergence_mean_l2"],
            "prediction_agreement_forget_set":
                federaser_report["prediction_agreement_forget_set"],
        },
        artifact=f"logs/federaser_report_client_{client_id}.json",
    )
    append_training_result(
        PROJECT_ROOT / cfg.get(
            "results_markdown_path", "./logs/experiment_results.md"
        ),
        method="FedEraser",
        phase="unlearning",
        round_idx="final",
        train_loss=None,
        test_accuracy=federaser_log["unlearned_global_accuracy"],
        test_loss=federaser_log["unlearned_global_loss"],
        elapsed_sec=federaser_log["reconstruction_time_sec"],
        details=(
            f"forget_client={client_id}; "
            f"calibration_epochs={federaser_log['calibration_epochs']}; "
            "verification_metrics=recorded"
        ),
    )

    # 8. Compare original vs retrain-unlearned (Step 3 baseline) if available
    retrain_report: Optional[dict] = None
    if retrain_model_path.exists():
        print("Comparing original model vs retrain-unlearned model …")
        retrain_report = compare_models(
            original_model_path=original_model_path,
            unlearned_model_path=retrain_model_path,
            test_dataset=test_dataset,
            forget_client_partition=forget_partition,
            train_dataset=train_dataset,
            config=cfg,
        )
        retrain_report["method"] = "retrain"

    # 9. Build combined report and save
    full_report = {
        "forget_client_id": client_id,
        "federaser":        federaser_report,
        "retrain":          retrain_report,   # None if Step 3 not run
    }
    log_dir.mkdir(parents=True, exist_ok=True)
    save_comparison_report(full_report, report_path)
    print(f"FedEraser report saved to: {report_path}")
    append_experiment_result(
        PROJECT_ROOT / cfg.get(
            "results_markdown_path", "./logs/experiment_results.md"
        ),
        stage="FedEraser",
        method="FedEraser",
        event=f"forget client {client_id}",
        metrics={
            "test_accuracy_percent":
                f"{federaser_log['unlearned_global_accuracy'] * 100:.2f}%",
            "test_loss": federaser_log["unlearned_global_loss"],
            "reconstruction_time_sec":
                federaser_log["reconstruction_time_sec"],
            "calibration_epochs": federaser_log["calibration_epochs"],
        },
        artifact=str(report_path.relative_to(PROJECT_ROOT)),
    )

    # 10. Print comparison table
    print_federaser_table(federaser_report, retrain_report)

    print("Step 4 complete. FedEraser unlearning done.\n")


if __name__ == "__main__":
    main()
