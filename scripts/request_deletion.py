"""
scripts/request_deletion.py
----------------------------
Entry point for Step 3: Federated Unlearning via client deletion request.

What this script does:
    1. Parses the requesting client's ID from the command line.
    2. Loads config and the pre-computed client partitions.
    3. Creates and saves a formal DeletionRequest record.
    4. Loads CIFAR-10 (train + test) with transforms.
    5. Retrains a fresh global model from scratch on all clients EXCEPT
       the forget client (exact unlearning / retrain-from-scratch baseline).
    6. Saves the unlearned model.
    7. Compares the original and unlearned models across multiple metrics.
    8. Saves the comparison report as JSON.
    9. Prints a clean human-readable verification table.

Usage:
    python scripts/request_deletion.py --client_id 3
    python scripts/request_deletion.py --client_id 3 --config config/config.yaml

Note:
    client_id is 0-indexed (Client 4 in 1-indexed display = --client_id 3).
    Retraining runs for num_rounds rounds on 9 clients — expect ~15-25 min
    on CPU.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List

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
from unlearning.retrain import retrain_without_client
from unlearning.verify_unlearning import compare_models, save_comparison_report
from utils.results_log import append_experiment_result


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(config_path: Path) -> dict:
    with config_path.open("r") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Pretty-print the comparison table
# ---------------------------------------------------------------------------

def print_verification_table(report: dict) -> None:
    cid        = report["forget_client_id"]
    n_samples  = report["forget_client_num_samples"]
    orig_g_acc = report["original_global_accuracy"]   * 100
    unl_g_acc  = report["unlearned_global_accuracy"]  * 100
    orig_f_acc = report["original_forget_accuracy"]   * 100
    unl_f_acc  = report["unlearned_forget_accuracy"]  * 100
    l2         = report["weight_divergence_mean_l2"]
    agree      = report["prediction_agreement_forget_set"] * 100

    print()
    print("=" * 46)
    print("     Unlearning Verification Report")
    print("=" * 46)
    print(f"  Forget client          : Client {cid + 1} (index: {cid})")
    print(f"  Samples forgotten      : {n_samples:,}")
    print()
    print("  Original model (trained on ALL clients):")
    print(f"    Global test accuracy : {orig_g_acc:.2f}%")
    print(f"    Forget-set accuracy  : {orig_f_acc:.2f}%")
    print()
    print(f"  Unlearned model (retrained WITHOUT Client {cid + 1}):")
    print(f"    Global test accuracy : {unl_g_acc:.2f}%")
    print(f"    Forget-set accuracy  : {unl_f_acc:.2f}%")
    print()
    print(f"  Weight divergence (mean L2) : {l2:.6f}")
    print(f"  Prediction agreement        : {agree:.2f}%")
    print("=" * 46)
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Submit a deletion request and produce an unlearned model."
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

    client_id     = args.client_id
    num_clients   = cfg["num_clients"]

    if not (0 <= client_id < num_clients):
        print(f"ERROR: --client_id must be in range 0–{num_clients - 1}.")
        sys.exit(1)

    partition_dir        = PROJECT_ROOT / cfg["partition_dir"]
    model_save_dir       = PROJECT_ROOT / cfg["model_save_dir"]
    deletion_request_dir = PROJECT_ROOT / cfg["deletion_request_dir"]
    log_dir              = PROJECT_ROOT / cfg["unlearning_log_dir"]
    data_dir             = PROJECT_ROOT / cfg["data_dir"]
    original_model_path  = model_save_dir / "global_model_final.pt"
    unlearned_model_path = model_save_dir / f"unlearned_model_client_{client_id}.pt"
    deletion_json_path   = deletion_request_dir / f"deletion_client_{client_id}.json"
    report_path          = log_dir / f"unlearning_report_client_{client_id}.json"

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

    # 5. Retrain without the forget client
    retrain_log = retrain_without_client(
        forget_client_id=client_id,
        partitions=partitions,
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        config=cfg,
        save_path=unlearned_model_path,
    )

    # Save retrain log alongside the report
    retrain_log_path = log_dir / f"retrain_log_client_{client_id}.json"
    log_dir.mkdir(parents=True, exist_ok=True)
    with retrain_log_path.open("w") as f:
        json.dump(retrain_log, f, indent=2)
    print(f"[RETRAIN] Retrain log saved to: {retrain_log_path}")

    # 6. Compare original vs. unlearned model
    print("\nComparing original and unlearned models …")
    report = compare_models(
        original_model_path=original_model_path,
        unlearned_model_path=unlearned_model_path,
        test_dataset=test_dataset,
        forget_client_partition=forget_partition,
        train_dataset=train_dataset,
        config=cfg,
    )

    # 7. Save comparison report
    save_comparison_report(report, report_path)
    print(f"Comparison report saved to: {report_path}")
    append_experiment_result(
        PROJECT_ROOT / cfg.get(
            "results_markdown_path", "./logs/experiment_results.md"
        ),
        stage="Verification",
        method="Retrain",
        event=f"forget client {client_id}",
        metrics={
            "verification_metrics_recorded": True,
            "original_accuracy_percent":
                f"{report['original_global_accuracy'] * 100:.2f}%",
            "unlearned_accuracy_percent":
                f"{report['unlearned_global_accuracy'] * 100:.2f}%",
            "original_loss": report["original_global_loss"],
            "unlearned_loss": report["unlearned_global_loss"],
            "forgetting_score": report["forgetting_score"],
            "weight_divergence_mean_l2":
                report["weight_divergence_mean_l2"],
            "prediction_agreement_forget_set":
                report["prediction_agreement_forget_set"],
        },
        artifact=str(report_path.relative_to(PROJECT_ROOT)),
    )

    # 8. Print table
    print_verification_table(report)

    print("Step 3 complete. Ready for proof/certificate generation.\n")


if __name__ == "__main__":
    main()
