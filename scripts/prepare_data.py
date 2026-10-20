"""
scripts/prepare_data.py
-----------------------
Entry point for Step 1: Dataset preparation and federated partitioning.

What this script does:
    1. Reads config/config.yaml.
    2. Fixes all random seeds for reproducibility.
    3. Downloads CIFAR-10 (if not already present).
    4. Applies the preprocessing pipeline.
    5. Partitions the training set among N federated clients (IID by default).
    6. Saves per-client index files and a global metadata snapshot.
    7. Prints a human-readable summary with class distributions.
    8. Runs three integrity checks:
         a) Every training sample belongs to exactly one client.
         b) No sample index is duplicated across clients.
         c) Total samples across all clients == total training samples.

Usage:
    python scripts/prepare_data.py
    python scripts/prepare_data.py --config path/to/other_config.yaml
"""

import argparse
import sys
from pathlib import Path
from collections import Counter
from typing import List

import yaml

# ---------------------------------------------------------------------------
# Path fix: allow running the script from the project root without installing
# the package (ensures `from data.xxx import ...` resolves correctly).
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.seed import set_seed
from data.download import load_cifar10, get_class_names
from data.preprocess import get_train_transform, get_test_transform
from data.partition import partition_dataset, save_partitions, ClientPartition


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(config_path: Path) -> dict:
    """Load and return the YAML configuration as a plain dict."""
    with config_path.open("r") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Summary / reporting helpers
# ---------------------------------------------------------------------------

def print_dataset_summary(num_train: int, num_test: int, num_classes: int) -> None:
    print("\nDataset:")
    print(f"  Train samples : {num_train:,}")
    print(f"  Test samples  : {num_test:,}")
    print(f"  Number of classes: {num_classes}")


def print_client_summary(
    partitions: List[ClientPartition],
    class_names: List[str],
) -> None:
    print("\nClients:")
    for p in partitions:
        print(f"  Client {p.client_id + 1:>2}: {p.num_samples:,} samples")

    print("\nClass distributions per client:")
    header = f"  {'Client':<10}" + "".join(f"  {name[:6]:>6}" for name in class_names)
    print(header)
    print("  " + "-" * (10 + 8 * len(class_names)))
    for p in partitions:
        row = f"  {f'Client {p.client_id + 1}' :<10}"
        for cls_idx in range(len(class_names)):
            count = p.class_distribution.get(cls_idx, 0)
            row += f"  {count:>6}"
        print(row)


# ---------------------------------------------------------------------------
# Integrity verification
# ---------------------------------------------------------------------------

def verify_partition_integrity(
    partitions: List[ClientPartition],
    total_train: int,
) -> None:
    """
    Assert three invariants that must hold for a valid IID partition:
        a) No index appears in more than one client.
        b) No index is duplicated within a single client.
        c) Union of all client indices == {0, …, total_train - 1}.
    """
    all_indices: List[int] = []
    for p in partitions:
        all_indices.extend(p.indices)

    # Check (b): duplicates within / across clients
    counter = Counter(all_indices)
    duplicates = [idx for idx, cnt in counter.items() if cnt > 1]
    if duplicates:
        raise AssertionError(
            f"INTEGRITY FAIL: {len(duplicates)} indices appear more than once "
            f"across clients. First few: {duplicates[:5]}"
        )

    # Check (a) + (c): total count and coverage
    total_client_samples = len(all_indices)
    if total_client_samples != total_train:
        raise AssertionError(
            f"INTEGRITY FAIL: Sum of client samples ({total_client_samples:,}) "
            f"!= total training samples ({total_train:,})."
        )

    expected_indices = set(range(total_train))
    actual_indices = set(all_indices)
    if actual_indices != expected_indices:
        missing = expected_indices - actual_indices
        extra   = actual_indices - expected_indices
        raise AssertionError(
            f"INTEGRITY FAIL: Index set mismatch. "
            f"Missing {len(missing)} indices, extra {len(extra)} indices."
        )

    print("\n✓ Integrity checks passed:")
    print("    a) Every training sample belongs to exactly one client.")
    print("    b) No sample index is duplicated across clients.")
    print(f"   c) Total client samples ({total_client_samples:,}) "
          f"== total training samples ({total_train:,}).")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare CIFAR-10 and partition among federated clients."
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

    seed          = cfg["seed"]
    num_clients   = cfg["num_clients"]
    partition_type = cfg["partition_type"]
    data_dir      = PROJECT_ROOT / cfg["data_dir"]
    partition_dir = PROJECT_ROOT / cfg["partition_dir"]

    # 2. Fix random seeds globally
    set_seed(seed)
    print(f"Random seed fixed: {seed}")

    # 3. Build transform pipelines
    train_transform = get_train_transform()
    test_transform  = get_test_transform()

    # 4. Download / load CIFAR-10
    print("\nLoading CIFAR-10 …")
    train_dataset = load_cifar10(data_dir, train=True,  transform=train_transform)
    test_dataset  = load_cifar10(data_dir, train=False, transform=test_transform)

    num_train  = len(train_dataset)
    num_test   = len(test_dataset)
    num_classes = cfg.get("num_classes", 10)
    class_names = get_class_names()

    print_dataset_summary(num_train, num_test, num_classes)

    # 5. Partition the training set
    print(f"\nPartitioning into {num_clients} clients ({partition_type}) …")
    partitions = partition_dataset(
        dataset=train_dataset,
        num_clients=num_clients,
        partition_type=partition_type,
        seed=seed,
    )

    # 6. Save partition artefacts (indices + metadata snapshot)
    metadata = {
        "dataset":        cfg["dataset"],
        "num_clients":    num_clients,
        "partition_type": partition_type,
        "seed":           seed,
        "num_train":      num_train,
        "num_test":       num_test,
        "num_classes":    num_classes,
    }
    save_partitions(partitions, partition_dir, metadata)
    print(f"Partition files saved to: {partition_dir}")

    # 7. Print summary
    print_client_summary(partitions, class_names)

    # 8. Verify integrity
    verify_partition_integrity(partitions, num_train)

    print("\nStep 1 complete. Ready for FedAvg implementation.\n")


if __name__ == "__main__":
    main()
