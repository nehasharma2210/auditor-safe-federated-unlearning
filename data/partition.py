"""
data/partition.py
-----------------
Federated client partitioning logic.

Design:
    The public entry point is `partition_dataset()`, which dispatches to
    a strategy function based on the `partition_type` string from the
    config.  Adding a new strategy (e.g. Dirichlet non-IID) requires only:
      1. Writing a new `_partition_<strategy>()` function.
      2. Adding it to the PARTITION_STRATEGIES registry dict.
    No other code needs to change — the rest of the pipeline uses the
    ClientPartition dataclass, which is strategy-agnostic.

ClientPartition dataclass:
    Stores per-client metadata WITHOUT duplicating image data.  Only the
    indices into the original dataset are kept, so the entire partition
    for 10 clients on CIFAR-10 is < 1 MB on disk.
"""

import json
import numpy as np
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List

import torchvision


# ---------------------------------------------------------------------------
# Data structure
# ---------------------------------------------------------------------------

@dataclass
class ClientPartition:
    """
    Lightweight descriptor for one federated client's local dataset.

    Attributes:
        client_id:          Zero-based integer identifier.
        indices:            List of indices into the *training* dataset.
        num_samples:        len(indices) — stored explicitly for fast lookup.
        class_distribution: Mapping from class label (int) to sample count.
    """
    client_id: int
    indices: List[int]
    num_samples: int
    class_distribution: Dict[int, int]


# ---------------------------------------------------------------------------
# IID strategy
# ---------------------------------------------------------------------------

def _partition_iid(
    dataset: torchvision.datasets.CIFAR10,
    num_clients: int,
    rng: np.random.Generator,
) -> List[ClientPartition]:
    """
    Partition the dataset uniformly at random (IID assumption).

    IID means every client receives the same number of samples and each
    client's class distribution approximates the global distribution.
    This is the standard baseline in federated learning literature
    (McMahan et al., 2017).

    Algorithm:
        1. Shuffle all training indices with the seeded RNG.
        2. Split the shuffled list into num_clients equal chunks
           (last chunk may be 1 sample larger if not evenly divisible).
        3. Compute per-client class distribution for logging/verification.

    Args:
        dataset:    The full CIFAR-10 training dataset.
        num_clients: Number of federated clients to create.
        rng:        Seeded NumPy random generator for reproducibility.

    Returns:
        List of ClientPartition objects, one per client.
    """
    n = len(dataset)
    all_indices = np.arange(n)
    rng.shuffle(all_indices)

    # np.array_split handles non-divisible sizes gracefully
    client_index_chunks = np.array_split(all_indices, num_clients)

    # Retrieve all labels once (avoid repeated dataset[i] calls)
    all_labels = np.array(dataset.targets)

    partitions: List[ClientPartition] = []
    for cid, chunk in enumerate(client_index_chunks):
        chunk_list = chunk.tolist()
        labels_in_chunk = all_labels[chunk]
        class_counts = {
            int(cls): int(count)
            for cls, count in zip(*np.unique(labels_in_chunk, return_counts=True))
        }
        partitions.append(ClientPartition(
            client_id=cid,
            indices=chunk_list,
            num_samples=len(chunk_list),
            class_distribution=class_counts,
        ))

    return partitions


# ---------------------------------------------------------------------------
# Strategy registry — extend here for non-IID strategies
# ---------------------------------------------------------------------------

PARTITION_STRATEGIES = {
    "iid": _partition_iid,
    # "non_iid_dirichlet": _partition_dirichlet,  # add in next milestone
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def partition_dataset(
    dataset: torchvision.datasets.CIFAR10,
    num_clients: int,
    partition_type: str,
    seed: int,
) -> List[ClientPartition]:
    """
    Partition *dataset* among *num_clients* clients using *partition_type*.

    Args:
        dataset:        Full CIFAR-10 training dataset.
        num_clients:    Number of clients (default 10 per config).
        partition_type: Strategy key — must exist in PARTITION_STRATEGIES.
        seed:           Integer seed for the NumPy RNG so the split is
                        reproducible independently of any other global state.

    Returns:
        List of ClientPartition descriptors (one per client).

    Raises:
        ValueError: If partition_type is not a registered strategy.
    """
    if partition_type not in PARTITION_STRATEGIES:
        available = list(PARTITION_STRATEGIES.keys())
        raise ValueError(
            f"Unknown partition_type '{partition_type}'. "
            f"Available: {available}"
        )

    # Use a dedicated RNG so partitioning is reproducible regardless of
    # what other random operations happened before this call.
    rng = np.random.default_rng(seed)
    strategy_fn = PARTITION_STRATEGIES[partition_type]
    return strategy_fn(dataset, num_clients, rng)


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------

def save_partitions(
    partitions: List[ClientPartition],
    partition_dir: Path,
    metadata: dict,
) -> None:
    """
    Persist partition data to *partition_dir* as JSON files.

    Files written:
        partitions/client_<id>.json  — per-client indices + class dist.
        partitions/metadata.json     — global config snapshot for reproducibility.

    Storing indices (not pixel data) keeps the saved artefacts tiny and
    avoids duplicating the dataset on disk.

    Args:
        partitions:    List of ClientPartition objects.
        partition_dir: Target directory (created if absent).
        metadata:      Dict of config values to embed in metadata.json.
    """
    partition_dir = Path(partition_dir)
    partition_dir.mkdir(parents=True, exist_ok=True)

    for p in partitions:
        client_file = partition_dir / f"client_{p.client_id}.json"
        with client_file.open("w") as f:
            json.dump(asdict(p), f, indent=2)

    meta_file = partition_dir / "metadata.json"
    with meta_file.open("w") as f:
        json.dump(metadata, f, indent=2)


def load_partitions(partition_dir: Path) -> List[ClientPartition]:
    """
    Reload saved partitions from *partition_dir*.

    Returns:
        List of ClientPartition objects sorted by client_id.

    Raises:
        FileNotFoundError: If partition_dir or any client file is missing.
    """
    partition_dir = Path(partition_dir)
    client_files = sorted(partition_dir.glob("client_*.json"))

    if not client_files:
        raise FileNotFoundError(
            f"No client partition files found in {partition_dir}. "
            "Run scripts/prepare_data.py first."
        )

    partitions: List[ClientPartition] = []
    for cf in client_files:
        with cf.open("r") as f:
            data = json.load(f)
        # Convert class_distribution keys back to int (JSON forces str keys)
        data["class_distribution"] = {
            int(k): v for k, v in data["class_distribution"].items()
        }
        partitions.append(ClientPartition(**data))

    return sorted(partitions, key=lambda p: p.client_id)
