"""
training/fedavg.py
------------------
FedAvg aggregation: weighted average of client model weights.

Reference:
    McMahan et al., "Communication-Efficient Learning of Deep Networks
    from Decentralized Data", AISTATS 2017.

Research note:
    The weighted average (weight proportional to local dataset size) is
    critical for correctness when clients have different numbers of samples.
    In this IID setup all clients have equal sizes, so the weights are
    uniform — but the implementation is general so it handles non-IID
    splits and unequal client sizes without modification.

    This aggregation function will also be used in the retraining reference
    model for the unlearning certification step (Step 5+): the same FedAvg
    logic runs after dropping the deleted client.
"""

from typing import Dict, List, Tuple

import torch


def fedavg_aggregate(
    global_model: torch.nn.Module,
    client_updates: List[Tuple[Dict[str, torch.Tensor], int]],
) -> Dict[str, torch.Tensor]:
    """
    Compute the FedAvg weighted average of client state dicts.

    Args:
        global_model:   The current global model.  Used only to determine
                        the set of parameter names and their dtypes; its
                        weights are NOT used in the average.
        client_updates: List of (state_dict, num_samples) pairs — one entry
                        per participating client.  state_dicts must all share
                        the same keys as global_model.state_dict().

    Returns:
        A new state_dict whose tensors are the weighted average.
        The returned dict can be loaded directly with
        model.load_state_dict(aggregated_state_dict).

    Raises:
        ValueError: If client_updates is empty.
    """
    if not client_updates:
        raise ValueError("client_updates must not be empty.")

    total_samples = sum(n for _, n in client_updates)

    # Initialise accumulator with zeros matching the global model's shapes
    aggregated: Dict[str, torch.Tensor] = {
        k: torch.zeros_like(v, dtype=torch.float32)
        for k, v in global_model.state_dict().items()
    }

    for state_dict, num_samples in client_updates:
        weight = num_samples / total_samples
        for key in aggregated:
            # Cast to float32 for accumulation (handles int buffers like
            # BatchNorm's num_batches_tracked which should not be averaged)
            aggregated[key] += state_dict[key].float() * weight

    # Restore original dtypes (e.g. Long for tracked integer buffers)
    original_dtypes = {k: v.dtype for k, v in global_model.state_dict().items()}
    for key in aggregated:
        aggregated[key] = aggregated[key].to(original_dtypes[key])

    return aggregated
