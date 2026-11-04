
"""
training/fedavg.py
------------------
Federated Averaging (FedAvg) aggregation.

Floating-point model parameters and buffers are aggregated using
sample-size-weighted averaging.

Non-floating-point buffers are not averaged:
- BatchNorm's num_batches_tracked uses the maximum client counter.
- Other non-floating buffers must be identical across clients.

Reference:
    McMahan et al., "Communication-Efficient Learning of Deep Networks
    from Decentralized Data", AISTATS 2017.
"""

from typing import Dict, List, Tuple

import torch


def fedavg_aggregate(
    global_model: torch.nn.Module,
    client_updates: List[Tuple[Dict[str, torch.Tensor], int]],
) -> Dict[str, torch.Tensor]:
    """
    Aggregate client model state dictionaries using FedAvg.

    Args:
        global_model:
            Current global model. Its state_dict provides the expected
            keys, shapes, and data types.

        client_updates:
            List of (client_state_dict, num_samples) pairs.

    Returns:
        Aggregated state dictionary that can be loaded into global_model.

    Raises:
        ValueError:
            If updates are empty, sample counts are invalid, state-dict
            keys/shapes differ, or non-counter integer buffers disagree.
    """

    # ---------------------------------------------------------
    # 1. Validate input
    # ---------------------------------------------------------

    if not client_updates:
        raise ValueError("client_updates must not be empty.")

    for client_index, (state_dict, num_samples) in enumerate(client_updates):
        if not isinstance(num_samples, int) or num_samples <= 0:
            raise ValueError(
                f"Client {client_index}: num_samples must be a positive integer."
            )

        if not isinstance(state_dict, dict):
            raise ValueError(
                f"Client {client_index}: state_dict must be a dictionary."
            )

    global_state = global_model.state_dict()
    expected_keys = set(global_state.keys())

    total_samples = sum(num_samples for _, num_samples in client_updates)

    # ---------------------------------------------------------
    # 2. Validate client state dictionaries
    # ---------------------------------------------------------

    for client_index, (client_state, _) in enumerate(client_updates):

        if set(client_state.keys()) != expected_keys:
            raise ValueError(
                f"Client {client_index}: state_dict keys do not match "
                "the global model."
            )

        for key, global_tensor in global_state.items():

            client_tensor = client_state[key]

            if not isinstance(client_tensor, torch.Tensor):
                raise ValueError(
                    f"Client {client_index}: '{key}' is not a tensor."
                )

            if client_tensor.shape != global_tensor.shape:
                raise ValueError(
                    f"Client {client_index}: shape mismatch for '{key}'."
                )

            if client_tensor.dtype != global_tensor.dtype:
                raise ValueError(
                    f"Client {client_index}: dtype mismatch for '{key}'."
                )

    # ---------------------------------------------------------
    # 3. Aggregate state dictionaries
    # ---------------------------------------------------------

    aggregated: Dict[str, torch.Tensor] = {}

    for key, global_tensor in global_state.items():

        # -----------------------------------------------------
        # Case A: Floating-point parameters and buffers
        # -----------------------------------------------------

        if torch.is_floating_point(global_tensor):

            # Use a stable accumulation type.
            accumulation_dtype = (
                torch.float64
                if global_tensor.dtype == torch.float64
                else torch.float32
            )

            accumulator = torch.zeros(
                global_tensor.shape,
                dtype=accumulation_dtype,
                device="cpu",
            )

            for client_state, num_samples in client_updates:

                weight = num_samples / total_samples

                client_tensor = client_state[key].detach().to(
                    device="cpu",
                    dtype=accumulation_dtype,
                )

                accumulator += weight * client_tensor

            aggregated[key] = accumulator.to(global_tensor.dtype)

        # -----------------------------------------------------
        # Case B: Complex-valued tensors
        # -----------------------------------------------------

        elif torch.is_complex(global_tensor):

            accumulation_dtype = (
                torch.complex128
                if global_tensor.dtype == torch.complex128
                else torch.complex64
            )

            accumulator = torch.zeros(
                global_tensor.shape,
                dtype=accumulation_dtype,
                device="cpu",
            )

            for client_state, num_samples in client_updates:

                weight = num_samples / total_samples

                client_tensor = client_state[key].detach().to(
                    device="cpu",
                    dtype=accumulation_dtype,
                )

                accumulator += weight * client_tensor

            aggregated[key] = accumulator.to(global_tensor.dtype)

        # -----------------------------------------------------
        # Case C: BatchNorm integer counter
        # -----------------------------------------------------

        elif key.endswith("num_batches_tracked"):

            # This is a counter, not a model parameter.
            # Averaging integer counters is not meaningful.
            # Use the largest observed client counter.
            counters = [
                client_state[key].detach().cpu()
                for client_state, _ in client_updates
            ]

            aggregated[key] = torch.stack(counters).max(dim=0).values

        # -----------------------------------------------------
        # Case D: Other non-floating-point buffers
        # -----------------------------------------------------

        else:

            reference = client_updates[0][0][key].detach().cpu()

            for client_state, _ in client_updates[1:]:

                current = client_state[key].detach().cpu()

                if not torch.equal(reference, current):
                    raise ValueError(
                        f"Non-floating buffer '{key}' differs across clients. "
                        "Define an explicit aggregation rule for this buffer."
                    )

            aggregated[key] = reference.clone()

    return aggregated
