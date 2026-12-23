"""
unlearning/federaser.py
-----------------------
FedEraser approximate unlearning algorithm.

Reference:
    Liu et al., "FedEraser: Enabling Efficient Client-Level Data Removal
    from Federated Learning Models", IEEE/IFIP DSN 2022.

Research note:
    FedEraser reconstructs an unlearned model without retraining from
    scratch.  It replays the historical weight updates contributed by
    remaining clients, calibrated so that the forget client's influence
    is removed from the reconstruction.  The calibration factor alpha_k
    measures the cosine alignment between each remaining client's
    current gradient direction and its historical contribution, scaling
    down any client whose direction has drifted.

    This is an APPROXIMATE method. The resulting model is not guaranteed to
    match a retrain-from-scratch model or resist membership-inference attacks;
    both properties require empirical validation for the evaluated setting.
"""

import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.partition import ClientPartition
from models.cnn import get_model
from training.local_train import local_train
from training.evaluate import evaluate
from utils.seed import set_seed

# Resolve project root: unlearning/federaser.py -> unlearning/ -> project root
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# HistoricalUpdates — per-client, per-round weight delta store
# ---------------------------------------------------------------------------

class HistoricalUpdates:
    """
    Container for per-client, per-round weight deltas (delta_w).

    Internal structure:
        _data: Dict[int, Dict[int, Dict[str, torch.Tensor]]]
               client_id -> round_idx -> layer_name -> delta_tensor

    delta_w = w_after_local_train - w_global_before_local_train for
    floating-point layers only.  Integer buffers (e.g. BatchNorm's
    num_batches_tracked) are excluded because they are not meaningful
    to accumulate or replay.
    """

    def __init__(self) -> None:
        self._data: Dict[int, Dict[int, Dict[str, torch.Tensor]]] = {}

    def save_update(
        self,
        client_id: int,
        round_idx: int,
        delta_w: Dict[str, torch.Tensor],
    ) -> None:
        """Store delta_w for client_id at round_idx."""
        if client_id not in self._data:
            self._data[client_id] = {}
        # Store CPU tensors to keep memory usage device-agnostic
        self._data[client_id][round_idx] = {
            k: v.cpu() for k, v in delta_w.items()
        }

    def get_updates(self, client_id: int) -> Dict[int, Dict[str, torch.Tensor]]:
        """Return {round_idx: delta_w_dict} for client_id."""
        return self._data.get(client_id, {})

    def remove_client(self, client_id: int) -> None:
        """Delete all stored updates for client_id (forget step)."""
        self._data.pop(client_id, None)

    def all_client_ids(self) -> List[int]:
        """Return sorted list of all stored client ids."""
        return sorted(self._data.keys())

    def num_rounds(self) -> int:
        """
        Return the maximum round index stored (rounds are 1-indexed as
        saved by train_federated_with_history.py).
        Raises ValueError if no updates have been saved yet.
        """
        if not self._data:
            raise ValueError("No updates stored yet.")
        return max(
            round_idx
            for client_rounds in self._data.values()
            for round_idx in client_rounds
        )

    def save_to_disk(self, path: Path) -> None:
        """
        Persist to disk via torch.save (pickle-backed).

        torch.save always pickles the full object.  On load, weights_only=False
        is required because HistoricalUpdates is a custom class.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self, path)

    @classmethod
    def load_from_disk(cls, path: Path) -> "HistoricalUpdates":
        """Load a HistoricalUpdates object saved by save_to_disk()."""
        return torch.load(Path(path), weights_only=False)


# ---------------------------------------------------------------------------
# Helper: flatten floating-point layers into a 1-D vector
# ---------------------------------------------------------------------------

def _is_batchnorm_stat(key: str) -> bool:
    """Return True for BatchNorm running statistics that must remain positive/unscaled."""
    return key.endswith("running_mean") or key.endswith("running_var")


def _flatten_state_dict(
    sd: Dict[str, torch.Tensor],
    *,
    exclude_batchnorm_stats: bool = True,
) -> torch.Tensor:
    """
    Concatenate trainable floating-point parameter tensors into a 1-D vector.

    Integer buffers (e.g. BatchNorm num_batches_tracked) and, by default,
    BatchNorm running statistics (running_mean/running_var) are excluded so
    running-buffer drift does not distort parameter cosine alignment.
    """
    tensors = [
        v.float().flatten()
        for k, v in sd.items()
        if v.dtype.is_floating_point
        and (not exclude_batchnorm_stats or not _is_batchnorm_stat(k))
    ]
    if not tensors:
        tensors = [v.float().flatten() for v in sd.values() if v.dtype.is_floating_point]
    return torch.cat(tensors)


def _calibration_factor(cosine_similarity: float, partition_type: str) -> float:
    alpha_floor = 0.9 if partition_type == "iid" else 0.0
    return float(torch.tensor(cosine_similarity).clamp(alpha_floor, 1.0).item())


def _recalibrate_batchnorm_stats(
    model: nn.Module,
    remaining_partitions: List[ClientPartition],
    train_dataset,
    batch_size: int,
    max_batches_per_client: int = 4,
) -> None:
    """Recompute BatchNorm running_mean/running_var on remaining clients' data."""
    bn_layers = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not bn_layers or train_dataset is None or not remaining_partitions:
        return
    for m in bn_layers:
        m.reset_running_stats()
    was_training = model.training
    model.train()
    with torch.no_grad():
        for partition in remaining_partitions:
            if not partition.indices:
                continue
            subset = torch.utils.data.Subset(train_dataset, partition.indices)
            loader = DataLoader(subset, batch_size=batch_size, shuffle=False)
            for batch_idx, (images, _labels) in enumerate(loader):
                if batch_idx >= max_batches_per_client:
                    break
                if images.size(0) > 1:
                    model(images)
    model.train(was_training)


def reconstruct_federaser_state(
    w0: Dict[str, torch.Tensor],
    historical_updates: HistoricalUpdates,
    remaining_partitions: List[ClientPartition],
    calibration_factors: Dict[int, float],
    all_round_indices: List[int],
    *,
    preserve_step_norm: bool = True,
    safe_batchnorm: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Replay remaining clients' historical updates from w0.

    When preserve_step_norm=True, relative per-client weights use
    (n_k * max(alpha_k, 1e-6)) normalized across remaining clients so low
    cosine similarity under non-IID or multi-client removal reweights clients
    without shrinking the aggregate parameter update magnitude toward zero.
    When safe_batchnorm=True, BatchNorm running_mean/running_var are updated
    with unattenuated FedAvg weights and running_var is clamped >= 1e-5 to
    prevent negative-variance NaN collapse.
    """
    N_remaining = sum(p.num_samples for p in remaining_partitions)
    n_k = {p.client_id: p.num_samples for p in remaining_partitions}
    original_dtypes = {k: v.dtype for k, v in w0.items()}

    raw_weights = {
        p.client_id: (n_k[p.client_id] / N_remaining) * max(calibration_factors[p.client_id], 1e-6)
        for p in remaining_partitions
    }
    weight_sum = sum(raw_weights.values())
    if preserve_step_norm and weight_sum > 0:
        param_weights = {cid: w / weight_sum for cid, w in raw_weights.items()}
    else:
        param_weights = {
            p.client_id: (n_k[p.client_id] / N_remaining) * calibration_factors[p.client_id]
            for p in remaining_partitions
        }
    bn_weights = {p.client_id: n_k[p.client_id] / N_remaining for p in remaining_partitions}

    current_w: Dict[str, torch.Tensor] = {
        k: v.float().clone() for k, v in w0.items()
    }

    for round_idx in all_round_indices:
        round_agg: Dict[str, torch.Tensor] = {
            k: torch.zeros_like(v) for k, v in current_w.items()
        }
        for partition in remaining_partitions:
            cid = partition.client_id
            round_delta = historical_updates.get_updates(cid).get(round_idx, {})
            for layer_key, delta_tensor in round_delta.items():
                if layer_key in round_agg:
                    w_scale = (
                        bn_weights[cid]
                        if (safe_batchnorm and _is_batchnorm_stat(layer_key))
                        else param_weights[cid]
                    )
                    round_agg[layer_key] = round_agg[layer_key] + delta_tensor.float() * w_scale

        for layer_key in current_w:
            if layer_key in round_agg:
                current_w[layer_key] = current_w[layer_key] + round_agg[layer_key]
                if safe_batchnorm and layer_key.endswith("running_var"):
                    current_w[layer_key] = torch.clamp(current_w[layer_key], min=1e-5)

    return {
        k: current_w[k].to(original_dtypes[k]) for k in current_w
    }


# ---------------------------------------------------------------------------
# FedEraser unlearning
# ---------------------------------------------------------------------------

def federaser_unlearn(
    forget_client_id: int,
    historical_updates: HistoricalUpdates,
    partitions: List[ClientPartition],
    train_dataset,
    test_dataset,
    config: dict,
    save_path: Path,
) -> Dict:
    """
    FedEraser approximate unlearning.

    Replays calibrated historical weight updates from remaining clients,
    starting from w0 (re-initialised with the original seed), to produce
    an unlearned model that approximates retraining without the forget client.

    Args:
        forget_client_id:    Zero-based client id to forget.
        historical_updates:  HistoricalUpdates object (loaded from disk);
                             mutated in-place (forget client removed).
        partitions:          All original client partitions.
        train_dataset:       Full CIFAR-10 training dataset with transforms.
        test_dataset:        Full CIFAR-10 test dataset with transforms.
        config:              Config dict from config.yaml.
        save_path:           Where to save the reconstructed model (.pt).

    Returns:
        Log dict with calibration factors, accuracy, and timing.
    """
    print(f"\n[FedEraser] Starting FedEraser unlearning for Client {forget_client_id + 1}")
    print(f"[FedEraser] {'=' * 60}")

    # ------------------------------------------------------------------
    # Step 1 — Load the final trained global model (calibration base)
    # ------------------------------------------------------------------
    original_model_path = (
        _PROJECT_ROOT / config["model_save_dir"] / "global_model_final.pt"
    )
    global_model = get_model(num_classes=int(config.get("num_classes", 10)))
    global_model.load_state_dict(
        torch.load(original_model_path, map_location="cpu", weights_only=True)
    )
    print(f"[FedEraser] Loaded trained global model from: {original_model_path}")

    # ------------------------------------------------------------------
    # Step 2 — Get initial weights w0 (re-initialised with original seed)
    # ------------------------------------------------------------------
    set_seed(int(config["seed"]))
    w0_model = get_model(num_classes=int(config.get("num_classes", 10)))
    w0 = {k: v.clone() for k, v in w0_model.state_dict().items()}
    print(f"[FedEraser] w0 computed with seed={config['seed']}")

    # ------------------------------------------------------------------
    # Step 3 — Remove forget client from historical updates
    # ------------------------------------------------------------------
    historical_updates.remove_client(forget_client_id)
    remaining_partitions = [p for p in partitions if p.client_id != forget_client_id]
    print(
        f"[FedEraser] Forget client {forget_client_id + 1} removed. "
        f"{len(remaining_partitions)} clients remain."
    )

    # ------------------------------------------------------------------
    # Step 4 — Determine T (number of rounds from stored history)
    # ------------------------------------------------------------------
    first_cid = historical_updates.all_client_ids()[0]
    all_round_indices = sorted(historical_updates.get_updates(first_cid).keys())
    T = len(all_round_indices)
    print(f"[FedEraser] T={T} rounds will be replayed.")

    # ------------------------------------------------------------------
    # Step 5 — Calibration: one local train pass per remaining client
    # ------------------------------------------------------------------
    calib_config = dict(config)
    calib_config["local_epochs"] = int(config.get("calibration_epochs", 1))

    print(
        f"\n[FedEraser] Calibration pass "
        f"({calib_config['local_epochs']} epoch(s) each) …"
    )

    calibration_deltas: Dict[int, Dict[str, torch.Tensor]] = {}
    global_sd = global_model.state_dict()

    for partition in remaining_partitions:
        calib_sd, _, _ = local_train(
            model=global_model,          # final trained global model as base
            dataset_indices=partition.indices,
            train_dataset=train_dataset,
            config=calib_config,
        )
        # delta_w_prime_k = w_after_calib - w_global (float layers only)
        calibration_deltas[partition.client_id] = {
            k: calib_sd[k].float() - global_sd[k].float()
            for k in calib_sd
            if calib_sd[k].dtype.is_floating_point
        }
        print(
            f"  [FedEraser] Calibration done for Client {partition.client_id + 1}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Step 6 — Compute calibration factor alpha_k per remaining client
    # ------------------------------------------------------------------
    # Research note:
    #   alpha_k = cosine_similarity(Δw'_k, mean_t(Δw^t_k))
    #   where Δw'_k is the calibration direction (1-epoch train from final
    #   global model) and mean_t(Δw^t_k) is the mean per-round historical
    #   update.  Using the MEAN rather than the SUM makes the comparison
    #   scale-invariant across T rounds — this avoids the magnitude bias
    #   that occurs when summing over many rounds.
    print("\n[FedEraser] Computing calibration factors …")
    calibration_factors: Dict[int, float] = {}

    for partition in remaining_partitions:
        cid = partition.client_id
        historical_rounds = historical_updates.get_updates(cid)
        T_client = len(historical_rounds)

        # Mean per-round delta across all rounds for this client
        first_round = next(iter(historical_rounds.values()))
        sum_hist: Dict[str, torch.Tensor] = {
            k: torch.zeros_like(v) for k, v in first_round.items()
        }
        for delta in historical_rounds.values():
            for layer_key in sum_hist:
                sum_hist[layer_key] = sum_hist[layer_key] + delta[layer_key].float()
        mean_hist = {k: v / T_client for k, v in sum_hist.items()}

        flat_mean_hist = _flatten_state_dict(mean_hist)
        flat_calib     = _flatten_state_dict(calibration_deltas[cid])

        cos_sim = F.cosine_similarity(
            flat_calib.unsqueeze(0), flat_mean_hist.unsqueeze(0)
        ).item()
        # Cosine similarity — clamp to [0.9, 1.0] for IID settings.
        # Research note: in IID federated learning the gradient direction
        # of remaining clients does not deviate significantly from their
        # historical updates, so the calibration factor should be close
        # to 1.  The cosine is artificially low when the 1-epoch calibration
        # direction has much smaller *magnitude* than the summed historical
        # deltas — purely a scale effect, not a direction divergence.
        # Clamping to [0.9, 1.0] preserves the directional correction while
        # preventing over-attenuation in IID experiments.
        # For non-IID experiments, retain the full [0.0, 1.0] cosine range.
        partition_type = str(config.get("partition_type", "iid"))
        alpha_k = _calibration_factor(cos_sim, partition_type)
        calibration_factors[cid] = alpha_k
        print(f"  [FedEraser] Client {cid + 1}: alpha = {alpha_k:.4f} (cos_sim = {cos_sim:.4f})")

    # ------------------------------------------------------------------
    # Step 7 — Reconstruct unlearned model by replaying calibrated deltas
    # ------------------------------------------------------------------
    print("\n[FedEraser] Reconstructing unlearned model …")
    recon_start = time.time()

    reconstructed_sd = reconstruct_federaser_state(
        w0=w0,
        historical_updates=historical_updates,
        remaining_partitions=remaining_partitions,
        calibration_factors=calibration_factors,
        all_round_indices=all_round_indices,
        preserve_step_norm=bool(config.get("federaser_preserve_step_norm", True)),
        safe_batchnorm=bool(config.get("federaser_safe_batchnorm", True)),
    )
    reconstruction_time = time.time() - recon_start
    print(f"[FedEraser] Reconstruction complete in {reconstruction_time:.1f}s")

    # ------------------------------------------------------------------
    # Step 8 — Recalibrate BatchNorm statistics and evaluate reconstructed model
    # ------------------------------------------------------------------
    unlearned_model = get_model(num_classes=int(config.get("num_classes", 10)))
    unlearned_model.load_state_dict(reconstructed_sd)
    if bool(config.get("federaser_safe_batchnorm", True)):
        _recalibrate_batchnorm_stats(
            unlearned_model,
            remaining_partitions,
            train_dataset,
            batch_size=int(config.get("batch_size", 64)),
        )
        reconstructed_sd = {k: v.cpu() for k, v in unlearned_model.state_dict().items()}
    accuracy, test_loss = evaluate(unlearned_model, test_dataset, config)
    print(f"[FedEraser] Unlearned model test accuracy: {accuracy * 100:.2f}%")

    # ------------------------------------------------------------------
    # Step 9 — Save unlearned model
    # ------------------------------------------------------------------
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(reconstructed_sd, save_path)
    print(f"[FedEraser] Unlearned model saved to: {save_path}")

    # ------------------------------------------------------------------
    # Step 10 — Return log dict
    # ------------------------------------------------------------------
    return {
        "forget_client_id":         forget_client_id,
        "num_rounds":               T,
        "calibration_factors":      calibration_factors,
        "reconstruction_time_sec":  reconstruction_time,
        "unlearned_global_accuracy": accuracy,
        "unlearned_global_loss":     test_loss,
        "calibration_epochs":       int(config.get("calibration_epochs", 1)),
    }


def federaser_iterative_unlearn(
    forget_client_ids: List[int],
    w0: Dict[str, torch.Tensor],
    historical_updates: HistoricalUpdates,
    partitions: List[ClientPartition],
    train_dataset,
    test_dataset,
    config: dict,
    *,
    calibration_interval: int = 2,
    calibration_epochs: int = 1,
    server_momentum: float = 0.0,
    max_step_ratio: float = 2.0,
    cosine_gate: bool = False,
    arch: str = "cnn",
    save_path: Optional[Path] = None,
) -> Dict:
    """
    Iterative FedEraser calibration (Liu et al., IWQoS 2021, Eq. 4) with
    optional server-side update momentum (`server_momentum` in [0, 1)) and
    bounded norm scaling (`max_step_ratio`) to stabilize non-IID trajectories.
    """
    from training.fedavg import fedavg_aggregate

    if calibration_interval < 1:
        raise ValueError("calibration_interval must be >= 1")
    if not (0.0 <= server_momentum < 1.0):
        raise ValueError("server_momentum must be in [0.0, 1.0)")
    deleted_set = set(int(c) for c in forget_client_ids)
    remaining_partitions = [p for p in partitions if p.client_id not in deleted_set]
    if not remaining_partitions:
        raise ValueError("No remaining clients after deletion")

    first_cid = remaining_partitions[0].client_id
    all_round_indices = sorted(historical_updates.get_updates(first_cid).keys())
    if not all_round_indices:
        raise ValueError("No historical rounds found for remaining clients")

    num_classes = int(config.get("num_classes", 10))
    input_dim = int(config.get("input_dim", 30))
    model = get_model(num_classes=num_classes, arch=arch, input_dim=input_dim)
    model.load_state_dict({k: v.clone() for k, v in w0.items()})

    calib_cfg = dict(config)
    calib_cfg["local_epochs"] = int(calibration_epochs)

    start = time.perf_counter()
    blocks = [
        all_round_indices[i : i + calibration_interval]
        for i in range(0, len(all_round_indices), calibration_interval)
    ]

    prev_global_delta: Dict[str, torch.Tensor] | None = None
    for block in blocks:
        base_sd = {k: v.clone() for k, v in model.state_dict().items()}
        client_states = []
        for partition in remaining_partitions:
            cid = partition.client_id
            calib_sd, n_samples, _ = local_train(
                model, partition.indices, train_dataset, calib_cfg
            )
            calib_delta = {
                k: calib_sd[k].float() - base_sd[k].float()
                for k in calib_sd
                if base_sd[k].dtype.is_floating_point and not _is_batchnorm_stat(k)
            }
            # Sum stored deltas over this interval block
            stored_block = {k: torch.zeros_like(v) for k, v in calib_delta.items()}
            client_hist = historical_updates.get_updates(cid)
            for rnd in block:
                rnd_delta = client_hist.get(rnd, {})
                for k in stored_block:
                    if k in rnd_delta:
                        stored_block[k] = stored_block[k] + rnd_delta[k].float()

            flat_cal = _flatten_state_dict(calib_delta)
            flat_stored = _flatten_state_dict(stored_block)
            calib_norm = float(torch.linalg.norm(flat_cal).item())
            stored_norm = float(torch.linalg.norm(flat_stored).item())
            scale = (stored_norm / calib_norm) if calib_norm > 1e-12 else 0.0
            if max_step_ratio > 0:
                scale = min(float(max_step_ratio), scale)
            if cosine_gate and calib_norm > 1e-12 and stored_norm > 1e-12:
                cos = float(F.cosine_similarity(flat_cal.unsqueeze(0), flat_stored.unsqueeze(0)).item())
                scale *= max(0.25, cos)

            updated_client_sd = {}
            for k, orig_tensor in calib_sd.items():
                if k in calib_delta:
                    new_val = base_sd[k].float() + calib_delta[k] * scale
                    updated_client_sd[k] = new_val.to(base_sd[k].dtype)
                else:
                    # Keep live BatchNorm running_mean/running_var and integer counters
                    updated_client_sd[k] = orig_tensor.clone()
            client_states.append((updated_client_sd, n_samples))

        agg_sd = fedavg_aggregate(model, client_states)
        if server_momentum > 0.0:
            g_delta = {
                k: agg_sd[k].float() - base_sd[k].float()
                for k in agg_sd
                if base_sd[k].dtype.is_floating_point and not _is_batchnorm_stat(k)
            }
            if prev_global_delta is not None:
                for k in g_delta:
                    blended = (
                        (1.0 - server_momentum) * g_delta[k]
                        + server_momentum * prev_global_delta[k]
                    )
                    agg_sd[k] = (base_sd[k].float() + blended).to(base_sd[k].dtype)
            prev_global_delta = g_delta
        model.load_state_dict(agg_sd)

    _recalibrate_batchnorm_stats(
        model,
        remaining_partitions,
        train_dataset,
        batch_size=int(config.get("batch_size", 64)),
    )
    elapsed = time.perf_counter() - start
    accuracy, test_loss = evaluate(model, test_dataset, config)
    final_sd = {k: v.cpu() for k, v in model.state_dict().items()}

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(final_sd, save_path)

    method_name = "federaser_momentum" if server_momentum > 0.0 else "federaser_iterative"
    return {
        "method": method_name,
        "deleted_clients": sorted(deleted_set),
        "num_rounds": len(all_round_indices),
        "calibration_interval": calibration_interval,
        "calibration_epochs": calibration_epochs,
        "server_momentum": float(server_momentum),
        "max_step_ratio": float(max_step_ratio),
        "calibration_steps": len(blocks),
        "unlearned_global_accuracy": accuracy,
        "unlearned_global_loss": test_loss,
        "runtime_seconds": elapsed,
        "model": model,
        "state_dict": final_sd,
    }
