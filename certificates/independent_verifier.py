"""Reference-model consistency checks for auditor-authorized evidence.

This module does not prove that a training procedure was honestly executed.
It evaluates supplied measurements against thresholds calibrated from repeated
exact-retraining runs and returns INCONCLUSIVE when calibration or provenance
is missing.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from models.cnn import get_model


@dataclass(frozen=True)
class ReferenceCalibration:
    max_retained_utility_gap: float
    max_reference_model_distance: float
    independent_seed_count: int
    confidence_level: float
    calibration_sha256: str

    def __post_init__(self) -> None:
        _finite_nonnegative(
            self.max_retained_utility_gap, "max_retained_utility_gap"
        )
        _finite_nonnegative(
            self.max_reference_model_distance, "max_reference_model_distance"
        )
        if self.independent_seed_count < 5:
            raise ValueError("Calibration must contain at least five independent seeds")
        if not 0.5 < self.confidence_level < 1.0:
            raise ValueError("confidence_level must be in (0.5, 1)")
        if not re.fullmatch(r"[0-9a-f]{64}", self.calibration_sha256):
            raise ValueError("calibration_sha256 must be a SHA-256 digest")


@dataclass(frozen=True)
class VerificationResult:
    status: str
    checks: Mapping[str, bool | None]
    measured: Mapping[str, float | None]
    calibration_sha256: str | None
    limitations: tuple[str, ...]


@dataclass(frozen=True)
class CheckpointComparison:
    unlearned_checkpoint_sha256: str
    reference_checkpoint_sha256: str
    state_l2_distance: float
    relative_state_l2_distance: float
    unlearned_test_accuracy: float
    reference_test_accuracy: float
    heldout_accuracy_gap: float
    state_tensor_count: int
    state_scalar_count: int


def _load_state_dict(path: Path) -> Mapping[str, torch.Tensor]:
    try:
        state = torch.load(Path(path), map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"Unable to load model checkpoint: {path}") from error
    if not isinstance(state, Mapping) or not state:
        raise ValueError(f"Checkpoint is not a non-empty state dictionary: {path}")
    if any(not isinstance(key, str) or not isinstance(value, torch.Tensor)
           for key, value in state.items()):
        raise ValueError(f"Checkpoint contains a non-tensor state entry: {path}")
    return state


def _checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _test_accuracy(model: nn.Module, dataset: Dataset, batch_size: int) -> float:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    correct = 0
    total = 0
    model.eval()
    with torch.inference_mode():
        for images, labels in loader:
            predictions = model(images).argmax(dim=1)
            correct += int((predictions == labels).sum().item())
            total += int(labels.numel())
    if total == 0:
        raise ValueError("Evaluation dataset is empty")
    return correct / total


def compare_model_checkpoints(
    unlearned_model_path: Path,
    reference_model_path: Path,
    evaluation_dataset: Dataset,
    *,
    batch_size: int = 64,
    num_classes: int = 10,
) -> CheckpointComparison:
    """Measure exact checkpoint distance and held-out utility against a reference.

    The relative distance is ||theta_u - theta_ref||_F / ||theta_ref||_F
    over floating-point state tensors, including floating-point buffers.
    This matches the repository's existing relative-weight-distance metric.
    """
    unlearned_state = _load_state_dict(unlearned_model_path)
    reference_state = _load_state_dict(reference_model_path)
    if set(unlearned_state) != set(reference_state):
        raise ValueError("Model checkpoints have different state-dictionary keys")

    difference_squared = 0.0
    reference_squared = 0.0
    scalar_count = 0
    for key in sorted(unlearned_state):
        unlearned_tensor = unlearned_state[key]
        reference_tensor = reference_state[key]
        if unlearned_tensor.shape != reference_tensor.shape:
            raise ValueError(f"Model state shape differs for {key}")
        if not (
            torch.isfinite(unlearned_tensor).all()
            and torch.isfinite(reference_tensor).all()
        ):
            raise ValueError(f"Model state contains non-finite values for {key}")
        if not (
            torch.is_floating_point(unlearned_tensor)
            and torch.is_floating_point(reference_tensor)
        ):
            if unlearned_tensor.dtype != reference_tensor.dtype:
                raise ValueError(f"Model state dtype differs for {key}")
            continue
        unlearned_values = unlearned_tensor.to(dtype=torch.float64).reshape(-1)
        reference_values = reference_tensor.to(dtype=torch.float64).reshape(-1)
        delta = unlearned_values - reference_values
        difference_squared += float(torch.dot(delta, delta).item())
        reference_squared += float(
            torch.dot(reference_values, reference_values).item()
        )
        scalar_count += unlearned_values.numel()

    state_distance = math.sqrt(difference_squared)
    reference_norm = math.sqrt(reference_squared)
    if reference_norm == 0:
        raise ValueError("Reference checkpoint has zero state norm")

    unlearned_model = get_model(num_classes=num_classes)
    reference_model = get_model(num_classes=num_classes)
    unlearned_model.load_state_dict(unlearned_state, strict=True)
    reference_model.load_state_dict(reference_state, strict=True)
    unlearned_accuracy = _test_accuracy(
        unlearned_model, evaluation_dataset, batch_size
    )
    reference_accuracy = _test_accuracy(
        reference_model, evaluation_dataset, batch_size
    )
    return CheckpointComparison(
        unlearned_checkpoint_sha256=_checkpoint_sha256(unlearned_model_path),
        reference_checkpoint_sha256=_checkpoint_sha256(reference_model_path),
        state_l2_distance=state_distance,
        relative_state_l2_distance=state_distance / reference_norm,
        unlearned_test_accuracy=unlearned_accuracy,
        reference_test_accuracy=reference_accuracy,
        heldout_accuracy_gap=abs(unlearned_accuracy - reference_accuracy),
        state_tensor_count=len(unlearned_state),
        state_scalar_count=scalar_count,
    )


def _finite_nonnegative(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a numeric value")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return numeric


def _nearest_rank(values: Sequence[float], confidence_level: float) -> float:
    ordered = sorted(values)
    rank = max(1, math.ceil(confidence_level * len(ordered)))
    return ordered[rank - 1]


def calibrate_reference_thresholds(
    *,
    retained_utility_gaps: Sequence[float],
    pairwise_reference_distances: Sequence[float],
    independent_seed_count: int,
    confidence_level: float = 0.95,
) -> ReferenceCalibration:
    """Calibrate acceptance limits from repeat-to-repeat retraining variability."""
    if independent_seed_count < 5:
        raise ValueError("At least five independent reference seeds are required")
    if not 0.5 < confidence_level < 1.0:
        raise ValueError("confidence_level must be in (0.5, 1)")
    if len(retained_utility_gaps) < 5 or len(pairwise_reference_distances) < 5:
        raise ValueError("At least five repeatability observations are required")

    utility_values = [
        _finite_nonnegative(value, "retained_utility_gap")
        for value in retained_utility_gaps
    ]
    distance_values = [
        _finite_nonnegative(value, "pairwise_reference_distance")
        for value in pairwise_reference_distances
    ]
    calibration_data = {
        "confidence_level": confidence_level,
        "independent_seed_count": independent_seed_count,
        "pairwise_reference_distances": distance_values,
        "retained_utility_gaps": utility_values,
    }
    calibration_digest = hashlib.sha256(
        json.dumps(
            calibration_data, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    ).hexdigest()
    return ReferenceCalibration(
        max_retained_utility_gap=_nearest_rank(
            utility_values, confidence_level
        ),
        max_reference_model_distance=_nearest_rank(
            distance_values, confidence_level
        ),
        independent_seed_count=independent_seed_count,
        confidence_level=confidence_level,
        calibration_sha256=calibration_digest,
    )


def verify_reference_evidence(
    evidence: Mapping[str, Any],
    calibration: ReferenceCalibration | None,
) -> VerificationResult:
    """Check unlearned evidence against an exact-retraining reference.

    Evidence contains already-computed scalar measurements and artifact hashes;
    no client examples are loaded or returned by this function.
    """
    required_hashes = (
        "original_model_hash",
        "unlearned_model_hash",
        "reference_model_hash",
    )
    missing = [key for key in required_hashes if not evidence.get(key)]
    if missing:
        return VerificationResult(
            "INCONCLUSIVE",
            {"provenance": None, "retained_utility": None, "reference_distance": None},
            {"retained_utility_gap": None, "reference_model_distance": None},
            calibration.calibration_sha256 if calibration else None,
            (f"Missing artifact identifiers: {', '.join(missing)}",),
        )
    if evidence.get("evidence_provenance_verified") is not True:
        return VerificationResult(
            "INCONCLUSIVE",
            {"provenance": False, "retained_utility": None, "reference_distance": None},
            {"retained_utility_gap": None, "reference_model_distance": None},
            calibration.calibration_sha256 if calibration else None,
            ("Evidence provenance has not been independently authenticated.",),
        )
    if calibration is None:
        return VerificationResult(
            "INCONCLUSIVE",
            {"provenance": True, "retained_utility": None, "reference_distance": None},
            {"retained_utility_gap": None, "reference_model_distance": None},
            None,
            ("No multi-seed retraining calibration was supplied.",),
        )
    if calibration.independent_seed_count < 5:
        raise ValueError("Calibration must contain at least five independent seeds")
    if not 0.5 < calibration.confidence_level < 1.0:
        raise ValueError("Calibration confidence level is invalid")

    try:
        for field in required_hashes:
            if not isinstance(evidence[field], str) or not re.fullmatch(
                r"[0-9a-f]{64}", evidence[field]
            ):
                raise ValueError(f"{field} must be a SHA-256 digest")
        unlearned_utility = float(evidence["unlearned_retained_utility"])
        reference_utility = float(evidence["reference_retained_utility"])
        reference_distance = _finite_nonnegative(
            evidence["unlearned_to_reference_model_distance"],
            "unlearned_to_reference_model_distance",
        )
    except (KeyError, TypeError, ValueError):
        return VerificationResult(
            "INCONCLUSIVE",
            {"provenance": True, "retained_utility": None, "reference_distance": None},
            {"retained_utility_gap": None, "reference_model_distance": None},
            calibration.calibration_sha256,
            ("Required reference measurements are missing or invalid.",),
        )
    if not (
        math.isfinite(unlearned_utility)
        and math.isfinite(reference_utility)
        and 0 <= unlearned_utility <= 1
        and 0 <= reference_utility <= 1
    ):
        raise ValueError("Retained utility measurements must be finite values in [0, 1]")

    utility_gap = abs(unlearned_utility - reference_utility)
    utility_ok = utility_gap <= calibration.max_retained_utility_gap
    distance_ok = (
        reference_distance <= calibration.max_reference_model_distance
    )
    status = "PASS" if utility_ok and distance_ok else "FAIL"
    return VerificationResult(
        status=status,
        checks={
            "provenance": True,
            "retained_utility": utility_ok,
            "reference_distance": distance_ok,
        },
        measured={
            "retained_utility_gap": utility_gap,
            "reference_model_distance": reference_distance,
        },
        calibration_sha256=calibration.calibration_sha256,
        limitations=(
            "A PASS means consistency with the supplied retraining reference, not proof of deletion.",
            "A malicious issuer can fabricate measurements unless their provenance is independently trusted.",
            "This predicate does not provide zero-knowledge or differential-privacy guarantees.",
        ),
    )


def calibration_record(calibration: ReferenceCalibration) -> dict[str, Any]:
    return asdict(calibration)
