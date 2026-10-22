"""
certificates/ablation.py
-------------------------
Certificate ablation study: controlled variants of the baseline certificate.

Purpose
-------
Determine which certificate fields contribute to privacy leakage.  We
create variants by progressively removing or masking fields.  For each
variant:
  - The privacy attack is run (same protocol as baseline).
  - Verification correctness is checked (can the outcome still be computed?).
  - Certificate size and generation time are recorded.

Ablation variants
-----------------
Each variant is identified by a name and a frozenset of REMOVED field names.

  VARIANT_FULL
    All baseline fields — used as the leakage reference.

  VARIANT_NO_METADATA
    Remove: timestamp, event_sequence, method.
    Keeps: hashes, metrics, outcome.
    Purpose: measure how much timing / ordering information contributes.

  VARIANT_NO_DETAILED_METRICS
    Remove: verification_metrics (the dict of float values).
    Keeps: hashes, thresholds, outcome.
    Purpose: measure how much per-metric floats contribute vs. just outcome.

  VARIANT_HASHES_ONLY
    Remove: verification_metrics, thresholds.
    Keeps: hashes, outcome, schema, event_id, method.
    Purpose: bare-minimum verifiable certificate.

  VARIANT_MINIMAL
    Keep ONLY: schema_version, event_id, original_model_hash,
    unlearned_model_hash, verification_outcome.
    Purpose: absolute minimum for integrity verification.

Design notes:
  - Removing a field does NOT change how the outcome was computed — the
    outcome was computed from the full metrics before masking.
  - Verification correctness for variants that omit metrics is defined as:
    "the auditor can still confirm the outcome given just the model hashes".
  - We do NOT remove model hashes because that breaks integrity entirely.
"""

import copy
import json
import time
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

from certificates.certificate import generate_certificate, DEFAULT_THRESHOLDS

# ---------------------------------------------------------------------------
# Variant definitions
# ---------------------------------------------------------------------------

VARIANT_FULL = "full"
VARIANT_NO_METADATA = "no_metadata"
VARIANT_NO_DETAILED_METRICS = "no_detailed_metrics"
VARIANT_HASHES_ONLY = "hashes_only"
VARIANT_MINIMAL = "minimal"

ALL_VARIANTS = [
    VARIANT_FULL,
    VARIANT_NO_METADATA,
    VARIANT_NO_DETAILED_METRICS,
    VARIANT_HASHES_ONLY,
    VARIANT_MINIMAL,
]

# Fields removed per variant (relative to the FULL baseline certificate)
VARIANT_REMOVED_FIELDS: Dict[str, FrozenSet[str]] = {
    VARIANT_FULL:                frozenset(),
    VARIANT_NO_METADATA:         frozenset({"timestamp", "event_sequence", "method"}),
    VARIANT_NO_DETAILED_METRICS: frozenset({"verification_metrics"}),
    VARIANT_HASHES_ONLY:         frozenset({"verification_metrics", "thresholds"}),
    VARIANT_MINIMAL:             frozenset({
        "event_sequence", "timestamp", "method",
        "client_id_hash", "deletion_request_hash",
        "retrain_model_hash", "verification_metrics", "thresholds",
    }),
}

# Fields retained per variant (for documentation)
VARIANT_DESCRIPTIONS: Dict[str, str] = {
    VARIANT_FULL:
        "All baseline fields — leakage reference.",
    VARIANT_NO_METADATA:
        "Remove timestamp, event_sequence, method. "
        "Measures leakage from ordering/timing metadata.",
    VARIANT_NO_DETAILED_METRICS:
        "Remove float metric values; keep outcome only. "
        "Measures leakage from per-metric floats.",
    VARIANT_HASHES_ONLY:
        "Keep hashes + outcome only; no metrics, no thresholds. "
        "Measures leakage from minimal verifiable certificate.",
    VARIANT_MINIMAL:
        "Absolute minimum: schema, event_id, two model hashes, outcome.",
}


# ---------------------------------------------------------------------------
# Variant generation
# ---------------------------------------------------------------------------

def generate_variant(
    baseline_certificate: Dict,
    variant_name: str,
) -> Dict:
    """
    Derive an ablation variant from a full baseline certificate by removing
    fields according to VARIANT_REMOVED_FIELDS[variant_name].

    The baseline_certificate must already be fully generated (call
    generate_certificate() first).

    Returns a new dict (does not mutate the input).
    """
    if variant_name not in VARIANT_REMOVED_FIELDS:
        raise ValueError(
            f"Unknown variant '{variant_name}'. "
            f"Choose from: {list(VARIANT_REMOVED_FIELDS.keys())}"
        )

    removed = VARIANT_REMOVED_FIELDS[variant_name]
    variant = {k: v for k, v in baseline_certificate.items() if k not in removed}
    variant["ablation_variant"] = variant_name
    return variant


def generate_all_variants(baseline_certificate: Dict) -> Dict[str, Dict]:
    """
    Generate all ablation variants from a baseline certificate.

    Returns:
        {variant_name: variant_certificate_dict}
    """
    return {
        name: generate_variant(baseline_certificate, name)
        for name in ALL_VARIANTS
    }


# ---------------------------------------------------------------------------
# Variant metadata
# ---------------------------------------------------------------------------

def certificate_byte_size(certificate: Dict) -> int:
    """Return the JSON serialised size of a certificate in bytes."""
    return len(json.dumps(certificate, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def variant_field_inventory(variant_name: str) -> Dict[str, Any]:
    """
    Return a description of what is retained and removed for *variant_name*.
    """
    removed = set(VARIANT_REMOVED_FIELDS[variant_name])

    # All possible baseline fields
    all_baseline = {
        "schema_version", "event_id", "event_sequence", "timestamp",
        "method", "client_id_hash", "deletion_request_hash",
        "original_model_hash", "unlearned_model_hash", "retrain_model_hash",
        "verification_metrics", "thresholds", "verification_outcome",
    }
    retained = all_baseline - removed

    return {
        "variant": variant_name,
        "description": VARIANT_DESCRIPTIONS[variant_name],
        "retained_fields": sorted(retained),
        "removed_fields":  sorted(removed),
        "num_retained": len(retained),
        "num_removed":  len(removed),
    }


def verification_possible(variant_name: str) -> bool:
    """
    Return True if a variant retains enough information for an auditor to
    confirm the verification_outcome is plausible (i.e. model hashes are
    present and outcome is present).

    Note: this is a structural check only — it does not rerun the
    verification computation.
    """
    removed = VARIANT_REMOVED_FIELDS[variant_name]
    # Minimum requirement: original + unlearned model hashes + outcome
    required_for_verification = {
        "original_model_hash",
        "unlearned_model_hash",
        "verification_outcome",
    }
    return not required_for_verification.intersection(removed)


# ---------------------------------------------------------------------------
# Ablation record persistence
# ---------------------------------------------------------------------------

def save_ablation_record(
    ablation_record: Dict,
    path: Path,
) -> None:
    """
    Save a full ablation record (all variants for one event) to JSON.
    Does not overwrite existing files.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Ablation record already exists at {path}")
    with path.open("w") as f:
        json.dump(ablation_record, f, indent=2, sort_keys=True)


def load_ablation_record(path: Path) -> Dict:
    """Load an ablation record from *path*."""
    with Path(path).open("r") as f:
        return json.load(f)
