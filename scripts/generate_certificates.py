"""
scripts/generate_certificates.py
----------------------------------
Step 5: Generate baseline and protected certificates for all completed
unlearning events.

What this script does
---------------------
For each client id where an unlearned model file exists, it:
  1. Loads the existing FedEraser or retrain unlearning report.
  2. Extracts verification metrics from compare_models().
  3. Generates a baseline certificate.
  4. Generates a protected certificate (with private salt).
  5. Saves both to certificates/ directory.
  6. Validates each certificate structurally.
  7. Stores issuer mappings and verification metrics privately.

Usage
-----
    # First make sure you have run train_federated_with_history.py and
    # request_deletion_federaser.py for each client you want to certify.
    python scripts/generate_certificates.py

    # Certify only specific clients:
    python scripts/generate_certificates.py --client_ids 0 1 2 3

    # Use retrain models instead of FedEraser:
    python scripts/generate_certificates.py --method retrain

Prerequisites
-------------
  - models/saved/global_model_final.pt
  - For FedEraser: models/saved/federaser_unlearned_client_N.pt
                   logs/federaser_report_client_N.json
                   data/deletion_requests/deletion_client_N.json
  - For retrain:   models/saved/unlearned_model_client_N.pt
                   logs/unlearning_report_client_N.json

Output locations
----------------
  certificates/baseline/cert_event_{seq}_client_{id}.json
  certificates/protected/cert_event_{opaque_id}.json
  certificates/private/issuer_registry.sqlite3  ← keep private
  certificates/private/salts/{opaque_id}.json  ← keep private
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.download import load_cifar10
from data.partition import load_partitions, ClientPartition
from data.preprocess import get_train_transform, get_test_transform
from unlearning.verify_unlearning import compare_models, save_comparison_report, append_verification_csv
from certificates.certificate import (
    generate_certificate,
    save_certificate,
    validate_certificate,
    DEFAULT_THRESHOLDS,
    hash_model_file,
    hash_deletion_request,
)
from certificates.protected_certificate import (
    generate_protected_certificate,
    save_protected_certificate,
    validate_protected_certificate,
)
from certificates.issuer_registry import IssuerEventRegistry
from certificates.authentication import (
    load_or_create_signing_key,
    sign_certificate_file,
    signature_path_for_certificate,
    verify_certificate_file,
)
from certificates.registry_integrity import append_registry_event
from utils.results_log import append_experiment_result


def load_config(path: Path) -> dict:
    with path.open("r") as f:
        return yaml.safe_load(f)


def _public_verification_log_metrics(metrics: Dict) -> Dict:
    """Keep per-event measurements in the private verification CSV only."""
    return {"verification_metrics_recorded": True}


def _get_unlearned_model_path(method: str, client_id: int, model_save_dir: Path) -> Optional[Path]:
    if method == "federaser":
        p = model_save_dir / f"federaser_unlearned_client_{client_id}.pt"
    else:
        p = model_save_dir / f"unlearned_model_client_{client_id}.pt"
    return p if p.exists() else None


def _get_deletion_request_path(client_id: int, deletion_dir: Path) -> Optional[Path]:
    p = deletion_dir / f"deletion_client_{client_id}.json"
    return p if p.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate baseline and protected unlearning certificates."
    )
    parser.add_argument(
        "--client_ids", type=int, nargs="*",
        help="Client ids to certify (default: all 0–9).",
    )
    parser.add_argument(
        "--method", choices=["federaser", "retrain"], default="federaser",
        help="Unlearning method to certify (default: federaser).",
    )
    parser.add_argument(
        "--config", type=Path,
        default=PROJECT_ROOT / "config" / "config.yaml",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    method = args.method

    model_save_dir       = PROJECT_ROOT / cfg["model_save_dir"]
    partition_dir        = PROJECT_ROOT / cfg["partition_dir"]
    deletion_dir         = PROJECT_ROOT / cfg["deletion_request_dir"]
    log_dir              = PROJECT_ROOT / cfg["log_dir"]
    data_dir             = PROJECT_ROOT / cfg["data_dir"]
    original_model_path  = model_save_dir / "global_model_final.pt"
    cert_baseline_dir    = PROJECT_ROOT / "certificates" / "baseline"
    cert_protected_dir   = PROJECT_ROOT / "certificates" / "protected"
    registry_path        = PROJECT_ROOT / "certificates" / "registry.json"
    private_registry_path = (
        PROJECT_ROOT / "certificates" / "private" / "issuer_registry.sqlite3"
    )
    private_dir           = PROJECT_ROOT / "certificates" / "private"
    verification_csv     = private_dir / "verification_metrics_v2.csv"
    signing_key_path     = private_dir / "ed25519_private.pem"
    public_key_path      = PROJECT_ROOT / "certificates" / "public" / "ed25519_public.pem"
    registry_chain_path  = private_dir / "registry_chain.jsonl"
    registry_checkpoint_path = private_dir / "registry_chain_checkpoint.json"

    cert_baseline_dir.mkdir(parents=True, exist_ok=True)
    cert_protected_dir.mkdir(parents=True, exist_ok=True)

    # --- Load shared resources ---
    partitions: List[ClientPartition] = load_partitions(partition_dir)
    partition_map = {p.client_id: p for p in partitions}

    print("\nLoading CIFAR-10 …")
    train_dataset = load_cifar10(data_dir, train=True,  transform=get_train_transform())
    test_dataset  = load_cifar10(data_dir, train=False, transform=get_test_transform())
    print(f"  Train: {len(train_dataset):,} | Test: {len(test_dataset):,}")

    if not original_model_path.exists():
        print(f"ERROR: Original model not found at {original_model_path}.")
        print("Run scripts/train_federated_with_history.py first.")
        sys.exit(1)

    client_ids = args.client_ids if args.client_ids is not None else list(range(cfg["num_clients"]))

    # Load or initialise registry
    registry: Dict = {}
    if registry_path.exists():
        with registry_path.open("r") as f:
            registry = json.load(f)

    # New protected mappings stay outside the historical/public registry.
    issuer_registry = IssuerEventRegistry(private_registry_path)
    legacy_max_sequence = max(
        (v.get("event_sequence", 0) for v in registry.values()),
        default=0,
    )
    private_max_sequence = max(
        (row["event_sequence"] for row in issuer_registry.events()),
        default=0,
    )
    next_sequence = max(legacy_max_sequence, private_max_sequence) + 1

    certified_count = 0
    signing_key = None
    authenticated_protected_certificates = []
    for client_id in client_ids:
        print(f"\n{'='*55}")
        print(f" Certifying Client {client_id + 1} (id={client_id}, method={method})")
        print(f"{'='*55}")

        unlearned_model_path = _get_unlearned_model_path(method, client_id, model_save_dir)
        if unlearned_model_path is None:
            print(f"  SKIP: No {method} unlearned model for client {client_id}.")
            continue

        deletion_request_path = _get_deletion_request_path(client_id, deletion_dir)
        if deletion_request_path is None:
            print(f"  SKIP: No deletion request for client {client_id}.")
            continue

        forget_partition = partition_map.get(client_id)
        if forget_partition is None:
            print(f"  SKIP: No partition for client {client_id}.")
            continue

        # --- Re-run compare_models to get fresh verification metrics ---
        print("  Computing verification metrics …")
        metrics = compare_models(
            original_model_path=original_model_path,
            unlearned_model_path=unlearned_model_path,
            test_dataset=test_dataset,
            forget_client_partition=forget_partition,
            train_dataset=train_dataset,
            config=cfg,
        )
        metrics["method"] = method

        # Append to CSV
        append_verification_csv(metrics, verification_csv)
        append_experiment_result(
            PROJECT_ROOT / cfg.get(
                "results_markdown_path", "./logs/experiment_results.md"
            ),
            stage="Verification",
            method=method,
            event="verification metrics recorded",
            metrics=_public_verification_log_metrics(metrics),
            artifact=str(verification_csv.relative_to(PROJECT_ROOT)),
        )

        # --- Retrain reference hash (if available) ---
        retrain_path = model_save_dir / f"unlearned_model_client_{client_id}.pt"
        retrain_model_path = retrain_path if retrain_path.exists() else None

        # Reserve or recover the protected event ID, salt, and private pairing.
        deletion_hash = hash_deletion_request(deletion_request_path)
        original_hash = hash_model_file(original_model_path)
        unlearned_hash = hash_model_file(unlearned_model_path)
        event_info = issuer_registry.get_or_create_event(
            client_id=client_id,
            method=method,
            deletion_request_hash=deletion_hash,
            original_model_hash=original_hash,
            unlearned_model_hash=unlearned_hash,
            unlearned_model_path=str(
                unlearned_model_path.relative_to(PROJECT_ROOT)
            ),
            first_sequence=next_sequence,
            baseline_dir=cert_baseline_dir,
            protected_dir=cert_protected_dir,
            private_dir=private_dir,
        )
        event_sequence = event_info["event_sequence"]
        next_sequence = max(next_sequence, event_sequence + 1)
        baseline_cert_path = Path(event_info["baseline_certificate_path"])
        protected_cert_path = Path(event_info["protected_certificate_path"])
        salt_path = Path(event_info["salt_path"])

        # --- Baseline certificate ---
        if not baseline_cert_path.exists():
            print("  Generating baseline certificate …")
            baseline_cert = generate_certificate(
                client_id=client_id,
                deletion_request_path=deletion_request_path,
                original_model_path=original_model_path,
                unlearned_model_path=unlearned_model_path,
                verification_metrics=metrics,
                method=method,
                event_sequence=event_sequence,
                retrain_model_path=retrain_model_path,
            )
            save_certificate(baseline_cert, baseline_cert_path)
            print(f"  Baseline cert saved: {baseline_cert_path.name}")

            # Validate
            val = validate_certificate(
                baseline_cert,
                original_model_path=original_model_path,
                unlearned_model_path=unlearned_model_path,
                deletion_request_path=deletion_request_path,
            )
            status = "VALID" if val["valid"] else "INVALID"
            print(f"  Baseline cert validation: {status}")
            if val["errors"]:
                for e in val["errors"]:
                    print(f"    ERROR: {e}")
            if val["warnings"]:
                for w in val["warnings"]:
                    print(f"    WARN: {w}")
        else:
            print(f"  Baseline cert already exists: {baseline_cert_path.name} (skipping)")
            with baseline_cert_path.open("r") as f:
                baseline_cert = json.load(f)

        # --- Protected certificate ---
        if not protected_cert_path.exists():
            print("  Generating protected certificate …")
            protected_cert, salt_hex = generate_protected_certificate(
                client_id=client_id,
                deletion_request_path=deletion_request_path,
                original_model_path=original_model_path,
                unlearned_model_path=unlearned_model_path,
                verification_metrics=metrics,
                method=method,
                event_sequence=event_sequence,
                event_id=event_info["protected_event_id"],
                salt_hex=event_info["salt_hex"],
            )
            save_protected_certificate(protected_cert, protected_cert_path, salt_hex, salt_path)
            print(f"  Protected cert saved: {protected_cert_path.name}")
            print(f"  Salt saved (PRIVATE):  {salt_path.name}")

            val_p = validate_protected_certificate(protected_cert)
            status_p = "VALID" if val_p["valid"] else "INVALID"
            print(f"  Protected cert validation: {status_p}")
            if val_p["errors"]:
                for e in val_p["errors"]:
                    print(f"    ERROR: {e}")
        else:
            print(f"  Protected cert already exists: {protected_cert_path.name} (skipping)")
            with protected_cert_path.open("r") as f:
                protected_cert = json.load(f)

        val = validate_certificate(
            baseline_cert,
            original_model_path=original_model_path,
            unlearned_model_path=unlearned_model_path,
            deletion_request_path=deletion_request_path,
        )
        val_p = validate_protected_certificate(protected_cert)
        for certificate_path, certificate in (
            (baseline_cert_path, baseline_cert),
            (protected_cert_path, protected_cert),
        ):
            signature_path = signature_path_for_certificate(
                certificate_path, PROJECT_ROOT
            )
            if signature_path.exists():
                verify_certificate_file(
                    certificate_path, PROJECT_ROOT, public_key_path
                )
            elif certificate.get("model_version"):
                if signing_key is None:
                    signing_key = load_or_create_signing_key(
                        signing_key_path, public_key_path
                    )
                sign_certificate_file(
                    certificate_path, PROJECT_ROOT, signing_key
                )
            else:
                print(
                    f"  WARN: Legacy certificate has no model_version and "
                    f"remains unsigned: {certificate_path.name}"
                )

        if signing_key is None:
            signing_key = load_or_create_signing_key(
                signing_key_path, public_key_path
            )
        authenticated_protected_certificates.append(protected_cert)

        append_experiment_result(
            PROJECT_ROOT / cfg.get(
                "results_markdown_path", "./logs/experiment_results.md"
            ),
            stage="Certificate generation",
            method=method,
            event=f"event {event_sequence}, protected {event_info['protected_event_id']}",
            metrics={
                "baseline_certificate_valid": val["valid"],
                "protected_certificate_valid": val_p["valid"],
                "baseline_verification_outcome":
                    baseline_cert.get("verification_outcome"),
                "protected_verification_outcome":
                    protected_cert.get("verification_outcome"),
            },
            artifact=(
                f"{protected_cert_path.relative_to(PROJECT_ROOT)}"
            ),
        )

        certified_count += 1

    if authenticated_protected_certificates:
        if signing_key is None:
            signing_key = load_or_create_signing_key(
                signing_key_path, public_key_path
            )
        for certificate in sorted(
            authenticated_protected_certificates,
            key=lambda item: item["event_sequence"],
        ):
            append_registry_event(
                registry_chain_path,
                certificate,
                signing_key,
                checkpoint_path=registry_checkpoint_path,
            )

    print(
        f"\nHistorical registry preserved: {registry_path} "
        f"({len(registry)} events); new issuer mappings are private."
    )
    print(
        "Ed25519 signatures authenticate complete certificate snapshots; "
        "the signed registry checkpoint and chain are private."
    )
    print(f"Certified {certified_count} event(s) in this run.")
    print("\nStep 5 complete.\n")


if __name__ == "__main__":
    main()
