"""
Master auditor-privacy evaluation runner.

Run from the repository root:
    python scripts/run_all_auditor_experiments.py

Uses the project's existing certificate and attack implementations. It does
not fabricate missing events: composition points are emitted only when that
many distinct, paired event artifacts exist.

Threat-model separation:
- Certificate-only: field disclosure, enumerable baseline client hash,
  protected opaque commitment, cumulative exposed-field analysis.
- Model-access: loss-threshold MIA and model/partition contribution inference.
  These attacks do not become certificate-only merely because a certificate
  points to a model.
- Integrity: structural validation, artifact-hash checks, commitment opening,
  and explicit tampering probes. A structural validator is not a signature.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from attacks.membership_inference import run_membership_inference_attack
from attacks.composition_attack import (
    UnlearningEvent,
    run_composition_experiment,
)
from attacks.contribution_inference import (
    certificate_metrics_attack,
    model_access_attack,
)
from certificates.certificate import (
    validate_certificate,
    hash_model_file,
    hash_deletion_request,
)
from certificates.protected_certificate import (
    validate_protected_certificate,
    open_metric_commitments,
)
from certificates.ablation import (
    ALL_VARIANTS,
    generate_variant,
    certificate_byte_size,
    verification_possible,
)
from data.download import load_cifar10
from data.preprocess import get_test_transform
from data.partition import load_partitions


OUT = ROOT / "logs" / "auditor_privacy_master"
BASELINE_DIR = ROOT / "certificates" / "baseline"
PROTECTED_DIR = ROOT / "certificates" / "protected"
PRIVATE_DIR = ROOT / "certificates" / "private"
REGISTRY_JSON = ROOT / "certificates" / "registry.json"


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)


def resolve_path(value: str | Path | None) -> Path | None:
    if not value:
        return None
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def find_registry_rows() -> list[dict]:
    """Read the private SQLite issuer registry, if present."""
    candidates = [
        PRIVATE_DIR / "issuer_registry.sqlite",
        PRIVATE_DIR / "issuer_registry.sqlite3",
        PRIVATE_DIR / "issuer_registry.db",
        ROOT / "certificates" / "issuer_registry.sqlite",
        ROOT / "certificates" / "issuer_registry.sqlite3",
        ROOT / "certificates" / "issuer_registry.db",
    ]
    candidates += list(PRIVATE_DIR.glob("*.sqlite*")) if PRIVATE_DIR.exists() else []
    for db in candidates:
        if not db.exists():
            continue
        try:
            con = sqlite3.connect(str(db))
            con.row_factory = sqlite3.Row
            tables = {
                r[0] for r in con.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            if "protected_events" not in tables:
                con.close()
                continue
            rows = [
                dict(r) for r in con.execute(
                    "SELECT * FROM protected_events ORDER BY event_sequence"
                )
            ]
            con.close()
            if rows:
                return rows
        except sqlite3.Error:
            continue
    return []


def baseline_client_id(cert: dict) -> int | None:
    """Recover the small-range SHA256 client hash used by the baseline schema."""
    value = cert.get("client_id_hash")
    if not isinstance(value, str):
        return None
    for cid in range(100):
        digest = hashlib.sha256(f"client_{cid}".encode()).hexdigest()
        if digest == value:
            return cid
    return None



def load_events() -> list[dict]:
    """
    Merge events from SQLite and the legacy JSON registry.
    SQLite is preferred when both contain the same event.
    """
    events = []
    seen_sequences = set()

    # 1. Load events from the private SQLite issuer registry.
    rows = find_registry_rows()

    for row in rows:
        bp = resolve_path(row.get("baseline_certificate_path"))
        pp = resolve_path(row.get("protected_certificate_path"))
        mp = resolve_path(row.get("unlearned_model_path"))

        if not bp or not bp.exists():
            continue

        baseline = read_json(bp)
        protected = read_json(pp) if pp and pp.exists() else None
        sequence = int(
            row.get("event_sequence", baseline.get("event_sequence", 0))
        )

        events.append({
            "client_id": int(row["client_id"])
                if row.get("client_id") is not None
                else baseline_client_id(baseline),
            "sequence": sequence,
            "baseline_path": bp,
            "protected_path": pp if pp and pp.exists() else None,
            "baseline": baseline,
            "protected": protected,
            "model_path": mp if mp and mp.exists() else None,
            "salt_hex": row.get("salt_hex"),
            "salt_path": resolve_path(row.get("salt_path")),
            "event_id": row.get("protected_event_id"),
        })
        seen_sequences.add(sequence)

    # 2. Merge events from the legacy JSON registry.
    if REGISTRY_JSON.exists():
        try:
            registry = read_json(REGISTRY_JSON)

            for key, item in registry.items():
                bp = resolve_path(item.get("baseline_cert_path"))
                pp = resolve_path(item.get("protected_cert_path"))
                mp = resolve_path(item.get("unlearned_model_path"))

                if not bp or not bp.exists():
                    continue

                baseline = read_json(bp)
                sequence = int(
                    item.get(
                        "event_sequence",
                        baseline.get("event_sequence", 0)
                    )
                )

                # Avoid duplicating events already loaded from SQLite.
                if sequence in seen_sequences:
                    continue

                protected = (
                    read_json(pp) if pp and pp.exists() else None
                )

                cid = item.get("client_id")
                if cid is None:
                    cid = baseline_client_id(baseline)

                events.append({
                    "client_id": int(cid) if cid is not None else None,
                    "sequence": sequence,
                    "baseline_path": bp,
                    "protected_path": pp if pp and pp.exists() else None,
                    "baseline": baseline,
                    "protected": protected,
                    "model_path": mp if mp and mp.exists() else None,
                    "salt_hex": None,
                    "salt_path": None,
                    "event_id": key,
                })
                seen_sequences.add(sequence)

        except Exception as exc:
            print(f"Warning: Could not fully read JSON registry: {exc}")

    return sorted(events, key=lambda x: x["sequence"])

def load_salt(event: dict) -> str | None:
    if event.get("salt_hex"):
        return event["salt_hex"]
    p = event.get("salt_path")
    if p and p.exists():
        try:
            obj = read_json(p)
            return obj.get("salt_hex")
        except Exception:
            return None
    return None


def certificate_only_analysis(events: list[dict]) -> dict:
    rows = []
    for e in events:
        b, p = e["baseline"], e["protected"]
        b_metrics = b.get("verification_metrics", {})
        p_metrics = p.get("verification_metrics", {}) if p else {}
        salt = load_salt(e)
        commitment_checks = {}
        if p and salt and b_metrics:
            commitment_checks = open_metric_commitments(
                p, b_metrics, salt
            )
        cid_from_hash = baseline_client_id(b)
        rows.append({
            "event_sequence": e["sequence"],
            "baseline_client_hash_enumerable": cid_from_hash is not None,
            "baseline_client_id_recovered_by_hash_enumeration": cid_from_hash,
            "baseline_raw_metric_fields": sorted(b_metrics.keys()),
            "baseline_raw_metric_count": len(b_metrics),
            "protected_certificate_available": p is not None,
            "protected_contains_raw_metrics": bool(
                p and "verification_metrics" in p
            ),
            "protected_commitment_count": len(
                p.get("metric_commitments", {}) if p else {}
            ),
            "protected_client_commitment_present": bool(
                p and p.get("client_commitment")
            ),
            "protected_commitments_opened": commitment_checks,
            "protected_commitments_all_match": (
                all(commitment_checks.values()) if commitment_checks else None
            ),
        })

    # Cumulative exposure inventory. This is not a predictive attack score.
    composition = []
    for n in (1, 2, 3, 5, 10):
        if len(events) < n:
            continue
        subset = events[:n]
        raw_metric_names = sorted({
            name
            for e in subset
            for name in e["baseline"].get("verification_metrics", {})
        })
        protected_commitments = sum(
            len(e["protected"].get("metric_commitments", {}))
            for e in subset if e["protected"]
        )
        composition.append({
            "n_events": n,
            "baseline_total_raw_metric_values": sum(
                len(e["baseline"].get("verification_metrics", {}))
                for e in subset
            ),
            "baseline_distinct_metric_names": raw_metric_names,
            "protected_total_commitments": protected_commitments,
            "protected_raw_metric_values": sum(
                len(e["protected"].get("verification_metrics", {}))
                for e in subset if e["protected"]
            ),
            "interpretation": (
                "Exposure inventory only; not an inference accuracy or "
                "proof of composition leakage."
            ),
        })
    return {"per_event": rows, "certificate_only_composition_inventory": composition}


def integrity_analysis(events: list[dict]) -> dict:
    results = []
    for e in events:
        b = e["baseline"]
        b_check = validate_certificate(
            b,
            original_model_path=ROOT / "models" / "saved" / "global_model_final.pt"
            if (ROOT / "models" / "saved" / "global_model_final.pt").exists() else None,
            unlearned_model_path=e["model_path"],
        )
        p_check = validate_protected_certificate(e["protected"]) if e["protected"] else None

        # Tamper probes operate on copies only; no source certificate is modified.
        b_tamper = dict(b)
        b_tamper["verification_outcome"] = (
            "FAIL" if b.get("verification_outcome") != "FAIL" else "PASS"
        )
        baseline_outcome_tamper_detected = not validate_certificate(b_tamper)["valid"]

        protected_outcome_tamper_detected = None
        if e["protected"]:
            p_tamper = dict(e["protected"])
            p_tamper["verification_outcome"] = (
                "FAIL" if p_tamper.get("verification_outcome") != "FAIL" else "PASS"
            )
            protected_outcome_tamper_detected = not validate_protected_certificate(
                p_tamper
            )["valid"]

        results.append({
            "event_sequence": e["sequence"],
            "baseline_structural_validation": b_check,
            "protected_structural_validation": p_check,
            "baseline_outcome_tampering_detected_by_structural_validator":
                baseline_outcome_tamper_detected,
            "protected_outcome_tampering_detected_by_structural_validator":
                protected_outcome_tamper_detected,
            "warning": (
                "The supplied schemas validate structure and artifact hashes; "
                "they do not authenticate the entire JSON certificate with a "
                "digital signature. A changed PASS/FAIL value may remain "
                "structurally valid."
            ),
        })
    return {"events": results}


def ablation_analysis(events: list[dict]) -> list[dict]:
    output = []
    for e in events:
        cert = e["baseline"]
        for name in ALL_VARIANTS:
            variant = generate_variant(cert, name)
            output.append({
                "event_sequence": e["sequence"],
                "variant": name,
                "bytes": certificate_byte_size(variant),
                "verification_structure_available": verification_possible(name),
                "retained_fields": sorted(variant.keys()),
                "removed_fields": sorted(set(cert) - set(variant)),
            })
    return output


def model_access_analysis(events: list[dict], cfg: dict) -> dict:
    """Run existing MIA and contribution inference only when data/artifacts exist."""
    saved = ROOT / "models" / "saved"
    partition_dir = ROOT / cfg["partition_dir"]
    data_dir = ROOT / cfg["data_dir"]
    original_path = saved / "global_model_final.pt"

    if not original_path.exists():
        return {"skipped": "global_model_final.pt not found"}
    if not partition_dir.exists():
        return {"skipped": "client partitions directory not found"}

    partitions = load_partitions(partition_dir)
    partition_map = {p.client_id: p for p in partitions}

    # Deterministic evaluation transform: no random augmentation during attacks.
    train_dataset = load_cifar10(
        data_dir, train=True, transform=get_test_transform()
    )
    test_dataset = load_cifar10(
        data_dir, train=False, transform=get_test_transform()
    )

    mia_rows, contribution_rows = [], []
    for e in events:
        cid, model_path = e["client_id"], e["model_path"]
        if cid is None or cid not in partition_map:
            continue
        if model_path is None or not model_path.exists():
            continue

        seed = int(cfg.get("seed", 42)) + int(e["sequence"])
        try:
            mia = run_membership_inference_attack(
                unlearned_model_path=model_path,
                forget_client_partition=partition_map[cid],
                train_dataset=train_dataset,
                test_dataset=test_dataset,
                config=cfg,
                seed=seed,
            )
            mia_rows.append({
                "event_sequence": e["sequence"],
                "client_id": cid,
                **mia,
            })
        except Exception as exc:
            mia_rows.append({
                "event_sequence": e["sequence"],
                "client_id": cid,
                "error": repr(exc),
            })

        try:
            attack = model_access_attack(
                original_model_path=original_path,
                unlearned_model_path=model_path,
                all_partitions=partitions,
                train_dataset=train_dataset,
                config=cfg,
                true_forget_client_id=cid,
                seed=seed,
            )
            contribution_rows.append({
                "event_sequence": e["sequence"],
                **attack,
            })
        except Exception as exc:
            contribution_rows.append({
                "event_sequence": e["sequence"],
                "client_id": cid,
                "error": repr(exc),
            })

    # Reuse the repository's adaptive/non-adaptive composition implementation
    # only when at least two distinct real event/model artifacts are available.
    usable = [
        e for e in events
        if e["client_id"] in partition_map
        and e["model_path"] is not None
        and e["model_path"].exists()
    ]
    composition = None
    if len(usable) >= 2:
        event_objects = [
            UnlearningEvent(
                client_id=e["client_id"],
                unlearned_model_path=e["model_path"],
                certificate=e["baseline"],
                event_index=i,
                seed=int(cfg.get("seed", 42)) + int(e["sequence"]),
                include_client_id_in_results=False,
                public_event_id=str(e["baseline"].get("event_id", "")),
            )
            for i, e in enumerate(usable)
        ]
        composition = run_composition_experiment(
            events=event_objects,
            forget_partitions=partition_map,
            train_dataset=train_dataset,
            test_dataset=test_dataset,
            config=cfg,
            n_values=[n for n in (1, 2, 3, 5, 10) if n <= len(usable)],
        )

    return {
        "threat_model": "model_access_not_certificate_only",
        "membership_inference": mia_rows,
        "model_access_contribution_inference": contribution_rows,
        "model_access_composition_adaptive_vs_nonadaptive": composition,
        "note": (
            "MIA and the supplied adaptive/non-adaptive composition module use "
            "unlearned-model access plus train/test samples and partitions. "
            "They are stronger model-access attacks, not certificate-only "
            "evidence. Composition is omitted unless at least two distinct "
            "real event/model artifacts are available."
        ),
    }


def save_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    # Flatten nested objects to JSON strings for CSV readability.
    fields = sorted({k for row in rows for k in row})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
                for k, v in row.items()
            })


def main() -> None:
    config_path = ROOT / "config" / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    events = load_events()
    if not events:
        raise RuntimeError(
            "No baseline certificate events found. Expected JSON files in "
            "certificates/baseline/ or rows in the private issuer SQLite registry."
        )

    print("=" * 68)
    print("AUDITOR-SAFE FEDERATED UNLEARNING: MASTER PRIVACY EVALUATION")
    print("=" * 68)
    print(f"Distinct paired/available events discovered: {len(events)}")
    print("Running certificate-only analysis, integrity checks and ablation...")

    cert_only = certificate_only_analysis(events)
    integrity = integrity_analysis(events)
    ablation = ablation_analysis(events)

    print("Running model-access attacks where model artifacts are available...")
    model_access = model_access_analysis(events, cfg)

    result = {
        "project": "Auditor-Safe Proof-of-Federated-Unlearning",
        "event_count": len(events),
        "event_sequences": [e["sequence"] for e in events],
        "certificate_only": cert_only,
        "integrity_and_tampering": integrity,
        "certificate_ablation": ablation,
        "model_access_attacks": model_access,
        "limitations": [
            "Certificate exposure inventory is not itself an inference attack.",
            "AUC near 0.5 does not prove successful unlearning.",
            "Model-access MIA and contribution inference are stronger threat "
            "models and must not be described as certificate-only attacks.",
            "Composition analysis requires multiple distinct real events; "
            "missing events are not synthesized.",
            "The current protected format uses keyed commitments and metric "
            "suppression, not differential privacy or zero-knowledge proofs.",
            "Structural validation does not authenticate the complete "
            "certificate JSON; a digital signature or authenticated envelope "
            "is needed to detect arbitrary field modification.",
        ],
    }

    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "master_results.json", result)
    save_csv(OUT / "certificate_only_events.csv", cert_only["per_event"])
    save_csv(
        OUT / "composition_exposure_inventory.csv",
        cert_only["certificate_only_composition_inventory"],
    )
    save_csv(OUT / "integrity_tampering.csv", integrity["events"])
    save_csv(OUT / "certificate_ablation.csv", ablation)
    save_csv(
        OUT / "membership_inference.csv",
        model_access.get("membership_inference", []),
    )
    save_csv(
        OUT / "contribution_model_access.csv",
        model_access.get("model_access_contribution_inference", []),
    )

    print("\n" + "=" * 68)
    print("COMPLETED")
    print("=" * 68)
    print(f"Events found: {len(events)}")
    print(
        "Composition counts evaluated: "
        + str(cert_only["certificate_only_composition_inventory"] and
              [x["n_events"] for x in cert_only["certificate_only_composition_inventory"]]
              or [])
    )
    if len(events) < 10:
        print(
            "NOTE: Only available real events were evaluated. To evaluate "
            "n=2,3,5,10, you must first generate that many distinct deletion "
            "events and corresponding certificate pairs."
        )
    print(f"Results: {OUT / 'master_results.json'}")


if __name__ == "__main__":
    main()
