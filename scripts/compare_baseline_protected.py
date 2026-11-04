"""
scripts/compare_baseline_protected.py
---------------------------------------
Step 8: Compare baseline vs. protected certificate attack performance.

For each registered unlearning event, runs the full attack suite
(MIA + contribution inference) against both the baseline and protected
certificate and reports the difference.

Also runs the multi-certificate composition experiment and generates
all leakage plots.

Usage
-----
    python scripts/compare_baseline_protected.py
    python scripts/compare_baseline_protected.py --max_events 5
    python scripts/compare_baseline_protected.py --n_values 1 2 3 5

Prerequisites
-------------
    certificates/registry.json must exist (run generate_certificates.py first).

Outputs
-------
    results/baseline_vs_protected.csv
    results/baseline_vs_protected.png
    results/leakage_vs_n.png
    results/single_vs_composed.png
    results/leakage_summary.csv
    results/composition_result.json
    results/comparison_summary.json
"""

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.download import load_cifar10
from data.partition import load_partitions, ClientPartition
from data.preprocess import get_train_transform, get_test_transform
from certificates.certificate import (
    _sha256_bytes,
    _check_thresholds,
    hash_client_id,
    load_certificate,
    validate_certificate,
)
from certificates.protected_certificate import (
    PROTECTED_SCHEMA_VERSION,
    load_protected_certificate,
    validate_protected_certificate,
    open_metric_commitments,
    verify_client_commitment,
)
from certificates.issuer_registry import IssuerEventRegistry
from attacks.membership_inference import run_membership_inference_attack
from attacks.contribution_inference import (
    certificate_metrics_attack,
    run_contribution_inference,
)
from attacks.composition_attack import (
    UnlearningEvent,
    run_composition_experiment,
    save_composition_result,
)
from analysis.leakage_analysis import (
    plot_leakage_vs_n,
    plot_single_vs_composed,
    plot_baseline_vs_protected,
    save_leakage_summary_csv,
)
from utils.results_log import append_experiment_result


def load_config(path: Path) -> dict:
    with path.open("r") as f:
        return yaml.safe_load(f)


def _private_comparison_event(row: Dict) -> Dict:
    """Build in-memory comparison metadata from trusted private issuer state."""
    return {
        "event_sequence": row["event_sequence"],
        "client_id": row["client_id"],
        "method": row["method"],
        "baseline_cert_path": row["baseline_certificate_path"],
        "protected_cert_path": row["protected_certificate_path"],
        "unlearned_model_path": row["unlearned_model_path"],
        "private_event_id": row["protected_event_id"],
        "salt_hex": row["salt_hex"],
        "paired_by_private_registry": True,
    }


def _public_verification_log_metrics(metrics: Dict) -> Dict:
    """Do not export per-event private verification measurements."""
    return {"verification_metrics_recorded": True}


def _unmapped_v2_certificates(
    protected_dir: Path,
    private_events: List[Dict],
) -> List[Path]:
    mapped_paths = {
        Path(event["protected_certificate_path"]).resolve()
        for event in private_events
    }
    unmapped = []
    for path in Path(protected_dir).glob("cert_event_*.json"):
        certificate = load_protected_certificate(path)
        if (
            certificate.get("schema_version") == PROTECTED_SCHEMA_VERSION
            and path.resolve() not in mapped_paths
        ):
            unmapped.append(path)
    return unmapped


def _verification_results(
    baseline_cert: Dict,
    protected_cert: Optional[Dict],
    baseline_validation: Dict,
    protected_validation: Dict,
    expected_protected_event_id: Optional[str] = None,
    paired_by_private_registry: bool = False,
    expected_client_id: Optional[int] = None,
    protected_salt_hex: Optional[str] = None,
) -> tuple[bool, bool]:
    expected_outcome = _check_thresholds(
        baseline_cert.get("verification_metrics", {}),
        baseline_cert.get("thresholds", {}),
    )
    baseline_valid = (
        baseline_validation["valid"]
        and all(value is True for value in baseline_validation["hash_checks"].values())
        and baseline_cert.get("verification_outcome") == expected_outcome
    )
    if expected_client_id is not None and "client_id_hash" in baseline_cert:
        expected_client_hash = hash_client_id(expected_client_id)
        expected_baseline_event_id = _sha256_bytes(
            (
                f"{expected_client_id}:{baseline_cert.get('event_sequence')}:"
                f"{baseline_cert.get('method')}"
            ).encode("utf-8")
        )[:32]
        baseline_valid = (
            baseline_valid
            and baseline_cert.get("client_id_hash") == expected_client_hash
            and baseline_cert.get("event_id") == expected_baseline_event_id
        )
    paired_event_ids = (
        protected_cert is not None
        and (
            protected_cert.get("event_id") == expected_protected_event_id
            if paired_by_private_registry
            else protected_cert.get("event_id") == baseline_cert.get("event_id")
        )
    )
    if (
        protected_cert is not None
        and protected_cert.get("schema_version") == PROTECTED_SCHEMA_VERSION
        and not paired_by_private_registry
    ):
        return bool(baseline_valid), False

    commitments_valid = True
    if paired_by_private_registry:
        if (
            protected_cert is None
            or protected_cert.get("schema_version") != PROTECTED_SCHEMA_VERSION
            or expected_client_id is None
            or protected_salt_hex is None
            or not isinstance(protected_cert.get("client_commitment"), str)
            or not isinstance(protected_cert.get("metric_commitments"), dict)
            or not isinstance(
                baseline_cert.get("verification_metrics"), dict
            )
        ):
            commitments_valid = False
        else:
            if not re.fullmatch(r"[0-9a-f]{64}", protected_salt_hex):
                commitments_valid = False
            else:
                salt_bytes = bytes.fromhex(protected_salt_hex)
                metrics = baseline_cert.get("verification_metrics", {})
                revealed_metrics = {
                    name: float(value)
                    for name, value in metrics.items()
                    if not isinstance(value, bool)
                    and isinstance(value, Real)
                }
                expected_metric_names = set(revealed_metrics)
                actual_metric_names = set(
                    protected_cert.get("metric_commitments", {})
                )
                commitment_results = open_metric_commitments(
                    protected_cert, revealed_metrics, protected_salt_hex
                )
                commitments_valid = (
                    bool(expected_metric_names)
                    and verify_client_commitment(
                        expected_client_id,
                        protected_cert.get("client_commitment", ""),
                        salt_bytes,
                    )
                    and actual_metric_names == expected_metric_names
                    and all(commitment_results.values())
                )
    protected_valid = (
        protected_cert is not None
        and protected_validation.get("valid", False)
        and baseline_valid
        and all(
            protected_cert.get(field) == baseline_cert.get(field)
            for field in (
                "deletion_request_hash",
                "original_model_hash",
                "unlearned_model_hash",
                "event_sequence",
                "method",
            )
            if field in baseline_cert or field in protected_cert
        )
        and paired_event_ids
        and commitments_valid
        and protected_cert.get("verification_outcome") == expected_outcome
    )
    return bool(baseline_valid), bool(protected_valid)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare baseline vs. protected certificate attacks."
    )
    parser.add_argument("--max_events", type=int, default=None)
    parser.add_argument(
        "--n_values", type=int, nargs="+", default=None,
        help="Certificate counts for composition experiment (default: 1 2 3 5 10).",
    )
    parser.add_argument(
        "--config", type=Path,
        default=PROJECT_ROOT / "config" / "config.yaml",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    registry_path = PROJECT_ROOT / "certificates" / "registry.json"
    if registry_path.exists():
        with registry_path.open("r") as f:
            registry: Dict = json.load(f)
    else:
        registry = {}

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    model_save_dir      = PROJECT_ROOT / cfg["model_save_dir"]
    partition_dir       = PROJECT_ROOT / cfg["partition_dir"]
    data_dir            = PROJECT_ROOT / cfg["data_dir"]
    original_model_path = model_save_dir / "global_model_final.pt"

    private_registry_path = (
        PROJECT_ROOT / "certificates" / "private" / "issuer_registry.sqlite3"
    )
    private_events = (
        IssuerEventRegistry(private_registry_path).events()
        if private_registry_path.exists()
        else []
    )
    unmapped_v2 = _unmapped_v2_certificates(
        PROJECT_ROOT / "certificates" / "protected",
        private_events,
    )
    if unmapped_v2:
        filenames = ", ".join(path.name for path in unmapped_v2)
        raise RuntimeError(
            "Protected v2 certificate(s) lack private issuer mappings: "
            f"{filenames}"
        )

    partitions: List[ClientPartition] = load_partitions(partition_dir)
    partition_map = {p.client_id: p for p in partitions}

    print("\nLoading CIFAR-10 …")
    train_dataset = load_cifar10(data_dir, train=True,  transform=get_train_transform())
    test_dataset  = load_cifar10(data_dir, train=False, transform=get_test_transform())

    legacy_events = list(registry.items())
    private_baseline_paths = {
        str(Path(row["baseline_certificate_path"]).resolve())
        for row in private_events
    }
    legacy_events = [
        (key, info)
        for key, info in legacy_events
        if str((PROJECT_ROOT / info["baseline_cert_path"]).resolve())
        not in private_baseline_paths
    ]
    events_sorted = [
        *legacy_events,
        *[
            (
                row["protected_event_id"],
                _private_comparison_event(row),
            )
            for row in private_events
        ],
    ]
    events_sorted.sort(key=lambda kv: kv[1]["event_sequence"])
    if args.max_events is not None:
        events_sorted = events_sorted[:args.max_events]

    if not events_sorted:
        print("No events in registry. Nothing to compare.")
        sys.exit(0)

    has_opaque_events = any(
        info.get("paired_by_private_registry") for _, info in events_sorted
    )
    result_names = (
        "composition_result.json",
        "comparison_summary.json",
        "baseline_vs_protected.csv",
        "baseline_vs_protected.png",
        "leakage_vs_n.png",
        "single_vs_composed.png",
        "leakage_summary.csv",
    )
    if has_opaque_events or any((results_dir / name).exists() for name in result_names):
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        run_parent = "opaque_event_ids" if has_opaque_events else "comparison_runs"
        results_dir = results_dir / run_parent / f"run_{run_id}"
        results_dir.mkdir(parents=True, exist_ok=False)

    print(f"\nComparing {len(events_sorted)} event(s): baseline vs. protected")

    # -----------------------------------------------------------------------
    # Per-event attack results for both certificate types
    # -----------------------------------------------------------------------
    baseline_mia_adv:  List[float] = []
    baseline_mia_auc:  List[float] = []
    protected_mia_adv: List[float] = []
    protected_mia_auc: List[float] = []
    baseline_metric_disclosure:  List[float] = []
    protected_metric_disclosure: List[float] = []
    baseline_verification: List[bool] = []
    protected_verification: List[bool] = []

    unlearning_events_for_composition: List[UnlearningEvent] = []
    forget_partitions_for_composition: Dict[int, ClientPartition] = {}
    per_event_summaries = []

    for event_key, event_info in events_sorted:
        client_id    = event_info["client_id"]
        seq          = event_info["event_sequence"]
        method       = event_info["method"]
        baseline_rel = event_info["baseline_cert_path"]
        protected_rel_raw = event_info.get("protected_cert_path", "")

        baseline_cert_path   = PROJECT_ROOT / baseline_rel
        protected_cert_path  = PROJECT_ROOT / protected_rel_raw if protected_rel_raw else None
        unlearned_model_path = PROJECT_ROOT / event_info["unlearned_model_path"]

        forget_partition = partition_map.get(client_id)
        if forget_partition is None:
            if event_info.get("paired_by_private_registry"):
                raise RuntimeError(
                    f"Private issuer event {event_key} has no client partition."
                )
            print(f"  SKIP {event_key}: no partition")
            continue
        if not baseline_cert_path.exists():
            if event_info.get("paired_by_private_registry"):
                raise RuntimeError(
                    f"Private issuer event {event_key} has no baseline certificate."
                )
            print(f"  SKIP {event_key}: baseline cert missing at {baseline_cert_path}")
            continue
        if not unlearned_model_path.exists():
            if event_info.get("paired_by_private_registry"):
                raise RuntimeError(
                    f"Private issuer event {event_key} has no unlearned model."
                )
            print(f"  SKIP {event_key}: unlearned model missing")
            continue

        display_event = event_info.get("private_event_id", f"client {client_id + 1}")
        print(f"\n  Event {seq} | {display_event} | Method={method}")

        baseline_cert  = load_certificate(baseline_cert_path)
        protected_cert = None
        if protected_cert_path and protected_cert_path.exists():
            protected_cert = load_protected_certificate(protected_cert_path)

        deletion_request_path = (
            PROJECT_ROOT / cfg["deletion_request_dir"]
            / f"deletion_client_{client_id}.json"
        )
        baseline_validation = validate_certificate(
            baseline_cert,
            original_model_path=original_model_path,
            unlearned_model_path=unlearned_model_path,
            deletion_request_path=deletion_request_path,
        )
        protected_validation = (
            validate_protected_certificate(protected_cert)
            if protected_cert is not None
            else {"valid": False}
        )
        baseline_valid, protected_valid = _verification_results(
            baseline_cert,
            protected_cert,
            baseline_validation,
            protected_validation,
            expected_protected_event_id=event_info.get("private_event_id"),
            paired_by_private_registry=event_info.get(
                "paired_by_private_registry", False
            ),
            expected_client_id=client_id,
            protected_salt_hex=event_info.get("salt_hex"),
        )
        baseline_verification.append(bool(baseline_valid))
        protected_verification.append(bool(protected_valid))

        seed = cfg["seed"] + client_id

        # MIA against unlearned model (same for both — cert type doesn't affect model)
        mia_result = run_membership_inference_attack(
            unlearned_model_path=unlearned_model_path,
            forget_client_partition=forget_partition,
            train_dataset=train_dataset,
            test_dataset=test_dataset,
            config=cfg,
            seed=seed,
        )
        mia_adv = mia_result["attack_advantage"]
        mia_auc = mia_result["roc_auc"]

        # Contribution inference — Scenario A differs between baseline and protected
        contrib_baseline  = certificate_metrics_attack(baseline_cert)
        contrib_protected = certificate_metrics_attack(
            protected_cert if protected_cert else {}
        )

        baseline_mia_adv.append(mia_adv)
        baseline_mia_auc.append(mia_auc)
        # MIA is same for both (same unlearned model) — record separately for symmetry
        protected_mia_adv.append(mia_adv)
        protected_mia_auc.append(mia_auc)

        baseline_metric_disclosure.append(
            1.0 if contrib_baseline.get("raw_metrics_disclosed") else 0.0
        )
        protected_metric_disclosure.append(
            1.0 if contrib_protected.get("raw_metrics_disclosed") else 0.0
        )

        # Accumulate unlearning events for composition experiment
        unlearning_events_for_composition.append(
            UnlearningEvent(
                client_id=client_id,
                unlearned_model_path=unlearned_model_path,
                certificate=baseline_cert,
                event_index=len(unlearning_events_for_composition),
                seed=seed,
                include_client_id_in_results=False,
                public_event_id=event_info.get("private_event_id"),
            )
        )
        forget_partitions_for_composition[client_id] = forget_partition

        event_summary = {
            "seq":               seq,
            "membership_threat_model": "stronger_model_access",
            "mia_advantage":     mia_adv,
            "mia_auc":           mia_auc,
            "baseline_raw_metrics_disclosed":
                contrib_baseline.get("raw_metrics_disclosed"),
            "protected_raw_metrics_disclosed":
                contrib_protected.get("raw_metrics_disclosed"),
            "baseline_verification_correct": bool(baseline_valid),
            "protected_verification_correct": bool(protected_valid),
        }
        if event_info.get("private_event_id"):
            event_summary["event_id"] = event_info["private_event_id"]
        per_event_summaries.append(event_summary)
        append_experiment_result(
            PROJECT_ROOT / cfg.get(
                "results_markdown_path", "./logs/experiment_results.md"
            ),
            stage="Attacks",
            method="model-access MIA + certificate metric disclosure",
            event=(
                f"event {seq}, protected {event_info['private_event_id']}"
                if event_info.get("paired_by_private_registry")
                else f"event {seq}"
            ),
            metrics=(
                {
                    "membership_attack_advantage": mia_adv,
                    "membership_roc_auc": mia_auc,
                    "baseline_raw_metrics_disclosed":
                        contrib_baseline.get("raw_metrics_disclosed"),
                    "protected_raw_metrics_disclosed":
                        contrib_protected.get("raw_metrics_disclosed"),
                    "baseline_verification_correct": bool(baseline_valid),
                    "protected_verification_correct": bool(protected_valid),
                }
                if not event_info.get("paired_by_private_registry")
                else {
                    "baseline_verification_correct": bool(baseline_valid),
                    "protected_verification_correct": bool(protected_valid),
                }
            ),
            artifact=str(
                (results_dir / "comparison_summary.json").relative_to(PROJECT_ROOT)
            ),
        )

        print(
            f"    MIA adv={mia_adv:.3f} | AUC={mia_auc:.3f} | "
            f"baseline_raw_metrics_disclosed="
            f"{contrib_baseline.get('raw_metrics_disclosed')} | "
            f"protected_raw_metrics_disclosed="
            f"{contrib_protected.get('raw_metrics_disclosed')}"
        )

    # -----------------------------------------------------------------------
    # Aggregate for baseline vs. protected table
    # -----------------------------------------------------------------------
    def _mean_std(lst: List[float]):
        arr = np.array(lst)
        return float(arr.mean()), float(arr.std()) if len(arr) > 1 else 0.0

    comparison_rows = []

    if baseline_mia_adv:
        adv_m, adv_s = _mean_std(baseline_mia_adv)
        auc_m, auc_s = _mean_std(baseline_mia_auc)
        comparison_rows.append({
            "cert_type":             "baseline",
            "attack_type":           "MIA",
            "threat_model":          "stronger_model_access",
            "attack_advantage_mean": adv_m,
            "attack_advantage_std":  adv_s,
            "roc_auc_mean":          auc_m,
            "roc_auc_std":           auc_s,
            "verification_correct":  all(baseline_verification),
            "raw_metrics_disclosed_rate":
                float(np.mean(baseline_metric_disclosure)),
        })
        comparison_rows.append({
            "cert_type":             "protected",
            "attack_type":           "MIA",
            "threat_model":          "stronger_model_access",
            "attack_advantage_mean": adv_m,  # MIA is same — model doesn't change
            "attack_advantage_std":  adv_s,
            "roc_auc_mean":          auc_m,
            "roc_auc_std":           auc_s,
            "verification_correct":  all(protected_verification),
            "raw_metrics_disclosed_rate":
                float(np.mean(protected_metric_disclosure)),
        })

    # -----------------------------------------------------------------------
    # Multi-certificate composition experiment
    # -----------------------------------------------------------------------
    n_values = args.n_values
    print(f"\nRunning composition experiment over {len(unlearning_events_for_composition)} events …")

    composition_result = run_composition_experiment(
        events=unlearning_events_for_composition,
        forget_partitions=forget_partitions_for_composition,
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        config=cfg,
        n_values=n_values,
    )

    # Save composition result
    comp_path = results_dir / "composition_result.json"
    save_composition_result(composition_result, comp_path)
    print(f"Composition result saved: {comp_path}")

    # -----------------------------------------------------------------------
    # Generate all plots
    # -----------------------------------------------------------------------
    plot_leakage_vs_n(
        composition_result,
        output_path=results_dir / "leakage_vs_n.png",
    )
    plot_single_vs_composed(
        composition_result,
        output_path=results_dir / "single_vs_composed.png",
    )
    if comparison_rows:
        plot_baseline_vs_protected(
            comparison_rows,
            plot_path=results_dir / "baseline_vs_protected.png",
            csv_path=results_dir / "baseline_vs_protected.csv",
        )
    save_leakage_summary_csv(
        composition_result,
        csv_path=results_dir / "leakage_summary.csv",
    )

    # -----------------------------------------------------------------------
    # Save final summary JSON
    # -----------------------------------------------------------------------
    summary = {
        "n_events_processed":  len(per_event_summaries),
        "composition_threat_model": composition_result["threat_model"],
        "per_event":           per_event_summaries,
        "aggregate_baseline":  comparison_rows[0] if len(comparison_rows) >= 1 else {},
        "aggregate_protected": comparison_rows[1] if len(comparison_rows) >= 2 else {},
        "composition_n_values": composition_result["n_values_evaluated"],
        "leakage_at_n1_adv_nonadaptive":
            composition_result["leakage_advantage_nonadaptive"].get("1", {}).get("mean"),
        "leakage_at_nmax_adv_nonadaptive":
            composition_result["leakage_advantage_nonadaptive"].get(
                str(max(composition_result["n_values_evaluated"])), {}
            ).get("mean"),
    }
    summary_path = results_dir / "comparison_summary.json"
    with summary_path.open("x") as f:
        json.dump(summary, f, indent=2)
    print(f"\nComparison summary saved: {summary_path}")
    n_values_evaluated = composition_result["n_values_evaluated"]
    max_n = max(n_values_evaluated) if n_values_evaluated else None
    append_experiment_result(
        (
            PROJECT_ROOT / "certificates" / "private"
            / "v2_comparison_log.md"
            if has_opaque_events
            else PROJECT_ROOT / cfg.get(
                "results_markdown_path", "./logs/experiment_results.md"
            )
        ),
        stage="Attacks",
        method="Composition leakage",
        event=f"{len(per_event_summaries)} event(s)",
        metrics={
            "events_processed": len(per_event_summaries),
            "n_values_evaluated": n_values_evaluated,
            "baseline_mia_advantage_mean":
                summary["aggregate_baseline"].get("attack_advantage_mean"),
            "baseline_mia_roc_auc_mean":
                summary["aggregate_baseline"].get("roc_auc_mean"),
            "baseline_raw_metrics_disclosed_rate":
                summary["aggregate_baseline"].get("raw_metrics_disclosed_rate"),
            "protected_raw_metrics_disclosed_rate":
                summary["aggregate_protected"].get("raw_metrics_disclosed_rate"),
            "leakage_advantage_at_n1":
                summary["leakage_at_n1_adv_nonadaptive"],
            "leakage_advantage_at_nmax":
                summary["leakage_at_nmax_adv_nonadaptive"],
            "leakage_auc_at_n1":
                composition_result["leakage_auc_nonadaptive"].get(
                    "1", {}
                ).get("mean"),
            "leakage_auc_at_nmax": (
                composition_result["leakage_auc_nonadaptive"]
                .get(str(max_n), {})
                .get("mean")
                if max_n is not None
                else None
            ),
        },
        artifact=str(summary_path.relative_to(PROJECT_ROOT)),
    )

    # -----------------------------------------------------------------------
    # Print readable summary
    # -----------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("  BASELINE vs. PROTECTED CERTIFICATE — SUMMARY")
    print(f"{'='*60}")
    print(f"  Events processed: {len(per_event_summaries)}")
    if comparison_rows:
        b = comparison_rows[0]
        p = comparison_rows[1] if len(comparison_rows) > 1 else {}
        print(f"\n  MIA Attack Advantage:")
        print(f"    Baseline:  {b['attack_advantage_mean']:.4f} ± {b['attack_advantage_std']:.4f}")
        print(f"    Protected: {p.get('attack_advantage_mean', 'N/A')}")
        print(f"\n  MIA ROC-AUC:")
        print(f"    Baseline:  {b['roc_auc_mean']:.4f} ± {b['roc_auc_std']:.4f}")
        print(f"    Protected: {p.get('roc_auc_mean', 'N/A')}")
        print(f"\n  Certificate raw-metric disclosure rate (not inference accuracy):")
        print(f"    Baseline:  {b['raw_metrics_disclosed_rate']:.2f}")
        print(f"    Protected: {p.get('raw_metrics_disclosed_rate', 'N/A'):.2f}")
    nvals = composition_result["n_values_evaluated"]
    print(f"\n  Leakage curve L(n) — non-adaptive MIA advantage:")
    for n in nvals:
        val = composition_result["leakage_advantage_nonadaptive"][str(n)]
        print(f"    n={n:>2}: {val['mean']:.4f} ± {val['std']:.4f}")
    print(f"\n  Note: MIA near 0.5 AUC / 0.0 advantage indicates the")
    print(f"  loss-threshold attack cannot distinguish members from")
    print(f"  non-members. This does NOT prove unlearning.")
    print(f"{'='*60}\n")
    print("Step 8 complete.\n")


if __name__ == "__main__":
    main()
