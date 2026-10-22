"""
scripts/run_ablation.py
------------------------
Step 7: Certificate ablation study.

For each registered unlearning event, generates all certificate variants
(full, no_metadata, no_detailed_metrics, hashes_only, minimal), runs the
membership inference and contribution inference attacks on each variant,
and produces an ablation table and plot.

Usage
-----
    python scripts/run_ablation.py
    python scripts/run_ablation.py --max_events 5

Prerequisites
-------------
    certificates/registry.json must exist (run generate_certificates.py first).

Outputs
-------
    results/ablation_table.csv
    results/ablation_table.png
    results/ablation_per_event.json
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
from certificates.certificate import load_certificate
from certificates.ablation import (
    generate_all_variants,
    certificate_byte_size,
    variant_field_inventory,
    verification_possible,
    save_ablation_record,
    ALL_VARIANTS,
    VARIANT_DESCRIPTIONS,
)
from attacks.membership_inference import run_membership_inference_attack
from attacks.contribution_inference import certificate_metrics_attack
from analysis.leakage_analysis import plot_ablation_results


def load_config(path: Path) -> dict:
    with path.open("r") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run certificate ablation study.")
    parser.add_argument(
        "--max_events", type=int, default=None,
        help="Maximum number of events to include (default: all).",
    )
    parser.add_argument(
        "--config", type=Path,
        default=PROJECT_ROOT / "config" / "config.yaml",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    registry_path = PROJECT_ROOT / "certificates" / "registry.json"
    if not registry_path.exists():
        print("ERROR: certificates/registry.json not found.")
        print("Run scripts/generate_certificates.py first.")
        sys.exit(1)

    with registry_path.open("r") as f:
        registry: Dict = json.load(f)

    results_dir      = PROJECT_ROOT / "results"
    ablation_dir     = results_dir / "ablation"
    ablation_dir.mkdir(parents=True, exist_ok=True)

    model_save_dir = PROJECT_ROOT / cfg["model_save_dir"]
    partition_dir  = PROJECT_ROOT / cfg["partition_dir"]
    data_dir       = PROJECT_ROOT / cfg["data_dir"]
    original_model_path = model_save_dir / "global_model_final.pt"

    partitions: List[ClientPartition] = load_partitions(partition_dir)
    partition_map = {p.client_id: p for p in partitions}

    print("\nLoading CIFAR-10 …")
    train_dataset = load_cifar10(data_dir, train=True,  transform=get_train_transform())
    test_dataset  = load_cifar10(data_dir, train=False, transform=get_test_transform())

    # --- Collect events ---
    events_sorted = sorted(registry.items(), key=lambda kv: kv[1]["event_sequence"])
    if args.max_events is not None:
        events_sorted = events_sorted[:args.max_events]

    if not events_sorted:
        print("No events in registry. Nothing to ablate.")
        sys.exit(0)

    print(f"\nAblation study: {len(events_sorted)} event(s) × {len(ALL_VARIANTS)} variants")

    # Accumulate per-variant results across all events
    variant_mia_adv:  Dict[str, List[float]] = {v: [] for v in ALL_VARIANTS}
    variant_mia_auc:  Dict[str, List[float]] = {v: [] for v in ALL_VARIANTS}
    variant_contrib:  Dict[str, List[float]] = {v: [] for v in ALL_VARIANTS}
    variant_verif:    Dict[str, bool]         = {v: True for v in ALL_VARIANTS}
    variant_sizes:    Dict[str, List[int]]    = {v: [] for v in ALL_VARIANTS}

    per_event_records = []

    for event_key, event_info in events_sorted:
        client_id   = event_info["client_id"]
        seq         = event_info["event_sequence"]
        method      = event_info["method"]

        baseline_cert_path   = PROJECT_ROOT / event_info["baseline_cert_path"]
        unlearned_model_path = PROJECT_ROOT / event_info["unlearned_model_path"]

        forget_partition = partition_map.get(client_id)
        if forget_partition is None:
            print(f"  SKIP {event_key}: no partition")
            continue
        if not baseline_cert_path.exists():
            print(f"  SKIP {event_key}: baseline cert missing")
            continue
        if not unlearned_model_path.exists():
            print(f"  SKIP {event_key}: unlearned model missing")
            continue

        print(f"\n  Event {seq} | Client {client_id + 1} | Method={method}")

        baseline_cert = load_certificate(baseline_cert_path)

        # Generate all variants
        variants = generate_all_variants(baseline_cert)

        event_record = {
            "event_key": event_key, "client_id": client_id, "seq": seq,
            "variants": {},
        }

        for variant_name, variant_cert in variants.items():
            # MIA attack (uses unlearned model — same regardless of variant)
            mia = run_membership_inference_attack(
                unlearned_model_path=unlearned_model_path,
                forget_client_partition=forget_partition,
                train_dataset=train_dataset,
                test_dataset=test_dataset,
                config=cfg,
                seed=cfg["seed"] + client_id,
            )

            # Contribution inference (depends on which fields the variant has)
            contrib = certificate_metrics_attack(variant_cert, client_id)

            size = certificate_byte_size(variant_cert)
            can_verify = verification_possible(variant_name)

            variant_mia_adv[variant_name].append(mia["attack_advantage"])
            variant_mia_auc[variant_name].append(mia["roc_auc"])
            variant_contrib[variant_name].append(
                1.0 if contrib.get("information_leaked") else 0.0
            )
            variant_verif[variant_name] = variant_verif[variant_name] and can_verify
            variant_sizes[variant_name].append(size)

            event_record["variants"][variant_name] = {
                "mia_advantage": mia["attack_advantage"],
                "mia_auc":       mia["roc_auc"],
                "contrib_leaks": contrib.get("information_leaked"),
                "cert_size":     size,
                "verif_possible": can_verify,
            }

            print(
                f"    {variant_name:<28} | MIA adv={mia['attack_advantage']:.3f} "
                f"| AUC={mia['roc_auc']:.3f} "
                f"| contrib_leak={contrib.get('information_leaked')} "
                f"| size={size}B | verif={can_verify}"
            )

        per_event_records.append(event_record)

    # --- Aggregate across events ---
    import numpy as np

    ablation_rows = []
    for variant_name in ALL_VARIANTS:
        adv_list = variant_mia_adv[variant_name]
        auc_list = variant_mia_auc[variant_name]
        if not adv_list:
            continue
        ablation_rows.append({
            "variant":               variant_name,
            "description":           VARIANT_DESCRIPTIONS[variant_name],
            "attack_advantage_mean": float(np.mean(adv_list)),
            "attack_advantage_std":  float(np.std(adv_list)),
            "roc_auc_mean":          float(np.mean(auc_list)),
            "roc_auc_std":           float(np.std(auc_list)),
            "contrib_inference_top1": float(np.mean(variant_contrib[variant_name])),
            "verification_possible": variant_verif[variant_name],
            "cert_size_bytes":       int(np.mean(variant_sizes[variant_name])),
            "n_events":              len(adv_list),
        })

    # --- Save per-event JSON ---
    per_event_path = ablation_dir / "ablation_per_event.json"
    if per_event_path.exists():
        per_event_path.unlink()
    with per_event_path.open("w") as f:
        json.dump(per_event_records, f, indent=2)
    print(f"\nPer-event ablation saved: {per_event_path}")

    # --- Plot + CSV ---
    plot_ablation_results(
        ablation_rows=ablation_rows,
        plot_path=results_dir / "ablation_table.png",
        csv_path=results_dir / "ablation_table.csv",
    )

    # --- Print summary table ---
    print(f"\n{'Variant':<28} | {'Adv':>6} | {'AUC':>6} | {'Contrib':>7} | {'Verif':>5} | {'Size':>6}")
    print("-" * 70)
    for row in ablation_rows:
        print(
            f"{row['variant']:<28} | "
            f"{row['attack_advantage_mean']:>6.3f} | "
            f"{row['roc_auc_mean']:>6.3f} | "
            f"{row['contrib_inference_top1']:>7.2f} | "
            f"{'Y' if row['verification_possible'] else 'N':>5} | "
            f"{row['cert_size_bytes']:>6}"
        )

    print("\nStep 7 (Ablation) complete.\n")


if __name__ == "__main__":
    main()
