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
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.download import load_cifar10
from data.partition import load_partitions, ClientPartition
from data.preprocess import get_train_transform, get_test_transform
from certificates.certificate import load_certificate
from certificates.protected_certificate import load_protected_certificate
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


def load_config(path: Path) -> dict:
    with path.open("r") as f:
        return yaml.safe_load(f)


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
    if not registry_path.exists():
        print("ERROR: certificates/registry.json not found.")
        print("Run scripts/generate_certificates.py first.")
        sys.exit(1)

    with registry_path.open("r") as f:
        registry: Dict = json.load(f)

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    model_save_dir      = PROJECT_ROOT / cfg["model_save_dir"]
    partition_dir       = PROJECT_ROOT / cfg["partition_dir"]
    data_dir            = PROJECT_ROOT / cfg["data_dir"]
    original_model_path = model_save_dir / "global_model_final.pt"

    partitions: List[ClientPartition] = load_partitions(partition_dir)
    partition_map = {p.client_id: p for p in partitions}

    print("\nLoading CIFAR-10 …")
    train_dataset = load_cifar10(data_dir, train=True,  transform=get_train_transform())
    test_dataset  = load_cifar10(data_dir, train=False, transform=get_test_transform())

    events_sorted = sorted(registry.items(), key=lambda kv: kv[1]["event_sequence"])
    if args.max_events is not None:
        events_sorted = events_sorted[:args.max_events]

    if not events_sorted:
        print("No events in registry. Nothing to compare.")
        sys.exit(0)

    print(f"\nComparing {len(events_sorted)} event(s): baseline vs. protected")

    # -----------------------------------------------------------------------
    # Per-event attack results for both certificate types
    # -----------------------------------------------------------------------
    baseline_mia_adv:  List[float] = []
    baseline_mia_auc:  List[float] = []
    protected_mia_adv: List[float] = []
    protected_mia_auc: List[float] = []
    baseline_contrib:  List[float] = []
    protected_contrib: List[float] = []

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
            print(f"  SKIP {event_key}: no partition")
            continue
        if not baseline_cert_path.exists():
            print(f"  SKIP {event_key}: baseline cert missing at {baseline_cert_path}")
            continue
        if not unlearned_model_path.exists():
            print(f"  SKIP {event_key}: unlearned model missing")
            continue

        print(f"\n  Event {seq} | Client {client_id + 1} | Method={method}")

        baseline_cert  = load_certificate(baseline_cert_path)
        protected_cert = None
        if protected_cert_path and protected_cert_path.exists():
            protected_cert = load_protected_certificate(protected_cert_path)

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
        contrib_baseline  = certificate_metrics_attack(baseline_cert, client_id)
        contrib_protected = certificate_metrics_attack(
            protected_cert if protected_cert else {}, client_id
        )

        baseline_mia_adv.append(mia_adv)
        baseline_mia_auc.append(mia_auc)
        # MIA is same for both (same unlearned model) — record separately for symmetry
        protected_mia_adv.append(mia_adv)
        protected_mia_auc.append(mia_auc)

        baseline_contrib.append(1.0 if contrib_baseline.get("information_leaked") else 0.0)
        protected_contrib.append(1.0 if contrib_protected.get("information_leaked") else 0.0)

        # Accumulate unlearning events for composition experiment
        unlearning_events_for_composition.append(
            UnlearningEvent(
                client_id=client_id,
                unlearned_model_path=unlearned_model_path,
                certificate=baseline_cert,
                event_index=len(unlearning_events_for_composition),
                seed=seed,
            )
        )
        forget_partitions_for_composition[client_id] = forget_partition

        per_event_summaries.append({
            "event_key":         event_key,
            "client_id":         client_id,
            "seq":               seq,
            "mia_advantage":     mia_adv,
            "mia_auc":           mia_auc,
            "contrib_baseline":  contrib_baseline.get("information_leaked"),
            "contrib_protected": contrib_protected.get("information_leaked"),
        })

        print(
            f"    MIA adv={mia_adv:.3f} | AUC={mia_auc:.3f} | "
            f"contrib_baseline={contrib_baseline.get('information_leaked')} | "
            f"contrib_protected={contrib_protected.get('information_leaked')}"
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
            "attack_advantage_mean": adv_m,
            "attack_advantage_std":  adv_s,
            "roc_auc_mean":          auc_m,
            "roc_auc_std":           auc_s,
            "verification_correct":  True,
            "contrib_top1":          float(np.mean(baseline_contrib)),
        })
        comparison_rows.append({
            "cert_type":             "protected",
            "attack_type":           "MIA",
            "attack_advantage_mean": adv_m,  # MIA is same — model doesn't change
            "attack_advantage_std":  adv_s,
            "roc_auc_mean":          auc_m,
            "roc_auc_std":           auc_s,
            "verification_correct":  True,
            "contrib_top1":          float(np.mean(protected_contrib)),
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
    if comp_path.exists():
        comp_path.unlink()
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
    if summary_path.exists():
        summary_path.unlink()
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nComparison summary saved: {summary_path}")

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
        print(f"\n  Contribution Inference (Scenario A, top-1 rate):")
        print(f"    Baseline:  {b['contrib_top1']:.2f}  (1.0 = forget client always identified)")
        print(f"    Protected: {p.get('contrib_top1', 'N/A'):.2f}")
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
