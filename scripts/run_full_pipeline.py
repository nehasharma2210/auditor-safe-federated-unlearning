"""
scripts/run_full_pipeline.py
-----------------------------
One-shot runner for the complete research pipeline.

Runs Steps 2 → 4 → 5 → 7 → 8 in sequence and prints a final summary.
Already-completed steps are skipped automatically (idempotent).

Usage:
    python scripts/run_full_pipeline.py
    python scripts/run_full_pipeline.py --num_clients 3   # quick test run
    python scripts/run_full_pipeline.py --skip_retrain    # skip slow retrain step

Steps:
    1. FedAvg training with history       → models/saved/global_model_final.pt
    2. FedEraser unlearning (all clients) → models/saved/federaser_unlearned_client_N.pt
    3. Certificate generation             → certificates/registry.json
    4. Ablation study                     → results/ablation_table.png
    5. Baseline vs protected comparison   → results/leakage_vs_n.png
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def run(cmd: list, desc: str) -> int:
    print(f"\n{'='*60}")
    print(f"  RUNNING: {desc}")
    print(f"  CMD: {' '.join(str(c) for c in cmd)}")
    print(f"{'='*60}")
    t0 = time.time()
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    elapsed = time.time() - t0
    status = "OK" if result.returncode == 0 else "FAILED"
    print(f"\n  [{status}] {desc} — {elapsed:.0f}s")
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description="Run full federated unlearning pipeline.")
    parser.add_argument("--num_clients", type=int, default=10,
                        help="Number of clients to run FedEraser for (default: 10).")
    parser.add_argument("--skip_retrain", action="store_true",
                        help="Skip retrain-from-scratch step (faster).")
    parser.add_argument("--n_values", type=int, nargs="+", default=[1, 2, 3, 5, 10])
    args = parser.parse_args()

    python = sys.executable
    model_dir = PROJECT_ROOT / "models" / "saved"
    cert_dir  = PROJECT_ROOT / "certificates"
    results_dir = PROJECT_ROOT / "results"

    errors = []

    # -----------------------------------------------------------------------
    # Step 2: FedAvg training with history
    # -----------------------------------------------------------------------
    if not (model_dir / "global_model_final.pt").exists():
        rc = run([python, "scripts/train_federated_with_history.py"], "FedAvg Training")
        if rc != 0:
            errors.append("FedAvg Training FAILED")
    else:
        print("\n[SKIP] global_model_final.pt already exists — skipping training.")

    # -----------------------------------------------------------------------
    # Step 4: FedEraser unlearning for each client
    # -----------------------------------------------------------------------
    for cid in range(args.num_clients):
        federaser_path = model_dir / f"federaser_unlearned_client_{cid}.pt"
        if federaser_path.exists():
            print(f"\n[SKIP] federaser_unlearned_client_{cid}.pt exists — skipping.")
            continue
        rc = run(
            [python, "scripts/request_deletion_federaser.py", "--client_id", str(cid)],
            f"FedEraser Unlearning — Client {cid+1}/{args.num_clients}",
        )
        if rc != 0:
            errors.append(f"FedEraser client {cid} FAILED")

    # -----------------------------------------------------------------------
    # Step 5: Certificate generation
    # -----------------------------------------------------------------------
    if not (cert_dir / "registry.json").exists():
        rc = run([python, "scripts/generate_certificates.py"], "Certificate Generation")
        if rc != 0:
            errors.append("Certificate Generation FAILED")
    else:
        # Registry exists but may need updating with new events
        rc = run([python, "scripts/generate_certificates.py"], "Certificate Generation (update)")
        if rc != 0:
            errors.append("Certificate Generation FAILED")

    # -----------------------------------------------------------------------
    # Step 7: Ablation study
    # -----------------------------------------------------------------------
    if not (results_dir / "ablation_table.png").exists():
        rc = run([python, "scripts/run_ablation.py"], "Certificate Ablation Study")
        if rc != 0:
            errors.append("Ablation Study FAILED")
    else:
        print("\n[SKIP] ablation_table.png exists — skipping ablation.")

    # -----------------------------------------------------------------------
    # Step 8: Full comparison + plots
    # -----------------------------------------------------------------------
    n_args = ["--n_values"] + [str(n) for n in args.n_values]
    rc = run(
        [python, "scripts/compare_baseline_protected.py"] + n_args,
        "Baseline vs Protected Comparison + Leakage Plots",
    )
    if rc != 0:
        errors.append("Comparison FAILED")

    # -----------------------------------------------------------------------
    # Final summary
    # -----------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("  PIPELINE COMPLETE — FINAL SUMMARY")
    print(f"{'='*60}")

    artifacts = {
        "global_model_final.pt":          model_dir / "global_model_final.pt",
        "historical_updates.pkl":         model_dir / "historical_updates.pkl",
        "certificates/registry.json":     cert_dir  / "registry.json",
        "results/leakage_vs_n.png":       results_dir / "leakage_vs_n.png",
        "results/single_vs_composed.png": results_dir / "single_vs_composed.png",
        "results/ablation_table.png":     results_dir / "ablation_table.png",
        "results/leakage_summary.csv":    results_dir / "leakage_summary.csv",
        "results/baseline_vs_protected.csv": results_dir / "baseline_vs_protected.csv",
    }

    for name, path in artifacts.items():
        status = "✓" if path.exists() else "✗"
        size = f"  ({path.stat().st_size:,} bytes)" if path.exists() else ""
        print(f"  {status}  {name}{size}")

    # Print training accuracy if available
    training_log = PROJECT_ROOT / "logs" / "training_log.json"
    if training_log.exists():
        with training_log.open() as f:
            log = json.load(f)
        rounds = log.get("rounds", [])
        if rounds:
            print(f"\n  FedAvg Training Accuracy:")
            for r in rounds:
                print(f"    Round {r['round']}: {r['test_accuracy']*100:.2f}%")
            print(f"  → Final accuracy: {rounds[-1]['test_accuracy']*100:.2f}%")

    # Print leakage summary if available
    leakage_summary = results_dir / "leakage_summary.csv"
    if leakage_summary.exists():
        import csv
        print(f"\n  Leakage L(n) — Non-adaptive MIA Advantage:")
        with leakage_summary.open() as f:
            for row in csv.DictReader(f):
                print(f"    n={row['n']:>2}: advantage={float(row['adv_nonadaptive_mean']):.4f} "
                      f"± {float(row['adv_nonadaptive_std']):.4f}  "
                      f"AUC={float(row['auc_nonadaptive_mean']):.4f}")

    # Print contribution inference finding
    comp_path = results_dir / "comparison_summary.json"
    if comp_path.exists():
        with comp_path.open() as f:
            comp = json.load(f)
        b = comp.get("aggregate_baseline", {})
        p = comp.get("aggregate_protected", {})
        if b:
            print(f"\n  Contribution Inference — Scenario A (cert-based):")
            print(f"    Baseline:  {b.get('contrib_top1', 'N/A'):.2f}  "
                  f"(1.0 = forget client always identifiable)")
            print(f"    Protected: {p.get('contrib_top1', 'N/A'):.2f}  "
                  f"(0.0 = not identifiable without salt)")

    if errors:
        print(f"\n  ERRORS ({len(errors)}):")
        for e in errors:
            print(f"    ✗ {e}")
        sys.exit(1)
    else:
        print(f"\n  All steps completed successfully.")

    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
