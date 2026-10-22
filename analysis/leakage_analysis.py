"""
analysis/leakage_analysis.py
-----------------------------
Cumulative leakage analysis and plot generation.

Produces:
  1. leakage_vs_n.png
     Leakage (attack advantage and ROC-AUC) vs. number of certificates n.
     Separate curves for non-adaptive and adaptive attacker.
     Includes random-chance baseline.

  2. single_vs_composed.png
     Bar chart comparing single-certificate (n=1) vs. composed (n=max)
     attack performance for both MIA metrics.

  3. ablation_table.png / ablation_table.csv
     Impact of each certificate field on leakage and verification.

  4. baseline_vs_protected.png / baseline_vs_protected.csv
     Comparison of baseline and protected certificate attacks.

All plots are saved to the results/ directory.
"""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Deferred matplotlib import (avoids error if backend unavailable)
# ---------------------------------------------------------------------------

def _get_plt():
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend for server environments
    import matplotlib.pyplot as plt
    return plt


# ---------------------------------------------------------------------------
# Plot 1: Leakage vs. n
# ---------------------------------------------------------------------------

def plot_leakage_vs_n(
    composition_result: Dict,
    output_path: Path,
    title: str = "Cumulative Privacy Leakage vs. Number of Certificates",
) -> None:
    """
    Plot attack advantage and ROC-AUC as a function of n certificates.

    Saves the plot to *output_path*.
    """
    plt = _get_plt()

    n_vals_na = sorted(int(k) for k in composition_result["leakage_advantage_nonadaptive"])
    n_vals_ad = sorted(int(k) for k in composition_result["leakage_advantage_adaptive"])

    adv_na   = [composition_result["leakage_advantage_nonadaptive"][str(n)]["mean"] for n in n_vals_na]
    adv_na_e = [composition_result["leakage_advantage_nonadaptive"][str(n)]["std"]  for n in n_vals_na]
    auc_na   = [composition_result["leakage_auc_nonadaptive"][str(n)]["mean"]        for n in n_vals_na]
    auc_na_e = [composition_result["leakage_auc_nonadaptive"][str(n)]["std"]         for n in n_vals_na]

    adv_ad   = [composition_result["leakage_advantage_adaptive"][str(n)]["mean"] for n in n_vals_ad]
    adv_ad_e = [composition_result["leakage_advantage_adaptive"][str(n)]["std"]  for n in n_vals_ad]
    auc_ad   = [composition_result["leakage_auc_adaptive"][str(n)]["mean"]        for n in n_vals_ad]
    auc_ad_e = [composition_result["leakage_auc_adaptive"][str(n)]["std"]         for n in n_vals_ad]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(title, fontsize=12, fontweight="bold")

    # --- Advantage ---
    ax1.errorbar(n_vals_na, adv_na, yerr=adv_na_e, fmt="o-", color="steelblue",
                 label="Non-adaptive", capsize=4, linewidth=2)
    ax1.errorbar(n_vals_ad, adv_ad, yerr=adv_ad_e, fmt="s--", color="darkorange",
                 label="Adaptive",     capsize=4, linewidth=2)
    ax1.axhline(0.0, color="gray", linestyle=":", linewidth=1.5, label="Random baseline (0.0)")
    ax1.set_xlabel("Number of certificates (n)")
    ax1.set_ylabel("Attack advantage  [0 = random, 1 = perfect]")
    ax1.set_title("MIA Advantage L(n)")
    ax1.legend()
    ax1.set_ylim(-0.05, 1.05)
    ax1.grid(True, alpha=0.3)

    # --- AUC ---
    ax2.errorbar(n_vals_na, auc_na, yerr=auc_na_e, fmt="o-", color="steelblue",
                 label="Non-adaptive", capsize=4, linewidth=2)
    ax2.errorbar(n_vals_ad, auc_ad, yerr=auc_ad_e, fmt="s--", color="darkorange",
                 label="Adaptive",     capsize=4, linewidth=2)
    ax2.axhline(0.5, color="gray", linestyle=":", linewidth=1.5, label="Random baseline (0.5)")
    ax2.set_xlabel("Number of certificates (n)")
    ax2.set_ylabel("ROC-AUC")
    ax2.set_title("MIA ROC-AUC L(n)")
    ax2.legend()
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Analysis] Saved: {output_path}")


# ---------------------------------------------------------------------------
# Plot 2: Single vs. composed
# ---------------------------------------------------------------------------

def plot_single_vs_composed(
    composition_result: Dict,
    output_path: Path,
) -> None:
    """
    Bar chart comparing n=1 (single cert) vs. n=max (composed) attack.
    """
    plt = _get_plt()

    all_n = sorted(int(k) for k in composition_result["leakage_advantage_nonadaptive"])
    n_max = max(all_n)

    def _get(key_prefix: str, metric: str, n: int) -> Tuple[float, float]:
        bucket = composition_result[f"{key_prefix}_{metric}"][str(n)]
        return bucket["mean"], bucket["std"]

    adv_na_1,  adv_na_1e  = _get("leakage_advantage_nonadaptive", "nonadaptive", 1)
    adv_na_m,  adv_na_me  = _get("leakage_advantage_nonadaptive", "nonadaptive", n_max)
    adv_ad_1,  adv_ad_1e  = _get("leakage_advantage_adaptive",    "adaptive",    1)
    adv_ad_m,  adv_ad_me  = _get("leakage_advantage_adaptive",    "adaptive",    n_max)

    # Fix key names — they follow the composition_result structure
    def _g(full_key: str, n: int) -> Tuple[float, float]:
        b = composition_result[full_key][str(n)]
        return b["mean"], b["std"]

    adv_na_1, adv_na_1e = _g("leakage_advantage_nonadaptive", 1)
    adv_na_m, adv_na_me = _g("leakage_advantage_nonadaptive", n_max)
    auc_na_1, auc_na_1e = _g("leakage_auc_nonadaptive", 1)
    auc_na_m, auc_na_me = _g("leakage_auc_nonadaptive", n_max)
    adv_ad_1, adv_ad_1e = _g("leakage_advantage_adaptive", 1)
    adv_ad_m, adv_ad_me = _g("leakage_advantage_adaptive", n_max)
    auc_ad_1, auc_ad_1e = _g("leakage_auc_adaptive", 1)
    auc_ad_m, auc_ad_me = _g("leakage_auc_adaptive", n_max)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        f"Single Certificate (n=1) vs. Composed (n={n_max})",
        fontsize=12, fontweight="bold"
    )

    categories = [f"n=1\nnon-adap.", f"n={n_max}\nnon-adap.",
                  f"n=1\nadaptive", f"n={n_max}\nadaptive"]
    colors = ["steelblue", "steelblue", "darkorange", "darkorange"]
    alphas = [0.6, 1.0, 0.6, 1.0]

    adv_vals  = [adv_na_1, adv_na_m, adv_ad_1, adv_ad_m]
    adv_errs  = [adv_na_1e, adv_na_me, adv_ad_1e, adv_ad_me]
    auc_vals  = [auc_na_1, auc_na_m, auc_ad_1, auc_ad_m]
    auc_errs  = [auc_na_1e, auc_na_me, auc_ad_1e, auc_ad_me]

    x = np.arange(len(categories))
    w = 0.5

    ax = axes[0]
    bars = ax.bar(x, adv_vals, width=w, yerr=adv_errs, capsize=5,
                  color=colors, alpha=0.85)
    ax.axhline(0.0, color="gray", linestyle=":", linewidth=1.5, label="Random (0.0)")
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9)
    ax.set_ylabel("Attack advantage")
    ax.set_title("MIA Advantage")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[1]
    ax.bar(x, auc_vals, width=w, yerr=auc_errs, capsize=5,
           color=colors, alpha=0.85)
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1.5, label="Random (0.5)")
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("MIA ROC-AUC")
    ax.set_ylim(0.0, 1.05)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Analysis] Saved: {output_path}")


# ---------------------------------------------------------------------------
# Plot 3: Ablation table plot + CSV
# ---------------------------------------------------------------------------

def plot_ablation_results(
    ablation_rows: List[Dict],
    plot_path: Path,
    csv_path: Path,
) -> None:
    """
    Visualise and save ablation study results.

    *ablation_rows* is a list of dicts, each with:
      - variant: variant name
      - attack_advantage_mean: MIA advantage
      - roc_auc_mean: MIA AUC
      - verification_possible: bool
      - cert_size_bytes: int
    """
    plt = _get_plt()

    variants = [r["variant"] for r in ablation_rows]
    adv      = [r.get("attack_advantage_mean", 0.0) for r in ablation_rows]
    auc      = [r.get("roc_auc_mean",          0.5) for r in ablation_rows]
    verif    = [r.get("verification_possible",  True) for r in ablation_rows]
    sizes    = [r.get("cert_size_bytes",        0)   for r in ablation_rows]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Certificate Ablation Study", fontsize=12, fontweight="bold")

    x = np.arange(len(variants))
    w = 0.5

    # Advantage
    ax = axes[0]
    colors = ["tomato" if v else "steelblue" for v in verif]
    ax.bar(x, adv, width=w, color=colors, alpha=0.85)
    ax.axhline(0.0, color="gray", linestyle=":", linewidth=1.5)
    ax.set_xticks(x)
    ax.set_xticklabels(variants, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("MIA Attack Advantage")
    ax.set_title("MIA Advantage by Variant\n(red = verification broken)")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, axis="y", alpha=0.3)

    # AUC
    ax = axes[1]
    ax.bar(x, auc, width=w, color=colors, alpha=0.85)
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1.5)
    ax.set_xticks(x)
    ax.set_xticklabels(variants, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("MIA ROC-AUC")
    ax.set_title("MIA AUC by Variant")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, axis="y", alpha=0.3)

    # Size
    ax = axes[2]
    ax.bar(x, sizes, width=w, color="mediumseagreen", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(variants, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Certificate size (bytes)")
    ax.set_title("Certificate Size by Variant")
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plot_path = Path(plot_path)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Analysis] Saved: {plot_path}")

    # CSV
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "variant", "attack_advantage_mean", "attack_advantage_std",
        "roc_auc_mean", "roc_auc_std",
        "verification_possible", "cert_size_bytes",
        "contrib_inference_top1",
    ]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ablation_rows)
    print(f"[Analysis] Saved: {csv_path}")


# ---------------------------------------------------------------------------
# Plot 4: Baseline vs. protected comparison
# ---------------------------------------------------------------------------

def plot_baseline_vs_protected(
    comparison_rows: List[Dict],
    plot_path: Path,
    csv_path: Path,
) -> None:
    """
    Bar chart comparing baseline and protected certificate attack results.

    *comparison_rows* — list of dicts with keys:
      cert_type, attack_type, attack_advantage_mean, attack_advantage_std,
      roc_auc_mean, roc_auc_std, verification_correct, contrib_top1
    """
    plt = _get_plt()

    cert_types = [r["cert_type"] for r in comparison_rows]
    adv_means  = [r.get("attack_advantage_mean", 0.0) for r in comparison_rows]
    adv_stds   = [r.get("attack_advantage_std",  0.0) for r in comparison_rows]
    auc_means  = [r.get("roc_auc_mean",          0.5) for r in comparison_rows]
    auc_stds   = [r.get("roc_auc_std",           0.0) for r in comparison_rows]

    x = np.arange(len(cert_types))
    w = 0.5
    colors = ["tomato" if "baseline" in t.lower() else "steelblue"
              for t in cert_types]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fig.suptitle(
        "Baseline vs. Protected Certificate — Privacy Attack Comparison",
        fontsize=12, fontweight="bold"
    )

    ax = axes[0]
    ax.bar(x, adv_means, width=w, yerr=adv_stds, capsize=5, color=colors, alpha=0.85)
    ax.axhline(0.0, color="gray", linestyle=":", linewidth=1.5, label="Random (0.0)")
    ax.set_xticks(x)
    ax.set_xticklabels(cert_types, rotation=20, ha="right")
    ax.set_ylabel("MIA Attack Advantage")
    ax.set_title("MIA Advantage")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[1]
    ax.bar(x, auc_means, width=w, yerr=auc_stds, capsize=5, color=colors, alpha=0.85)
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1.5, label="Random (0.5)")
    ax.set_xticks(x)
    ax.set_xticklabels(cert_types, rotation=20, ha="right")
    ax.set_ylabel("ROC-AUC")
    ax.set_title("MIA ROC-AUC")
    ax.set_ylim(0.0, 1.05)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plot_path = Path(plot_path)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Analysis] Saved: {plot_path}")

    # CSV
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "cert_type", "attack_type",
        "attack_advantage_mean", "attack_advantage_std",
        "roc_auc_mean", "roc_auc_std",
        "verification_correct", "contrib_top1",
    ]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(comparison_rows)
    print(f"[Analysis] Saved: {csv_path}")


# ---------------------------------------------------------------------------
# Leakage summary table (CSV)
# ---------------------------------------------------------------------------

def save_leakage_summary_csv(
    composition_result: Dict,
    csv_path: Path,
) -> None:
    """
    Save the L(n) leakage curve data as a CSV file.

    Columns: n, adv_nonadaptive_mean, adv_nonadaptive_std,
             auc_nonadaptive_mean, auc_nonadaptive_std,
             adv_adaptive_mean, adv_adaptive_std,
             auc_adaptive_mean, auc_adaptive_std,
             random_baseline_adv, random_baseline_auc
    """
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    n_values = composition_result["n_values_evaluated"]

    fieldnames = [
        "n",
        "adv_nonadaptive_mean", "adv_nonadaptive_std",
        "auc_nonadaptive_mean", "auc_nonadaptive_std",
        "adv_adaptive_mean",    "adv_adaptive_std",
        "auc_adaptive_mean",    "auc_adaptive_std",
        "random_baseline_adv",  "random_baseline_auc",
    ]

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for n in n_values:
            sn = str(n)
            writer.writerow({
                "n": n,
                "adv_nonadaptive_mean": composition_result["leakage_advantage_nonadaptive"][sn]["mean"],
                "adv_nonadaptive_std":  composition_result["leakage_advantage_nonadaptive"][sn]["std"],
                "auc_nonadaptive_mean": composition_result["leakage_auc_nonadaptive"][sn]["mean"],
                "auc_nonadaptive_std":  composition_result["leakage_auc_nonadaptive"][sn]["std"],
                "adv_adaptive_mean":    composition_result["leakage_advantage_adaptive"][sn]["mean"],
                "adv_adaptive_std":     composition_result["leakage_advantage_adaptive"][sn]["std"],
                "auc_adaptive_mean":    composition_result["leakage_auc_adaptive"][sn]["mean"],
                "auc_adaptive_std":     composition_result["leakage_auc_adaptive"][sn]["std"],
                "random_baseline_adv":  composition_result["random_baseline_advantage"],
                "random_baseline_auc":  composition_result["random_baseline_auc"],
            })
    print(f"[Analysis] Saved: {csv_path}")
