#!/usr/bin/env python3
"""Generate publication-quality figures for the revised IEEEtran paper."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "logs" / "review_fixes" / "professor_revisions_validation.json"
OUT_DIR = PROJECT_ROOT / "paper"


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9})

    # 1. Client-count scaling & heterogeneous datasets (Dirichlet alpha=0.1)
    suite_a = data["suite_a_client_scaling_heterogeneous"]["summary"]
    ns = [5, 10, 20]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1), sharey=False)
    ds_titles = [
        ("wbcd", "WBCD Clinical (Dir. a=0.1)"),
        ("letter", "UCI Letter 26-cls (Dir. a=0.1)"),
        ("digits", "UCI Digits CNN (Dir. a=0.1)"),
    ]
    for ax, (ds, title) in zip(axes, ds_titles):
        sub = suite_a[ds]["dirichlet_alpha_0.1"]
        ret = [sub[str(n)]["retrain_accuracy"]["mean"] * 100 for n in ns]
        leg = [sub[str(n)]["legacy_accuracy"]["mean"] * 100 for n in ns]
        mom = [sub[str(n)]["momentum_accuracy"]["mean"] * 100 for n in ns]
        x = np.arange(len(ns))
        w = 0.25
        ax.bar(x - w, ret, width=w, label="Exact Retrain", color="#2b6cb0")
        ax.bar(x, leg, width=w, label="Legacy Unsafe", color="#c53030")
        ax.bar(x + w, mom, width=w, label="Momentum FE", color="#2f855a")
        ax.set_xticks(x)
        ax.set_xticklabels([f"N={n}" for n in ns])
        ax.set_ylabel("Test Accuracy (%)")
        ax.set_title(title)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_client_scaling_heterogeneous.png", dpi=220)
    plt.close(fig)

    # 2. Crypto compute + communication time across constrained network tiers
    suite_b = data["suite_b_crypto_compute_and_comm"]
    profs = suite_b["profiles"]
    tiers = [
        ("NB_IoT_100kbps_100msRTT", "NB-IoT (100 kbps)"),
        ("Edge_3G_1Mbps_50msRTT", "Edge 3G (1 Mbps)"),
        ("WiFi_4G_10Mbps_20msRTT", "WiFi/4G (10 Mbps)"),
    ]
    pkeys = ["v2.0_protected", "v2.1_hardened", "v2.2_protected_zkp"]
    plabels = ["v2.0 Protected", "v2.1 Hardened", "v2.2 + P-256 ZKP"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.2))
    x = np.arange(len(tiers))
    w = 0.25
    colors = ["#4a5568", "#3182ce", "#805ad5"]
    for idx, (pk, plab, col) in enumerate(zip(pkeys, plabels, colors)):
        comp = [profs[pk]["gen_ms"] + profs[pk]["verify_ms"] for _ in tiers]
        comm = [profs[pk]["communication_tiers"][tk]["transmit_plus_rtt_ms"] for tk, _ in tiers]
        ax1.bar(x + (idx - 1) * w, comp, width=w, color=col, alpha=0.9, label=f"{plab} (comp)")
        ax1.bar(x + (idx - 1) * w, comm, width=w, bottom=comp, color=col, alpha=0.45, hatch="//")
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels([t[1] for t in tiers])
    ax1.set_ylabel("End-to-End Latency (ms, log)")
    ax1.set_title("Compute + Comm. Latency (solid=CPU, hatch=Net)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=7.5, loc="upper right")

    models = suite_b["model_checkpoint_bytes"]
    m_names = ["MLP (WBCD)", "MLP (Letter)", "SmallResNet", "CIFAR10CNN"]
    m_bytes = [
        models["TabularMLP_WBCD"],
        models["TabularMLP_Letter"],
        models["SmallResNet"],
        models["CIFAR10CNN"],
    ]
    v21_pct = [profs["v2.1_hardened"]["payload_bytes"] / b * 100.0 for b in m_bytes]
    v22_pct = [profs["v2.2_protected_zkp"]["payload_bytes"] / b * 100.0 for b in m_bytes]
    xm = np.arange(len(m_names))
    ax2.bar(xm - 0.18, v21_pct, width=0.35, label="v2.1 (2.38 KB)", color="#3182ce")
    ax2.bar(xm + 0.18, v22_pct, width=0.35, label="v2.2 ZKP (21.8 KB)", color="#805ad5")
    ax2.set_yscale("log")
    ax2.set_xticks(xm)
    ax2.set_xticklabels(m_names, rotation=12)
    ax2.set_ylabel("Cert Size / Model Size (%)")
    ax2.set_title("Audit Payload vs. One Model Checkpoint")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_crypto_comm_compute.png", dpi=220)
    plt.close(fig)

    # 3. Weight-space leakage mitigations: DP cohort scaling + Batched deletion
    suite_c = data["suite_c_privileged_mitigations"]
    dp = suite_c["dp_cohort_scaling_letter_dir01"]
    sigmas = ["0.0", "0.1", "0.25", "0.5"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.1))
    for n, col, mk in [("5", "#c53030", "o"), ("10", "#d69e2e", "s"), ("20", "#2f855a", "^")]:
        accs = [dp[n][s]["unlearned_accuracy"]["mean"] * 100 for s in sigmas]
        ax1.plot([float(s) for s in sigmas], accs, marker=mk, lw=2, color=col, label=f"N={n}")
    ax1.set_xlabel("DP-FedAvg Noise Multiplier (sigma_dp)")
    ax1.set_ylabel("Unlearned Accuracy (%)")
    ax1.set_title("DP Cohort Scaling (UCI Letter Dir. a=0.1)")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8)

    batch = suite_c["batched_deletion_dir01"]["letter"]["10"]
    ks = ["1", "2", "3"]
    exact_set = [batch[k]["exact_set_match_rate"] * 100 for k in ks]
    c0_top1 = [batch[k]["client0_top1_rate"] * 100 for k in ks]
    mom_acc = [batch[k]["momentum_accuracy"]["mean"] * 100 for k in ks]
    xb = np.arange(len(ks))
    ax2.bar(xb - 0.2, exact_set, width=0.25, label="Exact-Set Match (%)", color="#c53030")
    ax2.bar(xb + 0.05, c0_top1, width=0.25, label="Client-0 Top-1 (%)", color="#dd6b20")
    ax2.plot(xb, mom_acc, marker="o", color="#2b6cb0", lw=2, label="Momentum FE Acc (%)")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([f"k={k} deleted" for k in ks])
    ax2.set_ylabel("Rate / Accuracy (%)")
    ax2.set_title("Batched Deletion Mitigation (Letter N=10)")
    ax2.set_ylim(0, 95)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_weight_mitigation.png", dpi=220)
    plt.close(fig)
    print("Generated 3 figures in", OUT_DIR)


if __name__ == "__main__":
    main()
