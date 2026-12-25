# Auditor-Safe Federated Unlearning: Privacy-Preserving Certificates, Metadata Hardening, and Reference Controls

**Authors:** Akshaya Kamuni, Rachana Bonigala, Neha Sharma, Arti Jangid, Tanmoy Hazra, Nitesh A. Funde  
**Affiliation:** Department of Artificial Intelligence, Sardar Vallabhbhai National Institute of Technology, Surat, India  
**Repository:** https://github.com/nehasharma2210/auditor-safe-federated-unlearning

---

## Research Overview

Auditing federated unlearning requires evidence that a client was removed without revealing which client it was. This project studies two joint objectives without claiming formal proofs of complete forgetting:

1. **Privacy-preserving auditability:** Baseline (`1.0`), protected (`2.0-protected`), metadata-hardened (`2.1-protected-hardened`), and zero-knowledge threshold (`2.2-protected-zkp`) certificate profiles, Ed25519 signatures, NIST P-256 Pedersen commitments + 16-bit CDS94 Fiat-Shamir range proofs, an incremental $O(1)$-append / $O(\log n)$-Merkle signed registry, and empirical composition/linkage audits.
2. **Effective federated unlearning:** A BatchNorm-safe, server-momentum FedEraser variant ($I = 1$, $\beta = 0.3$, step ratio $\le 1.5$), exact retraining reference controls, a calibrated multi-signal forgetting detector (1:1 class-matched three-model MIA, public + held-out randomized canary probes, forget-set JSD), multi-cohort scaling ($N \in \{5, 10, 20\}$) across four heterogeneous datasets, and evaluation of weight-space leakage mitigations.

---

## Project Structure

```text
auditor-safe-federated-unlearning-main/
├── config/
│   ├── config.yaml                          # Central CIFAR-10 configuration
│   └── composition_attack.yaml              # Public-certificate composition settings
├── data/
│   ├── download.py                          # CIFAR-10 loader + LocalCIFAR10Dataset fallback
│   ├── partition.py                         # IID and Dirichlet (alpha=0.5, 0.1) partitioning
│   └── preprocess.py                        # Normalization & transforms
├── models/
│   └── cnn.py                               # CIFAR10CNN (~2.18M), SmallResNet (~0.45M), TabularMLP
├── training/
│   ├── fedavg.py                            # Weighted FedAvg aggregation
│   ├── local_train.py                       # Local SGD (with single-sample BatchNorm safety)
│   └── evaluate.py                          # Global test-set evaluation
├── unlearning/
│   ├── deletion_request.py                  # DeletionRequest dataclass + JSON
│   ├── federaser.py                         # BatchNorm-safe, server-momentum FedEraser & replay
│   ├── gradient_ascent.py                   # Bounded gradient ascent + recovery baseline
│   ├── retrain.py                           # Exact retraining reference
│   ├── canary_test.py                       # Public + held-out randomized canary probes
│   ├── dp_defense.py                        # DP-FedAvg, post-hoc noise, restricted prediction API
│   └── verify_unlearning.py                 # Multi-signal verdict & comparison metrics
├── certificates/
│   ├── certificate.py                       # Baseline v1.0 certificate + SHA-256 hashing
│   ├── protected_certificate.py             # Protected v2.0 + v2.1/v2.2 metadata hardening
│   ├── commitments.py                       # Keyed HMAC-SHA256 client/artifact & metric commitments
│   ├── authentication.py                    # Ed25519 signing/verification (v2.0, v2.1, v2.2)
│   ├── issuer_registry.py                   # Private SQLite issuer mapping + salt storage
│   ├── registry_integrity.py                # Signed hash chain, incremental=True, Merkle proofs
│   ├── independent_verifier.py              # 5-seed calibrated reference verifier (VERIFIED/INCONCLUSIVE)
│   ├── zk_threshold_proof.py                # NIST P-256 Pedersen + 16-bit CDS94 Fiat-Shamir ZKP
│   └── ablation.py                          # Certificate ablation variants
├── attacks/
│   ├── membership_inference.py              # 1:1 class-matched 3-model MIA + KS/JSD indistinguishability
│   ├── contribution_inference.py            # Scenario A (cert-only) & Scenario B (model-access)
│   ├── composition_attack.py                # Legacy model-access composition helper
│   └── certificate_composition.py           # Stripped-baseline audit, ML linkage, composition draws
├── scripts/
│   ├── run_full_research_pipeline.py        # 15-cell CIFAR-10 single-client matrix (IID, Dir 0.5, 0.1)
│   ├── run_cifar10_momentum_validation.py   # 5-seed CIFAR-10 two-client ({0,1}) Momentum FedEraser
│   ├── run_comprehensive_validation.py      # 5-seed UCI Digits matrix, DP-FedAvg, 50-event ML linkage
│   ├── run_final_upgrades_validation.py     # ZKP, O(1) Merkle registry, Digits Momentum FE & detector
│   ├── run_phase3_phase4.py                 # Frozen-threshold adaptive evasion, API queries, 120-event linkage
│   ├── run_professor_revisions_eval.py      # N={5,10,20} scaling (WBCD/Letter/Digits), crypto comm, mitigations
│   ├── plot_professor_revisions.py          # Generates paper/fig_*.png figures from validation JSON
│   ├── run_repeated_client_composition.py   # 100-event repeated-client pilot
│   ├── run_certificate_composition_attack.py# 10-event public-certificate composition draws
│   ├── benchmark_certificate_registry.py    # 1,000-event naive vs. incremental registry benchmark
│   └── run_security_tests.py                # 20 adversarial certificate/registry tampering checks
├── tests/                                   # Unit & security regression suites
├── docs/                                    # Formal problem, threat model, security properties, reproducibility
├── logs/                                    # Preserved experiment outputs and validation JSONs
└── paper/                                   # Published LaTeX manuscript, figures, and drafts
```

---

## Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

---

## Certificate Profiles & Cryptographic Mechanisms

| Field | Baseline (`1.0`) | Protected (`2.0`) | Hardened (`2.1` / `2.2`) |
|---|---|---|---|
| Client ID | Raw + SHA-256 | HMAC-SHA256 commit | HMAC-SHA256 commit |
| Metrics (15) | Raw floats | 15 salted hashes | 14 hashes + ZKP (`v2.2`) |
| Event ID / Seq | Hash / Seq | Opaque / Seq | Opaque / Omitted |
| Model / Req hashes | Cleartext | Cleartext | HMAC-SHA256 commits |
| Timestamp | Exact UTC | Exact UTC | UTC day bucket (`YYYY-MM-DD`) |
| Authentication | HMAC sidecar | Ed25519 JSON | Ed25519 + P-256 ZKP (`v2.2`) |

- **Metadata hardening (`v2.1`):** Eliminates cross-format rule linkage (`1.000` $\rightarrow$ `0.103` at $k=10$) and drops 120-event Random Forest cross-certificate linkage from `99.92%` (`1.000` AUC) to `50.46%` (`0.505` AUC).
- **Zero-knowledge threshold proofs (`v2.2`):** Quantizes metrics to basis points ($10^4$) and proves `unlearned_global_accuracy`, `accuracy_drop`, and `relative_l2_distance` satisfy policy bounds under a software Ed25519-attested evaluator key (`577.2 ms` prove / `578.6 ms` verify, `21,814 B` payload = `0.25%` of a `CIFAR10CNN` checkpoint, `1.38 s` end-to-end over a simulated `1 Mbps` Edge 3G link, `0 ms` edge-client ZKP load).
- **Incremental Merkle registry:** Setting `incremental=True` in `certificates/registry_integrity.py` validates the signed head checkpoint in $O(1)$ per append (`13.96 s` for 1,000 appends vs. `857.1 s` naive full revalidation) with `947 B` ($10$-step) Merkle inclusion proofs verified in `0.018 ms`.

---

## Reproducing Paper Experiments & Tests

```powershell
# 1. Run unit tests (unittest-compatible suites)
python -m unittest discover -s tests -p "test_review_fixes.py" -v
python -m unittest discover -s tests -p "test_certificate.py" -v
python -m unittest discover -s tests -p "test_protected_certificate.py" -v
python -m unittest discover -s tests -p "test_attacks.py" -v
python -m unittest discover -s tests -p "test_verify_unlearning.py" -v

# Or full pytest suite when pytest is installed:
python -m pytest tests/ -q

# 2. Reproduce core validation suites from the paper
python scripts/run_cifar10_momentum_validation.py       # Table 6 (CIFAR-10 two-client)
python scripts/run_comprehensive_validation.py          # Table 7, DP Digits, 50-event linkage
python scripts/run_final_upgrades_validation.py         # ZKP/Merkle + Digits detector
python scripts/run_phase3_phase4.py                     # Table 13 adaptive evasion, API, 120-event RF
python scripts/run_professor_revisions_eval.py          # Tables 8, 11, 14 (N={5,10,20}, WBCD/Letter/Digits)
python scripts/plot_professor_revisions.py              # Figures 2, 3, 4
```

Key preserved outputs matching the paper:
- **Table 5 (15-cell CIFAR-10 matrix):** `logs/research_pipeline/full_matrix_20261105_1103/20261105T053547Z_66cec7af/{aggregated_summary.json, paired_tests_holm.json}`
- **Table 6 (CIFAR-10 two-client Momentum FE):** `logs/review_fixes/cifar10_momentum_validation.json`
- **Tables 7, 12, 13 (Digits matrix, 3-model MIA, canary detector & adaptive evasion):** `logs/review_fixes/{comprehensive_validation,final_upgrades_validation,phase3_phase4_validation,targeted_improvements_validation,verification_results}.json`
- **Tables 8, 11, 14 (Heterogeneous client scaling $N\in\{5,10,20\}$, crypto compute/comm cost, weight-leakage mitigations):** `logs/review_fixes/professor_revisions_validation.json`

---

## Scope, Security Boundaries, and Open Challenges

- **Certificate vs. model-layer boundary:** Keyed commitments and `v2.1`/`v2.2` hardening protect certificate-only, metadata-only, and auxiliary-registry adversaries, assuming secret salt/key custody (note: Event 1's historical legacy salt file remains on disk as a documented counterexample).
- **Privileged weight-space leakage:** Once an adversary obtains both $\theta$ and $\theta^{-i}$ alongside partitions $\{D_j\}$, accuracy-drop ranking identifies deleted clients (`1.00` Top-1 on CIFAR-10; `0.80` on Digits at $\sigma_{\mathrm{dp}}=0.0, C=1.0$). On UCI Letter (Dirichlet $\alpha=0.1$), scaling $N\in\{5,10,20\}$ improves DP-FedAvg ($\sigma_{\mathrm{dp}}=0.5$) utility (`9.93%` $\rightarrow$ `38.80%`) while Top-1 attack rates remain `0.60–0.80`; batched $k$-client deletion reduces attribution at $N=10$ (`0.80` $\rightarrow$ `0.20` exact-set) without eliminating weight-space leakage.
- **No hardware TEE implemented:** The restricted-interface `0.10` chance result uses a simulated closed interface (returning no model-dependent output) paired with software Ed25519 attestation; hardware TEEs (e.g., Intel SGX / AMD SEV), sensitivity-calibrated certified removal, and secure aggregation remain future work.
