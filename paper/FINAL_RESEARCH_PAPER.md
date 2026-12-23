# Auditor-Safe Federated Unlearning: Privacy-Preserving Certificates, Metadata Hardening, and Reference Controls

**Authors:** Akshaya Kamuni, Rachana Bonigala, Neha Sharma, Arti Jangid, Dr. Tanmoy Hazra  
**Affiliation:** Department of Artificial Intelligence, Sardar Vallabhbhai National Institute of Technology, Surat, India

## Abstract

External auditing of federated unlearning faces a dual challenge: receipts must verify client removal without leaking participant identities, and unlearning updates must remain accurate across heterogeneous cohorts. This work addresses two focused objectives: **privacy-preserving auditability** and **effective federated unlearning**. For privacy-preserving auditability, we combine keyed HMAC-SHA256 commitments, metadata hardening (`v2.1`), and software-attested NIST P-256 Pedersen/Fiat-Shamir threshold proofs (`v2.2`) backed by an incremental Merkle registry. Across real and sequential corpora, these controls cut client identity recovery from 100% to 10.1% chance, reduce Random Forest cross-certificate linkage from 99.92% to 50.46% (0.505 AUC at *k* = 120), and verify policy bounds in 578.6 ms using 21.8 KB per deletion (0.25% of a CIFAR-10 update, 1.38 s end-to-end over 1 Mbps links). For effective federated unlearning, a BatchNorm-safe, server-momentum FedEraser variant (*I* = 1, β = 0.3) paired with multi-signal behavioral verification (1:1 MIA, held-out canary probes, and forget-set JSD) eliminates NaN collapse across all 10 CIFAR-10 two-client runs and 78 multi-client runs (*N* ∈ {5, 10, 20}) over CIFAR-10, UCI Digits, UCI Letter, and WBCD clinical data with up to 2.03× speedup, while flagging gradient-ascent and probe-aware evasions. Finally, we evaluate cohort scaling and batched deletions against privileged attackers holding model weights and outline mitigations for future deployment.

**Keywords:** federated unlearning; audit certificates; keyed commitments; metadata linkage; resource-constrained FL; FedEraser; weight-space leakage.

## 1. Introduction

Suppose *N* organizations train a shared classifier via FedAvg without centralizing local data. When a participant withdraws and requests erasure, federated unlearning attempts to remove its influence from the global model, and external auditors ask for evidence that unlearning actually ran. However, publishing raw verification metrics or unkeyed client hashes exposes the withdrawing client, and collecting multiple receipts over time enables cross-certificate correlation (*certificate composition*). In resource-constrained federated environments, audit cryptography must also remain lightweight, and unlearning must scale across varying cohort sizes and heterogeneous non-IID datasets.

This study jointly addresses **privacy-preserving auditability** and **effective federated unlearning** across four datasets (CIFAR-10, UCI Digits, UCI Letter, and Wisconsin Breast Cancer Diagnostic) and three client counts (*N* ∈ {5, 10, 20}), without claiming formal mathematical proofs of complete forgetting.

## 2. Threat Model and Certificate Profiles

We separate four adversary tiers: (1) **Certificate-only** (published JSON only), (2) **Metadata-only** (sequence counters, timestamps, method strings, artifact digests), (3) **Auxiliary registry** (protected certificates plus a partial sequence-to-client map), and (4) **Privileged model** (original θ, unlearned θ⁻ˢ, and all client partitions {*D*ⱼ}).

| Field | Baseline (`1.0`) | Protected (`2.0`) | Hardened (`2.1` / `2.2`) |
|---|---|---|---|
| Client ID | Raw + SHA-256 | HMAC-SHA256 commit | HMAC-SHA256 commit |
| Metrics (15) | Raw floats | 15 salted hashes | 14 salted hashes + ZKP (`v2.2`) |
| Event ID / Seq | Hash / Seq | Opaque / Seq | Opaque / Omitted |
| Model / Req hashes | Cleartext | Cleartext | HMAC-SHA256 commits |
| Timestamp | Exact UTC | Exact UTC | UTC day bucket |
| Authentication | HMAC sidecar | Ed25519 JSON | Ed25519 + P-256 ZKP (`v2.2`) |

Under `2.2-protected-zkp`, an Ed25519-attested evaluator commits to quantized metrics (`10^4` basis points) on NIST P-256 using Pedersen commitments and 16-bit CDS94 Schnorr OR-proofs via domain-separated Fiat-Shamir challenges, certifying accuracy, accuracy drop, and relative *L*₂ bounds without revealing raw values.

## 3. FedEraser Repair and Multi-Signal Forgetting Detector

Legacy FedEraser failed under multi-client and non-IID deletion due to two bugs in `unlearning/federaser.py`: (1) rescaling BatchNorm running variance deltas by *N*/(*N* − *k*) drove negative variances and `NaN` logits, and (2) unnormalized cosine attenuation shrank updates toward *w*₀. We exclude BatchNorm buffers from cosine flattening, clamp `running_var ≥ 1e-5` with a single-sample-safe `no_grad` refresh pass (`training/local_train.py` and `unlearning/federaser.py`), renormalize remaining client weights, calibrate every round (*I* = 1, step ratio ≤ 1.5), and apply server Polyak momentum (β = 0.3).

For behavioral auditing, `compare_mia_across_models` pairs forget-set members 1:1 per class with held-out non-members across original, unlearned, and retrained models, combined with public (`bottom_right`) and held-out randomized (`top_left`) canary probes plus forget-set Jensen-Shannon divergence (JSD).

## 4. Client-Count Scaling and Heterogeneous Datasets

We evaluated `TabularMLP` (`models/cnn.py`), `CIFAR10CNN`, and `SmallResNet` across *N* ∈ {5, 10, 20} under IID and Dirichlet α = 0.1 partitions (`scripts/run_professor_revisions_eval.py`, `logs/review_fixes/professor_revisions_validation.json`).

| Dataset (Model) | Split / *N* | Original | Retrain (*N*−1) | Legacy (NaNs) | Momentum FE | Rel. *L*₂ | Speedup (Time) |
|---|---|---|---|---|---|---|---|
| WBCD Clinical (`TabularMLP`) | IID, *N*=5 | 97.72% | 97.89% | 84.04% (1/5) | 97.02% (0/5) | 0.036 | 1.60× (0.77 s) |
| WBCD Clinical (`TabularMLP`) | IID, *N*=10 | 97.72% | 97.37% | 96.67% (0/5) | 96.14% (0/5) | 0.018 | 1.49× (1.04 s) |
| WBCD Clinical (`TabularMLP`) | IID, *N*=20 | 96.32% | 96.84% | 96.84% (0/5) | 95.96% (0/5) | 0.013 | 1.46× (1.60 s) |
| WBCD Clinical (`TabularMLP`) | Dir 0.1, *N*=5 | 68.25% | 65.26% | 48.95% (3/5) | 66.14% (0/5) | 0.210 | 1.57× (0.76 s) |
| WBCD Clinical (`TabularMLP`) | Dir 0.1, *N*=10 | 81.93% | 83.51% | 54.74% (3/5) | 71.75% (0/5) | 0.065 | 1.49× (1.14 s) |
| WBCD Clinical (`TabularMLP`) | Dir 0.1, *N*=20 | 79.30% | 80.00% | 74.91% (1/5) | 78.25% (0/5) | 0.090 | 1.43× (1.66 s) |
| UCI Letter (`TabularMLP`) | IID, *N*=5 | 93.37% | 93.17% | 89.54% (0/5) | 89.25% (0/5) | 0.214 | 2.03× (3.84 s) |
| UCI Letter (`TabularMLP`) | IID, *N*=10 | 90.22% | 90.27% | 88.63% (0/5) | 84.39% (0/5) | 0.159 | 1.77× (4.79 s) |
| UCI Letter (`TabularMLP`) | IID, *N*=20 | 84.04% | 84.06% | 83.45% (0/5) | 76.17% (0/5) | 0.132 | 1.72× (5.94 s) |
| UCI Letter (`TabularMLP`) | Dir 0.1, *N*=5 | 77.70% | 71.74% | 15.02% (4/5) | 61.99% (0/5) | 0.176 | 1.85× (3.75 s) |
| UCI Letter (`TabularMLP`) | Dir 0.1, *N*=10 | 76.37% | 74.27% | 30.67% (3/5) | 66.35% (0/5) | 0.156 | 1.87× (4.65 s) |
| UCI Letter (`TabularMLP`) | Dir 0.1, *N*=20 | 72.29% | 71.60% | 61.22% (0/5) | 63.31% (0/5) | 0.089 | 1.83× (6.58 s) |
| UCI Digits (`CIFAR10CNN`) | IID, *N*=5 | 97.69% | 97.41% | 93.61% (0/3) | 92.04% (0/3) | 0.052 | 1.73× (18.9 s) |
| UCI Digits (`CIFAR10CNN`) | IID, *N*=10 | 94.07% | 94.91% | 93.98% (0/3) | 87.13% (0/3) | 0.043 | 1.68× (23.2 s) |
| UCI Digits (`CIFAR10CNN`) | IID, *N*=20 | 87.59% | 88.80% | 86.30% (0/3) | 84.91% (0/3) | 0.042 | 1.39× (30.7 s) |
| UCI Digits (`CIFAR10CNN`) | Dir 0.1, *N*=5 | 75.28% | 66.76% | 10.00% (3/3) | 70.19% (0/3) | 0.179 | 1.73× (19.7 s) |
| UCI Digits (`CIFAR10CNN`) | Dir 0.1, *N*=10 | 65.93% | 58.33% | 55.93% (0/3) | 64.35% (0/3) | 0.105 | 1.73× (22.3 s) |
| UCI Digits (`CIFAR10CNN`) | Dir 0.1, *N*=20 | 61.85% | 53.06% | 50.28% (0/3) | 67.59% (0/3) | 0.045 | 1.53× (21.3 s) |

Momentum FedEraser eliminates `NaN` collapse across all 78 scaling cells (0/78 vs. 18/78 legacy crashes) and all 10 two-client CIFAR-10 runs (59.17% IID vs. 59.67% retrain; 40.34% Dir. 0.1 vs. 36.45% retrain), with relative *L*₂ distance decreasing monotonically as *N* grows.

## 5. Cryptographic Compute and Communication Cost in Constrained FL

Edge clients execute **zero** ZKP or commitment generation during training. Across 20 benchmark trials:

| Profile / Operation | Gen / Verify (ms) | Payload (Bytes) | NB-IoT (100 kbps) | Edge 3G (1 Mbps) | Wi-Fi / 4G (10 Mbps) |
|---|---|---|---|---|---|
| `v1.0` Baseline | 9.12 / — | 1,208 | 205.8 ms | 68.8 ms | 30.1 ms |
| `v2.0` Protected | 7.03 / 0.29 | 2,382 | 297.9 ms | 76.4 ms | 29.2 ms |
| `v2.1` Hardened | 6.91 / 0.24 | 2,382 | 297.7 ms | 76.2 ms | 29.1 ms |
| `v2.2` Auth. ZKP | 577.2 / 578.6 | 21,814 | 3,001 ms | 1,380 ms | 1,193 ms |
| Merkle Proof (1k) | 1.62 / 0.018 | 947 | 177.4 ms | 59.2 ms | 22.4 ms |

The complete `v2.2` ZKP bundle (21,814 B) is 0.25% of a single `CIFAR10CNN` checkpoint (8.74 MB) and is transmitted once per deletion event, while incremental Merkle-backed registry appends average 23.5 ms (1,000 appends in 13.96 s vs. 857.1 s naive full revalidation).

## 6. Privileged Weight-Space Leakage, Mitigations, and Future Work

When an adversary holds both raw models (θ, θ⁻ⁱ) and client partitions {*D*ⱼ}, accuracy-drop ranking identifies the deleted client in 10/10 CIFAR-10 events (Top-1 = 1.00) and 0.80 Top-1 on Digits (*N* = 10, Dir. 0.1, *C* = 1.0, σ_dp = 0.0). Relative to raw-weight access, replacing raw weights with a prediction API on Digits yields 0.40 Top-1 across *Q* ∈ {10..140} queries, while a simulated closed interface exporting only `v2.2` ZKP bounds holds identification at 0.10 by construction.

On UCI Letter (Dir. α = 0.1), the two evaluated mitigation protocols differ in training clipping and unlearning method: (1) **DP-FedAvg (*C* = 1.0 clipped exact retrain)** scales cohort size *N* from 5 → 10 → 20 and improves σ_dp = 0.5 accuracy from 9.93% → 25.08% → 38.80% (clean σ_dp = 0.0 accuracy is 51.84%, 53.63%, 52.60% due to clipping), yet Top-1 identification remains 0.60–0.80; (2) **batched *k*-client unlearning (unclipped Momentum FedEraser)** achieves 65.85% (*N* = 10) and 62.90% (*N* = 20) at *k* = 1, reduces exact-set identification at *N* = 10 from 0.80 (*k* = 1) to 0.20 (*k* = 2, 3) and client-0 Top-1 attribution from 0.80 → 0.40 → 0.20, and drops Top-1 to 0.00 at *N* = 20 because Momentum FedEraser's approximation residual across 20 remaining clients masks the single-client drop.

Privileged weight access remains an open challenge—attacks still succeed at practical utility. Future work to address weight-space leakage includes: (1) hardware-attested Trusted Execution Environments (Intel SGX / AMD SEV) releasing only `v2.2` ZKP attestations without raw weight exposure, (2) sensitivity-calibrated certified removal perturbations bounded by step divergence rather than full-training DP noise, (3) secure aggregation with masked-sum replay and split/encrypted inference, and (4) scaling dual-canary adaptive verification to CIFAR-10 and *N* ≥ 100 cohorts.
