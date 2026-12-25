# Threat Model

## System participants

| Participant | Role | Data or authority held |
|---|---|---|
| Federated server | Orchestrates rounds, aggregates updates, and processes single or batched ($k$-client) deletion requests | Global model, per-round delta history, event state |
| Federated clients ($N \in \{5,10,20\}$) | Train locally and contribute updates | Private local dataset $D_i$ and local training state |
| Unlearning requester(s) | Identifies client contribution(s) $\mathcal{S}$ for removal | Authority to request deletion |
| Certificate issuer | Produces `v1.0`/`v2.0`/`v2.1`/`v2.2` certificates and Ed25519 attestations | Signing key, commitment salts, authorized measurements |
| Independent auditor | Checks Ed25519 signatures, Merkle inclusion, and `v2.2` ZKP threshold bounds | Public signing/evaluator keys, certificate, and authorized evidence |
| Potential adversary | Collects, correlates, or inspects artifacts across four strictly separated tiers | Determined by the adversary tier below |

## Protected assets

1. Client identity and the mapping between a client and its deletion event.
2. Client training examples, labels, and partitions $\{D_j\}$.
3. Per-round gradients, parameter updates, and historical delta caches.
4. Verification metrics (`unlearned_global_accuracy`, `accuracy_drop`, `relative_l2_distance`, etc.).
5. Model weights $(\theta, \theta^{-\mathcal{S}})$ and certificate metadata that enable inference or linkage.
6. Ed25519 private signing/evaluator keys, HMAC keys, and 256-bit per-event commitment salts.

## Evaluated adversary tiers (Table 3 of Paper)

| Level | Information available to adversary | Capabilities, goal, and observed outcome |
|---|---|---|
| **Certificate-only** | Published JSON files only; no salt, signing key, weights, or $D_j$ | Enumerates `10/10` stripped `v1.0` baselines via SHA-256 and unique 14-metric vectors; recovers `0/10` from keyed `v2.0`/`v2.1` commitments (`0.101` chance at $k=10$). |
| **Metadata-only** | Sequence counter, timestamp, method string, and artifact hashes | Links `v2.0` records to baselines at `1.000` ($k \ge 2$) and links 120 sequential `v2.0` records via Random Forest at `99.92%` (`1.000` AUC). `v2.1`/`v2.2` hardening drops linkage to `0.103` ($k=10$) and `50.46%` (`0.505` AUC at $k=120$). |
| **Auxiliary registry** | Protected certificates plus a partial legacy sequence-to-client map | Resolves events covered by the leaked mapping (`0.186` at $k=10$ for 1 leaked entry) without generalizing to unmapped events. |
| **Privileged model** | Original $\theta$, unlearned $\theta^{-\mathcal{S}}$, and all client partitions $\{D_j\}$ | Accuracy-drop ranking identifies deleted clients (`1.00` Top-1 on CIFAR-10; `0.80` on Digits Dir. $\alpha=0.1$ at $C=1.0, \sigma_{\mathrm{dp}}=0.0$). Prediction APIs yield `0.40` Top-1 on Digits; a simulated closed `v2.2` ZKP interface holds `0.10` chance by construction. |

## Trust assumptions and out-of-scope claims

- **Key and salt custody:** Ed25519 signing keys and 256-bit per-event salts stay secret off-disk (Event 1's preserved legacy salt file is a documented counterexample).
- **Software-key evaluator attestation (`v2.2`):** NIST P-256 Pedersen + 16-bit CDS94 range proofs certify that signed commitments satisfy public bounds over quantized slacks in $[0, 65{,}535]$, assuming an honest evaluator holding $sk_{\mathrm{eval}}$. No hardware TEE (Intel SGX / AMD SEV) is implemented.
- **Weight-space leakage boundary:** Neither certificate hardening nor practical `DP-FedAvg` prevents privileged attackers with raw weights from identifying deleted clients (`0.60–0.80` Top-1 on UCI Letter Dir. $\alpha=0.1$ even as $N$ scales to $20$); hardware TEEs, sensitivity-calibrated certified removal, and secure aggregation remain future work.
- **No formal proof of forgetting:** Behavioral detectors (`1:1` MIA, public + held-out randomized canary probes, forget-set JSD) provide empirical consistency checks relative to retraining variance, not formal mathematical deletion proofs (small blends $\alpha \le 0.30$ evade frozen canary thresholds).
