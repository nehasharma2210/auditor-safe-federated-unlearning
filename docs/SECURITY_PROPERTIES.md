# Security Properties and Limitations

| Property | Mechanism and intended guarantee | Observed scope and limitations |
|---|---|---|
| Confidentiality / minimization | `v2.0` omits raw floats and replaces client hashes with keyed HMAC-SHA256; `v2.1` rounds timestamps to UTC days, omits `event_sequence`, and replaces artifact hashes with keyed HMAC commitments | Does not guarantee differential privacy; Event 1's historical legacy salt file remains on disk and opens Event 1 commitments. Privacy holds only for certificate-only, metadata-only, auxiliary-registry, and closed-interface tiers. |
| Metadata unlinkability (`v2.1`) | Coarsened `timestamp_bucket` (`YYYY-MM-DD`), omitted `event_sequence`, keyed `artifact_commitments` | Reduces rule-based cross-format linkage (`1.000` $\rightarrow$ `0.103` at $k=10$) and 120-event Random Forest linkage (`99.92%` $\rightarrow$ `50.46%`, `0.505` AUC); assumes other side channels outside tested fields are absent. |
| Threshold privacy (`v2.2` ZKP) | NIST P-256 Pedersen commitments ($C = vG + rH$) + 16-bit CDS94 Schnorr OR-proofs compiled with domain-separated SHA-256 Fiat-Shamir challenges bound to `event_id` and evaluator signature | Proves policy bounds over quantized slacks in $[0, 65{,}535]$ ($10^{-4}$ basis points) in `577.2 ms` / `578.6 ms` (`21,814 B`), rejecting `10/10` hash-swap, untrusted-key, and policy violations. Trusts software evaluator key $pk_{\mathrm{eval}}$; no hardware TEE. |
| Integrity & authenticity | Ed25519 over canonical JSON (`v2.0`, `v2.1`, `v2.2`) and append-only registry entries | Authenticates bytes from signing time under trusted key custody; does not prevent a compromised server/evaluator from signing fabricated metrics. |
| Registry & Merkle checkpoints | Ed25519-signed hash chain + signed head checkpoint with binary SHA-256 Merkle root (`incremental=True` for $O(1)$ appends) | Cuts 1,000 sequential appends from `857.1 s` to `13.96 s`; `947 B` Merkle inclusion proofs verify in `0.018 ms` ($10$ steps). Single-issuer chain without external witnesses/gossip; requires external checkpoint copy against rollback. |
| Empirical forgetting & detector | `BatchNorm`-safe server-momentum FedEraser + 5-seed calibrated reference verifier (`VERIFIED` / `INCONCLUSIVE`) + `1:1` 3-model MIA + public/held-out canary probes + forget-set JSD | Rejects `5/5` gradient-ascent and `3/3` out-of-sample probe-aware attacks on UCI Digits Dir. $\alpha=0.1$; passes `5/5` Momentum FedEraser (`VERIFIED` on Digits CNN Dir. $\alpha=0.1$). Small blends ($\alpha \le 0.30$) evade frozen thresholds; no formal proof of forgetting. |
| Weight-space privacy | Cohort-scaled `DP-FedAvg` ($N\in\{5,10,20\}$), batched $k$-client deletion ($k\in\{1,2,3\}$), restricted prediction APIs, simulated closed `v2.2` interface | Raw weights leak deleted clients (`1.00` CIFAR-10; `0.80` Digits). Larger $N$ rescues DP utility (`9.93%` $\rightarrow$ `38.80%` at $\sigma_{\mathrm{dp}}=0.5$) while leaving `0.60–0.80` Top-1 leakage. Batched deletion cuts $N=10$ exact-set recovery (`0.80` $\rightarrow$ `0.20`). Closed ZKP interface holds `0.10` chance by construction. |

## Key separation and custody

- Ed25519 issuer signing keys, evaluator attestation keys (`sk_eval`), and per-event 256-bit HMAC salts are separated.
- Private keys and salts reside only under ignored private directories; public keys are distributed out-of-band.
- Signing supports both `2.0-protected` and hardened `2.1-protected-hardened` / `2.2-protected-zkp` certificate schemas (`certificates/authentication.py`).

## Multi-signal detector and calibration scope

- `certificates/independent_verifier.py` returns `VERIFIED` only when valid evaluator attestation and 5-seed calibrated thresholds $(\tau_u, \tau_\theta)$ are supplied; otherwise it returns `INCONCLUSIVE`.
- On UCI Digits Dirichlet $\alpha=0.1$, 5-seed calibrated verification returns `VERIFIED` for Momentum FedEraser (`Delta_u = 0.0806 <= 0.3028`, `Delta_theta = 0.1105 <= 1.2168`). Because retraining variance under Dirichlet $\alpha=0.1$ is wide, `VERIFIED` denotes consistency within observed retraining variation rather than formal removal.
