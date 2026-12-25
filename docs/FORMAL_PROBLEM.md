# Formal Problem Definition

## Federated learning and subset deletion

Let there be \(N\) clients (\(N \in \{5, 10, 20\}\)) with disjoint local datasets \(D_0, \ldots, D_{N-1}\), and let \(D = \bigcup_{i=0}^{N-1} D_i\). Federated Averaging (FedAvg) produces global model \(\theta = A(D; r)\). Given a deletion subset \(\mathcal{S} \subset \{0,\ldots,N-1\}\) (single client \(|\mathcal{S}|=1\) or batched deletion \(|\mathcal{S}|=k\)), an approximate unlearning procedure \(U\) computes
\[
\theta^{-\mathcal{S}} = U(\theta, \mathcal{S}, h; r'),
\]
where \(h\) denotes cached per-round client parameter deltas. The exact-retraining reference is
\[
\theta_{\mathrm{ref}}^{-\mathcal{S}} = A\!\left(\bigcup_{j \notin \mathcal{S}} D_j; r_{\mathrm{ref}}\right).
\]

## Certificate profiles and zero-knowledge policy compliance

Across the four implemented profiles (`1.0`, `2.0-protected`, `2.1-protected-hardened`, `2.2-protected-zkp`):
- **`2.0-protected`** commits client identity via \(\operatorname{HMAC\mbox{-}SHA256}(r, \texttt{"client\_"}\|i)\) and each metric via \(\operatorname{SHA256}(m\|\texttt{":"}\|\mathrm{fmt}(x)\|\texttt{":"}\|\mathrm{hex}(r))\) under a 32-byte per-event salt \(r\), with an opaque 128-bit `event_id` and Ed25519 signature.
- **`2.1-protected-hardened`** rounds timestamps to UTC dates (`YYYY-MM-DD`), removes `event_sequence` and client metric commitments, and replaces cleartext artifact digests with \(\operatorname{HMAC\mbox{-}SHA256}(r, \texttt{"artifact\_"}\|\text{name}\|\texttt{":"}\|\text{digest})\).
- **`2.2-protected-zkp`** embeds NIST P-256 Pedersen commitments \(C_m = v_m G + r_m H\) over \(10^4\)-quantized metrics (`unlearned_global_accuracy`, `accuracy_drop` shifted by \(+10^4\), and `relative_l2_distance`) signed by an attested evaluator key \((sk_{\mathrm{eval}}, pk_{\mathrm{eval}})\), plus 16-bit CDS94 Schnorr OR-proofs via domain-separated Fiat-Shamir challenges certifying nonnegative threshold slacks \(\Delta \in [0, 65{,}535]\).

## Reference-consistency predicate

For held-out evaluation set \(D_{\mathrm{eval}}\), define the utility gap and relative Frobenius distance:
\[
\Delta_u = \left|\operatorname{Acc}(\theta^{-\mathcal{S}}; D_{\mathrm{eval}}) - \operatorname{Acc}(\theta_{\mathrm{ref}}^{-\mathcal{S}}; D_{\mathrm{eval}})\right|, \qquad
\Delta_\theta = \frac{\|\theta^{-\mathcal{S}} - \theta_{\mathrm{ref}}^{-\mathcal{S}}\|_F}{\|\theta_{\mathrm{ref}}^{-\mathcal{S}}\|_F}.
\]
Thresholds \((\tau_u, \tau_\theta)\) are calibrated from at least five independent retraining seeds at the empirical 95th percentile (`calibrate_reference_thresholds`). The verifier returns `VERIFIED` iff valid evaluator attestation and calibrated thresholds hold and \(\Delta_u \le \tau_u \land \Delta_\theta \le \tau_\theta\); otherwise it returns `INCONCLUSIVE` (missing provenance/calibration) or `REJECTED` (invalid signature or exceeded bounds).

## Empirical multi-signal forgetting check

To avoid conflating class-prior skew with memorization, `compare_mia_across_models` draws non-members 1:1 per class across original \(\theta\), unlearned \(\theta^{-\mathcal{S}}\), and never-seen \(\theta_{\mathrm{ref}}^{-\mathcal{S}}\), reporting accuracy, ROC-AUC, and direction-aware AUC \(\max(\mathrm{AUC}, 1-\mathrm{AUC})\). `compute_combined_forgetting_verdict` combines 1:1 MIA gap, public (`bottom_right`) and held-out randomized (`top_left`) canary attack success rates, forget-set softmax Jensen-Shannon divergence (JSD), and utility/\(L_2\) distance against frozen inter-retrain thresholds.

## Composition and weight-space objectives

Cross-certificate composition is scored by balanced accuracy (five-fold Logistic Regression and Random Forest on sequential records) and one-to-one assignment accuracy across \(k\). Privileged weight-space leakage is measured by Top-1 and Top-3 accuracy (plus exact-set match for \(k > 1\) batches) of ranking per-client accuracy drops \(\operatorname{Acc}(\theta; D_j) - \operatorname{Acc}(\theta^{-\mathcal{S}}; D_j)\) across \(j \in \{0,\ldots,N-1\}\).
