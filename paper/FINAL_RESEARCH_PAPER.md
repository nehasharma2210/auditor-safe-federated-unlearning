# Auditor-Safe Evidence for Federated Unlearning: Privacy, Integrity, and Reference-Model Verification

**Manuscript status:** evidence-grounded research draft; not publication-ready.
**Authors:** to be completed by the project authors.

## Abstract

Federated learning aggregates locally computed model updates, but a deletion
request raises a separate question: what evidence can an auditor inspect
without receiving unnecessary client information? This work evaluates an
auditor-safe certificate design for federated unlearning. The protected
certificate omits raw verification metrics, replaces a small-domain client
hash with a keyed commitment, uses opaque event identifiers, and supports
detached Ed25519 signatures. Across ten recorded CIFAR-10 deletion events,
the artifact inventory contains 150 raw baseline metric values and 150
protected metric commitments, with no raw metric values in the protected
certificates. Ten of ten Event 1–10 candidate openings were verified,
including the legacy Event 1 salt file found on disk; no salt was regenerated.
The loss-threshold
membership-inference attack achieved mean accuracy 49.13% and mean ROC-AUC
0.4889; the privileged contribution-inference experiment achieved 100% Top-1
and Top-3 accuracy when the attacker had original/unlearned model access and
client partitions. HMAC snapshot checks detected 20 of 20 tested changes, and
41 existing Ed25519 signatures verified under the published public key.
The baseline certificate weakness is direct client-identity disclosure:
10 of 20 baseline files expose `forget_client_id`, in addition to the
enumerable client hash. The protected certificates suppress raw metrics and
use keyed commitments. A signed hash-chained registry with signed head
checkpoints is implemented and adversarially tested. These results do not prove
forgetting, differential privacy, zero knowledge, or resistance to all
certificate-composition attacks. An existing client-0 retraining checkpoint
was compared with its FedEraser model, but the absence of authenticated
provenance and multi-seed calibration leaves the reference predicate
`INCONCLUSIVE`.

## 1. Introduction

Federated learning permits model training from distributed client data without
centralizing raw examples [1]. It does not by itself establish that a client's
influence can be removed or that an auditor can validate a deletion request.
Machine-unlearning research studies how to remove the effect of training
examples or clients [2, 4], while membership-inference research shows that
model outputs can disclose training participation [3].

An unlearning certificate can create an additional disclosure channel. Raw
verification metrics may directly expose a target-client identifier or reveal
information when an observer collects multiple events. Cryptographic
authentication helps detect later edits, but authenticating a claim is not the
same as proving the claim true.

This study asks: **Can an auditor receive useful, tamper-evident evidence of a
federated deletion event while reducing the information exposed by an
individual certificate or a collection of certificates?**

## 2. Research questions and contributions

The study addresses:

- **RQ1:** How much direct information is present in baseline and protected
  certificates?
- **RQ2:** Do client and metric commitment openings match the available
  private evidence?
- **RQ3:** Do the evaluated membership and contribution attacks recover
  information under their stated access assumptions?
- **RQ4:** Which certificate fields remain independently recomputable after
  ablation?
- **RQ5:** What can a signature and a retraining reference establish, and
  what remains outside their guarantees?

Contributions implemented in the repository:

1. A measured comparison of baseline and protected certificate disclosure.
2. Keyed client commitments, metric commitments, and selective opening
   checks.
3. Full-certificate Ed25519 authentication with public-key verification and
   a signed hash-chain witness for newly indexed events.
4. A reference-consistency verifier with thresholds derived from repeated
   exact-retraining variability rather than hard-coded values.
5. Adversarial tests for certificate edits, openings, replay, key mismatch,
   and registry deletion/reordering.

No formal cryptographic proof of the complete system is claimed.

## 3. Background and related work

Federated averaging aggregates client updates over communication rounds [1].
Machine unlearning studies deletion procedures and their relationship to
retraining [2, 4]. Membership inference attacks test whether an example was
used to train a model [3]. Ed25519 is standardized as an EdDSA instantiation
in RFC 8032 [5].

The repository includes FedEraser-style approximate unlearning and exact
retraining code, but this paper does not claim that its implementation
reproduces a published baseline's full protocol or performance. The
reference-model comparison is treated as an empirical benchmark rather than a
proof of deletion.

## 4. Research gap

Existing model-level unlearning evidence and certificate disclosure are
different problems. A certificate may authenticate a metric without
independently recomputing it. Suppressing metrics can reduce direct disclosure
while also limiting an auditor's ability to recompute the outcome. Repeated
events may expose additional correlations through event metadata or stable
artifact hashes. This repository measures field exposure and selected attacks,
but does not establish a formal bound on cumulative leakage.

## 5. Problem formulation

Let client \(i\) hold private dataset \(D_i\), and let
\(\theta=A(\bigcup_iD_i;r)\) be the model trained by a federated algorithm
\(A\) under randomness \(r\). An unlearning procedure produces
\(\theta^{-i}\) after a deletion request. The retraining reference is
\(\theta_{\mathrm{ref}}^{-i}=A(\bigcup_{j\ne i}D_j;r_{\mathrm{ref}})\).

The auditor observes a certificate \(C_i\), a public verification key, and
only the evidence explicitly authorized for release. The objective is to
reduce leakage about client identity, client data, and model state while
retaining integrity and useful audit evidence. The system does not meet a
formal indistinguishability definition and does not claim differential
privacy.

The complete formalization and threat assumptions are in
[`docs/FORMAL_PROBLEM.md`](../docs/FORMAL_PROBLEM.md) and
[`docs/THREAT_MODEL.md`](../docs/THREAT_MODEL.md).

## 6. Threat model

The system has a federated server, clients, deletion requester, certificate
issuer, independent auditor, and adversary. We distinguish a curious
certificate-only auditor, malicious server, malicious client, certificate
collector, cross-event linker, colluding parties, model-access attacker, and
attacker with auxiliary information.

The contribution experiment in this paper is explicitly the privileged case:
it uses original and unlearned models and client partitions. It is not a
certificate-only attack. The membership experiment also requires model
outputs. The complete case-by-case capabilities and limitations are listed in
[`docs/THREAT_MODEL.md`](../docs/THREAT_MODEL.md).

### Threat-model diagram

```text
 private D_i, local updates
        │
        ▼
 ┌───────────────┐     deletion request      ┌─────────────────┐
 │ Federated     │ ─────────────────────────▶│ Certificate     │
 │ clients/server│                            │ issuer          │
 └───────────────┘                            └──────┬──────────┘
                                                     │ signed C_i
                               public key ───────────┤
                                                     ▼
                                            ┌─────────────────┐
                                            │ Independent     │
                                            │ auditor         │
                                            └────────┬────────┘
                                                     │
                          certificates + auxiliary information
                                                     ▼
                                            ┌─────────────────┐
                                            │ Collector /     │
                                            │ linkage attacker│
                                            └─────────────────┘
```

## 7. Proposed auditor-safe certificate architecture

The baseline certificate includes a plain client hash and raw numeric metrics.
Because client identifiers occupy a small domain, the plain hash is
enumerable. Additionally, 10 of the 20 baseline certificate files contain an
explicit `forget_client_id` metric, so the hash is not the only identity
disclosure. The protected certificate replaces the hash with an HMAC-SHA256
client commitment and publishes metric commitments instead of raw metrics. It
uses opaque event IDs and retains model/deletion hashes, sequence, timestamp,
method, and outcome; these retained fields may still be linkable.

```text
Client request ──▶ unlearning/evaluation ──▶ certificate
       │                    │                    │
       │                    ├─ reference evidence│
       │                    ├─ metrics ──commit──┤
       │                    └─ model hashes      │
       │                                         ▼
       │                              canonical complete payload
       │                                         │
       │                             Ed25519 signature
       │                                         │
       ▼                                         ▼
 private event registry                 public cert + signature
 salts / mapping / chain                 public verification key
```

### Certificate lifecycle

```text
REQUEST → TRAIN/UNLEARN → MEASURE → COMMIT → SIGN → PUBLISH
                                           │             │
                                           └── private   └── auditor checks:
                                               evidence      signature, freshness,
                                               and salts     optional opening/reference
```

## 8. Cryptographic construction

For a secret per-event salt \(r\), the client commitment is
\[
\operatorname{HMAC\mbox{-}SHA256}(r,\texttt{"client\_"}\|i).
\]
Metric commitments preserve the existing encoding
\[
\operatorname{SHA256}(\texttt{name:}\|\operatorname{format}_8(x)
\|\texttt{:}\|\operatorname{hex}(r)).
\]
The salt is not a public certificate field. It is stored as issuer material and
must not be published. These commitments are not zero-knowledge proofs or
differential privacy.

Ed25519 authenticates a domain-separated canonical JSON envelope containing
the whole certificate, signing-key identifier, and signing time. This covers
event ID, sequence, timestamp, client commitment, model version, method,
verification outcome, model/deletion hashes, and metric commitments. The
public-key verifier does not need the private key. Existing legacy signatures
cover raw certificate snapshots; newly generated signatures use canonical
JSON.

Each event-log record binds the event sequence, event ID, canonical
certificate SHA-256 digest, and previous entry hash. Ed25519 signs each
record. A separate signed checkpoint binds the entry count, first and last
sequence, current head hash, key identifier, and signing time. Verification can
also compare every record's digest and sequence to the supplied certificate
files. Tests reject deletion, modification, unsigned insertion, reordering,
certificate mismatch, and checkpoint tampering. The checkpoint detects tail
truncation while it is retained; an externally kept checkpoint is needed if
an attacker may delete both local files. The historical SQLite and public
registries were preserved and are not retroactively included in the new
chain. The generator will chain newly issued events only.

## 9. Independent verification procedure

The auditor-side comparison loads the unlearned and exact-retraining
checkpoints, evaluates both on the deterministic CIFAR-10 test split, and
computes the relative Frobenius distance over floating-point model state. For
test accuracies \(u\) and \(u_{\mathrm{ref}}\), the measured quantities are
\[
\Delta_u=|u-u_{\mathrm{ref}}|,
\qquad
\Delta_\theta=
\frac{\|\theta^{-i}-\theta_{\mathrm{ref}}^{-i}\|_F}
{\|\theta_{\mathrm{ref}}^{-i}\|_F}.
\]
Given calibrated thresholds, the predicate accepts only when
\(\Delta_u\leq\tau_u\) and \(\Delta_\theta\leq\tau_\theta\); without calibration
or trusted provenance it returns `INCONCLUSIVE`.
The comparison for Event 1 measured FedEraser test accuracy 0.6865, retraining
test accuracy 0.7051, absolute gap 0.0186, and relative state distance
0.30208. The candidate checkpoint hash matches the unlearned-model hash in
the Event 1 baseline certificate; the reference-model hash is not bound into
that certificate (`retrain_model_hash` is null). A run report states that
client 0 was excluded and records 10 rounds and 964.96 seconds, but that report
and checkpoint are not independently authenticated. No multi-seed reference
calibration is present, so the real-event verification result remains
`INCONCLUSIVE`; the measurements are descriptive, not a PASS or proof of
forgetting. No new training was launched. Even with calibration, a dishonest
issuer could fabricate measurements without a trusted independent evaluator.
No zero-knowledge proof or verifiable training computation is implemented.

## 10. Security analysis

The cryptographic code uses the established `cryptography` Ed25519
implementation. A valid signature detects changes after signing, under the
assumption that the private key is controlled and the public key is trusted.
An event signature does not prove that the claimed training or evaluation
occurred. Commitment opening proves consistency between disclosed values and
their commitments only. A complete opening also does not prove that the
original metrics were honestly computed.

The signed registry hash chain detects sequence gaps, altered records,
reordering, certificate mismatch, and unauthorized insertion. The signed
checkpoint detects suffix deletion while retained. The legacy SQLite registry
predates this witness and has no chain; no historical authenticity is claimed.
Removing both the new chain and its checkpoint still requires an externally
retained checkpoint to detect.

Formal definitions and caveats are in
[`docs/SECURITY_PROPERTIES.md`](../docs/SECURITY_PROPERTIES.md).

## 11. Experimental methodology

The configured pipeline uses CIFAR-10, 10 IID clients, seed 42, 10 FedAvg
rounds, 2 local epochs, batch size 64, learning rate 0.02, momentum 0.9, and
weight decay 0.0005. The existing paper draft and README also contain stale
5-round / 0.01 values; this manuscript follows `config/config.yaml`.

Results were checked against raw CSV and JSON files in `logs/`,
`results/`, and `research_finalization/`. Per-event MIA metrics are summarized
across the ten event rows; the resulting intervals describe variation across
events, not uncertainty across independent full-training seeds. The
contribution-inference run uses model and partition access. The composition
JSON output processes one event and cannot support an inference claim for
multiple-event collections.

## 12. Privacy attack evaluation

### 12.1 Membership inference

The available `membership_inference.csv` reports a loss-threshold attack with
10 event-level rows. The descriptive 95% \(t\)-intervals below are computed
over those rows; they are not full-pipeline seed intervals.

| Metric | Mean | Sample SD | 95% event-level \(t\)-interval |
|---|---:|---:|---:|
| Accuracy | 0.49128 | 0.00523 | [0.48754, 0.49502] |
| Precision | 0.49128 | 0.00523 | [0.48754, 0.49502] |
| Recall | 0.49128 | 0.00523 | [0.48754, 0.49502] |
| F1 | 0.49128 | 0.00523 | [0.48754, 0.49502] |
| ROC-AUC | 0.48892 | 0.00562 | [0.48491, 0.49294] |
| Attack advantage | 0.01744 | 0.01046 | [0.00996, 0.02493] |

This result is near chance for this attack and setup. It does not demonstrate
that a client was forgotten or that another attack would fail.

### 12.2 Contribution inference by threat model

| Threat model | Access used | Result | Interpretation |
|---|---|---:|---|
| Certificate-only | Certificate fields only | Not measured as a separate inference experiment | Ten baseline files explicitly include `forget_client_id`; exposure is not an attack score |
| Metadata-only | Event metadata and public auxiliary facts | Not measured | Requires a separately designed held-out linkage experiment |
| Model-access | Original/unlearned models and client partitions | 10 events; mean Top-1 1.00 and Top-3 1.00 | Strong privileged inference; do not generalize to certificate-only access |
| Privileged partition access | Models plus target/client partitions | Same 10-row experiment | The most powerful evaluated case, not a certificate privacy result |

The raw `contribution_model_access.csv` contains the 10 event-level outcomes.
The existing finalization JSON reports this experiment as unavailable; that
summary is inconsistent with the raw CSV and is not used here.

## 13. Certificate-composition analysis

The exposure inventory scales counts from the observed 15 numeric baseline
fields per event and 15 protected commitments per event. Ten of the 20
baseline certificate files also explicitly expose `forget_client_id`. This
direct client-identity disclosure, not just the enumerable hash, is the
demonstrated baseline weakness:

| Events | Baseline raw metric values | Protected raw metric values | Protected commitments |
|---:|---:|---:|---:|
| 1 | 15 | 0 | 15 |
| 2 | 30 | 0 | 30 |
| 3 | 45 | 0 | 45 |
| 5 | 75 | 0 | 75 |
| 10 | 150 | 0 | 150 |

This is a disclosure inventory, not measured identity recovery, linkage
accuracy, metric inference, or an auxiliary-information attack. The checked
`results/composition_result.json` reports one processed event. Event
timestamps, sequence values, model hashes, and other metadata can still
support linkage; no claim of composition resistance is made.

## 14. Unlearning effectiveness and utility

The repository contains FedEraser and retraining implementations, including
an existing client-0 exact-retraining checkpoint. The Event 1 comparison
measured test accuracy 0.6865 for FedEraser and 0.7051 for the reference, an
absolute held-out utility gap of 0.0186; the relative floating-state L2
distance was 0.30208. The reference report says that client 0 was excluded,
but the report/checkpoint are not authenticated and the historical certificate
does not bind the reference hash. Only one reference seed exists, so no
repeatability calibration is possible. The measured result is descriptive and
the independent predicate remains `INCONCLUSIVE`. No new full model run was
launched.

The membership result is not a substitute for forgetting evaluation.
Prediction changes, accuracy changes, and model distance are evidence
summaries, not proofs that the target contribution has been removed.

## 15. Ablation study

The raw ablation capability file contains 50 records: 50 retain model hashes
and an outcome structurally, while 20 retain enough published metrics and
thresholds to independently recompute the outcome. Structural sufficiency is
not independent recomputability. See
[`logs/auditor_privacy_final/ablation_verification_capability.csv`](../logs/auditor_privacy_final/ablation_verification_capability.csv).

## 16. Computational overhead

The repository contains no verified repeatable benchmark for certificate
generation, signature generation/verification, commitment operations,
registry growth, or event-count scaling. No timing numbers are reported.
The 41-signature verification count is functional evidence, not a performance
benchmark. Model training time and cryptographic overhead have not been
separated by a new benchmark.

## 17. Discussion

The evidence supports a narrow finding: protected certificates omit raw
metrics and use non-enumerable keyed client commitments while preserving
commitment-opening checks for all ten recorded events. Event 1's legacy salt
candidate was found on disk and matched its certificate, client commitment,
and all 15 metrics from the baseline certificate. Ten baseline certificate
files explicitly expose `forget_client_id`, in addition to an enumerable
client hash. Signatures, HMAC snapshots, and the new signed chain/checkpoint
implementation detect the tested forms of post-creation tampering. The
protected design still exposes hashes and event metadata, and commitment
salts require strong operational protection. The Event 1 candidate salt is
present in the historical protected-certificate directory; because it opens
all commitments, it is treated as exposed and must not be redistributed.

The model-access contribution attack achieved perfect event-level recovery in
the evaluated privileged setup. Certificate minimization does not defend
against an attacker holding the models and partitions. The contribution result
must not be presented as a certificate-only result.

## 18. Limitations

1. One configured CIFAR-10 / 10-IID-client setup; no verified independent
   multi-seed generalization study.
2. The event-level attack intervals are not independent full-training
   confidence intervals.
3. Event 1's legacy salt candidate is available and verified against all 15
   commitments and the baseline metrics. The historical commitment-opening
   CSV still marks it unavailable because the private SQLite registry has no
   sequence-1 row; that CSV was not rewritten. The accessible candidate is
   treated as exposed, so the protected hiding property does not apply to
   Event 1 against readers who can access that file.
4. Existing composition inference processes one event; larger-size values in
   the exposure table are counts, not attack success.
5. Contribution inference assumes privileged model and partition access.
6. Only one client-0 retraining reference is available; its run report is
   unauthenticated, its digest is not in the old certificate, and no
   multi-seed calibration exists. The reference predicate is therefore
   inconclusive.
7. No zero-knowledge proof or verifiable training computation is implemented.
8. Ed25519 and HMAC authenticate snapshots only from signing time; neither
   validates the truth of the issuer's initial claim.
9. A hash-chain suffix needs its signed checkpoint; deleting both local files
   requires an externally retained checkpoint to detect.
10. No repeatable performance benchmark, additional dataset, non-IID study, or
   independently verified alternate baseline is reported.
11. The complete project suite passed after installing CPU PyTorch
    (2.15.0) and torchvision (0.29.2). No new training run was launched because
    an existing checkpoint and historical outputs must be preserved; no new
    seed, non-IID, or additional-dataset results are claimed.

## 19. Conclusion

The protected certificate design reduces direct metric disclosure and
supports keyed commitment opening without publishing raw metrics in the
protected file; the Event 1 candidate salt now verifies all 15 openings.
Full-field signatures and a tested signed registry/checkpoint implementation
provide integrity mechanisms, subject to key custody and external anchoring.
The reported attacks and openings are limited to their recorded access
models. The client-0 retraining comparison is measured but not calibrated or
independently attested. No result here proves actual forgetting or formal
privacy.

## 20. References

1. H. B. McMahan, E. Moore, D. Ramage, S. Hampson, and B. A. y Arcas,
   “Communication-Efficient Learning of Deep Networks from Decentralized
   Data,” *Proceedings of the 20th International Conference on Artificial
   Intelligence and Statistics*, PMLR 54, pp. 1273–1282, 2017.
   [PMLR publication page](https://proceedings.mlr.press/v54/mcmahan17a.html).
2. Y. Cao and J. Yang, “Towards Making Systems Forget with Machine
   Unlearning,” *2015 IEEE Symposium on Security and Privacy*, pp. 463–480,
   2015. [DOI: 10.1109/SP.2015.35](https://doi.org/10.1109/SP.2015.35).
3. R. Shokri, M. Stronati, C. Song, and V. Shmatikov, “Membership Inference
   Attacks Against Machine Learning Models,” *2017 IEEE Symposium on Security
   and Privacy*, pp. 3–18, 2017.
   [DOI: 10.1109/SP.2017.41](https://doi.org/10.1109/SP.2017.41).
4. L. Bourtoule et al., “Machine Unlearning,” *2021 IEEE Symposium on
   Security and Privacy*, 2021.
   [DOI: 10.1109/SP40001.2021.00019](https://doi.org/10.1109/SP40001.2021.00019).
5. S. Josefsson and I. Liusvaara, “Edwards-Curve Digital Signature Algorithm
   (EdDSA),” RFC 8032, January 2017.
   [RFC 8032](https://www.rfc-editor.org/rfc/rfc8032).

The PMLR publication page and RFC 8032 text were checked directly; the DOI
links for the IEEE works resolve to the corresponding IEEE Xplore records.
Before submission, verify page ranges, author lists, and the precise
unlearning-baseline attribution against the publishers' final records.
