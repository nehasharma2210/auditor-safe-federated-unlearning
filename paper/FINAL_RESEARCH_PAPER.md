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
All 10 baseline certificate payloads expose `forget_client_id`, in addition
to the enumerable client hash; the directory contains 10 corresponding HMAC
sidecars, which are not certificates. A new public-certificate experiment
used 1,000 resampling repetitions at each \(k\in\{1,2,3,5,10\}\). Baseline
identity recovery was 100% already at \(k=1\); protected-certificate-only
recovery averaged 10.11% at \(k=10\), consistent with the 10% random-guess
baseline. Public event metadata linked baseline/protected representations
perfectly for \(k\ge2\), but this is cross-format event matching, not
same-client linkage across repeated events. The protected certificates
suppress raw metrics and use keyed commitments. A signed hash-chained registry
with signed head checkpoints is implemented and adversarially tested. These
results do not prove forgetting, differential privacy, zero knowledge, or
resistance to all certificate-composition attacks. A separate low-data pilot
produced 100 signed protected certificates across ten independent model
seeds and ten fixed clients; all recorded a `FAIL` outcome. Uniform identity
guessing scored 8.8% (88/1,000; 10% random chance), and commitment- and
original-model-hash-equality rules had 0.50 balanced accuracy for
\(k=2,3,5,10\). One full-configuration IID seed-42 cell measured test
accuracy 0.691 for the original model, 0.1995 for FedEraser, and 0.702 for
exact retraining. This single uncalibrated comparison is not proof of
forgetting; the reference predicate remains `INCONCLUSIVE` without
multi-seed calibration and authenticated provenance.

**Keywords:** federated learning; machine unlearning; audit certificates;
cryptographic commitments; Ed25519; event logs; privacy leakage.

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
4. A reference-consistency predicate that accepts caller-supplied,
   multi-seed calibration and remains `INCONCLUSIVE` when provenance or
   calibration is missing. A new single-seed comparison is descriptive only;
   calibration was not run.
5. A low-data repeated-client pilot with 100 signed protected certificates,
   matched same-client/different-client linkage trials, and explicit
   certificate-only scope.
6. Adversarial tests for certificate edits, openings, replay, key mismatch,
   and registry deletion/reordering.

No formal cryptographic proof of the complete system is claimed.

## 3. Background and related work

Federated averaging aggregates client updates over communication rounds [1].
Machine unlearning studies deletion procedures and their relationship to
retraining [2, 4]. Membership inference attacks test whether an example was
used to train a model [3]. Certificate Transparency describes auditable
append-only logs using Merkle trees and signed tree heads [6]. This
implementation instead uses a linear hash chain with signed records and a
signed checkpoint; it does not implement Merkle inclusion or consistency
proofs, public witnesses, or a network transparency service. Ed25519 is
standardized as an EdDSA instantiation in RFC 8032 [5].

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
enumerable. All 10 actual baseline certificate JSON payloads contain an
explicit `forget_client_id` metric; the directory also contains 10 HMAC
sidecars, which are not certificates. The protected certificate replaces the hash with an HMAC-SHA256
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
The evaluator can sign the canonical evidence containing model hashes,
reference metadata, and measured values with a separate Ed25519 key. The
auditor checks that attestation with a trusted evaluator public key. The
decision is `VERIFIED` only when the attestation is valid, calibration exists,
and \(\Delta_u\leq\tau_u\) and \(\Delta_\theta\leq\tau_\theta\);
invalid evidence is `REJECTED`, while absent provenance or calibration is
`INCONCLUSIVE`. The signature binds submitted evidence but does not prove that
the evaluator actually performed the claimed training.
The comparison for Event 1 measured FedEraser test accuracy 0.6865, retraining
test accuracy 0.7051, absolute gap 0.0186, and relative state distance
0.30208. The candidate checkpoint hash matches the unlearned-model hash in
the Event 1 baseline certificate; the reference-model hash is not bound into
that certificate (`retrain_model_hash` is null). A run report states that
client 0 was excluded and records 10 rounds and 964.96 seconds, but that report
and checkpoint are not independently authenticated. No multi-seed reference
calibration is present, so the real-event verification result remains
`INCONCLUSIVE`; the measurements are descriptive, not a verification or proof
of forgetting. A new full-configuration IID run at seed 42 compared the
original, FedEraser, and exact-retraining models for client 0. Their global
test accuracies were 0.691, 0.1995, and 0.702, respectively; the
FedEraser/retraining accuracy gap was 0.5025 and their relative
floating-state L2 distance was 1.17425. This single run has no calibrated
thresholds or independently authenticated training attestation, so the
predicate remains `INCONCLUSIVE`; the large discrepancy is descriptive, not
proof that the client was forgotten. The signature and calibration APIs are
implemented, but no authenticated calibration dataset or multi-seed reference
runs were produced. Even with calibration, a dishonest evaluator could
fabricate measurements unless the evaluator key and provenance are
independently trusted.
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
weight decay 0.0005, as specified by `config/config.yaml`.

Results were checked against raw CSV and JSON files in `logs/`,
`results/`, and `research_finalization/`. Per-event MIA metrics are summarized
across the ten event rows; the resulting intervals describe variation across
events, not uncertainty across independent full-training seeds. The
contribution-inference run uses model and partition access. A separate public
certificate experiment samples the ten paired certificate records at
\(k=1,2,3,5,10\), with 1,000 repeated event-subset/guess draws per size.
Those empirical intervals describe resampling variability over the fixed
corpus, not independent training runs. The older `results/composition_result.json`
is a one-event model-access result and is not used as the new certificate-only
composition measurement.

For runtime calibration, one complete IID seed-42 cell used the configured
10 clients, 10 rounds, 2 local epochs, batch size 64, and the full CIFAR-10
training and test data. FedAvg, FedEraser, exact retraining, and evaluation
took 4,465.70 seconds (74.43 minutes) in total. The configured 15-cell matrix
would take about 18.6 hours if every cell matched this single IID measurement;
this is a linear planning estimate, not a measured full-study runtime. A new
15-cell run using seeds 42–46 across IID and Dirichlet alpha 0.5/0.1 was
started after this historical result. At the latest recorded status, the first
cell was running and no completed-cell results were available; therefore no
new matrix results are included here.

The original pipeline implementation constructed a model before applying the
cell seed. The recorded full-config cell therefore has a seed-controlled
partition/configuration but not a verified seed-controlled initial model.
This implementation issue was corrected after that run; its historical
artifacts and metrics were not regenerated. Consequently, the original,
FedEraser, and retraining measurements are not a controlled same-initial-
weights comparison, and the large observed gap cannot be attributed to a
specific cause without a fresh, correctly seeded run.

After those experiments, the runner was corrected to seed before model
construction. New training checkpoints save and restore Python, NumPy, and
PyTorch CPU RNG states, use restricted `weights_only=True` checkpoint loading
with a narrow legacy NumPy allowlist, and are atomically replaced. Resume
validates the dataset archive SHA-256 recorded in the run manifest. The
current runner is CPU-only; CUDA training and CUDA RNG-state recovery are not
implemented. These engineering changes were regression-tested and a separate low-data
repeated-client pilot was rerun with the corrected seeding path. The historical
full-config FedAvg/FedEraser/retraining results were not regenerated, and the
new pilot is not a replacement controlled full-config comparison.

The FedEraser calibration-factor lower bound is regime-specific in the current
implementation: 0.9 for IID and 0.0 for Dirichlet partitions. Regression tests
cover these bounds and clipping to \([0,1]\). This implementation correction
is not empirical calibration and does not establish that the chosen factors
improve forgetting or membership-inference resistance. The requested
five-seed, three-partition matrix was resumed from its preserved two-round
checkpoint after this correction; at the latest status check, `iid__seed_42`
was running with 4 of 10 FedAvg rounds saved, and no completed-cell result
was available.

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
| Certificate-only | Public certificate JSON only; no key, salt, model, or partition | Baseline identity is directly readable in 10/10 payloads; protected-only identity guesses average 10.11% at \(k=10\) | Baseline result is direct disclosure; protected score is at the 10% random-guess level and is not an attack on commitments |
| Metadata-only | Shared event metadata in paired baseline/protected records | Cross-format event linkage 100% for \(k=2,3,5,10\) | Links two certificate representations of the same event, not repeated events for the same client |
| Auxiliary-information | Protected certificates plus the one-entry local legacy registry mapping | 18.61% identity accuracy at \(k=10\) | Result applies to this local mapping and uses random guesses for unmapped events |
| Model-access | Original/unlearned models and client partitions | 10 events; mean Top-1 1.00 and Top-3 1.00 | Strong privileged inference; do not generalize to certificate-only access |
| Privileged partition access | Models plus target/client partitions | Same 10-row experiment | The most powerful evaluated case, not a certificate privacy result |

The raw `contribution_model_access.csv` contains the 10 event-level outcomes.
The existing finalization JSON reports this experiment as unavailable; that
summary is inconsistent with the raw CSV and is not used here.

## 13. Certificate-composition analysis

The exposure inventory scales counts from the observed 15 numeric baseline
fields per event and 15 protected commitments per event. The directory
contains 10 baseline certificate JSON payloads and 10 HMAC sidecars; every
actual baseline payload contains `forget_client_id`. This direct
client-identity disclosure, not just the enumerable hash, is the demonstrated
baseline weakness:

| Events | Baseline raw metric values | Protected raw metric values | Protected commitments |
|---:|---:|---:|---:|
| 1 | 15 | 0 | 15 |
| 2 | 30 | 0 | 30 |
| 3 | 45 | 0 | 45 |
| 5 | 75 | 0 | 75 |
| 10 | 150 | 0 | 150 |

### 13.1 Public-certificate identity experiment

The new experiment reads the certificate JSON payloads and excludes filenames
and HMAC sidecars. It samples \(k\in\{1,2,3,5,10\}\) distinct event records
for 1,000 repetitions per size. The baseline attacker reads the public
`forget_client_id` field, falling back to enumeration of the documented
small-domain SHA-256 client hash. The protected-only attacker has no identity
field or salt and therefore uses a uniform random guess over ten clients.
Random guessing and a cohort-wide shuffled-label control are included. The
auxiliary-information attacker is separately given the local legacy
registry's event-sequence/client mapping, which covers only one event.

| \(k\) events | Baseline direct recovery | Protected-only accuracy (95% resampling interval) | Protected + local registry accuracy (95% interval) |
|---:|---:|---:|---:|
| 1 | 1.000 | 0.104 [0.000, 1.000] | 0.189 [0.000, 1.000] |
| 2 | 1.000 | 0.106 [0.000, 0.500] | 0.188 [0.000, 1.000] |
| 3 | 1.000 | 0.098 [0.000, 0.333] | 0.187 [0.000, 0.667] |
| 5 | 1.000 | 0.094 [0.000, 0.400] | 0.188 [0.000, 0.600] |
| 10 | 1.000 | 0.101 [0.000, 0.300] | 0.186 [0.100, 0.400] |

These intervals are empirical percentiles across repeated event-subset and
guess draws from this fixed ten-event corpus. They are not independent-seed
confidence intervals. The baseline value is already 1.0 at \(k=1\), so this
experiment finds no additional identity-recovery gain attributable to
composition. Protected-only results remain at the 10% random baseline; this
is not a proof of commitment hiding.

All 150 baseline metric values are directly published and hence exactly
recoverable by reading the fields (MAE 0). The 150 protected metric fields
are commitments, not values. Metric inference from protected certificates
was not measured because no salt/opening data was used.

### 13.2 Metadata-only cross-format linkage

The metadata attacker ranks each baseline record against protected candidates
using public sequence, timestamp, method, and artifact hashes. It obtains
100% one-to-one linkage accuracy, precision, recall, F1, and ROC-AUC for every
measured \(k\ge2\); for \(k=1\), linkage is not measurable because there is no
competing candidate. At \(k=10\), random assignment accuracy is 0.095 and
shuffled-label accuracy is 0.101. This demonstrates that shared event
metadata can link the two certificate variants. It does not show linkage of
multiple protected events to the same client, because the corpus contains
only one event per client.

The old `results/composition_result.json` and
`results/comparison_summary.json` are preserved historical artifacts from a
model-access experiment that processed one event. They are not evidence of
certificate-only multi-event inference and are not overwritten by this study.
The detailed trial-level data, summary CSV/JSON, plots, manifest, and
interpretation report are under
[`logs/composition_attack/20261104T145149Z/`](../logs/composition_attack/20261104T145149Z/).

### 13.3 Repeated-client certificate pilot

A second, explicitly low-data experiment generated one protected FedEraser
certificate for each of ten client IDs across ten independently trained
models (seeds 42, 123, 2024, 3407, 5678, 2025, 7319, 8675309, 31415, and
27182). It reused one fixed IID partition, capped each client at eight
training examples, and used one round, one local epoch, and a 128-example
test subset. FedEraser's initial-weight reconstruction used the corresponding
model seed for each generation. The 100 certificates have fresh per-event salts; salts and the
ephemeral signing private key were not persisted. All 100 certificate
structures and detached signatures verified, and the signed registry and
checkpoint verified with 100 entries. However, all 100 certificate outcomes
were `FAIL`; these artifacts are not evidence of successful unlearning.
These artifacts predate the final `_fit_fedavg()` initialization fix. Their
recorded seed labels controlled partitioning and FedEraser reconstruction,
but did not control FedAvg model initialization. The historical pilot is
preserved and is not represented as a deterministic seed-controlled training
study; rerun evidence is required before making that claim.

The identity-only control uniformly guessed among ten client IDs and
succeeded 88/1,000 times (8.8%; Wilson 95% interval [7.2%, 10.7%]), around
the 10% random baseline. For \(k=2,3,5,10\), each of 1,000 positive draws
contained the same client across \(k\) distinct seeds, while its paired
negative draw used \(k\) different clients from those same seeds. Equality of
all client commitments and equality of all original-model hashes each gave
TPR 0, FPR 0, and balanced accuracy 0.50 at every \(k\); the \(k=1\)
pairwise linkage case is not applicable. These equality rules never linked a
positive sample and did not outperform balanced random classification.

Across all 4,950 event pairs, the client-commitment equality rule had 450
same-client false negatives and no false positives (balanced accuracy 0.50).
The original-model-hash equality rule had 450 false negatives and 450 false
positives (10% FPR; balanced accuracy 0.45): it marked clients from the same
model generation as linked, but missed the same client across generations.
The model hash is therefore a cohort marker in this dataset, not a
same-client identifier. Pairwise intervals are descriptive because pairs
overlap; none of these fixed-corpus results generalizes to a population of
training runs or rules out stronger attacks. The pilot does not test
sequential deletions from one already-unlearned checkpoint, metric inference,
or privileged model/partition attacks. Raw pilot metrics and ground truth are
kept outside the public certificate directory in
[`logs/repeated_client_pilot/20261105T051541Z_7b525587/`](../logs/repeated_client_pilot/20261105T051541Z_7b525587/).

## 14. Unlearning effectiveness and utility

The repository contains FedEraser and retraining implementations, including
an existing client-0 exact-retraining checkpoint. The Event 1 comparison
measured test accuracy 0.6865 for FedEraser and 0.7051 for the reference, an
absolute held-out utility gap of 0.0186; the relative floating-state L2
distance was 0.30208. The reference report says that client 0 was excluded,
but the report/checkpoint are not authenticated and the historical certificate
does not bind the reference hash. Only one reference seed exists, so no
repeatability calibration is possible. The historical measured result is
descriptive. In the new single-seed pipeline cell, the original/FedEraser/
retraining test accuracies were 0.691/0.1995/0.702, with relative state
distance 1.17425 between FedEraser and retraining. Neither comparison has
multi-seed calibration or an authenticated training attestation, so the
independent predicate remains `INCONCLUSIVE`.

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

A synthetic-only benchmark was run on Windows 11 with Python 3.13.5,
`cryptography` 50.0.2, and an Intel i5-1135G7 CPU (four cores, eight logical
processors). No training data, historical certificate, client partition, or
production key was used. Results for 1--500 events use five independent
registry constructions; the 1,000-event extension uses two. Brackets show
the first and third quartiles, not confidence intervals over production
workloads. The two-repeat 1,000-event estimate is especially exploratory.

| Synthetic events | Append all events (s), median [Q1, Q3] | Derived append throughput (events/s) | Full chain verification (s), median [Q1, Q3] | Certificate bytes | Signature sidecars | Registry bytes | Checkpoint bytes | Peak traced Python bytes (median) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.0431 [0.0425, 0.0445] | 23.20 | 0.0287 [0.0268, 0.0323] | 607 | 403 | 508 | 413 | 38,391 |
| 10 | 0.6744 [0.6533, 0.7104] | 14.83 | 0.0310 [0.0236, 0.0317] | 6,071 | 4,030 | 5,081 | 415 | 120,357 |
| 50 | 4.5808 [4.4845, 4.6540] | 10.91 | 0.0484 [0.0452, 0.0598] | 30,391 | 20,150 | 25,441 | 415 | 427,412 |
| 100 | 12.1707 [11.8594, 12.2085] | 8.22 | 0.0760 [0.0730, 0.0763] | 60,792 | 40,300 | 50,892 | 417 | 760,475 |
| 500 | 158.6166 [158.0054, 160.1195] | 3.15 | 0.3237 [0.2507, 0.3416] | 304,392 | 201,500 | 254,892 | 417 | 3,178,168 |
| 1,000 | 857.129 [722.380, 991.878] | 1.17 | 0.5417 [0.4945, 0.5888] | 608,893 | 403,000 | 509,893 | 419 | 6,309,237 |

The benchmark also measured certificate/commitment generation, detached
signature generation and verification, commitment opening verification, and
checkpoint creation and verification. Raw repetitions, summary statistics,
plots, and environment manifest are in
[`logs/certificate_registry_benchmarks/20261104T160257265994Z/`](../logs/certificate_registry_benchmarks/20261104T160257265994Z/).
The 500-event result uses a separate five-repeat run at
[`logs/certificate_registry_benchmarks/20261104T160953918345Z/`](../logs/certificate_registry_benchmarks/20261104T160953918345Z/).
The bounded two-repeat 1,000-event extension is preserved at
[`logs/certificate_registry_benchmarks/20261105T044504254137Z/`](../logs/certificate_registry_benchmarks/20261105T044504254137Z/).
At 1,000 events, append times were 587.630 and 1,126.628 seconds across the
two repetitions; the median corresponds to 1.17 events/s. The near-1.92x
repeat-to-repeat spread makes this estimate unstable, and the 5.4x append-time
increase from 500 to 1,000 events is descriptive rather than a reliable
scaling law. Peak memory is Python `tracemalloc` allocation, not process RSS.
These are synthetic operation measurements, not training throughput or
production latency. Append throughput is derived as event count divided by
total append time, not an independent measurement. Append cost grows
substantially because the current append path validates the existing log and
refreshes the checkpoint for every event. The
five-repeat 500-event run completed in a median 158.62 seconds; a 1,000-event
condition was also measured with two repetitions; its high variability
precludes a stable scaling claim.

## 17. Discussion

The evidence supports a narrow finding: protected certificates omit raw
metrics and use non-enumerable keyed client commitments while preserving
commitment-opening checks for all ten recorded events. Event 1's legacy salt
candidate was found on disk and matched its certificate, client commitment,
and all 15 metrics from the baseline certificate. All ten actual baseline
certificate JSON payloads expose `forget_client_id`; the apparent 10-of-20
count arose from counting ten HMAC sidecars together with ten certificate
payloads. The new composition experiment reproduces 100% baseline identity
recovery at \(k=1\), protected-only random-level recovery, and perfect
baseline/protected event matching from shared metadata. This does not
demonstrate same-client linkage among protected events. In the separate
100-event low-data pilot, tested equality rules did not exceed balanced
random classification; original-model-hash equality grouped clients by
training generation rather than by client. All pilot certificates recorded
`FAIL`, so their valid signatures and chain do not imply successful
unlearning. One full-config seed-42 cell showed a large FedEraser/retraining
discrepancy, but it was not calibrated across seeds. Signatures, HMAC
snapshots, and the new signed chain/checkpoint implementation detect the
tested forms of post-creation tampering. The protected design still exposes
hashes and event metadata, and commitment salts require strong operational
protection. The Event 1 candidate salt is present in the historical
protected-certificate directory; because it opens all commitments, it is
treated as exposed and must not be redistributed.

The model-access contribution attack achieved perfect event-level recovery in
the evaluated privileged setup. Certificate minimization does not defend
against an attacker holding the models and partitions. The contribution result
must not be presented as a certificate-only result.

## 18. Ethical considerations

The experiments use the CIFAR-10 benchmark and existing project artifacts;
they did not recruit human participants or collect new personal data. This
does not constitute a claim about institutional review or dataset licensing.
The baseline certificate experiment documents direct client-ID disclosure
because it is the measured weakness under study. The historical Event 1 salt
candidate is known to open the commitments and is treated as compromised; it
is not reproduced in this paper or redistributed as an experimental output.
Future deployments should avoid publishing identifiers, salts, private keys,
or per-client mappings, and should define retention and access controls for
auditor evidence.

## 19. Limitations

1. One historical full-configuration CIFAR-10 / 10-IID-client training cell
   was run at seed 42. A new 15-cell, five-seed IID/non-IID run is in progress;
   no new cell result is reported until its artifacts are complete.
2. The event-level attack intervals are not independent full-training
   confidence intervals.
3. Event 1's legacy salt candidate is available and verified against all 15
   commitments and the baseline metrics. The historical commitment-opening
   CSV still marks it unavailable because the private SQLite registry has no
   sequence-1 row; that CSV was not rewritten. The accessible candidate is
   treated as exposed, so the protected hiding property does not apply to
   Event 1 against readers who can access that file.
4. The repeated-client study is a low-data pilot with eight examples per
   client. Its latest run uses the corrected seed-before-initialization path
   and samples same-client events across separately trained models, not
   sequential deletions from one checkpoint. The earlier November 4 run
   predates the fix. Equality rules and fixed-corpus pairwise statistics do
   not rule out stronger linkage attacks.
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
10. Synthetic crypto/registry timing was measured through 1,000 events, but
   the 1,000-event result has only two repetitions and high timing variability.
   Additional datasets and an independently verified alternate baseline
   remain unmeasured; the current implementation comparison contains FedEraser
   and exact retraining only.
11. The current composition experiment uses only public certificate JSON and
    a local one-entry auxiliary mapping; it does not access salts, keys,
    weights, or partitions.
12. One historical full-config IID seed-42 cell and ten low-data pilot models
    were completed. The requested full multi-seed/non-IID run is in progress,
    but no matrix result is claimed until each cell's artifacts are complete.
    The historical canonical cell took 74.43 minutes; a linear estimate for
    15 cells is 18.6 hours and is not a measured full-study runtime.

## 20. Future work

The current 15-cell run should first complete five independent
training/retraining seeds across IID and Dirichlet partitions before
reference thresholds, non-IID robustness, or population-level uncertainty can
be claimed. The 74.43-minute single-cell measurement implies a substantial
serial workload, so a documented compute budget or parallel hardware is
needed. Follow-up certificate experiments should test sequential deletions
from one checkpoint, stronger metadata/linkage classifiers, metric inference,
and privileged attacks separately. Additional priorities are a compatible
alternative unlearning baseline, 1,000-event cryptographic/storage benchmarks,
and external anchoring of signed chain checkpoints.

## 21. Conclusion

The protected certificate design reduces direct metric disclosure and
supports keyed commitment opening without publishing raw metrics in the
protected file; the Event 1 candidate salt now verifies all 15 openings.
Full-field signatures and a tested signed registry/checkpoint implementation
provide integrity mechanisms, subject to key custody and external anchoring.
The public-certificate experiment confirms the demonstrated baseline identity
leak and measures cross-format metadata linkage. The separate repeated-event
pilot's identity guesses and tested equality rules did not exceed balanced
random classification, but the pilot is low-data and all its certificate
outcomes are `FAIL`. One full-config seed-42 cell showed a large
FedEraser/retraining discrepancy; without calibration it remains descriptive,
not proof of forgetting. No result here establishes a general composition
bound, actual forgetting, or formal privacy.

## 22. References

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
6. B. Laurie, A. Langley, and E. Kasper, “Certificate Transparency,” RFC
   6962, June 2013. [RFC 6962](https://www.rfc-editor.org/rfc/rfc6962).

The PMLR publication page and RFCs 8032 and 6962 were checked directly; the
DOI links for the IEEE works resolve to the corresponding IEEE Xplore records.
Before submission, verify page ranges, author lists, and the precise
unlearning-baseline attribution against the publishers' final records.
