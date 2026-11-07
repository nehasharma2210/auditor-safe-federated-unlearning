# Formal Problem Definition

## Federated learning and deletion

Let there be \(m\) clients with datasets \(D_1,\ldots,D_m\), and let
\(D=\bigcup_{i=1}^{m}D_i\). A federated training algorithm \(A\), including
its architecture, optimizer, partition, and randomness, produces
\(\theta=A(D;r)\). A deletion request for client \(i\) asks an unlearning
procedure \(U\) to produce
\[
\theta^{-i}=U(\theta,i,D_i,h;r'),
\]
where \(h\) is the recorded training history available to the procedure.
The exact-retraining reference is
\[
\theta_{\mathrm{ref}}^{-i}=A(D\setminus D_i;r_{\mathrm{ref}}).
\]
The reference is a comparison baseline, not a cryptographic proof. Its
reproducibility depends on the specified seed policy and training pipeline.

## Certificate and audit interfaces

The issuer maps an event to a certificate
\[
C_i = \operatorname{Cert}(i,s,t,v,M,\mathcal{K},o),
\]
where \(s\) is a sequence number, \(t\) a timestamp, \(v\) a model-version
identifier, \(M\) artifact hashes, \(\mathcal{K}\) client/metric commitments,
and \(o\in\{\mathrm{PASS},\mathrm{FAIL},\mathrm{INCONCLUSIVE}\}\).
The auditor's view of \(n\) events is
\[
\mathsf{View}_n=(C_1,\ldots,C_n,\mathsf{pk},E_{\mathrm{authorized}}),
\]
where \(\mathsf{pk}\) is the issuer's public verification key and
\(E_{\mathrm{authorized}}\) is any evidence explicitly released to the
auditor.

The privacy goal is to minimize information in \(\mathsf{View}_n\) about
client identity, private data, and training state while preserving useful
integrity checks. This is an empirical design objective, not a formal privacy
guarantee.

## Reference-consistency predicate

For an authorized held-out evaluation set \(D_{\mathrm{eval}}\), define the
utility gap
\[
\Delta_{\mathrm{util}}
=\left|\operatorname{Acc}(\theta^{-i};D_{\mathrm{eval}})
-\operatorname{Acc}(\theta_{\mathrm{ref}}^{-i};D_{\mathrm{eval}})\right|
\]
and define the relative floating-state distance
\[
\Delta_{\mathrm{model}}
=\frac{\left(\sum_{k\in F}\left\|\theta^{-i}_k
-\theta_{\mathrm{ref},k}^{-i}\right\|_2^2\right)^{1/2}}
{\left(\sum_{k\in F}\left\|\theta_{\mathrm{ref},k}^{-i}\right\|_2^2
\right)^{1/2}},
\]
where \(F\) contains the floating-point tensors in the model state
dictionary, including floating-point buffers. Integer counters are excluded.
The implemented comparison helper computes both quantities from the supplied
checkpoints and evaluation set. The auditor-side predicate is
\[
V(E,\mathcal{T},\sigma_{\mathrm{eval}})=
\begin{cases}
\mathrm{INCONCLUSIVE}, & \text{if evaluator attestation or calibration is absent},\\
\mathrm{REJECTED}, & \text{if the evaluator signature is invalid},\\
\mathrm{VERIFIED}, &
\Delta_{\mathrm{util}}\leq\tau_{\mathrm{util}}
\land \Delta_{\mathrm{model}}\leq\tau_{\mathrm{model}},\\
\mathrm{REJECTED}, & \text{otherwise}.
\end{cases}
\]

The evidence evaluator signs the canonical evidence containing original,
unlearned, and reference model hashes; reference metadata; and measured
utility/model-distance values with an Ed25519 key. The auditor verifies this
attestation against a trusted evaluator public key. The signature binds the
evidence bytes but does not prove that the evaluator actually ran the claimed
training; evaluator key custody and provenance remain trust assumptions.

Thresholds are not hard-coded. Given at least five independent reference
seeds, and using the same evaluator and distance definition above, the helper
selects the empirical nearest-rank 95th percentile of repeat-to-repeat
utility gaps and reference-model distances:
\[
\tau_x = x_{(\lceil 0.95N\rceil)}.
\]
The confidence level and calibration observations are recorded and hashed.
The available client-0 reference checkpoint is accompanied by a run report
that states client 0 was excluded. That report is not cryptographically
authenticated, and there is only one reference seed. The measured comparison
is therefore descriptive; the predicate remains `INCONCLUSIVE`. The signature mechanism and calibration API are implemented,
but no authenticated calibration dataset or repeated reference runs have been
produced for this project.

This predicate tests consistency with a reference retraining run; it does not
prove that a server followed a specific procedure or that no information
about \(D_i\) remains. A dishonest issuer can fabricate measurements unless
their provenance is independently trusted.

## Utility and forgetting measurements

For \(N\) evaluated examples with predictions \(\hat y_j\) and labels \(y_j\),
global accuracy is
\[
\operatorname{Acc}=\frac{1}{N}\sum_{j=1}^{N}\mathbf 1[\hat y_j=y_j],
\quad
\operatorname{Loss}=\frac{1}{N}\sum_{j=1}^{N}
\ell_{\mathrm{CE}}(\hat z_j,y_j).
\]
For class \(c\), precision \(P_c=TP_c/(TP_c+FP_c)\), recall
\(R_c=TP_c/(TP_c+FN_c)\), and \(F1_c=2P_cR_c/(P_c+R_c)\), with zero for a
zero denominator. Macro precision, recall and F1 average these class values
over classes represented in the evaluation labels; balanced accuracy is the
mean class recall over the same classes. The runner reports these metrics
separately on the held-out global test set, the target client's training
partition, and the union of retained clients' training partitions.

The measured forget-set accuracy change is
\[
\Delta_{\mathrm{forget}}=
\operatorname{Acc}(\theta;D_i)-\operatorname{Acc}(\theta^{-i};D_i).
\]
A positive value is only behavioral evidence, not proof of data deletion.
Model comparison with retraining also reports
\[
d_{\mathrm{rel}}=
\frac{\|\theta^{-i}-\theta_{\mathrm{ref}}^{-i}\|_F}
{\|\theta_{\mathrm{ref}}^{-i}\|_F},
\]
where the norm includes floating-point model state parameters and buffers.
Accuracy/loss gaps and prediction agreement are reported alongside it; no
single metric is interpreted as a formal forgetting certificate.

For a model state containing \(B\) serialized parameter/buffer bytes, the
runner's communication estimate for FedAvg is \(2BCR\), where \(C\) is the
number of participating clients and \(R\) the number of rounds (one complete
model download and upload per client-round). Retraining uses the same formula
with the target excluded. This is a declared payload estimate, not measured
network traffic; optimizer state, protocol headers, compression, and actual
transport are not included.

## Commitment and authenticity construction

For a 32-byte event salt \(r\), the client commitment is
\[
\mathsf{Com}_{\mathrm{client}} =
\operatorname{HMAC\mbox{-}SHA256}(r,\texttt{"client\_"}\|i).
\]
Metric commitments preserve the existing encoding
\[
\mathsf{Com}_{j} =
\operatorname{SHA256}(\texttt{name:}\| \operatorname{format}_8(x_j)
\|\texttt{:}\| \operatorname{hex}(r)).
\]
The metric salt must remain secret for this encoding to hide low-entropy
values. An opening checks consistency with the commitment; it does not verify
how the metric was computed.

Certificates are serialized canonically and signed with Ed25519 over a
domain-separated envelope containing the complete certificate, signing-key
identifier, and signing timestamp. Verification binds every certificate
field, including event metadata, outcome, commitments, artifact hashes, and
model version. Ed25519 authenticates the issuer's snapshot; it does not
establish historical existence or unlearning correctness.

Each event-log record binds its sequence, event ID, canonical certificate
SHA-256 digest, and preceding entry hash, and is signed with Ed25519. A
separate signed checkpoint binds the current entry count, sequence range, and
head hash. A verifier compares supplied certificate files to the recorded
digests. Alteration, interior deletion, insertion without a valid signature,
and reordering fail verification. Deleting a suffix fails when the signed
checkpoint is retained. The legacy registry is preserved and is not
retroactively covered by the new chain; an independently retained checkpoint
is still needed if an attacker can delete both the chain and its local
checkpoint.

## Composition objective

For an adversary \(A_k\) attempting to infer protected fact \(Z\) from
\(k\) event records, define the empirical recovery score
\[
\mathsf{Score}_k =
\frac{1}{k}\sum_{j=1}^{k}
\mathbf{1}[A_k(\mathsf{View}_k)_j=Z_j].
\]
The score is compared across certificate variants and
\(k\in\{1,2,3,5,10\}\) under identical sampling and auxiliary-information
conditions. Random prediction and shuffled-label controls are required; a
field-count inventory alone is not an inference result.

The public-certificate experiment in
[`logs/composition_attack/20261104T145149Z/`](../logs/composition_attack/20261104T145149Z/)
uses ten paired baseline/protected records, one per distinct client, and
1,000 resampling repetitions per \(k\). Baseline certificates disclose
`forget_client_id` directly; protected-certificate identity predictions are
at the 10-client random-guess level. Shared sequence and artifact metadata
links baseline/protected variants of the same event, but does not establish
same-client linkage across repeated events. The local auxiliary registry
maps only one event. The older `results/composition_result.json` remains a
one-event model-access result and is not evidence for the certificate-only
study. Resampling intervals describe variability over the fixed artifact
cohort, not independent training seeds or a target population.

A separate low-data repeated-client pilot is recorded in
[`logs/repeated_client_pilot/20261105T051541Z_7b525587/`](../logs/repeated_client_pilot/20261105T051541Z_7b525587/).
It contains one certificate per client across ten independent model seeds,
with a fixed IID partition and eight training examples per client. Identity
guessing was 8.8% (88/1,000; 10% random chance); matched commitment- and
original-model-hash-equality rules had balanced accuracy 0.50 for
\(k=2,3,5,10\). This run uses the corrected seed-before-model initialization
path. All certificates recorded `FAIL`. This fixed-corpus pilot does not test
sequential deletion from one checkpoint or stronger linkage attacks, and it
is not evidence of successful forgetting.
