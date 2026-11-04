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
V(E,\mathcal{T})=
\begin{cases}
\mathrm{INCONCLUSIVE}, & \text{if evidence provenance or calibration is absent},\\
\mathrm{PASS}, &
\Delta_{\mathrm{util}}\leq\tau_{\mathrm{util}}
\land \Delta_{\mathrm{model}}\leq\tau_{\mathrm{model}},\\
\mathrm{FAIL}, & \text{otherwise}.
\end{cases}
\]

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
is therefore descriptive; the predicate remains `INCONCLUSIVE`.

This predicate tests consistency with a reference retraining run; it does not
prove that a server followed a specific procedure or that no information
about \(D_i\) remains. A dishonest issuer can fabricate measurements unless
their provenance is independently trusted.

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

For an adversary attempting to infer a protected fact \(Z\) from \(n\)
certificates, an empirical composition experiment would compare the
adversary's recovery score
\[
\mathsf{Score}(Z\mid\mathsf{View}_n)
\]
across certificate variants and \(n\in\{1,2,3,5,10\}\), using held-out
targets and the same auxiliary information. A field-count or exposure
inventory is not an inference score. The supplied composition attack output
contains only one processed event; it cannot support a multi-event inference
claim.
