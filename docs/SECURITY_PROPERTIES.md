# Security Properties and Limitations

| Property | Mechanism and intended guarantee | What is not guaranteed |
|---|---|---|
| Confidentiality / minimization | Protected certificates omit raw metric values and replace the enumerable client hash with a keyed commitment | No differential privacy; all 10 actual baseline certificate payloads include an enumerable hash and explicit `forget_client_id` (the directory also contains 10 HMAC sidecars); hashes, model identifiers, timestamps, outcomes, and methods can still leak or link events |
| Integrity | Ed25519 signs a canonical, domain-separated envelope containing the entire certificate | Does not establish truthfulness of fields before signing |
| Authenticity | Auditor verifies the detached signature with a trusted public key and key identifier | A valid signature proves only that the corresponding key signed the snapshot; key custody and trust distribution remain assumptions |
| Commitment binding | HMAC-SHA256 for client identifiers and SHA-256 metric commitments bind the supplied value under the secret salt | Not a zero-knowledge proof; the metric commitment is not a formal commitment scheme with a proven security reduction |
| Commitment hiding | A fresh, secret 256-bit salt prevents straightforward enumeration under the stated cryptographic assumptions | The historical Event 1 candidate salt is accessible in the protected-certificate directory and matches its commitments; treat that event's salt as exposed. Salt compromise enables opening/dictionary testing |
| Event freshness | Unique event IDs, positive monotonic sequence numbers, timezone-aware timestamps, duplicate detection, and the issuer registry | A timestamp is not a trusted timestamp; offline validation cannot prove global freshness without a trusted registry/checkpoint |
| Replay resistance | Duplicate identifiers/sequences are rejected; signed registry entries bind sequence and certificate digest | Replay across independent registries requires a shared trusted checkpoint or online state |
| Registry consistency | Per-event Ed25519 signatures bind sequence, event ID, certificate digest, and predecessor hash; a separately signed head checkpoint binds count, sequence range, and chain head | Suffix truncation is detected while the checkpoint is retained; if both local files can be deleted, an external checkpoint copy is required. The legacy registry is not retroactively chained |
| Auditability | Certificates bind artifact hashes and expose an outcome; authorized openings can check committed values | Structure and signatures do not independently prove unlearning |
| Unlearning-evidence correctness | A calibrated retraining-reference predicate checks utility gap and model distance | It is conditional on trusted measurement provenance and calibration; no proof of actual forgetting is implemented |
| Composition resistance | Fixed-corpus studies measure direct identity disclosure, cross-format linking, and a limited repeated-client equality-rule attack | No formal unlinkability or composition bound; all ten actual baseline certificates expose `forget_client_id`; cross-format metadata links baseline/protected variants; the low-data repeated-client pilot did not show linkage above balanced random for its tested equality rules |

## Key separation and handling

- Ed25519 signing keys are separate from client/metric commitment salts and
  HMAC snapshot-authentication keys.
- The signing private key belongs only in the issuer's private directory. The
  auditor needs the public key only. Never copy or commit private keys, salts,
  or HMAC keys.
- The new event chain and its signed checkpoint cover only events appended
  after deployment. They do not authenticate the prior SQLite/public registry
  or certify when any historical record was created.
- Key generation uses exclusive file creation and refuses to replace an
  existing key. Windows deployments must enforce restrictive NTFS ACLs;
  POSIX-style mode bits alone are not a complete Windows ACL policy.
- Rotate keys by creating a new key identifier, publishing its public key
  through the trust channel, recording activation/revocation metadata, and
  retaining old public keys for historical verification. Revocation is an
  external trust decision; the repository does not maintain a trusted
  revocation authority.

## Opening authorization

The commitment helper enforces exact, complete metric openings when strict
mode is requested. It cannot determine whether a caller is authorized to
receive the salt. Production deployments must put salt release behind an
authenticated issuer workflow and audit the release; possession of a salt
file is itself authority to open its commitments.

## Reference-model comparison

The auditor comparison uses the relative Frobenius distance between floating
state-dictionary tensors and the absolute gap in held-out test accuracy.
Reference evidence can be signed by a separate evaluator Ed25519 key; the
signature binds the canonical evidence, including model hashes, metadata, and
measurements. Invalid signatures or values outside supplied thresholds yield
`REJECTED`; missing provenance or calibration yields `INCONCLUSIVE`;
threshold-compliant signed evidence yields `VERIFIED`. Calibration must use
this same metric and at least five independent reference seeds. No such
calibration data exists in this project, and a small distance or signature is
not proof of forgetting.

## Composition experiment evidence

The public-certificate experiment uses ten distinct-client event pairs and
1,000 repeated event-subset/guess draws for each of \(k=1,2,3,5,10\). The
baseline identity is directly readable at \(k=1\); protected-only identity
guesses remain at chance. Shared metadata links paired baseline/protected
representations, which is an event-linkability result, not a proof of
same-client linkage across events. The local auxiliary registry contains one
mapping. Resampling intervals are conditional on this artifact corpus and
must not be interpreted as training-seed confidence intervals.

## Malicious-issuer boundary

A malicious server or issuer can create false measurements and sign them with
its own valid key. A signature makes later modification detectable; it does
not make the measurement honest. Independent verification therefore requires
an evaluator whose evidence provenance the auditor trusts. Zero-knowledge
proofs or verifiable computation remain future work.

## Repeated-client pilot threat model

The separate repeated-event pilot uses a certificate-only adversary and a
public-registry adversary. Both know the certificate schema and can inspect
event IDs, sequence numbers, timestamps, methods, artifact hashes,
commitments, signatures, and the signed chain/checkpoint. Neither receives
the issuer salt, signing key, training partition, model weights, or the
private analysis ground-truth mapping. The experiment trains repeated
independent model generations with the same fixed client partition and issues
one actual FedEraser deletion certificate per client per generation.

The completed low-data run contains 100 certificates from ten model seeds;
all 100 certificate outcomes are `FAIL`. Uniform identity guessing succeeded
88/1,000 times (8.8%, with 10% random chance). For \(k=2,3,5,10\), matched
same-client/different-client samples gave TPR 0, FPR 0, and balanced accuracy
0.50 for both commitment equality and original-model-hash equality. Across all
event pairs, original-model-hash equality had a 10% FPR and 0.45 balanced
accuracy because it links same-seed cohorts rather than same clients.
These measurements cover events for the same client across independently
trained models, not sequential deletions from one model checkpoint. They are
descriptive results from one fixed low-data corpus and are not population
confidence intervals or evidence against stronger linkers.
The latest run at
`logs/repeated_client_pilot/20261105T051541Z_7b525587/` was generated after
the fix that seeds before model construction; its ten distinct seeds control
FedAvg initialization. The prior November 4 run predates that fix. Interpret
the latest results as certificate/registry and fixed-corpus linkage evidence
only, not full-data forgetting or population-level privacy evidence.

The pilot tests (a) uniform identity guessing against the ten-client random
baseline, (b) event linking by equality of keyed client commitments, and (c)
the potential false link created by equal original-model hashes for different
clients in the same model generation. It reports TPR, FPR, FNR and balanced
accuracy for \(k=2,3,5,10\); \(k=1\) is not a pairwise linkage test. Model
access and client-partition access are excluded from this privacy threat model
and are not mixed with the results. The default experiment uses eight
training examples per client and one round/epoch, so it tests the real
certificate/registry lifecycle but does not support full-dataset or
population-level claims.

The generated public registry contains signed entries and a signed head
checkpoint; the saved research analysis contains ground-truth client labels
for scoring attacks. Ground truth is not an attacker input. Commitment
opening is checked in memory before each salt is discarded; salts and the
ephemeral signing private key are not saved.

The implementation-to-test mapping, including schema rejection, rollback
limits, and append atomicity caveats, is summarized in
[`CERTIFICATE_SECURITY_MATRIX.md`](CERTIFICATE_SECURITY_MATRIX.md).

## Reproducible training checkpoint boundary

The research runner trains and evaluates on CPU only. Its checkpoint restores
Python, NumPy, and PyTorch CPU RNG state; CUDA RNG state is not saved because
the runner does not move models or batches to CUDA. New checkpoints use
restricted `weights_only=True` loading and a tensor/primitive NumPy-state
encoding. The legacy NumPy RNG representation is loaded with a narrow
allowlist, not unrestricted pickle execution. Checkpoint integrity is not
cryptographically authenticated, so resumed directories must be treated as
trusted local experiment inputs.
