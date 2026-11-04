# Security Properties and Limitations

| Property | Mechanism and intended guarantee | What is not guaranteed |
|---|---|---|
| Confidentiality / minimization | Protected certificates omit raw metric values and replace the enumerable client hash with a keyed commitment | No differential privacy; historical baseline files include an enumerable hash and 10 include an explicit `forget_client_id`; hashes, model identifiers, timestamps, outcomes, and methods can still leak or link events |
| Integrity | Ed25519 signs a canonical, domain-separated envelope containing the entire certificate | Does not establish truthfulness of fields before signing |
| Authenticity | Auditor verifies the detached signature with a trusted public key and key identifier | A valid signature proves only that the corresponding key signed the snapshot; key custody and trust distribution remain assumptions |
| Commitment binding | HMAC-SHA256 for client identifiers and SHA-256 metric commitments bind the supplied value under the secret salt | Not a zero-knowledge proof; the metric commitment is not a formal commitment scheme with a proven security reduction |
| Commitment hiding | A fresh, secret 256-bit salt prevents straightforward enumeration under the stated cryptographic assumptions | The historical Event 1 candidate salt is accessible in the protected-certificate directory and matches its commitments; treat that event's salt as exposed. Salt compromise enables opening/dictionary testing |
| Event freshness | Unique event IDs, positive monotonic sequence numbers, timezone-aware timestamps, duplicate detection, and the issuer registry | A timestamp is not a trusted timestamp; offline validation cannot prove global freshness without a trusted registry/checkpoint |
| Replay resistance | Duplicate identifiers/sequences are rejected; signed registry entries bind sequence and certificate digest | Replay across independent registries requires a shared trusted checkpoint or online state |
| Registry consistency | Per-event Ed25519 signatures bind sequence, event ID, certificate digest, and predecessor hash; a separately signed head checkpoint binds count, sequence range, and chain head | Suffix truncation is detected while the checkpoint is retained; if both local files can be deleted, an external checkpoint copy is required. The legacy registry is not retroactively chained |
| Auditability | Certificates bind artifact hashes and expose an outcome; authorized openings can check committed values | Structure and signatures do not independently prove unlearning |
| Unlearning-evidence correctness | A calibrated retraining-reference predicate checks utility gap and model distance | It is conditional on trusted measurement provenance and calibration; no proof of actual forgetting is implemented |
| Composition resistance | Suppression of raw metrics reduces direct disclosure | No formal unlinkability or composition bound; timestamps, model hashes, event sequence, and auxiliary information remain |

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
Calibration must use this same metric. A measured comparison without
independently trusted training provenance and at least five independent
reference seeds remains `INCONCLUSIVE`; a small distance or an authenticated
certificate is not proof of forgetting.

## Malicious-issuer boundary

A malicious server or issuer can create false measurements and sign them with
its own valid key. A signature makes later modification detectable; it does
not make the measurement honest. Independent verification therefore requires
an evaluator whose evidence provenance the auditor trusts. Zero-knowledge
proofs or verifiable computation remain future work.
