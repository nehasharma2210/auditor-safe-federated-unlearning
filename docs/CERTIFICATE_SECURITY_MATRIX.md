# Certificate Security Matrix

This matrix separates cryptographic artifact checks from claims about the
underlying training and unlearning process. Functionality and adversarial
tests are evidence about implementation behavior, not a proof of system-wide
security.

| Property | Mechanism | Required assumptions | Verification procedure | Test/evidence | Known limitation |
|---|---|---|---|---|---|
| Certificate byte integrity | Ed25519 over domain-separated canonical JSON for the complete certificate | Trusted public key; private key remains protected; canonical JSON implementation is consistent | Recompute the certificate digest and verify the detached signature | `tests/test_security_complete.py`: modified payload, outcome, event ID/sequence, timestamp, model version, wrong key and invalid signature cases; 41 historical signatures previously verified | A signature authenticates the signed bytes, not their truth or time of creation |
| Issuer authenticity | Public-key signature and key identifier | Auditor obtains the correct public key out-of-band | Check key ID and verify signature | Signature tests and historical signature verification | No managed trust store, key rotation/revocation protocol, or trusted timestamp service |
| Client commitment consistency | HMAC-SHA256 with a 32-byte salt over the client identifier encoding | Correct authorized client ID and original salt | `verify_client_commitment` / `verify_complete_opening` | Wrong-client and wrong-salt tests; ten historical candidate openings reported, including Event 1 | Possession of exposed salt permits opening; Event 1's candidate is compromised |
| Metric commitment consistency | SHA-256 over metric name, fixed 8-decimal value representation, and salt | Same metric canonicalization and salt | `verify_metric_commitment`; strict complete opening checks exact field sets | Wrong metric, wrong salt, partial opening, and full-opening tests | Opening only establishes consistency with a supplied value; it does not validate how that value was computed |
| Commitment hiding | Secret, high-entropy salt; keyed HMAC for client ID and salted metric digest | Salt secrecy and secure random generation; no salt disclosure to the adversary | No direct public verification of the hidden value; opening is a separate authorized operation | Public composition experiment reports protected-only identity guesses near the 10% random baseline | Not zero knowledge or differential privacy; small-domain values are vulnerable if salts leak; Event 1 salt is exposed |
| Replay resistance / freshness | Positive sequence, event IDs, timestamp checks, issuer state and registry append constraints | Verifier has current issuer state or a fresh trusted anchor | `ensure_certificate_freshness` and registry append/verification | Duplicate event/sequence and registry tampering tests | Offline validation cannot establish global latest state without an independently trusted checkpoint |
| Chain consistency / ordering | Signed record binds sequence, event ID, certificate digest and previous-entry hash | Trusted signing key and complete ordered log | `verify_registry_log`, optionally with the matching certificate map | Deletion, insertion, reordering, digest mismatch, malformed JSON, reused ID and invalid ID tests | Validates only the new chain; does not retroactively authenticate the legacy registry |
| Checkpoint integrity | Ed25519 checkpoint binds count, sequence range and head hash | Trusted public key and retained checkpoint | `verify_registry_checkpoint` and compare against `verify_registry_log` | Altered, stale, and tail-deletion checkpoint tests | Deleting both local log and local checkpoint is detectable only with an external trusted copy; an old valid checkpoint is not globally stale unless freshness is anchored |
| Append failure atomicity | Validate identifiers and existing chain before appending; atomically replace checkpoint file | Filesystem atomic replacement behavior | Verify failed append leaves prior log/checkpoint bytes unchanged | Reused-ID no-mutation test; long Windows path test for checkpoint refresh | Power-loss behavior across two separate files is not a transactional atomic commit |
| Metric computation correctness | No cryptographic proof in the certificate format | Trust in the evaluator or independent recomputation | Requires external evaluation evidence, not signature verification alone | Not established by commitment tests | A valid commitment does not prove correct evaluation |
| Actual model forgetting | Reference-model consistency comparison and attack measurements | Trusted data, evaluation, and reference provenance; calibrated repeated runs | Auditor predicate returns `INCONCLUSIVE` when provenance/calibration is absent | Existing single client-0 comparison remains `INCONCLUSIVE` | No five-seed calibration; model distance/signatures do not prove removal of client influence |
| Auditor privacy | Protected certificate removes raw metric fields and uses commitments | Private salts/keys remain secret; public metadata does not identify the client | Inspect public payload and run explicitly scoped attacker analyses | Ten-event fixed-corpus public-certificate experiment | No formal privacy bound; every baseline payload explicitly discloses `forget_client_id`; same-client repeated-event linkage is unmeasured |

## Serialization and key lifecycle

Certificate signatures use canonical JSON with sorted keys, compact
separators, UTF-8, and non-finite numbers rejected. Signature records declare
the algorithm, payload format, key ID, digest, and signing time. Event and
checkpoint signatures use separate domain strings. Key IDs identify a key but
do not establish trust or revocation; those remain deployment responsibilities.

Registry checkpoints are refreshed atomically as individual files. A process
failure between appending a record and refreshing its checkpoint can leave a
log whose retained checkpoint does not match; the verifier rejects that state
and an operator must recover from a trusted copy rather than silently
regenerating the anchor.
