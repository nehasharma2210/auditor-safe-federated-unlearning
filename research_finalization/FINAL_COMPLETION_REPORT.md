# Final Completion Report

Completed 2026-11-04 for the Auditor-Safe Proof-of-Federated-Unlearning
project. Historical certificates, salts, registries, checkpoints, and result
files were preserved. No new model training was launched.

## Completed work

- Implemented append-only signed registry events binding sequence, event ID,
  canonical certificate digest, and previous-event hash. Added signed
  checkpoints binding the chain count, range, and head. New events are wired
  into certificate generation; historical records were not backfilled.
- Added adversarial tests for event deletion, modification, insertion,
  reordering, certificate mismatch, checkpoint tampering, and signed
  checkpoint verification.
- Reconciled Event 1: the original candidate salt was found in the preserved
  protected-certificate directory. It matches the Event 1 certificate, client
  commitment, and all 15 baseline metric commitments. The salt was not
  regenerated or replaced; because it is accessible, treat it as exposed.
- Compared the existing client-0 FedEraser and retraining checkpoints without
  training. The verifier computes held-out accuracy gap and relative
  floating-state L2 distance. Its result remains `INCONCLUSIVE` because the
  single reference and its report are unauthenticated and there is no
  multi-seed calibration.
- Updated the evidence-grounded paper and exported editable DOCX and PDF
  versions from the Markdown source.
- Updated the audit and documentation to distinguish certificate-only
  disclosure from privileged model-access attacks and to state what signatures,
  commitments, and model comparisons do not prove.

## Validation

The configured Python 3.13 environment uses CPU PyTorch 2.15.0 and
torchvision 0.29.2.

| Check | Result |
|---|---|
| Complete project test suite | 178 passed |
| Security test module | 29 passed |
| Required adversarial security scenarios | 20/20 passed |
| Existing Ed25519 snapshots | 41/41 verified |
| Existing HMAC snapshots and tamper probes | 20/20 verified/detected |
| Commitment openings | 10/10 verified, including Event 1's 15/15 metric openings |
| Existing client-0 checkpoint comparison | FedEraser accuracy 0.6865; reference accuracy 0.7051; absolute gap 0.0186; relative state distance 0.302084; `INCONCLUSIVE` |
| DOCX/PDF export | Both generated; DOCX reopened successfully; PDF header, page objects, cross-reference marker, and EOF validated |
| New training | Not run; existing checkpoints and historical outputs were preserved |

The complete safe-runner execution is recorded in
[`logs/research_runs/20261104_194150_114130/run_manifest.json`](../logs/research_runs/20261104_194150_114130/run_manifest.json).
Its full-suite log records 178 passing tests, and its security log records 29
passing tests and 20/20 required scenarios. The runner verified 41 Ed25519
snapshots, 20 HMAC snapshots and 20 tamper probes, and 10/10 commitment
openings. Training was skipped because an existing global checkpoint was
found. The legacy registry has no chain, so the runner correctly did not claim
historical chain validation.

Commands executed from the nested project root:

```powershell
.\.venv\Scripts\python.exe scripts\run_complete_research.py --full-tests
.\.venv\Scripts\python.exe scripts\export_research_paper.py
```

## Event 1 and independent verification

The old 9/10 opening result reflected an inventory that only consulted the
nine-row private SQLite registry. A separate preserved Event 1 salt candidate
was found and verified against the protected certificate, client commitment,
and all 15 baseline metric commitments. The historical inventory CSV was not
rewritten, and the exposed candidate salt was not reproduced in this report.

The client-0 comparison uses the pre-existing
[`retrain_excluding_client_0.pt`](../models/saved/retraining_reference/retrain_excluding_client_0.pt)
checkpoint and a corresponding unsigned run report. The mathematical
predicate compares held-out utility gap and relative floating-state distance
with calibrated thresholds; no thresholds can be justified from the available
single reference. The checkpoint comparison is descriptive only and does not
prove that client 0 was forgotten.

## Integrity and limitations

- The signed chain format is implemented and adversarially tested, but the
  historical SQLite/public registries remain unchanged and unchained. The
  chain is for future events; an externally retained signed checkpoint is
  needed to detect removal of both local chain files.
- Ten of 20 baseline certificate files explicitly disclose `forget_client_id`.
  This is the demonstrated baseline identity disclosure, separate from the
  enumerable client hash.
- The contribution-inference result (Top-1/Top-3 1.0 over 10 events) requires
  model and client-partition access and is not a certificate-only result.
- No multi-seed, non-IID, additional-dataset, alternative-baseline, or
  performance experiment was run. No new training run was launched.
- Signatures authenticate signed bytes, commitments bind values to openings,
  and the reference comparison measures model differences. None proves the
  truth of an issuer's claim, actual forgetting, differential privacy, or a
  formal privacy bound.

## Deliverables

- [Research paper (Markdown)](../paper/FINAL_RESEARCH_PAPER.md)
- [Research paper (editable DOCX)](../paper/FINAL_RESEARCH_PAPER.docx)
- [Research paper (PDF)](../paper/FINAL_RESEARCH_PAPER.pdf)
- [Project audit](PROJECT_AUDIT.md)
- [Threat model](../docs/THREAT_MODEL.md)
- [Formal problem definition](../docs/FORMAL_PROBLEM.md)
- [Security properties](../docs/SECURITY_PROPERTIES.md)
- [Reproducibility guide](../docs/REPRODUCIBILITY.md)
