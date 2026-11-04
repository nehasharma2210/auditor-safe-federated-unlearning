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
- Added a synthetic certificate/registry benchmark. Five repetitions completed
  for 1, 10, 50, 100, and 500 events. Median total-append time was 158.6166
  seconds at 500 events; full-chain verification was 0.3237 seconds. No
  1,000-event result is claimed.
- Updated the audit and documentation to distinguish certificate-only
  disclosure from privileged model-access attacks and to state what signatures,
  commitments, and model comparisons do not prove.

## Validation

The configured Python 3.13 environment uses CPU PyTorch 2.15.0 and
torchvision 0.29.2.

| Check | Result |
|---|---|
| Complete project test suite | 200 passed in the final post-change run |
| Focused certificate/statistics/benchmark tests | 137 passed |
| Earlier narrow security/composition selection | 35 passed |
| Required adversarial security scenarios | 20/20 passed in the prior security-runner execution |
| Python syntax check | `py_compile` passed for changed production modules and scripts |
| Existing Ed25519 snapshots | 41/41 verified |
| Existing HMAC snapshots and tamper probes | 20/20 verified/detected |
| Commitment openings | 10/10 verified, including Event 1's 15/15 metric openings |
| Existing client-0 checkpoint comparison | FedEraser accuracy 0.6865; reference accuracy 0.7051; absolute gap 0.0186; relative state distance 0.302084; `INCONCLUSIVE` |
| DOCX/PDF export | Regenerated after the final manuscript edits; DOCX ZIP integrity and added text validated; PDF header, 9 page objects, cross-reference marker, and EOF validated |
| Synthetic registry benchmark | Five repetitions completed at 1, 10, 50, 100, and 500 events; 500-event median append 158.6166s [Q1 158.0054, Q3 160.1195], chain verification 0.3237s [Q1 0.2507, Q3 0.3416]; no 1,000-event run |
| New training | Not run; existing checkpoints and historical outputs were preserved |

The earlier safe-runner execution is recorded in
[`logs/research_runs/20261104_194150_114130/run_manifest.json`](../logs/research_runs/20261104_194150_114130/run_manifest.json).
That historical run recorded 178 passing tests and 29 security-module tests.
A later full-suite rerun passed 184 tests; the final post-change suite passed
200. The earlier focused security and composition files passed 35 tests, and
the final focused certificate, security, benchmark and statistics selection
passed 137. The runner verified 41 Ed25519
snapshots, 20 HMAC snapshots and 20 tamper probes, and 10/10 commitment
openings. Training was skipped because an existing global checkpoint was
found. The legacy registry has no chain, so the runner correctly did not claim
historical chain validation.

Follow-up validation commands executed from the nested project root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pytest tests\test_security_complete.py tests\test_certificate_composition.py -q
.\.venv\Scripts\python.exe scripts\export_research_paper.py --overwrite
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
- The 1/10/50/100-event performance results use synthetic records and
  ephemeral keys. Earlier failed benchmark runs and their failure manifests
  are preserved; their partial timings are not treated as completed results.
- The 500-event five-repeat result is in
  [`logs/certificate_registry_benchmarks/20261104T160953918345Z/`](../logs/certificate_registry_benchmarks/20261104T160953918345Z/).
  Its raw repetitions, summary, plots, and run manifest are preserved. The
  earlier failed attempts remain separate artifacts.
- All 10 actual baseline certificate JSON payloads explicitly disclose
  `forget_client_id`; the directory also contains 10 HMAC sidecars, which are
  not certificate payloads. This is the demonstrated baseline identity
  disclosure, separate from the enumerable client hash.
- The public-certificate experiment used 1,000 resampling draws at
  \(k=1,2,3,5,10\). Baseline identity recovery was 100% already at \(k=1\);
  protected-only recovery was 10.11% at \(k=10\) (10% random baseline).
  Cross-format baseline/protected metadata linkage was 100% for \(k\ge2\).
  These resampling intervals are conditional on the fixed ten-event corpus,
  not independent-seed confidence intervals. The corpus contains one event
  per client, so repeated same-client composition remains unmeasured.
- The contribution-inference result (Top-1/Top-3 1.0 over 10 events) requires
  model and client-partition access and is not a certificate-only result.
- The ten-record public-certificate experiment does not test repeated events
  for the same client. Baseline identity disclosure is direct at \(k=1\);
  protected-only identity guesses remain at the 10% random baseline.
  Cross-format event metadata linkage is not same-client linkage.
- No multi-seed, non-IID, additional-dataset, alternative-baseline, or
  performance experiment was run. No new training run was launched.
- The project is not publication-ready: repeated same-client composition,
  independent-seed calibration, broader datasets/baselines, and performance
  measurements remain uncompleted; literature citations also require a final
  source-by-source review.
- Signatures authenticate signed bytes, commitments bind values to openings,
  and the reference comparison measures model differences. None proves the
  truth of an issuer's claim, actual forgetting, differential privacy, or a
  formal privacy bound.

## Deliverables

- [Research paper (Markdown)](../paper/FINAL_RESEARCH_PAPER.md)
- [Research paper (editable DOCX)](../paper/FINAL_RESEARCH_PAPER.docx)
- [Research paper (PDF)](../paper/FINAL_RESEARCH_PAPER.pdf)
- [Final evidence matrix](FINAL_EVIDENCE_MATRIX.md)
- [Final research gap audit](FINAL_RESEARCH_GAP_AUDIT.md)
- [Public-certificate composition results](../logs/composition_attack/20261104T145149Z/interpretation_report.md)
- [Project audit](PROJECT_AUDIT.md)
- [Threat model](../docs/THREAT_MODEL.md)
- [Formal problem definition](../docs/FORMAL_PROBLEM.md)
- [Security properties](../docs/SECURITY_PROPERTIES.md)
- [Reproducibility guide](../docs/REPRODUCIBILITY.md)
