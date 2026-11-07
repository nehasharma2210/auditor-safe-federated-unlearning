# Final Completion Report

Project work completed 2026-11-04 with a reproducibility follow-up on
2026-11-05 for Auditor-Safe Proof-of-Federated-Unlearning. Historical
certificates, salts, registries, checkpoints, and result files were preserved.
Training includes one historical full-configuration IID seed-42 comparison
cell and low-data repeated-client pilots. The requested five-seed,
three-partition matrix has since been launched in the resumable run directory
recorded in `FINAL_PROJECT_STATUS.md`; its final results are not yet available.

## Follow-up reproducibility audit (2026-11-05)

The final code audit found that `_fit_fedavg()` constructed its model before
applying the cell seed. The seed call now precedes model creation. New
checkpoints preserve Python, NumPy, and PyTorch CPU RNG states and load through
PyTorch's restricted `weights_only=True` loader; legacy NumPy RNG arrays use
only a narrow safe-global allowlist. Resume now rejects a missing or changed
CIFAR-10 archive by comparing its SHA-256 with the run manifest. The pipeline
is CPU-only; CUDA training and CUDA RNG checkpointing are not claimed.

The FedEraser calibration factor now uses a lower bound of 0.9 for IID and 0.0
for Dirichlet partitions; four regression cases cover both regimes and
clipping. The prior unconditional IID floor was not appropriate for
non-IID configurations. This code correction does not itself constitute
empirical non-IID calibration or evidence of forgetting. The matrix was
resumed from its preserved two-round checkpoint with the corrected code. At
the latest status check, the first cell was running and its atomic FedAvg
checkpoint recorded four of ten rounds; no new matrix result is claimed.

These are code changes only: existing result directories were not modified
or regenerated. In particular, the prior full-config run's recorded seed
controlled its data partition/configuration but not its initial model
parameters. Its FedAvg/FedEraser/retraining comparison is not a controlled
same-initialization comparison; the large accuracy gap is preserved as an
historical observation and its cause remains undetermined. A separate
repeated-client pilot was rerun after the initialization fix in
`logs/repeated_client_pilot/20261105T051541Z_7b525587/`; its ten independent
model seeds now control initial weights, but the low-data pilot remains
descriptive and does not replace the full-config comparison.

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
- Ran one full-configuration IID seed-42 cell with FedAvg, FedEraser, and
  exact retraining. Global test accuracies were 0.691, 0.1995, and 0.702;
  FedEraser/retraining accuracy gap was 0.5025 and relative floating-state L2
  was 1.17425. This is one descriptive, uncalibrated comparison, not proof of
  forgetting.
- Generated 100 protected FedEraser certificates across ten independent
  model seeds and ten clients using a low-data fixed-IID pilot. All 100
  certificate structures and signatures verified, the signed 100-entry
  registry verified, and all 100 in-memory commitment openings verified.
  All certificates recorded a `FAIL` outcome. The identity guesser scored
  8.8% (88/1,000; 10% random chance); tested commitment/hash equality linkage
  had 0.50 balanced accuracy for each \(k=2,3,5,10\). Salts and the ephemeral
  private key were not persisted.
- Measured the full-config cell at 4,465.70 seconds (74.43 minutes). A
  15-cell serial extrapolation is approximately 18.6 hours if every cell
  matches the one IID measurement; this estimate is not a full-study result.
- Fixed and tested the Windows peak-working-set query after the canonical
  cell's manifest recorded `null`; that run's peak RSS cannot be recovered.
  The earlier corrected November 4 repeated-client pilot recorded a
  1,001,230,336-byte process peak; the latest November 5 rerun recorded
  1,004,584,960 bytes.
- Updated the evidence-grounded paper and exported editable DOCX and PDF
  versions from the Markdown source.
- Added a synthetic certificate/registry benchmark. Five repetitions completed
  for 1, 10, 50, 100, and 500 events. The bounded two-repeat 1,000-event run
  also completed with a passing correctness preflight. Its median append time
  was 857.128957 seconds (derived throughput 1.17 events/second), full-chain
  verification took 0.541654 seconds, and median peak Python-traced allocation
  was 6,309,237 bytes. The raw append times were 587.630 and 1,126.628 seconds,
  so the two-repeat estimate is variable and not a stable scaling result.
- Updated the audit and documentation to distinguish certificate-only
  disclosure from privileged model-access attacks and to state what signatures,
  commitments, and model comparisons do not prove.

## Validation

The configured Python 3.13 environment uses CPU PyTorch 2.15.0 and
torchvision 0.29.2.

| Check | Result |
|---|---|
| Complete project test suite | 247 passed after adding and validating explicit matrix seed selection and partition-sensitive FedEraser calibration |
| Focused security/research-pipeline tests | 85 passed across registry, request, partition, runner, and repeated-client modules; 23 research-pipeline tests passed separately |
| Earlier narrow security/composition selection | 35 passed |
| Required adversarial security scenarios | 20/20 passed in the prior security-runner execution |
| Python syntax check | `py_compile` passed for changed production modules and scripts |
| Existing Ed25519 snapshots | 41/41 verified |
| Existing HMAC snapshots and tamper probes | 20/20 verified/detected |
| Commitment openings | 10/10 verified, including Event 1's 15/15 metric openings |
| Existing client-0 checkpoint comparison | FedEraser accuracy 0.6865; reference accuracy 0.7051; absolute gap 0.0186; relative state distance 0.302084; `INCONCLUSIVE` |
| Full-config seed-42 comparison | Original/FedEraser/retraining global test accuracy 0.691/0.1995/0.702; gap 0.5025; relative state L2 1.17425; one complete cell took 4,465.70s |
| Repeated-client pilot | 100/100 certificate structures and signatures valid; 100-entry registry/checkpoint valid; all outcomes `FAIL`; identity guesses 88/1,000 (8.8%) |
| Repeated-pilot linkage | For \(k=2,3,5,10\), tested equality rules TPR/FPR 0/0 and balanced accuracy 0.50; all-pairs original-model-hash rule FPR 0.10 and balanced accuracy 0.45 |
| Repeated-pilot runtime/memory | 172.72s; peak working set 1,004,584,960 bytes; salts and ephemeral private key not persisted |
| Full model-matrix feasibility | Requested seeds 42–46 across IID and Dirichlet alpha 0.5/0.1 resumed from the preserved two-round checkpoint; latest manifest showed `iid__seed_42` running. No matrix cell is claimed complete here until its result artifacts are present |
| DOCX/PDF export | Regenerated after the final manuscript edits; DOCX ZIP integrity and current text validated; PDF header, EOF, and 10 page objects validated |
| Synthetic registry benchmark | Five repetitions completed at 1, 10, 50, 100, and 500 events; two repetitions at 1,000 events. The 1,000-event median append was 857.128957s [Q1 722.379528, Q3 991.878387], chain verification 0.541654s [Q1 0.494535, Q3 0.588773], and peak Python-traced allocation 6,309,237 bytes |
| New training | One historical full-config IID seed-42 cell and low-data pilot models completed; requested 15-cell matrix is in progress in the isolated run recorded in `FINAL_PROJECT_STATUS.md` |

The earlier safe-runner execution is recorded in
[`logs/research_runs/20261104_194150_114130/run_manifest.json`](../logs/research_runs/20261104_194150_114130/run_manifest.json).
That historical run recorded 178 passing tests and 29 security-module tests.
A later full-suite rerun passed 184 tests; prior post-change suites passed
200, 230, 231 and 241 tests; the current full suite passes 243. Earlier
focused security/research-pipeline selections passed 68, 69 and 79; the
current selection passes 81. The runner verified 41 Ed25519
snapshots, 20 HMAC snapshots and 20 tamper probes, and 10/10 commitment
openings. Training was skipped because an existing global checkpoint was
found. The legacy registry has no chain, so the runner correctly did not claim
historical chain validation.

The current validation also passed Python compilation with `compileall` and
`git diff --check`. The paper exports were regenerated from the final Markdown
and validated after the content changes described below.

Follow-up validation commands executed from the nested project root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pytest tests\test_security_complete.py tests\test_repeated_client_composition.py tests\test_research_pipeline.py tests\test_deletion_request.py -q
.\.venv\Scripts\python.exe scripts\export_research_paper.py --overwrite
```

The full matrix was started with:

```powershell
.\.venv\Scripts\python.exe scripts\run_full_research_pipeline.py --full --seeds 42 43 44 45 46 --output-root logs\research_pipeline\full_matrix_20261105_1103
```

Resume with the same mode, seeds, configuration and run directory documented
in [`FINAL_PROJECT_STATUS.md`](../FINAL_PROJECT_STATUS.md).

## Event 1 and independent verification

The old 9/10 opening result reflected an inventory that only consulted the
nine-row private SQLite registry. A separate preserved Event 1 salt candidate
was found and verified against the protected certificate, client commitment,
and all 15 baseline metric commitments. The historical inventory CSV was not
rewritten, and the exposed candidate salt was not reproduced in this report.

The historical Event 1 comparison remains separate from the new full-config
seed-42 run. In that run, FedAvg reached 0.691 global test accuracy,
FedEraser reached 0.1995, and exact retraining without client 0 reached
0.702. The FedEraser/retraining absolute accuracy gap was 0.5025 and relative
floating-state L2 distance was 1.17425. This single run has no multi-seed
calibration or authenticated training attestation, so it remains descriptive
and the independent predicate is `INCONCLUSIVE`.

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
- The 1/10/50/100/500/1,000-event performance results use synthetic records
  and ephemeral keys. The 1,000-event condition has only two repeats, with
  substantial variation; earlier failed benchmark runs and their failure
  manifests are preserved, and their partial timings are not treated as
  completed results.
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
  not independent-seed confidence intervals.
- A separate low-data repeated-client pilot generated 100 protected
  certificates across ten independent model seeds and ten clients (eight
  training examples/client, one round/epoch, 128 test examples). All 100
  structures and signatures verified; the registry/checkpoint validated.
  The latest run used the corrected seed-before-model initialization path.
  Identity guesses were 8.8% (88/1,000). Commitment- and original-model-hash
  equality rules had balanced accuracy 0.50 for matched \(k=2,3,5,10\)
  groups. Across all pairs, model-hash equality had 10% FPR and 0.45
  balanced accuracy because it linked same-seed cohorts, not same clients.
  All certificates recorded `FAIL`, and this pilot does not test sequential
  deletion from one checkpoint or stronger attacks.
- The contribution-inference result (Top-1/Top-3 1.0 over 10 events) requires
  model and client-partition access and is not a certificate-only result.
- The latest repeated-client pilot took 172.72 seconds and had a measured
  peak process working set of 1,004,584,960 bytes. The full-config seed-42
  cell took 74.43 minutes. A linear 15-cell estimate
  is 18.6 hours, not a measured runtime for the full five-seed,
  three-partition study. The current matrix has been launched, but its latest
  manifest showed no completed cells. The historical cell's peak RSS was
  unavailable because the Windows measurement call was misdeclared; the
  instrumentation was fixed and exercised on the subsequent repeated pilot.
- One initial repeated-pilot attempt failed before recording any event because
  the original checkpoint was not staged at FedEraser's expected path. That
  failed output directory
  [`20261104T180017Z_c6a2846d`](../logs/repeated_client_pilot/20261104T180017Z_c6a2846d/)
  is preserved separately; the checkpoint staging fix is covered by a test
  and the successful run is reported above.
- A prior completed-looking 100-event run,
  [`20261104T180146Z_4251b9d4`](../logs/repeated_client_pilot/20261104T180146Z_4251b9d4/),
  is preserved but excluded from current claims: FedEraser's initial-weight
  reconstruction reused base seed 42 across all model generations. The runner
  was subsequently changed to pass each generation's training seed. The
  November 4 run at
  [`20261104T181725Z_e345b600`](../logs/repeated_client_pilot/20261104T181725Z_e345b600/)
  fixed that issue but still predates the model-initialization seed-order
  fix; the latest post-fix pilot is
  [`20261105T051541Z_7b525587`](../logs/repeated_client_pilot/20261105T051541Z_7b525587/).
- No full multi-seed/non-IID matrix, additional-dataset experiment, or
  alternative baseline was run. The project is not publication-ready:
  independent-seed calibration, larger-scale repeated-event studies, broader
  datasets/baselines, and literature citation review remain.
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
- [Final project status](../FINAL_PROJECT_STATUS.md)
- [Full-config seed-42 run](../logs/research_pipeline/20261104T164325Z_2b674644/)
- [Latest repeated-client pilot results](../logs/repeated_client_pilot/20261105T051541Z_7b525587/research_evaluation/composition_analysis.json)
- [Public-certificate composition results](../logs/composition_attack/20261104T145149Z/interpretation_report.md)
- [Project audit](PROJECT_AUDIT.md)
- [Threat model](../docs/THREAT_MODEL.md)
- [Formal problem definition](../docs/FORMAL_PROBLEM.md)
- [Security properties](../docs/SECURITY_PROPERTIES.md)
- [Reproducibility guide](../docs/REPRODUCIBILITY.md)
