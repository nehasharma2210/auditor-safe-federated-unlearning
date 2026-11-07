# Project Audit

Audited on 2026-11-04. This audit preserves all pre-existing checkpoints,
results, certificates, and user-authored worktree changes. The initial worktree
was already dirty; no unrelated changes were reverted.

## Repository evidence

- The nested project contains 56 Python source files across training,
  unlearning, certificate, attack, analysis, test, and script modules.
- The current YAML configuration specifies CIFAR-10, 10 IID clients, seed 42,
  10 rounds, 2 local epochs, batch size 64, learning rate 0.02, momentum 0.9,
  and weight decay 0.0005. The pre-existing research draft contains stale
  5-round / 0.01 text; the README was corrected.
- The private issuer registry contains 9 records with unique IDs and sequences
  2 through 10. The preserved legacy registry contains Event 1. Its historical
  protected certificate has a flat salt candidate outside the private SQLite
  mapping; this candidate was independently verified against the certificate,
  client commitment, and all 15 baseline metrics.
- The installed venv is Python 3.13.5 with CPU PyTorch 2.15.0 and
  torchvision 0.29.2. The original PyTorch DLL failure was resolved by
  installing matching CPU wheels.
- The prior follow-up complete project suite passed 184 tests; subsequent
  full suites passed 230 and 231, focused security/research selections passed
  68 and 69, and the latest full/focused runs passed 243/81. The earlier
  security-only run also covered all 20
  required adversarial scenarios. Current counts are recorded in
  `FINAL_COMPLETION_REPORT.md`.
- A new signed chain/checkpoint format is implemented and adversarially tested.
  The legacy registry was not rewritten or retroactively authenticated. A
  separate 100-event research pilot generated a verified signed chain in its
  isolated output directory; it is not the production historical registry.
- New training included one historical full-config IID seed-42 comparison
  cell and low-data certificate pilots. The requested full five-seed,
  three-partition matrix has now been started in
  `logs/research_pipeline/full_matrix_20261105_1103/`; at initial inspection
  no cells had completed.
- No source file, certificate, checkpoint, or historical result was deleted
  or overwritten during this audit.

## Verified experimental results

The results below were checked against raw CSV/JSON artifacts, not taken from
the supplied prompt or paper draft alone.

| Claim | Evidence and verified result | Interpretation |
|---|---|---|
| Ten deletion events | `logs/auditor_privacy_master/master_results.json`; sequences 1–10 | The summary records 10 events |
| Baseline disclosure | `research_finalization/final_metrics.json`; 15 raw metric values per event, 150 over 10 | Disclosure inventory, not an attack score |
| Protected disclosure | Same summary; 0 raw values and 15 commitments per event, 150 total | Commitments still require secret salts for opening |
| Membership inference | `logs/auditor_privacy_master/membership_inference.csv`; 10 rows; mean accuracy 0.49128, ROC-AUC 0.488923104, advantage 0.01744 | Loss-threshold attack only; does not prove forgetting or general privacy |
| Contribution inference | `logs/auditor_privacy_master/contribution_model_access.csv`; 10 rows; mean Top-1 1.0, Top-3 1.0 | Privileged model-access attack with partitions, not certificate-only |
| Baseline target identity | All 10 actual certificate JSON payloads under `certificates/baseline/` contain `forget_client_id`; the directory also contains 10 `.hmac.json` sidecars | Direct identity disclosure in every baseline certificate; the earlier 10-of-20 count included HMAC sidecars as files |
| HMAC authentication | `logs/auditor_privacy_final/tamper_authentication_tests.csv`; independent rerun verified 20 snapshots and detected 20/20 tamper probes | Snapshot integrity since HMAC key creation; symmetric-key trust required |
| Commitment openings | 10/10 event salt candidates verified against their protected certificates and baseline metrics; Event 1 has 15/15 metrics plus a matching client commitment | The older CSV marks Event 1 unavailable because its scan relied on the nine-row private SQLite registry; a separate legacy flat candidate was found and tested. No salt was regenerated |
| Event 1 discrepancy | `certificates/protected/salt_event_1_client_0.json` matches the Event 1 protected certificate and its baseline metrics; four preserved protected-certificate copies were checked | The earlier 9/10 statement reflected registry-scope inventory, not a failed commitment; the private database still has no sequence-1 row |
| Client-0 retraining comparison | Existing report says client 0 was excluded; direct checkpoint evaluation: FedEraser test accuracy 0.6865, retraining test accuracy 0.7051, absolute gap 0.0186, relative floating-state L2 0.302084 | Descriptive comparison only; the reference report is unsigned, its hash is not bound into the old certificate, and no multi-seed calibration exists; result remains INCONCLUSIVE |
| Ed25519 signatures | `research_finalization/ed25519_status.json` reports 41/41; the safe runner independently verified 41 signatures with the public key | Signatures protect exact snapshots from signing time |
| Ablation | `logs/auditor_privacy_final/ablation_verification_capability.csv`; 50/50 structurally sufficient, 20/50 independently recomputable | Structure is not outcome recomputation |
| Public-certificate composition | `logs/composition_attack/20261104T145149Z/`; 1,000 resampling draws at each k=1,2,3,5,10 | Baseline identity recovery 1.0 at all k; protected-only accuracy 0.1011 at k=10; metadata links baseline/protected variants at 1.0 for k>=2. Random and shuffled k=10 linkage controls were 0.0954 and 0.1006. Resampling intervals are conditional on this ten-event corpus |
| Auxiliary-information composition | Same run; local legacy registry contains one sequence/client mapping | Protected identity accuracy 0.1861 at k=10; applies to the single mapped event plus random guesses for other events |
| Historical composition outputs | `results/composition_result.json` and `results/comparison_summary.json` process one event | Preserved as historical model-access/exposure outputs; they are not multi-event certificate-only results |
| Full-config IID seed-42 comparison | `logs/research_pipeline/20261104T164325Z_2b674644/cells/iid__seed_42/result.json`; original/FedEraser/retraining global test accuracy 0.691/0.1995/0.702, relative state distance 1.17425 | One full CIFAR-10 cell, seed 42, 10 rounds and 2 local epochs; completed in 4,465.70 seconds | One descriptive, uncalibrated seed; the large FedEraser/reference difference does not prove forgetting |
| Repeated-client certificate pilot | `logs/repeated_client_pilot/20261105T051541Z_7b525587/`; 100 certificates/signatures, 15 commitments each, 100-entry chain valid | Ten low-data models, ten clients, one fixed IID partition, 1,000 linkage draws/class/k; run after seed-before-model initialization fix | All outcomes `FAIL`; identity guess 8.8%, equality-rule BA 0.50 for k=2,3,5,10; no sequential same-checkpoint deletion |

The existing `research_finalization/final_metrics.json` reports contribution
inference as zero events / unavailable. That summary conflicts with the raw
10-row contribution CSV; the raw CSV is used above. The older generated draft
is marked as superseded; use `paper/FINAL_RESEARCH_PAPER.md` as the
authoritative manuscript.

## Implementation status

Status values in this section follow the requested taxonomy.

| Component | Classification | Evidence / gap |
|---|---|---|
| CIFAR-10 data preparation and IID partitioning | IMPLEMENTED_AND_TESTED | One full-data IID seed-42 cell and ten low-data pilot models completed |
| FedAvg training and history | IMPLEMENTED_AND_TESTED | Full-config seed-42 FedAvg completed 10 rounds; isolated output includes full history and hashes |
| FedEraser and exact retraining | IMPLEMENTED_AND_TESTED | One full-config seed-42 comparison completed; FedEraser/retraining results remain uncalibrated and descriptive |
| Baseline and protected certificates | IMPLEMENTED_AND_TESTED | Generator suite passes; preserved 10-event artifacts inspected |
| Client and metric commitments | IMPLEMENTED_AND_TESTED | 10/10 event openings verified, including Event 1's legacy candidate; strict complete-opening helper tested |
| Certificate Ed25519 authentication | IMPLEMENTED_AND_TESTED | Complete-field signing added; legacy 41 signatures verified |
| HMAC snapshot authentication | IMPLEMENTED_AND_TESTED | 20/20 existing snapshots and tamper probes verified |
| Event freshness checks | IMPLEMENTED_AND_TESTED | Duplicate identifiers/sequences and regressing timestamps covered |
| Signed registry hash chain | IMPLEMENTED_AND_TESTED | Event records bind sequence, ID, canonical certificate digest, and predecessor; signed checkpoints bind count/range/head; tests reject deletion, modification, insertion, reordering, certificate mismatch, and checkpoint tampering. Generator appends future events; legacy records remain unchained |
| Independent reference verifier | PARTIALLY_IMPLEMENTED | Comparison/calibration APIs and Ed25519 evaluator attestations binding reference metadata, hashes, and measurements are implemented. The client-0 report is unsigned and no five-seed calibration data exists, so the real-event result remains INCONCLUSIVE |
| Certificate-only / metadata-only composition | PARTIALLY_IMPLEMENTED | Existing ten-event cross-format study plus a 100-certificate low-data repeated-client pilot; the latter tests random identity guesses and equality rules only, not stronger attacks or population generalization |
| Membership-inference evaluation | IMPLEMENTED_NOT_TESTED | Raw 10-row results verified; no repeated full-training seeds or confidence intervals |
| Contribution-inference evaluation | IMPLEMENTED_NOT_TESTED | Raw 10-row result verified; threat model has model/partition access |
| Certificate ablation | IMPLEMENTED_NOT_TESTED | Raw 50-record outputs verified; legacy suite could not be collected |
| Adversarial security tests | IMPLEMENTED_AND_TESTED | Security module and composition tests pass 35 tests together, covering all required tamper scenarios and public-certificate controls |
| Multiple-seed / non-IID / additional-dataset experiments | PARTIALLY_IMPLEMENTED | Dirichlet alpha .5/.1 partitioning and a resumable runner are implemented; the requested 15-cell run is active from its two-round checkpoint. A 15-cell serial extrapolation is 18.6 hours, not measured |
| Additional unlearning baseline | PARTIALLY_IMPLEMENTED | Retraining reference exists; a second approximate baseline is not established by verified evidence |
| Performance/scalability benchmark | PARTIALLY_IMPLEMENTED | Synthetic five-repeat runs completed at 1, 10, 50, 100, and 500 events; the 1,000-event condition completed with two repeats and high variability |
| Reproducible run orchestration | IMPLEMENTED_AND_TESTED | Isolated/resumable full-matrix runner and non-overwriting repeated-client pilot runner; validated with smoke, one full cell, and 100-event outputs |
| Threat model, formal definition, security properties | IMPLEMENTED_AND_TESTED | New documentation added; it states assumptions and does not claim a formal proof |
| Research paper and exports | PARTIALLY_IMPLEMENTED | Evidence-grounded Markdown now includes the one-cell comparison, repeated-client pilot, measured benchmark, signed chain, and limitations; DOCX/PDF regenerated and validated. Not publication-ready |
| Full end-to-end model validation | IN_PROGRESS | One historical IID seed-42 FedAvg/FedEraser/retraining cell and low-data pilots completed; requested seeds 42–46 across all three partitions are running in the isolated matrix directory |

## Reproducibility follow-up (2026-11-05)

The final source review found that the historical `_fit_fedavg()` sequence
initialized model weights before applying the run seed. The implementation
now seeds first, and regression tests cover same-seed/different-seed initial
weights and uninterrupted-versus-resumed training. Training checkpoints
preserve and restore Python, NumPy, and PyTorch CPU RNG states; new checkpoint
payloads are compatible with restricted `weights_only=True` loading, with a
narrow safe-global allowlist for historical NumPy state. Atomic checkpoint
replacement and rejection of unallowlisted pickle payloads are tested.

Run resume now requires a recorded CIFAR-10 archive SHA-256 and rejects a
missing or mismatched local archive before loading data. The runner is CPU-only
and does not implement CUDA training or CUDA RNG restoration. Historical
full-configuration training artifacts were not regenerated; in particular,
the prior full configuration comparison remains a one-cell exploratory result
whose initial model parameters were not controlled by the recorded seed. The
low-data repeated-client pilot was rerun after this fix at
`logs/repeated_client_pilot/20261105T051541Z_7b525587/`; it does not replace
the historical full-config comparison. The requested 15-cell run using seeds
42–46 is now in progress at
`logs/research_pipeline/full_matrix_20261105_1103/20261105T053547Z_66cec7af/`;
the initial manifest recorded `iid__seed_42` as running.

## Evidence status at follow-up

The 1,000-event synthetic registry benchmark completed in a new timestamped
directory with two repetitions and a passing correctness preflight. Median
append time was 857.128957 seconds, derived throughput was 1.17 events/second,
and full-chain verification took 0.541654 seconds. The 587.630- and
1,126.628-second append observations show substantial variability; memory is
Python-traced rather than process RSS. The five-seed, three-partition
training matrix is now running, with no completed cells at the initial status
check. Current tests, benchmark outcomes, paper export
validation, and the final readiness classification are consolidated in
[`../FINAL_PROJECT_STATUS.md`](../FINAL_PROJECT_STATUS.md).

## Issues requiring follow-up

1. Establish independent, repeatable full-pipeline seeds (at least five) before
   calibrating the reference verifier or generalizing the MIA/contribution
   results.
2. Deploy the new chain for future events and externally retain its signed
   head checkpoint; legacy events cannot be retroactively authenticated.
3. Generate authenticated repeated references before making a calibrated
   unlearning-verification decision; current client-0 result remains
   INCONCLUSIVE.
4. Extend the low-data repeated-client pilot to sequential deletions from one
   checkpoint and stronger linkage/attribute attacks before generalizing its
   fixed-corpus equality-rule results.
5. Reconcile the stale contribution-inference status in the existing
   final-metrics summary against the raw 10-event contribution CSV before
   future result aggregation or submission.
6. Remove or protect the direct `forget_client_id` field in any newly issued
   baseline certificate; historical artifacts were not rewritten.
7. Configure NTFS ACLs for issuer secrets; Git ignore rules are not access
   control.
8. Benchmark 1,000 events only if its expected runtime and storage cost are
   justified; current evidence ends at 500 events.
9. Keep the final evidence matrix synchronized with the final test and export
   validation outcomes.
