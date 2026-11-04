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
- The follow-up complete project suite passed 184 tests. The security module
  and public-certificate composition tests passed 35 tests together; the
  earlier security-only run also covered all 20 required adversarial scenarios.
  Final counts after the latest changes are recorded in
  `FINAL_COMPLETION_REPORT.md`.
- A new signed chain/checkpoint format is implemented and adversarially tested.
  The legacy registry was not rewritten or retroactively authenticated; no
  production chain log was generated during this follow-up.
- New model training and expanded research experiments were not launched:
  the runner found an existing global checkpoint and suppresses retraining to
  preserve historical artifacts.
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

The existing `research_finalization/final_metrics.json` reports contribution
inference as zero events / unavailable. That summary conflicts with the raw
10-row contribution CSV; the raw CSV is used above. The older generated draft
is marked as superseded; use `paper/FINAL_RESEARCH_PAPER.md` as the
authoritative manuscript.

## Implementation status

Status values in this section follow the requested taxonomy.

| Component | Classification | Evidence / gap |
|---|---|---|
| CIFAR-10 data preparation and IID partitioning | IMPLEMENTED_NOT_TESTED | Full test suite passes, but the data-download/partitioning pipeline was not rerun |
| FedAvg training and history | IMPLEMENTED_NOT_TESTED | Training code/log/checkpoints exist; full pipeline not rerun here |
| FedEraser and exact retraining | IMPLEMENTED_NOT_TESTED | Implementations and reports exist; no current end-to-end rerun |
| Baseline and protected certificates | IMPLEMENTED_AND_TESTED | Generator suite passes; preserved 10-event artifacts inspected |
| Client and metric commitments | IMPLEMENTED_AND_TESTED | 10/10 event openings verified, including Event 1's legacy candidate; strict complete-opening helper tested |
| Certificate Ed25519 authentication | IMPLEMENTED_AND_TESTED | Complete-field signing added; legacy 41 signatures verified |
| HMAC snapshot authentication | IMPLEMENTED_AND_TESTED | 20/20 existing snapshots and tamper probes verified |
| Event freshness checks | IMPLEMENTED_AND_TESTED | Duplicate identifiers/sequences and regressing timestamps covered |
| Signed registry hash chain | IMPLEMENTED_AND_TESTED | Event records bind sequence, ID, canonical certificate digest, and predecessor; signed checkpoints bind count/range/head; tests reject deletion, modification, insertion, reordering, certificate mismatch, and checkpoint tampering. Generator appends future events; legacy records remain unchained |
| Independent reference verifier | PARTIALLY_IMPLEMENTED | Comparison/calibration APIs and Ed25519 evaluator attestations binding reference metadata, hashes, and measurements are implemented. The client-0 report is unsigned and no five-seed calibration data exists, so the real-event result remains INCONCLUSIVE |
| Certificate-only / metadata-only composition | PARTIALLY_IMPLEMENTED | New fixed-corpus experiment tests direct identity disclosure and cross-format metadata linkage with random/shuffled controls. Only one event per client exists, so repeated same-client composition and population generalization remain unmeasured |
| Membership-inference evaluation | IMPLEMENTED_NOT_TESTED | Raw 10-row results verified; no repeated full-training seeds or confidence intervals |
| Contribution-inference evaluation | IMPLEMENTED_NOT_TESTED | Raw 10-row result verified; threat model has model/partition access |
| Certificate ablation | IMPLEMENTED_NOT_TESTED | Raw 50-record outputs verified; legacy suite could not be collected |
| Adversarial security tests | IMPLEMENTED_AND_TESTED | Security module and composition tests pass 35 tests together, covering all required tamper scenarios and public-certificate controls |
| Multiple-seed / non-IID / additional-dataset experiments | NOT_IMPLEMENTED | No matching complete raw artifacts were found |
| Additional unlearning baseline | PARTIALLY_IMPLEMENTED | Retraining reference exists; a second approximate baseline is not established by verified evidence |
| Performance/scalability benchmark | PARTIALLY_IMPLEMENTED | Synthetic five-repeat runs completed at 1, 10, 50, 100, and 500 events; 1,000-event performance remains unmeasured. Earlier failures are retained and are not reported as completed results |
| Reproducible run orchestration | IMPLEMENTED_AND_TESTED | Safe runner records configuration, commands, statuses, and does not retrain over checkpoints |
| Threat model, formal definition, security properties | IMPLEMENTED_AND_TESTED | New documentation added; it states assumptions and does not claim a formal proof |
| Research paper and exports | PARTIALLY_IMPLEMENTED | Evidence-grounded Markdown includes the measured benchmark, signed chain, commitment-opening, attack-scope, and limitation claims; DOCX/PDF must be regenerated after the latest manuscript changes. Not publication-ready |
| Full end-to-end model validation | IMPLEMENTED_NOT_TESTED | Model-dependent tests pass; no fresh full training/unlearning run was launched |

## Issues requiring follow-up

1. Establish independent, repeatable full-pipeline seeds (at least five) before
   calibrating the reference verifier or generalizing the MIA/contribution
   results.
2. Deploy the new chain for future events and externally retain its signed
   head checkpoint; legacy events cannot be retroactively authenticated.
3. Generate authenticated repeated references before making a calibrated
   unlearning-verification decision; current client-0 result remains
   INCONCLUSIVE.
4. Collect repeated events for the same client before claiming cross-event
   same-client composition; the current attack links only baseline/protected
   representations of one event.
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
