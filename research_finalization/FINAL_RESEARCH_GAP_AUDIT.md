# Final Research Gap Audit

Audited 2026-11-04 against the current `main` checkout at `f4b4b89`.
Historical outputs and user data were preserved. No commit, push, cleanup, or
training run was performed during this audit.

## Repository and evidence state

- The Git root is the nested project directory. The initial worktree had no
  tracked or staged changes; it contained untracked
  `logs/composition_attack/20261104T144257Z/`,
  `logs/composition_attack/20261104T144454Z/`, and
  `logs/ten_event_backups/`. These are preserved. The backup directory is now
  ignored by `.gitignore` without deleting it.
- The repository has an active `.gitignore` policy for raw data, partitions,
  model checkpoints, private certificate material, signature/HMAC sidecars,
  salts, and issuer metadata. Private material was identified by location
  only; secret values were not opened, copied, printed, or exported.
- Local CIFAR-10 archive and extracted batches are present under
  `data/raw/`; ten partition JSON files and one metadata file are present.
  Model checkpoints are present under ignored `models/saved/`. The private
  issuer directory and historical salt-bearing certificate files are present
  and remain excluded from ordinary result exports.
- The active environment is Python 3.13.5, CPU PyTorch 2.15.0 and torchvision
  0.29.2; CUDA is unavailable. The machine is an Intel i5-1135G7 with four
  cores and eight logical processors.
- Existing training evidence records 964.96 seconds for one client-0
  retraining reference. Fifteen exact references for five seeds across three
  partition conditions would therefore require about four CPU-hours if that
  single recorded runtime were representative, before adding FedAvg and
  FedEraser runs. This is a planning estimate, not a measured runtime for the
  requested full experiment.
- The correct public-certificate experiment is
  `logs/composition_attack/20261104T145149Z/`. The two earlier untracked
  folders are preserved but are not the final result.

## Requirement-by-requirement audit

| Research requirement | Existing implementation | Existing evidence | Remaining gap | Planned action | Feasible now |
|---|---|---|---|---|---|
| Repository, branch, worktree, and secret hygiene | Git repository, `.gitignore`, separated private certificate directory | Initial status, root listing, ignore rules, file counts | Backup directory was not ignored; no tracked worktree changes at audit start | Add a narrow ignore rule; preserve all untracked files and secrets | Yes; done |
| Baseline/protected certificate lifecycle | Certificate generators, keyed client commitments, metric commitments, issuer registry | Historical ten-event artifacts; generator and certificate tests | No clean-room re-generation; existing secrets/checkpoints make a destructive rerun unsafe | Retain historical records; verify code behavior through tests and existing snapshots | Partial |
| Canonical signature and certificate authenticity | Ed25519 detached signatures, canonical JSON, key identifiers | Existing 41 signatures; signature/adversarial tests | No managed trust-store, rotation/revocation protocol, or trusted timestamp service | Document the key-distribution boundary; add targeted tests only where missing | Partial |
| Signed append-only event chain | Ed25519-signed chain records and signed head checkpoints | Adversarial chain tests; previous 20-scenario run | Append path needed pre-write validation for malformed/reused identifiers; rollback of both log and trusted anchor needs external freshness | Reject malformed/reused IDs before mutation; test stale checkpoint; document external-anchor requirement | Yes; implemented and tested |
| Commitment openings | Client HMAC and metric SHA-256 opening helpers | Ten event openings verified; Event 1's 15 metrics verified with preserved candidate | Historical CSV remains registry-scoped and says 9/10; Event 1 salt is compromised | Keep the CSV unchanged, explain discrepancy and exposure; never publish salt | Yes; documented |
| Independent forgetting verification | Auditor-side checkpoint comparison and reference-evidence attestation API | Historical Event 1 pair plus a new full-config seed-42 cell; latest FedEraser/retraining accuracy 0.1995/0.702, gap 0.5025, relative state distance 1.17425 | No authenticated training attestation or multi-seed calibration; actual forgetting remains inconclusive | Retain `INCONCLUSIVE`; treat the large discrepancy as descriptive, not proof | Partial |
| Genuine repeated-same-client composition | Protected-certificate generator and balanced equality-rule analysis | 100 actual signed certificates across 10 seeds and 10 clients; 1,000 trials per class at \(k=2,3,5,10\); identity guesses 8.8% | Low-data (8 samples/client), one event per client per independent model; all outcomes `FAIL`; no sequential same-checkpoint deletion or stronger attack | Preserve public/private separation and report fixed-corpus limits | Partial; pilot complete |
| Multi-seed IID/non-IID model study | CIFAR-10 FedAvg, Dirichlet partitioning, FedEraser, retraining, isolated resumable runner | Historical full-config IID seed-42 cell; requested seeds 42–46 run at `logs/research_pipeline/full_matrix_20261105_1103/20261105T053547Z_66cec7af/` | Resumed from the preserved two-round checkpoint after correcting the non-IID FedEraser calibration floor; `iid__seed_42` running and no cell complete at last inspection | Do not claim results until each cell artifact and manifest state is complete; resume with exact settings | In progress |
| Unlearning baselines | FedEraser and exact retraining implementations | Historical seed-42 IID comparison plus client-0 pair; corrected full matrix is running | Historical initialization was uncontrolled; no calibrated decision thresholds or verified alternate baseline | Report the observation, do not claim forgetting. Do not introduce an unvalidated method as a baseline; complete the matched multi-seed study first | Partial |
| Certificate-only and privileged attacks | MIA, contribution inference, and certificate-composition modules | Existing MIA/contribution CSVs; fixed-corpus composition; 100-event repeated-client pilot | Repeated pilot tests only identity guessing and two equality rules; metric inference and stronger attacks remain unmeasured | Keep certificate-only and privileged-model claims separate | Partial |
| Statistical analysis | Per-event summaries and fixed-corpus resampling intervals | 1,000 repeated same-client/different-client draws per \(k\); all 4,950 event-pair comparisons | Draws/pairs overlap; no independent full-training-seed distributions or population intervals | Report confusion counts and Wilson intervals as descriptive only | Partial |
| Certificate/registry scalability | Existing cryptographic operations and chain implementation | Five-repeat benchmark at 1, 10, 50, 100, and 500 events; two-repeat 1,000-event benchmark completed | Append cost grows because each append revalidates the growing chain and refreshes the checkpoint; 1,000-event append times varied substantially | Report exact timings, derived throughput, repeat count, and Python-traced memory limitation; avoid stable scaling claims | Partial; 1–1,000 synthetic sizes tested |
| Reproducible orchestration | Full research runner isolates/resumes cells and writes hashes, checkpoints, metrics, and estimates; repeated-client runner writes protected certificates and chain | Three-partition smoke run, one full-config cell, completed 100-event pilot, and new 15-cell run in progress | Latest run status at the manifest and output directory | Preserve run directories and do not infer full-matrix results from smoke/pilot runs | In progress |
| Full tests and security validation | Pytest suites and security scenarios | Latest full suite 247 passed; latest focused security/research selection 85 passed; adversarial scenarios covered | No current blocker for tested paths | Preserve exact commands/counts in completion report | Yes; validated |
| Manuscript, exports and evidence traceability | Final Markdown, regenerated DOCX/PDF, final evidence matrix | DOCX archive integrity, added ethics/RFC text, and 9-page PDF structure validated | Broad literature review and future experiments remain; manuscript is not submission-ready | Keep claims linked to raw files; complete only measured benchmark rows | Yes; exports validated |

## Security review boundary

The mechanisms authenticate specific bytes and detect tested modifications.
They do not establish that the issuer computed metrics honestly or that a
model has forgotten a client. Hash-chain rollback is detectable only when
checked against an independently retained trusted head/checkpoint; replacing
both local files with an older valid pair cannot be detected from those files
alone. Commitment hiding depends on keeping the relevant salt secret; the
historical Event 1 candidate is exposed.

## Feasibility decision

The existing ten-event public-certificate result is not rerun. No historical
experiment directory or checkpoint is overwritten. The low-data repeated-event composition pilot and one full-config IID seed-42
cell were completed in isolated output directories. The full five-seed,
three-partition matrix was not launched: the measured cell took 74.43 minutes,
which gives a linear 18.6-hour estimate for 15 cells if representative. This
is a planning estimate, not a measured full-study duration. The synthetic
cryptographic benchmark and its correctness/security tests remain separate
from model-training measurements.

## Follow-up audit (2026-11-05)

The source audit found and fixed an initialization-order reproducibility bug:
`_fit_fedavg()` now seeds before constructing the model. The pipeline also
stores/restores Python, NumPy, and PyTorch CPU RNG states with restricted
checkpoint loading, and validates the CIFAR-10 archive SHA-256 before resume.
The existing full-config cell was not regenerated; its recorded seed did not
control its model initialization, so its FedAvg/FedEraser/retraining values
remain historical, uncalibrated observations. The repeated-client pilot was
rerun after the initialization fix at
`logs/repeated_client_pilot/20261105T051541Z_7b525587/`; its ten model seeds
control initialization, but it remains a low-data certificate/composition
pilot, not a full-config forgetting comparison. The requested full matrix is
now running at `logs/research_pipeline/full_matrix_20261105_1103/`; its initial
manifest marks the first cell as running and contains no completed cells yet.
The CPU-only pipeline does not claim CUDA RNG reproducibility.

The bounded two-repeat 1,000-event synthetic benchmark completed with a
passing correctness preflight. Median append time was 857.128957 seconds
[Q1 722.379528, Q3 991.878387], derived throughput 1.17 events/second, and
full-chain verification 0.541654 seconds [Q1 0.494535, Q3 0.588773]. The two
append observations (587.630 and 1,126.628 seconds) vary substantially.
Peak memory is Python-traced allocation, not process RSS. This establishes
feasibility at 1,000 synthetic events only; it is not a stable scaling model
or a production-performance claim.

The latest validation passed 81 focused pipeline/security tests and 243 tests
in the complete suite; Python compilation and `git diff --check` also passed.
