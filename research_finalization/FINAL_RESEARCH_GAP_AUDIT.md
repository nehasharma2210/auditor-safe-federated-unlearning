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
| Independent forgetting verification | Auditor-side checkpoint comparison and reference-evidence attestation API | Existing client-0 pair; accuracy gap 0.0186 and relative state distance 0.302084 | One unsigned reference, no five-seed calibration; actual forgetting remains inconclusive | Retain `INCONCLUSIVE`; do not treat signatures/commitments as forgetting evidence | Partial |
| Genuine repeated-same-client composition | Public-certificate analysis over ten paired event records | 1,000 resampling draws at each \(k=1,2,3,5,10\), one event per client | No repeat event for the same client; duplicating JSON or changing identities would be invalid | Do not synthesize records; block until genuine repeated-event data can be generated | No, not without new model runs |
| Multi-seed IID/non-IID model study | CIFAR-10 FedAvg, partitioning and FedEraser code | Existing one-seed IID artifacts; no verified five-seed, alpha .5/.1 result set | Required 15 seed/partition combinations and method comparisons are CPU intensive; no safe orchestrator isolates all outputs yet | Report as not run; estimate workload and preserve existing checkpoints | Not in this run |
| Unlearning baselines | FedEraser and exact retraining implementations | One client-0 reference comparison | No matched five-seed IID/non-IID evaluation or verified alternative baseline | Do not mislabel an unvalidated method; future controlled study required | Partial |
| Certificate-only and privileged attacks | MIA, contribution inference and certificate-composition modules | Raw ten-event MIA/contribution CSVs; composition report and controls | No repeated-event attack; metric-commitment attack not measured; fixed-corpus resampling is not independent-seed inference | Preserve threat-model distinctions and state unmeasured attacks | Partial |
| Statistical analysis | Per-event summaries and fixed-corpus resampling intervals | Raw trial outputs and summary files for composition | No per-training-seed distributions, inferential test, or cross-seed confidence interval | Avoid unsupported hypothesis tests; report only observed descriptive statistics | Partial |
| Certificate/registry scalability | Existing cryptographic operations and chain implementation | Synthetic five-repeat benchmark completed at 1, 10, 50, 100, and 500 events | No 1,000-event result; append cost grows because each append revalidates the growing chain and refreshes the checkpoint | Preserve failure artifacts; report only completed sizes and measured timings | Partial; 1–500 complete |
| Reproducible orchestration | Safe research runner records commands, logs, statuses and avoids retraining over existing outputs | Existing timestamped run manifests | It does not orchestrate a complete multi-seed/non-IID comparison or synthetic benchmark suite | Document current runner scope and expose benchmark command | Partial |
| Full tests and security validation | Pytest suites and security scenarios | Final post-change full suite 200 passed; focused selection 137 passed; adversarial scenarios covered | No current blocker for the tested code paths | Preserve exact commands/counts in completion report | Yes; validated |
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
experiment directory or checkpoint is overwritten. The full five-seed,
three-partition model study and genuine repeated-event composition study are
not launched in this CPU-only execution: the available single retraining
measurement already implies several CPU-hours for reference models alone,
with additional FedAvg/FedEraser jobs and no validated result-isolation runner.
The synthetic cryptographic benchmark and its correctness/security tests are
independent of those unavailable model runs and are executed separately.
