# Final Project Status

**Audit date:** 2026-11-05
**Project:** Auditor-Safe Proof-of-Federated-Unlearning
**Git branch/base:** `main`, `381ebdf`
**Execution:** Windows 11, Python 3.13.5, CPU PyTorch 2.15.0, torchvision 0.29.2
**Repository state:** The worktree was already dirty. Existing edits and historical evidence were preserved; no commit or push was made.

## Executive status

| Area | Status | Basis |
|---|---|---|
| Implementation | **INCOMPLETE overall** | Certificate protections, signed event chain, archive validation, checkpoint recovery and CPU reproducibility paths are implemented. The system does not provide verified training, formal privacy, or a proof of forgetting. |
| Testing | **COMPLETE for the current test inventory** | Focused selection: 85 passed (including 23 research-pipeline tests). Complete pytest suite: 247 passed. Python compilation and `git diff --check` passed. This does not certify untested behaviors or experimental claims. |
| Experimental evaluation | **IN PROGRESS / INCOMPLETE** | The requested 15-cell matrix (seeds 42–46 across IID and Dirichlet alpha 0.5/0.1) is running in a new resumable directory; no cell is yet marked complete in its manifest. Calibrated unlearning evaluation remains pending. |
| Security evaluation | **INCOMPLETE** | Tested certificate/registry tampering is covered, but stronger attacks, external checkpoint anchoring, formal privacy and malicious-issuer measurement truth remain unresolved. |
| Publication readiness | **NOT READY** | Results are narrow and mostly exploratory; full multi-seed/non-IID evaluation, an independent forgetting basis, a broader related-work review and additional attack evaluation remain necessary. |

## Existing implementation and completed changes

- Baseline certificates expose `forget_client_id`; this is the demonstrated
  weakness. Protected certificates suppress raw metric fields, use keyed
  client commitments, and support salted metric commitments and selective
  opening checks.
- Ed25519 signatures authenticate signed certificate bytes. The append-only
  event registry binds event sequence, event ID, certificate digest and
  previous-event hash. Signed checkpoints bind chain count/range/head.
  Adversarial tests cover deletion, modification, insertion, reordering,
  digest mismatch, stale/altered checkpoints and rollback against a retained
  external head. The existing legacy registry and historical records were
  not rewritten or backfilled.
- Event 1's original candidate salt was found among preserved artifacts. It
  matches the protected certificate, client commitment and all 15 baseline
  metric commitments. The earlier 9/10 opening count was registry-scoped: the
  private SQLite registry has no sequence-1 row. The historical inventory
  CSV was not rewritten, and the original salt was not regenerated. Since
  the candidate is accessible, treat it as exposed.
- `_fit_fedavg()` now calls `set_seed(seed)` before model construction.
  Regression tests cover same-seed initial-parameter equality, different-seed
  initializations, RNG restoration and interrupted/resumed training parity.
- FedEraser's calibration-factor lower bound now follows the partition regime:
  0.9 for IID and 0.0 for Dirichlet partitions. Four regression cases cover
  both bounds and clipping. This is an implementation correction, not
  empirical calibration or evidence of forgetting.
- Training checkpoints preserve Python, NumPy and PyTorch CPU RNG states,
  use restricted `weights_only=True` loading (with a narrow legacy NumPy
  allowlist), validate required fields/schema, and are atomically replaced.
  Resume requires a matching CIFAR-10 archive SHA-256. The runner is CPU-only;
  CUDA training and CUDA RNG-state restoration are not implemented.
- The full-config comparison's historical result directory was not
  regenerated after fixing seed order. The new, separate November 5
  repeated-client pilot was run after the fix; it does not replace the
  historical full-config comparison.

## Verified experimental results

### Full-config training and independent unlearning comparison

The preserved run at
[`logs/research_pipeline/20261104T164325Z_2b674644/`](logs/research_pipeline/20261104T164325Z_2b674644/)
contains one full-config IID seed-42 comparison. Original/FedEraser/exact
retraining test accuracy was **0.691 / 0.1995 / 0.702**. The absolute
FedEraser-to-retraining accuracy gap was **0.5025** and relative floating
state L2 distance was **1.17425**; runtime was **4,465.70 seconds**
(74.43 minutes).

This run predates the seed-before-model fix: its recorded seed did not control
initial model parameters. It is an historical, uncontrolled observation, not
a causal comparison and not evidence that FedEraser did or did not forget the
target client. The auditor-side reference predicate remains
`INCONCLUSIVE`: there is no authenticated training provenance or multi-seed
calibration. No second approximate unlearning baseline was validated.

The requested five-seed, three-partition study (IID, Dirichlet alpha 0.5 and
0.1; seeds 42–46, 15 cells) is running at
[`logs/research_pipeline/full_matrix_20261105_1103/20261105T053547Z_66cec7af/`](logs/research_pipeline/full_matrix_20261105_1103/20261105T053547Z_66cec7af/).
It was resumed from its preserved two-round checkpoint after the FedEraser
calibration correction. At the latest check, `iid__seed_42` remained
`running`, and its atomic checkpoint recorded 4 of 10 FedAvg rounds; no cell
had yet been marked complete. The run is resumable with the same full mode, seed list,
configuration and archive hash. One earlier full-config cell took 74.43
minutes; the linear 18.6-hour estimate is only a planning estimate. No
historical results were regenerated.

### Repeated-client certificate pilot

The latest run is
[`logs/repeated_client_pilot/20261105T051541Z_7b525587/`](logs/repeated_client_pilot/20261105T051541Z_7b525587/).
It used 10 independent model seeds, a fixed IID partition, 10 clients, 8
training examples per client, 1 round, 1 local epoch and a 128-example test
subset. The dataset archive SHA-256 was
`6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`.
The 100 event IDs and sequences were unique/contiguous; the signed chain
verified from sequence 1 through 100. Certificates, signatures and in-memory
commitment openings were checked by the generator. All 100 reported
verification outcomes were `FAIL`.

Uniform identity guessing was **88/1,000 (8.8%)**, against 10% random chance.
For \(k=2,3,5,10\), the tested matched commitment-equality and
original-model-hash-equality rules each had TPR/FPR 0/0 and balanced accuracy
0.50. Across all pairs, commitment equality had TPR/FPR 0/0; model-hash
equality had TPR 0, FPR 0.10 and balanced accuracy 0.45 because it linked
same-seed cohorts rather than same clients. Pairwise observations overlap.
This is a low-data certificate/composition pilot, not sequential deletion
from one checkpoint, full-data forgetting evidence, a population estimate,
or a test of stronger linkers. Runtime was **172.72 seconds**; measured peak
working set was **1,004,584,960 bytes**. Salts and the ephemeral private key
were not persisted.

### Synthetic registry benchmark

The two-repeat 1,000-event result is preserved at
[`logs/certificate_registry_benchmarks/20261105T044504254137Z/`](logs/certificate_registry_benchmarks/20261105T044504254137Z/).
Correctness preflight passed. Median total append time was **857.128957 s**
(raw repetitions 587.630 and 1,126.628 s; Q1 722.379528, Q3 991.878387),
derived throughput was **1.17 events/s**, full-chain verification was
**0.541654 s** (Q1 0.494535, Q3 0.588773), and median peak Python-traced
allocation was **6,309,237 bytes**. Two repetitions are insufficient for a
stable scaling estimate; `tracemalloc` is not process RSS. Append timings
include the growing-log validation/checkpoint behavior and are not production
latency.

## Security claims and boundaries

- **Integrity/authenticity:** Signatures and signed checkpoints authenticate
  exact bytes from signing time under trusted key custody. They do not prove
  that an issuer's measurements were honestly or correctly computed.
- **Commitment consistency:** A matching opening shows that a supplied value
  is consistent with the commitment and salt. It does not prove the metric was
  correctly measured or that forgetting occurred. Event 1's candidate salt
  is exposed.
- **Actual forgetting:** Not established. The comparison to a retrained
  reference is descriptive and uncalibrated; hashes, signatures and
  certificates alone do not prove removal of client influence.
- **Privacy:** No differential privacy, zero-knowledge proof, formal
  unlinkability bound or formal privacy guarantee is implemented. Baseline
  certificates directly disclose client ID. Protected certificates still
  expose metadata and depend on secret salt handling.
- **Rollback:** Removing both local log and checkpoint requires a separately
  retained trusted head to detect rollback. Historical registries are not
  retroactively chained.
- **Threat separation:** The perfect contribution-inference result relies on
  privileged model/partition access; it is not a certificate-only result.
  Certificate-only and privileged attacks must not be conflated.

## Validation and reproduction commands

Run from the nested project root:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_research_pipeline.py tests\test_repeated_client_composition.py tests\test_security_complete.py tests\test_deletion_request.py -q
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m compileall -q certificates data scripts tests training unlearning
git diff --check
```

Latest results: **85 focused tests passed in 11.62 s** (23 research-pipeline
tests passed in 6.32 s); **247 complete tests passed in 31.47 s**;
compilation passed; `git diff --check` passed.

Useful reproduction commands (each new experiment writes to a unique output
directory; do not overwrite historical artifacts):

```powershell
.\.venv\Scripts\python.exe scripts\run_full_research_pipeline.py --smoke-test
.\.venv\Scripts\python.exe scripts\run_full_research_pipeline.py --pilot
.\.venv\Scripts\python.exe scripts\run_full_research_pipeline.py --full --seeds 42 43 44 45 46
.\.venv\Scripts\python.exe scripts\run_repeated_client_composition.py
.\.venv\Scripts\python.exe scripts\benchmark_certificate_registry.py --event-counts 1000 --repeats 2
.\.venv\Scripts\python.exe scripts\export_research_paper.py --overwrite
```

The current full matrix is in progress. Resume it using the run directory above
and the exact same `--full --seeds 42 43 44 45 46` arguments if interrupted.
Do not treat incomplete cells as results.

## Paper and documentation

The authoritative manuscript is
[`paper/FINAL_RESEARCH_PAPER.md`](paper/FINAL_RESEARCH_PAPER.md). Editable
exports are [`paper/FINAL_RESEARCH_PAPER.docx`](paper/FINAL_RESEARCH_PAPER.docx)
and [`paper/FINAL_RESEARCH_PAPER.pdf`](paper/FINAL_RESEARCH_PAPER.pdf).
The completion report, evidence matrix, research gap audit, reproducibility
guide, threat model and security-property documentation provide linked detail.
DOCX/PDF exports were regenerated from the final Markdown. The DOCX archive
integrity and extracted current text were checked; the PDF header, EOF marker
and 10 page objects were checked. PDF text extraction was unavailable in the
environment.

## Changed and generated paths

The relevant source/test paths in the final worktree are
[`scripts/run_full_research_pipeline.py`](scripts/run_full_research_pipeline.py),
[`scripts/run_repeated_client_composition.py`](scripts/run_repeated_client_composition.py),
[`tests/test_research_pipeline.py`](tests/test_research_pipeline.py),
[`tests/test_repeated_client_composition.py`](tests/test_repeated_client_composition.py),
[`tests/test_security_complete.py`](tests/test_security_complete.py),
[`tests/test_deletion_request.py`](tests/test_deletion_request.py), and
[`unlearning/deletion_request.py`](unlearning/deletion_request.py).

Updated documentation and research outputs are
[`README.md`](README.md),
[`docs/CERTIFICATE_SECURITY_MATRIX.md`](docs/CERTIFICATE_SECURITY_MATRIX.md),
[`docs/FORMAL_PROBLEM.md`](docs/FORMAL_PROBLEM.md),
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md),
[`docs/SECURITY_PROPERTIES.md`](docs/SECURITY_PROPERTIES.md),
[`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md),
[`paper/FINAL_RESEARCH_PAPER.md`](paper/FINAL_RESEARCH_PAPER.md),
[`paper/FINAL_RESEARCH_PAPER.docx`](paper/FINAL_RESEARCH_PAPER.docx),
[`paper/FINAL_RESEARCH_PAPER.pdf`](paper/FINAL_RESEARCH_PAPER.pdf),
[`research_finalization/ADDITIONAL_EXPERIMENT_PLAN.md`](research_finalization/ADDITIONAL_EXPERIMENT_PLAN.md),
[`research_finalization/FINAL_COMPLETION_REPORT.md`](research_finalization/FINAL_COMPLETION_REPORT.md),
[`research_finalization/FINAL_EVIDENCE_MATRIX.md`](research_finalization/FINAL_EVIDENCE_MATRIX.md),
[`research_finalization/FINAL_RESEARCH_GAP_AUDIT.md`](research_finalization/FINAL_RESEARCH_GAP_AUDIT.md),
[`research_finalization/PROJECT_AUDIT.md`](research_finalization/PROJECT_AUDIT.md),
and this status report.

The final worktree also contains carried-forward, already-dirty changes in
[`config/config.yaml`](config/config.yaml), [`data/partition.py`](data/partition.py),
and other paths; these were preserved, not reset. Experiment artifacts remain
in the cited timestamped benchmark, repeated-client, composition and research
pipeline directories under `logs/`. No files were staged, committed or pushed.

## Remaining work

1. Complete and validate all 15 currently running IID/Dirichlet cells,
   retaining every cell and any failure manifest separately.
2. Diagnose the large historical FedEraser/retraining discrepancy in a
   properly seeded, calibrated comparison; authenticate reference provenance.
3. Test an independently validated alternative unlearning baseline or record
   why it cannot be integrated.
4. Evaluate sequential same-checkpoint deletion, stronger certificate
   linkage and protected-metric inference, with confidence intervals based on
   independent training seeds where appropriate.
5. Add external signed-head publication/retention, key lifecycle controls,
   broader datasets and a deeper related-work/citation review.
