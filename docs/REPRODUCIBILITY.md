# Reproducibility

## Configuration and environment

The current central configuration is `config/config.yaml`: CIFAR-10,
10 IID clients, seed 42, 10 FedAvg rounds, 2 local epochs, batch size 64,
learning rate 0.02, momentum 0.9, and weight decay 0.0005. The README and
historical paper draft contain older 5-round / 0.01 learning-rate text; use
the current YAML and record any deliberate changes.

Install PyTorch and torchvision using the official CPU/GPU instructions for
the selected platform, then install the project requirements:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Use the same Python interpreter for tests and experiments. Confirm that
`python -c "import torch; print(torch.__version__)"` succeeds before running
model-dependent tests or training.

## Existing pipeline commands

Run commands from the project root:

```powershell
python scripts/prepare_data.py
python scripts/train_federated_with_history.py
python scripts/request_deletion_federaser.py --client_id 3
python scripts/request_deletion.py --client_id 3
python scripts/generate_certificates.py --client_ids 0 1 2 3
python scripts/run_ablation.py
python scripts/compare_baseline_protected.py --n_values 1 2 3 5 10
```

These legacy scripts use fixed output paths. Preserve existing models, logs,
and result files before invoking a command that writes to one of those paths.
Do not treat their presence as proof that an experiment can be reproduced
from scratch.

## Safe verification workflow

```powershell
python scripts/run_security_tests.py
python scripts/run_complete_research.py
python scripts/run_complete_research.py --full-tests
```

The security test runner writes a per-case CSV and refuses to overwrite an
existing report. The research runner snapshots the YAML configuration and
writes logs plus a JSON manifest under a unique
`logs/research_runs/<run-id>/` directory. It verifies available Ed25519 and
HMAC snapshots and commitment openings without printing or persisting key or
salt material. It suppresses retraining when a checkpoint already exists.
`--full-tests` runs the legacy suite; it may be blocked by model-runtime
dependencies.

To compare the existing client-0 FedEraser checkpoint with its saved
retraining reference, without launching training:

```powershell
python scripts/compare_reference_checkpoints.py
```

The script writes a timestamped report under `logs/research_runs/`, verifies
the candidate checkpoint against the Event 1 baseline model hash, measures
relative floating-state L2 distance and held-out CIFAR-10 test accuracy, and
records whether the reference was bound into the historical certificate.
The output is descriptive and remains `INCONCLUSIVE` without trusted
reference-training provenance and multi-seed calibration.

To run the public-certificate composition experiment:

```powershell
python scripts/run_certificate_composition_attack.py
```

The YAML configuration is `config/composition_attack.yaml`. The command
samples \(k=1,2,3,5,10\) from the ten paired baseline/protected event records
for 1,000 repetitions per size and creates a unique output folder under
`logs/composition_attack/`. It writes raw trial CSVs, summary CSV/JSON,
identity and linkage plots, a run manifest, and an interpretation report.
The runner ignores HMAC sidecars and filenames and never reads salts or model
weights. The local legacy registry is used only as explicitly labelled
auxiliary information; it maps one event. The experiment has one event per
client, so it does not measure repeated same-client linkage. Its resampling
intervals are not independent-seed confidence intervals.

## Federated model experiments

The research runner is the non-overwriting alternative to legacy scripts with
fixed output paths. It writes one timestamped run directory under
`logs/research_pipeline/`, records the source configuration and CIFAR-10
archive SHA-256, preserves per-round RNG/model checkpoints, and resumes only
when the manifest configuration and dataset archive SHA-256 match exactly.
New training checkpoints use PyTorch's restricted `weights_only=True` loader.
Legacy NumPy RNG arrays are accepted only through a narrow safe-global
allowlist; new checkpoints encode NumPy state using tensors and primitives.
The runner is CPU-only: models and batches remain on CPU, and CUDA RNG state
is not checkpointed. Reproducibility is intended for the same software/runtime
configuration, not bit-for-bit across arbitrary hardware or library versions.

```powershell
python scripts/run_full_research_pipeline.py --smoke-test
python scripts/run_full_research_pipeline.py --pilot
python scripts/run_full_research_pipeline.py --full --seeds 42 43 44 45 46
```

The smoke test uses 8 examples per client, one round, one local epoch, and
128 test examples across IID and symmetric class-wise Dirichlet alpha 0.5 and
0.1. It validates orchestration only. The pilot runs the configured 10-round,
2-epoch IID experiment for seed 42. The full command above runs seeds 42–46
for all three partition strategies. The `--seeds` override is recorded in the
run manifest; resume with the identical seed list. Each cell
trains FedAvg, FedEraser for target client 0, and a retraining reference from
scratch with client 0 excluded. The paired models share their partition,
architecture, optimizer, rounds, and initialization seed. No alternative
approximate baseline is claimed.

The measured seed-42 full-config cell is preserved at
`logs/research_pipeline/20261104T164325Z_2b674644/`. It took 4,465.70 seconds
(74.43 minutes) and produced global test accuracies 0.691 (original), 0.1995
(FedEraser), and 0.702 (retraining). This one-seed comparison is descriptive
and does not establish forgetting. A linear estimate for the 15-cell full
matrix is 18.6 hours if every cell takes the same time; the active matrix is
being resumed from its preserved checkpoint, and its incomplete cells are not
results.

Dirichlet partitioning assigns each class independently: draw client
proportions from a symmetric Dirichlet distribution with concentration alpha,
then distribute that class's examples by a multinomial draw. Alpha 0.1 is
expected to be more class-skewed than alpha 0.5; IID uses a uniform shuffle and
equal-size split. The partition hash and class counts are recorded per cell.
The experimental runner does not overwrite `data/partitions/`.

To resume an interrupted run, pass its existing run directory and exactly the
same mode/configuration. Resume verifies the local CIFAR-10 archive SHA-256
before loading the dataset; a missing, unhashed, or changed archive is
rejected rather than silently accepted.

```powershell
python scripts/run_full_research_pipeline.py --pilot --resume logs/research_pipeline/<run-id>
```

For the seed-42-through-46 full matrix:

```powershell
python scripts/run_full_research_pipeline.py --full --seeds 42 43 44 45 46 --resume logs/research_pipeline/<run-id>
```

The runner atomically replaces the per-round checkpoint only after saving its
round updates; an interrupted write leaves the previous complete checkpoint
intact. It restores Python, NumPy, and PyTorch CPU RNG states before
continuing. Its `raw_metrics.csv`, `aggregated_summary.json`, and
`paired_tests_holm.json` keep per-seed observations, Student-t confidence
intervals, paired FedEraser/retraining tests, and Holm correction distinct.
The communication column is an estimate based on one full model download and
upload per participating client and round; no network traffic is measured.
Peak process RSS is measured through Windows process counters (or `resource`
on POSIX).

The genuine repeated-client pilot is separate:

```powershell
python scripts/run_repeated_client_composition.py
```

It trains ten small IID models with the same fixed client partition and
distinct training seeds, then creates one fresh FedEraser deletion event per
client per model. The resulting 100 protected certificates have contiguous
sequences, unique opaque IDs, individual Ed25519 signatures, and a signed
hash-chain checkpoint. The latest run is preserved at
`logs/repeated_client_pilot/20261105T051541Z_7b525587/`; it was executed after
the seed-before-model-initialization fix, so each recorded model seed controls
its FedAvg initialization. The earlier November 4 run is preserved, but its
initial weights were not tied to the recorded seed labels. Treat the latest
run as a reproducible low-data cryptographic/composition pilot, not a
full-data forgetting or privacy-generalization study. All signatures,
commitment openings (checked in memory), and the registry verified. All
certificates recorded a `FAIL` outcome. The identity guesser scored 8.8%
(88/1,000; 10% random chance). Same-client linkage uses balanced
same-client/different-client samples at \(k=2,3,5,10\), matched on the same
model seeds; \(k=1\) is not a pairwise linkage test. Commitment- and
original-model-hash-equality rules had balanced accuracy 0.50 at each tested
\(k\). The default is deliberately a low-data pipeline pilot (8 training
examples per client, one round/epoch, 128 test examples), not a full CIFAR-10
privacy or forgetting result. It measures the same client across separately
trained model generations, not sequential deletion of one checkpoint. Ground-truth
labels and raw metrics are written only under `research_evaluation/`;
commitment salts and the ephemeral private key are never persisted. The public
attacker is not given model weights, partitions, salts, or the ground-truth
file.

To benchmark the signed certificate and registry operations on synthetic
records, run:

```powershell
python scripts/benchmark_certificate_registry.py --event-counts 1 10 50 100 --repeats 5
python scripts/benchmark_certificate_registry.py --event-counts 500 --repeats 5
python scripts/benchmark_certificate_registry.py --event-counts 1000 --repeats 2
```

Each command creates a new timestamped directory under
`logs/certificate_registry_benchmarks/`; completed repetitions are flushed to
the raw CSV and a failed run records its error and partial count. The benchmark
uses ephemeral Ed25519 keys and synthetic commitment salts, with a correctness
preflight before timing. It does not use or export issuer keys, historical
certificates, client partitions, or training data. The tested implementation
validates the growing chain and refreshes a checkpoint on each append, so the
500-event five-repeat run took about 13 minutes; median total append time was
158.6166 seconds and median full-chain verification was 0.3237 seconds. The
two-repeat 1,000-event run completed its correctness preflight and both
repetitions. Median append time was 857.128957 seconds [Q1 722.379528, Q3
991.878387], equivalent to a derived 1.17 events/second; full-chain
verification took 0.541654 seconds [Q1 0.494535, Q3 0.588773]. Peak
Python-traced allocation had a 6,309,237-byte median and 6,336,182-byte
maximum. The append times were 587.630 and 1,126.628 seconds, so two runs
show substantial timing variability. This is a feasibility measurement, not
a stable scaling estimate. Python `tracemalloc` does not measure total process
RSS or native allocations. Exact artifacts and the final scope/limitations are
recorded in
[`FINAL_PROJECT_STATUS.md`](../FINAL_PROJECT_STATUS.md) and
[`logs/certificate_registry_benchmarks/20261105T044504254137Z/`](../logs/certificate_registry_benchmarks/20261105T044504254137Z/).
The verified medians through 100 and 500 events are recorded in the
[`final evidence matrix`](../research_finalization/FINAL_EVIDENCE_MATRIX.md)
and the computational-overhead table in the manuscript. These timings are
specific to this CPU/runtime and are not production-service latency estimates.

To reproduce the descriptive per-event membership-inference intervals from
the preserved raw CSV:

```powershell
python scripts/summarize_mia_results.py
```

The output includes the input SHA-256, event-row count, mean, sample standard
deviation, and Student-t interval. It explicitly treats the unit as an event
row, not an independent training seed, and runs no hypothesis test or
population-level inference.

The latest full and focused test counts, compilation, and static checks are
recorded in [`FINAL_PROJECT_STATUS.md`](../FINAL_PROJECT_STATUS.md).

To export the final Markdown manuscript to editable Word and PDF formats,
install the optional document-export tools and run:

```powershell
python -m pip install -r requirements-paper.txt
python scripts/export_research_paper.py
```

The exporter refuses to overwrite an existing DOCX or PDF.
After deliberate manuscript changes, use `--overwrite` and validate both
exports; the current validation outcome is recorded in the completion report.

## Checkpoints, failures, and outputs

- Checkpoint existence is not enough to establish checkpoint validity. The
  runner reports a blocked validation if the configured PyTorch runtime
  cannot load.
- Training is not started automatically. If outputs exist, the runner will
  report that training could overwrite them and stop.
- Every run records the command, return code, status, and a captured log.
  Failed tasks remain failures; missing results are not imputed.
- Run folders and reports are non-overwriting. Copy/archive a run explicitly
  before replacing or comparing it.
- The protected issuer database, salts, HMAC key, and Ed25519 private key
  must be backed up only as encrypted, access-controlled issuer material.

## Current execution limits

The available machine is an Intel i5-1135G7 with four cores and eight logical
processors; CUDA is unavailable. The project virtual environment is Python
3.13.5 with CPU PyTorch 2.15.0 and torchvision 0.29.2. The local CIFAR-10
archive SHA-256 is
`6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`.
The latest complete suite passes 247 tests; the focused pipeline/security
selection passes 85 tests. Python `compileall` and `git diff --check` also
passed. The FedEraser calibration floor is 0.9 for IID and 0.0 for Dirichlet
partitions; regression tests cover this handling, but non-IID calibration
against multi-seed references is still pending. Earlier counts are historical and recorded separately in
`research_finalization/FINAL_COMPLETION_REPORT.md`. One historical client-0 retraining report records
964.96 seconds, but this single runtime is not a measured estimate for every
seed or partition. The requested five-seed IID/non-IID model study is now
running in the resumable directory recorded in `FINAL_PROJECT_STATUS.md`; no
new independent-seed or non-IID result is available yet. No alternate-baseline
or repeated-same-client result should be inferred from existing fixed-corpus
artifacts.
