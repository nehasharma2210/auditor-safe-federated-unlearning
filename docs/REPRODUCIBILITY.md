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

To benchmark the signed certificate and registry operations on synthetic
records, run:

```powershell
python scripts/benchmark_certificate_registry.py --event-counts 1 10 50 100 --repeats 5
python scripts/benchmark_certificate_registry.py --event-counts 500 --repeats 5
```

Each command creates a new timestamped directory under
`logs/certificate_registry_benchmarks/`; completed repetitions are flushed to
the raw CSV and a failed run records its error and partial count. The benchmark
uses ephemeral Ed25519 keys and synthetic commitment salts, with a correctness
preflight before timing. It does not use or export issuer keys, historical
certificates, client partitions, or training data. The tested implementation
validates the growing chain and refreshes a checkpoint on each append, so the
500-event five-repeat run took about 13 minutes; median total append time was
158.6166 seconds and median full-chain verification was 0.3237 seconds. A
1,000-event result is not claimed unless run to completion with the configured
repetitions.
The current verified medians through 100 events and status for larger sizes
are recorded in the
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

The final post-change full test suite passed 200 tests; the exact validation
commands and focused-test count are recorded in
[`FINAL_COMPLETION_REPORT.md`](../research_finalization/FINAL_COMPLETION_REPORT.md).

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
The last full-suite count and the follow-up count are recorded in
`research_finalization/FINAL_COMPLETION_REPORT.md`; do not substitute a prior
test count for a new run. One historical client-0 retraining report records
964.96 seconds, but this single runtime is not a measured estimate for every
seed or partition. The requested five-seed IID/non-IID model study was not
started. No new independent-seed, non-IID, alternate-baseline, or repeated-
same-client results should be inferred from existing fixed-corpus artifacts.
