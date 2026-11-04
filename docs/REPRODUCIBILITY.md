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

To export the final Markdown manuscript to editable Word and PDF formats,
install the optional document-export tools and run:

```powershell
python -m pip install -r requirements-paper.txt
python scripts/export_research_paper.py
```

The exporter refuses to overwrite an existing DOCX or PDF.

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

The available machine reports four CPU cores and eight logical processors.
The project virtual environment is Python 3.13 with CPU PyTorch 2.15.0 and
torchvision 0.29.2. The complete test suite passes (172 tests). A new training
run was not launched because an existing global checkpoint and historical
outputs are present; the runner suppresses retraining to avoid overwriting
them. No new seeds, non-IID partitions, alternate datasets, or unlearning
baselines are claimed as completed by this verification workflow.
