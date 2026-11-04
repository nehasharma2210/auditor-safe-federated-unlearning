# Auditor-Safe Proof-of-Federated-Unlearning

> Measuring Disclosure and Verifiability in Federated Unlearning Certificates

---

## Research Overview

This project measures direct identity disclosure and cross-format metadata
linkage in the available federated-unlearning certificate corpus. Repeated
events for the same client are not available, so same-client composition is
left unevaluated.
The core contributions are:

1. Empirical measurement of **privacy leakage from a single unlearning certificate**
2. **Public-certificate composition measurements** with random and shuffled
   controls
3. **Certificate ablation** — identifying which fields drive leakage
4. A **minimally disclosing protected certificate** that reduces leakage while preserving verifiability
5. Joint evaluation of **privacy, verifiability, utility, and efficiency**

---

## Research Question

> "Can we verify that a client has been forgotten without revealing more about
> that client through repeated verification?"

---

## Pipeline

```
CIFAR-10
→ IID client partitioning (10 clients)
→ Local CNN training
→ FedAvg (10 rounds, with random-crop and horizontal-flip augmentation)
→ Training-history storage (per-client per-round weight deltas)
→ Client deletion request
→ Federated unlearning: FedEraser (approximate) + Full retrain (reference)
→ Unlearning verification (accuracy, F1, forgetting score, weight divergence)
→ Certificate generation (baseline + protected)
→ Single-certificate attacks (MIA + contribution inference)
→ Public-certificate identity and metadata-linkage analysis
→ Certificate ablation study
→ Protected certificate evaluation
→ Final comparison
```

---

## Project Structure

```
auditor-safe-federated-unlearning/
├── config/
│   └── config.yaml                    # Central configuration
├── data/
│   ├── download.py                    # CIFAR-10 download/load
│   ├── partition.py                   # IID partitioning + JSON persistence
│   ├── preprocess.py                  # Transform pipelines
│   └── partitions/                    # Generated JSON partition files
├── models/
│   └── cnn.py                         # CIFAR10CNN (2,184,202 params)
├── training/
│   ├── fedavg.py                      # Weighted FedAvg aggregation
│   ├── local_train.py                 # Per-client local SGD
│   └── evaluate.py                    # Global test-set evaluation
├── unlearning/
│   ├── deletion_request.py            # DeletionRequest dataclass + JSON
│   ├── federaser.py                   # FedEraser + HistoricalUpdates
│   ├── retrain.py                     # Exact unlearning (retrain reference)
│   └── verify_unlearning.py           # Comparison metrics + CSV output
├── certificates/
│   ├── certificate.py                 # Baseline certificate + SHA-256 hashing
│   ├── protected_certificate.py       # Minimally disclosing protected cert
│   └── ablation.py                    # Certificate variant generation
├── attacks/
│   ├── membership_inference.py        # Loss-threshold MIA
│   ├── contribution_inference.py      # Client-identity inference (A + B)
│   ├── composition_attack.py          # Model-access composition experiment
│   └── certificate_composition.py     # Public-certificate composition analysis
├── analysis/
│   └── leakage_analysis.py            # Plots + CSV export
├── scripts/
│   ├── prepare_data.py                # Step 1: data prep
│   ├── train_federated.py             # Step 2a: FedAvg (no history)
│   ├── train_federated_with_history.py# Step 2b: FedAvg + history (for FedEraser)
│   ├── request_deletion.py            # Step 3: retrain-from-scratch unlearning
│   ├── request_deletion_federaser.py  # Step 4: FedEraser unlearning
│   ├── generate_certificates.py       # Step 5: generate baseline + protected certs
│   ├── run_ablation.py                # Step 7: certificate ablation study
│   └── compare_baseline_protected.py  # Step 8: full comparison + plots
├── tests/
│   ├── test_verify_unlearning.py
│   ├── test_certificate.py
│   ├── test_protected_certificate.py
│   └── test_attacks.py
├── results/                           # Generated plots and CSVs
└── requirements.txt
```

---

## Installation

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install PyTorch (CPU build)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 3. Install remaining dependencies
pip install -r requirements.txt
```

---

## Running the Pipeline

Run all commands from the project root directory.

### Step 1 — Dataset preparation & partitioning

```powershell
python scripts/prepare_data.py
```

Generates `data/partitions/client_N.json` for 10 IID clients.

### Step 2 — Federated training with history

```powershell
python scripts/train_federated_with_history.py
```

Saves:
- `models/saved/global_model_final.pt`
- `models/saved/historical_updates.pkl`
- `logs/training_log.json`
- `logs/experiment_results.md` (consolidated results from the pipeline)

Training accuracy and loss vary by seed and environment; use the per-round
metrics in `logs/experiment_results.md` to compare runs. The configured run uses
10 rounds, SGD weight decay, and CIFAR-10 training augmentation to improve
generalization over the original five-round, non-augmented setup.

### Step 3 — Retrain-from-scratch unlearning (reference)

```powershell
python scripts/request_deletion.py --client_id 3
```

Saves:
- `models/saved/unlearned_model_client_3.pt`
- `logs/unlearning_report_client_3.json`

Repeat for each client you want a reference for.

### Step 4 — FedEraser approximate unlearning

```powershell
python scripts/request_deletion_federaser.py --client_id 3
```

Saves:
- `models/saved/federaser_unlearned_client_3.pt`
- `logs/federaser_report_client_3.json`
- `logs/experiment_results.md` (FedEraser accuracy, loss, and verification metrics)

For multiple events (needed for composition experiment — all 10 clients):

```powershell
for ($i = 0; $i -lt 10; $i++) {
    python scripts/request_deletion_federaser.py --client_id $i
}
```

### Step 5 — Certificate generation

```powershell
python scripts/generate_certificates.py
```

Certificate validation and generation outcomes are appended to
`logs/experiment_results.md`.

Or for specific clients:

```powershell
python scripts/generate_certificates.py --client_ids 0 1 2 3 4
```

Saves:
- `certificates/baseline/cert_event_N_client_M.json`
- `certificates/protected/cert_event_N_client_M.json`
- `certificates/private/salts/<opaque-event-id>.json` ← **keep private**
- `certificates/registry.json`
- `logs/verification_metrics.csv`

### Step 6 — Run tests

```powershell
python -m pytest tests/ -v
```

Run the complete test suite with `python -m pytest tests/ -q`.

### Step 7 — Certificate ablation study

```powershell
python scripts/run_ablation.py
```

Saves:
- `results/ablation_table.png`
- `results/ablation_table.csv`
- `results/ablation/ablation_per_event.json`

### Step 8 — Full comparison: baseline vs. protected + composition experiment

```powershell
python scripts/compare_baseline_protected.py
```

Per-event membership/contribution attack metrics and composition leakage
summaries are also appended to `logs/experiment_results.md`.

Or with custom n values:

```powershell
python scripts/compare_baseline_protected.py --n_values 1 2 3 5 10
```

Saves:
- `results/leakage_vs_n.png`          ← L(n) curve
- `results/single_vs_composed.png`    ← n=1 vs n=max bar chart
- `results/baseline_vs_protected.png` ← privacy comparison
- `results/baseline_vs_protected.csv`
- `results/leakage_summary.csv`
- `results/composition_result.json`
- `results/comparison_summary.json`

When v2 opaque-ID events are present, comparison outputs are written to a new
timestamped directory under `results/opaque_event_ids/` so prior experiment
results are not replaced. The generator reads the historical
`certificates/registry.json` but does not update it for v2 events.

---

## Configuration

Edit `config/config.yaml` to change any parameter:

| Key | Default | Description |
|-----|---------|-------------|
| `num_clients` | `10` | Number of federated clients |
| `num_rounds` | `10` | FedAvg communication rounds |
| `local_epochs` | `2` | Local SGD epochs per round |
| `batch_size` | `64` | Mini-batch size |
| `learning_rate` | `0.02` | SGD learning rate |
| `seed` | `42` | Global random seed |
| `calibration_epochs` | `1` | FedEraser calibration epochs |

---

## Certificate Design

### Baseline Certificate

Contains: event ID, client ID hash (SHA-256), deletion request hash, original model hash,
unlearned model hash, verification metrics (floats), verification outcome, thresholds, timestamp.

**Security note:** SHA-256 provides artifact fingerprinting, not proof of
unlearning. A recorded outcome is a claim produced by the issuer; a certificate
hash does not independently establish that its verification conditions hold.
The baseline format remains unchanged and its client hash is enumerable; baseline
metrics may also disclose client-related values. Opaque IDs apply only to new
protected certificates and do not sanitize the paired baseline release.

### Protected Certificate

Reduces disclosure by:
- Omitting raw metric values (replaced with salted SHA-256 commitments)
- Using keyed client commitment HMAC-SHA256(salt, "client_{id}") instead of plain hash
- Publishing only the verification **outcome** (PASS/FAIL), not the metric values

New certificates use schema `2.0-protected` and a random opaque event ID.
The issuer persists that ID and its private client/baseline pairing in the
ignored `certificates/private/issuer_registry.sqlite3`; reissuing the same
logical event reuses its ID and commitment salt. New protected-certificate
filenames contain the opaque ID, not the client ID. Historical
`1.0-protected` certificates remain readable and are not rewritten.

The issuer registry and salts are private. An auditor with a disclosed salt
and alleged metric value can verify the corresponding commitment. Protected
certificates still expose sequence numbers, timestamps, method labels,
deletion-request hashes, model hashes, model version, and other metadata.
These fields can correlate events or link releases when an observer has
related artifacts. Opaque IDs and commitments do not guarantee unlinkability
or differential privacy. Structural validation, artifact-hash verification,
commitment verification, and signature verification are distinct checks.
Certificates are signed with detached Ed25519 sidecars; new certificates use a
canonical complete-field payload, while older sidecars authenticate their
exact raw JSON snapshot. Signing authenticates the issuer's snapshot, not the
truth of the unlearning claim or its historical existence before signing.
New events are also appended to a private Ed25519-signed hash chain at
`certificates/private/registry_chain.jsonl`, with a signed head checkpoint at
`certificates/private/registry_chain_checkpoint.json`. Records bind event
sequence, event ID, the canonical certificate digest, and the previous entry
hash. The generator does not backfill or alter the legacy public or SQLite
registries; the chain applies only to future events. Keep an independent copy
of the latest signed checkpoint outside the issuer host to detect deletion of
both local chain files.
New v2 verification metrics, issuer mappings, and salts are kept under the
ignored `certificates/private/` directory rather than appended to public logs.
Restrict the private directory with filesystem ACLs to the issuer service
account; `.gitignore` is not an access-control mechanism. Back up the issuer
database and salt files together using encrypted, access-controlled backups.
The historical `1.0-protected` salt file in `certificates/protected/` has
already disclosed its corresponding commitment key and must be treated as
exposed; it is retained unchanged as a historical artifact and must not be
redistributed. The ignore rule only prevents future accidental additions to
Git and does not secure local access or remove previously tracked copies.
Previously written shared experiment logs may likewise contain raw
verification values; this change prevents new generator entries from
repeating those values but does not rewrite historical logs.

Existing `results/composition_result.json` and
`results/comparison_summary.json` are historical, pre-labeling outputs. They
contain one event only and include model-access metrics (and the composition
artifact contains a legacy client-identification result). Do not interpret
them as certificate-only evidence or as cumulative multi-event results; they
are retained unchanged.

## Security verification and current evidence

The certificate/authentication helpers and the run workflow are documented in
[`docs/SECURITY_PROPERTIES.md`](docs/SECURITY_PROPERTIES.md) and
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md). Run:

```powershell
python scripts/run_security_tests.py
python scripts/run_complete_research.py
```

The security test runner covers 20 required adversarial scenarios and records
each outcome to a new CSV. Additional tests cover signed checkpoints,
certificate-to-log digest binding, forged outcomes, and model comparison. The
complete runner records a configuration
snapshot, logs, artifact verification summaries, and task statuses under
`logs/research_runs/<run-id>/`. It refuses to retrain over existing
checkpoints and does not overwrite prior run reports.

Raw result files verify 10 event-level records. The loss-threshold MIA mean
accuracy is 49.13%, mean ROC-AUC is 0.4889, and mean advantage is 0.01744.
The privileged model-access contribution experiment has 100% Top-1 and
Top-3 accuracy over 10 events; it uses model and client-partition access and
is not certificate-only. Ten of ten commitment openings are verified. Event
1's legacy candidate salt file matches its client commitment and all 15
baseline metrics; earlier 9/10 summaries relied on the nine-row private
SQLite registry and missed that flat candidate file. Treat that historical
salt as exposed and do not redistribute or replace it. The 41 existing
Ed25519 signatures were independently verified. These results do not prove
unlearning or general privacy. See
[`research_finalization/PROJECT_AUDIT.md`](research_finalization/PROJECT_AUDIT.md)

The client-0 retraining checkpoint can be compared without running training:

```powershell
python scripts/compare_reference_checkpoints.py
```

The existing checkpoint comparison is descriptive only; its run report is
not authenticated and there is no multi-seed reference calibration. Export
the manuscript to editable Word and PDF formats with the optional tools in
`requirements-paper.txt`:

```powershell
python -m pip install -r requirements-paper.txt
python scripts/export_research_paper.py
```
and [`paper/FINAL_RESEARCH_PAPER.md`](paper/FINAL_RESEARCH_PAPER.md) for
evidence and limitations.

---

## Attack Evaluation

### Membership Inference Attack (MIA)
Loss-threshold attack with unlearned-model access: predict MEMBER if loss <
median threshold. This is a stronger model-access threat model, not a
certificate-only result.
- Random baseline: AUC = 0.5, advantage = 0.0
- Under IID with 5000 samples/client, expect near-random performance (mild memorisation)

### Contribution Inference
- **Scenario A** (cert-only): baseline certificates expose forget-set accuracy → client directly identifiable
- **Scenario B** (model access): evaluate all 10 clients' accuracy gap to predict forget client

### Public-certificate composition

Run the separate public-certificate experiment with:

```powershell
python scripts/run_certificate_composition_attack.py
```

It evaluates certificate-only identity recovery, metadata-only linkage of
baseline/protected variants, and a separately labelled auxiliary-registry
attacker at `k = 1, 2, 3, 5, 10`. Each size uses 1,000 repeated draws from the
ten observed event records. The baseline directly exposes `forget_client_id`
in all ten certificate payloads; protected-only identity guesses remain at
the 10% random-guess level. Shared sequence and artifact metadata links
baseline/protected representations perfectly for `k >= 2`, but this is not
same-client linkage among protected events. The local auxiliary registry
maps one event only. Trial-level files, summaries, plots, and caveats are
written under a unique `logs/composition_attack/<run-id>/` directory.

The older `attacks/composition_attack.py` experiment uses model access and
processes only the events supplied to it; its historical one-event output is
not a certificate-only composition result. Because the available corpus has
only one event per client, repeated same-client composition and population
generalization remain future work.

### Synthetic certificate and registry benchmark

Run the isolated, synthetic benchmark with:

```powershell
python scripts/benchmark_certificate_registry.py
```

By default, it measures 1, 10, 50, and 100 synthetic events with five
independent registry constructions per size. Each run verifies generated
signatures and commitment openings before measuring append, verification,
checkpoint, storage, and Python-traced memory behavior. Results are written to
a unique `logs/certificate_registry_benchmarks/<run-id>/` folder. This is a
cryptographic/storage microbenchmark; it does not measure federated model
training. Larger sizes can take substantially longer because the append API
validates the existing chain while extending it.

To opt into larger conditions, pass them explicitly; for example:

```powershell
python scripts/benchmark_certificate_registry.py --event-counts 500 --repeats 5
python scripts/benchmark_certificate_registry.py --event-counts 1000 --repeats 5
```

---

## Ablation Variants

| Variant | Removed Fields | Verification Possible |
|---------|---------------|----------------------|
| `full` | — | Yes |
| `no_metadata` | timestamp, event_sequence, method | Yes |
| `no_detailed_metrics` | verification_metrics | Yes |
| `hashes_only` | verification_metrics, thresholds | Yes |
| `minimal` | all except schema, event_id, model hashes, outcome | Yes |

---

## Reproducibility

- All experiments use `seed = 42` (configurable in `config.yaml`)
- Seeds are recorded in all output JSON files
- FedEraser retrain uses `seed = config_seed + client_id`
- Fixed seeds used for MIA member/non-member splits

---

## Limitations

- Loss-threshold MIA is a **weak lower bound**. Near-random performance does not prove unlearning.
- Under IID with equal client sizes, contribution inference may be near-trivial from cert metrics.
- Protected certificate HMAC commitments are not zero-knowledge proofs. Full ZKP is future work.
- Client ID hashes in the baseline cert are enumerable (only 10 possible values).
- FedEraser alpha clamp [0.9, 1.0] is calibrated for IID; adjust for non-IID experiments.

---

## File Locations After Full Run

| Artifact | Location |
|----------|----------|
| Trained global model | `models/saved/global_model_final.pt` |
| FedEraser unlearned model | `models/saved/federaser_unlearned_client_N.pt` |
| Retrain reference model | `models/saved/unlearned_model_client_N.pt` |
| Historical updates | `models/saved/historical_updates.pkl` |
| Baseline certificates | `certificates/baseline/cert_event_*.json` |
| Protected certificates | `certificates/protected/cert_event_<opaque-id>.json` |
| Certificate registry | `certificates/registry.json` |
| Private v2 issuer mapping | `certificates/private/issuer_registry.sqlite3` (ignored; do not distribute) |
| Verification metrics CSV | `logs/verification_metrics.csv` |
| L(n) leakage plot | `results/leakage_vs_n.png` |
| Single vs. composed plot | `results/single_vs_composed.png` |
| Baseline vs. protected plot | `results/baseline_vs_protected.png` |
| Ablation table | `results/ablation_table.png` / `.csv` |
| Leakage summary CSV | `results/leakage_summary.csv` |
