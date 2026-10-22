# Auditor-Safe Proof-of-Federated-Unlearning

> Preventing Privacy Leakage from Composed Unlearning Certificates

---

## Research Overview

This project investigates whether an auditor can combine multiple proofs of
federated unlearning and use them to infer information about forgotten clients.
The core contributions are:

1. Empirical measurement of **privacy leakage from a single unlearning certificate**
2. **Cumulative leakage analysis** as an auditor accumulates more certificates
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
→ FedAvg (5 rounds)
→ Training-history storage (per-client per-round weight deltas)
→ Client deletion request
→ Federated unlearning: FedEraser (approximate) + Full retrain (reference)
→ Unlearning verification (accuracy, F1, forgetting score, weight divergence)
→ Certificate generation (baseline + protected)
→ Single-certificate attacks (MIA + contribution inference)
→ Multi-certificate composition attack (L(n) leakage curve)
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
│   └── composition_attack.py         # Multi-certificate L(n) experiment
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

> Expected: ~69% test accuracy after 5 rounds.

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

Or for specific clients:

```powershell
python scripts/generate_certificates.py --client_ids 0 1 2 3 4
```

Saves:
- `certificates/baseline/cert_event_N_client_M.json`
- `certificates/protected/cert_event_N_client_M.json`
- `certificates/protected/salt_event_N_client_M.json` ← **keep private**
- `certificates/registry.json`
- `logs/verification_metrics.csv`

### Step 6 — Run tests

```powershell
python -m pytest tests/ -v
```

All 114 tests should pass.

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

---

## Configuration

Edit `config/config.yaml` to change any parameter:

| Key | Default | Description |
|-----|---------|-------------|
| `num_clients` | `10` | Number of federated clients |
| `num_rounds` | `5` | FedAvg communication rounds |
| `local_epochs` | `2` | Local SGD epochs per round |
| `batch_size` | `64` | Mini-batch size |
| `learning_rate` | `0.01` | SGD learning rate |
| `seed` | `42` | Global random seed |
| `calibration_epochs` | `1` | FedEraser calibration epochs |

---

## Certificate Design

### Baseline Certificate

Contains: event ID, client ID hash (SHA-256), deletion request hash, original model hash,
unlearned model hash, verification metrics (floats), verification outcome, thresholds, timestamp.

**Security note:** SHA-256 provides integrity/fingerprinting, not proof of unlearning.
The certificate is valid because the verification conditions hold, not because a hash exists.

### Protected Certificate

Reduces disclosure by:
- Omitting raw metric float values (replaced with HMAC-SHA256 commitments)
- Using keyed client commitment HMAC-SHA256(salt, "client_{id}") instead of plain hash
- Publishing only the verification **outcome** (PASS/FAIL), not the metric values

The salt is kept private by the certificate issuer.
An auditor with the salt can verify any committed metric value.

---

## Attack Evaluation

### Membership Inference Attack (MIA)
Loss-threshold attack: predict MEMBER if loss < median threshold.
- Random baseline: AUC = 0.5, advantage = 0.0
- Under IID with 5000 samples/client, expect near-random performance (mild memorisation)

### Contribution Inference
- **Scenario A** (cert-only): baseline certificates expose forget-set accuracy → client directly identifiable
- **Scenario B** (model access): evaluate all 10 clients' accuracy gap to predict forget client

### Composition Experiment L(n)
Evaluates attack advantage as n = 1, 2, 3, 5, 10 certificates accumulate.
Reports non-adaptive and adaptive auditor variants.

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
| Protected certificates | `certificates/protected/cert_event_*.json` |
| Certificate registry | `certificates/registry.json` |
| Verification metrics CSV | `logs/verification_metrics.csv` |
| L(n) leakage plot | `results/leakage_vs_n.png` |
| Single vs. composed plot | `results/single_vs_composed.png` |
| Baseline vs. protected plot | `results/baseline_vs_protected.png` |
| Ablation table | `results/ablation_table.png` / `.csv` |
| Leakage summary CSV | `results/leakage_summary.csv` |
