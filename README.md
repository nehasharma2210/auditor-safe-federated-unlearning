# Auditor-Safe Proof-of-Federated-Unlearning

> Certification Without Reconstruction Leakage

---

## Project Overview

This project implements a federated machine-unlearning certification scheme that
allows an auditor to verify that a model has genuinely "forgotten" a client's data
without the auditor ever reconstructing that data.

This repository currently contains **Step 1 and Step 2**: dataset preparation,
federated client partitioning, and FedAvg training loop.

---

## Step 1 — Dataset Preparation & Federated Partitioning

### What it does

| Step | Description |
|------|-------------|
| Download | Fetches CIFAR-10 via torchvision (auto, no manual download needed) |
| Preprocess | Converts images to normalised tensors using fixed CIFAR-10 statistics |
| Partition | Splits the 50 000 training images among N clients (IID by default) |
| Save | Stores per-client index lists as JSON (no image duplication) |
| Verify | Checks coverage, uniqueness, and count invariants |

### Project structure

```
federated-unlearning/
├── config/
│   └── config.yaml          # Central config (dataset, num_clients, seed …)
├── data/
│   ├── __init__.py
│   ├── download.py          # CIFAR-10 download/load
│   ├── preprocess.py        # Transform pipelines
│   ├── partition.py         # IID partitioning + persistence
│   └── partitions/          # Generated JSON files (git-ignored)
├── utils/
│   ├── __init__.py
│   └── seed.py              # Global seed fixture
├── scripts/
│   └── prepare_data.py      # Entry-point for Step 1
├── requirements.txt
└── README.md
```

### Installation

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

# 2. Install PyTorch (CPU build — works everywhere)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 3. Install remaining dependencies
pip install -r requirements.txt
```

### Run Step 1

```bash
# From the project root
python scripts/prepare_data.py
```

Use a custom config path if needed:

```bash
python scripts/prepare_data.py --config config/config.yaml
```

### Configuration

Edit `config/config.yaml` to change:

| Key | Default | Description |
|-----|---------|-------------|
| `num_clients` | `10` | Number of federated clients |
| `partition_type` | `iid` | Partitioning strategy |
| `seed` | `42` | Global random seed |
| `data_dir` | `./data/raw` | Where CIFAR-10 is stored |
| `partition_dir` | `./data/partitions` | Where JSON partition files go |

### Generated files

After running `prepare_data.py`:

```
data/
├── raw/
│   └── cifar-10-batches-py/   # Raw CIFAR-10 (~170 MB)
└── partitions/
    ├── metadata.json           # Config snapshot for reproducibility
    ├── client_0.json           # Client 0: indices + class distribution
    ├── client_1.json
    ⋮
    └── client_9.json
```

Each `client_N.json` stores:

```json
{
  "client_id": 0,
  "indices": [12345, 7891, ...],
  "num_samples": 5000,
  "class_distribution": {"0": 498, "1": 512, ...}
}
```

---

## Step 2 — CNN Model + FedAvg Training Loop

### What it does

`scripts/train_federated.py` loads the partitions from Step 1, initialises a
fresh CNN, and runs the FedAvg algorithm for `num_rounds` communication rounds.
Each round: all 10 clients train locally on their subset for `local_epochs`
epochs, the updated weight dicts are aggregated via weighted average
(McMahan et al., 2017), the global model is updated, and test accuracy/loss are
reported. After all rounds the final weights and a JSON training log are saved.

### New config keys (Step 2)

| Key | Default | Description |
|-----|---------|-------------|
| `num_rounds` | `5` | Number of FedAvg communication rounds |
| `local_epochs` | `2` | Local SGD epochs per client per round |
| `batch_size` | `64` | Mini-batch size for local training and evaluation |
| `learning_rate` | `0.01` | SGD learning rate |
| `momentum` | `0.9` | SGD momentum |
| `model_save_dir` | `./models/saved` | Where the final model is saved |
| `log_dir` | `./logs` | Where the training JSON log is saved |

### Run Step 2

```bash
# From the project root
python scripts/train_federated.py
```

### Generated files

```
models/
└── saved/
    └── global_model_final.pt   # Final federated model weights (~8.7 MB)
logs/
└── training_log.json           # Per-round metrics (loss, accuracy, time)
```

---

## Roadmap

- [x] Step 1 — Dataset preparation & federated partitioning
- [x] Step 2 — CNN model definition + FedAvg training loop
- [ ] Step 3 — Federated unlearning (client deletion)
- [ ] Step 4 — Proof / certificate generation
- [ ] Step 5 — Auditor verification (zero-leakage)
- [ ] Step 6 — Privacy attack evaluation

---

## Reproducibility

All experiments use `seed = 42` (configurable).  The seed is embedded in
`data/partitions/metadata.json` so any downstream script can verify it is
using the correct split.
# auditor-safe-federated-unlearning
Auditor-safe certification framework for federated machine unlearning with privacy-preserving verification and protection against reconstruction leakage.
