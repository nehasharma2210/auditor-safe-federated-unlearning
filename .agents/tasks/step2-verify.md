# Step 2 Verification Note

## Files Created

| File | Status |
|------|--------|
| `config/config.yaml` | Updated — 6 new keys added (num_rounds, local_epochs, batch_size, learning_rate, momentum, model_save_dir, log_dir) |
| `models/__init__.py` | Created |
| `models/cnn.py` | Created — CIFAR10CNN with 2 conv blocks + 3 FC layers, 2,184,202 parameters |
| `training/__init__.py` | Created |
| `training/local_train.py` | Created — local_train() with deep-copy, SGD, Subset+DataLoader |
| `training/fedavg.py` | Created — fedavg_aggregate() with weighted average + dtype restore |
| `training/evaluate.py` | Created — evaluate() with CrossEntropyLoss(reduction="sum") |
| `scripts/train_federated.py` | Created — main FedAvg entry point |
| `models/saved/global_model_final.pt` | Generated — 8,744,965 bytes |
| `logs/training_log.json` | Generated — 5 round entries |
| `README.md` | Updated — Step 2 section added, roadmap updated |

## Printed Output (from successful run)

```
Loaded config: C:\MLDEMO\federated-unlearning\config\config.yaml
Random seed fixed: 42
Loaded 10 client partitions from C:\MLDEMO\federated-unlearning\data\partitions

Loading CIFAR-10 …
  Train: 50,000 samples | Test: 10,000 samples

Global model initialised (2,184,202 parameters)

Starting FedAvg training: 5 rounds, 10 clients
=================================================================
Round  1/5 | Train loss: 1.4851 | Test acc: 52.24% | Test loss: 1.3482 | Time: 204.0s
Round  2/5 | Train loss: 1.2302 | Test acc: 60.58% | Test loss: 1.1110 | Time: 178.6s
Round  3/5 | Train loss: 1.0695 | Test acc: 64.38% | Test loss: 1.0089 | Time: 197.9s
Round  4/5 | Train loss: 0.9568 | Test acc: 67.39% | Test loss: 0.9254 | Time: 158.4s
Round  5/5 | Train loss: 0.8637 | Test acc: 69.47% | Test loss: 0.8755 | Time: 146.5s
=================================================================

Final model saved to: C:\MLDEMO\federated-unlearning\models\saved\global_model_final.pt
Training log saved to: C:\MLDEMO\federated-unlearning\logs\training_log.json

Step 2 complete. Ready for federated unlearning implementation.
```

## Artifact Verification

| Check | Result |
|-------|--------|
| `models/saved/global_model_final.pt` exists | ✓ True |
| `models/saved/global_model_final.pt` non-empty | ✓ 8,744,965 bytes |
| `logs/training_log.json` exists | ✓ True |
| `logs/training_log.json` contains valid JSON | ✓ Parsed successfully |
| `training_log.json` rounds count | ✓ 5 entries |
| Script exit code | ✓ 0 |

## Training Metrics Summary

| Round | Train Loss | Test Acc | Test Loss |
|-------|-----------|---------|----------|
| 1 | 1.4851 | 52.24% | 1.3482 |
| 2 | 1.2302 | 60.58% | 1.1110 |
| 3 | 1.0695 | 64.38% | 1.0089 |
| 4 | 0.9568 | 67.39% | 0.9254 |
| 5 | 0.8637 | 69.47% | 0.8755 |

Loss decreasing and accuracy increasing monotonically across all 5 rounds confirms the FedAvg loop is functioning correctly.
