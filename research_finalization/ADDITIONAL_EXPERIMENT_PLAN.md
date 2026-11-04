# Additional robustness experiment plan

These experiments are **not yet run**. Do not report them as results.

1. Full-pipeline random seeds: run the same end-to-end CIFAR-10, IID, 10-client pipeline under at least 3 independently chosen seeds (e.g. 42, 123, 2026). Recreate partitions, FedAvg, training history, unlearning events, certificates, and attacks consistently per seed.
2. Client-count sensitivity: evaluate 5 and 20 clients while holding data split policy and training budget documented. Rebuild partitions and retrain; do not reuse old model checkpoints.
3. Non-IID sensitivity: add a documented Dirichlet partition (report alpha and per-client class distributions), then repeat the pipeline.
4. Unlearning baseline: compare FedEraser with exact retraining from scratch using the same deletion events and evaluation metrics.
5. Dataset sensitivity: add one public benchmark only after a clear model/data pipeline is defined.
6. Report mean ± standard deviation and confidence intervals across independent runs; use paired comparisons where the same seeds/events are shared.
7. Keep threat models separate: certificate-only, unlearned-model access, and original+unlearned-model+partition access.

## Execution safety
The existing project scripts are designed around a fixed configuration and may overwrite model artifacts. Before each run, use a separate worktree/output directory or archive the full run outputs. Do not run all configurations against the same model/checkpoint paths.
