# Additional robustness experiment plan

Status updated 2026-11-05. Completed outputs are recorded in the final
evidence matrix and completion report. The five-seed, three-partition matrix
has been launched in a new resumable run; its cells remain incomplete until
their artifacts and run manifest confirm completion. Do not report unexecuted
items as results.

1. **Full-pipeline random seeds — in progress.** One historical full-config
   CIFAR-10 IID cell (seed 42) completed all three methods, but predates the
   seed-before-model fix. The requested 15-cell matrix (seeds 42–46, IID and
   Dirichlet alpha 0.5/0.1) is running at
   `logs/research_pipeline/full_matrix_20261105_1103/20261105T053547Z_66cec7af/`.
   It was resumed from its preserved two-round checkpoint after the
   FedEraser calibration fix; `iid__seed_42` is still in progress and no cell
   is claimed complete. The predecessor's 74.43-minute
   runtime gives only a rough 18.6-hour linear planning estimate.
2. **Client-count sensitivity — pending.** Evaluate 5 and 20 clients while
   holding data split policy and training budget documented. Rebuild
   partitions and retrain; do not reuse old model checkpoints.
3. **Non-IID sensitivity — implementation complete, experiment pending.**
   Dirichlet alpha 0.5 and 0.1 partitioning is implemented and tested;
   complete the corresponding model runs and report per-client class
   distributions.
4. **Unlearning baseline — partial.** The historical seed-42 cell compared
   FedEraser with exact retraining, but its model initialization was not
   controlled by the recorded seed. The new comparison is pending in the
   matrix; no alternative method is currently implemented or validated.
   Adding an unreviewed variant without protocol fidelity, method-specific
   tests, and matched multi-seed results would not be a defensible baseline.
   Keep this as future work unless those prerequisites are met.
5. **Dataset sensitivity — pending.** Add one public benchmark only after a
   clear model/data pipeline is defined.
6. **Statistical analysis — partial.** The low-data repeated-client pilot
   reports fixed-corpus Wilson intervals and confusion counts. Report mean,
   standard deviation, confidence intervals, and paired comparisons across
   independent full-training runs when those runs exist.
7. **Repeated-client certificate composition — low-data pilot complete,
   extensions pending.** The pilot produced 100 signed certificates over
   ten seeds and ten clients; all outcomes were `FAIL`. Extend to sequential
   deletions from one checkpoint, stronger linkage classifiers, and broader
   training conditions.
8. **Threat-model separation — ongoing.** Keep certificate-only,
   unlearned-model access, and original+unlearned-model+partition access
   results distinct.

## Execution safety
The research runner writes each configuration to a unique output directory
and supports exact-configuration resume. Preserve every run directory,
including failed attempts, and do not point experiments at legacy
`models/saved/` or historical result paths.
