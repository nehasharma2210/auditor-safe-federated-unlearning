# Finalization report

Generated: 2026-11-04T16:53:16.494862

## Existing experiment summary
- Events: 10 ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
- Baseline raw metrics/event: 15; protected raw metrics/event: 0; commitments/event: 15
- MIA mean ROC-AUC: 0.4889; mean accuracy: 49.13%
- Contribution inference mean Top-1: not available; Top-3: not available
- HMAC authenticated snapshots: 20; tamper detected: 20/20
- Commitment opening: 9/10 events
- Ablation: 20/50 independently recomputable

## Security and provenance
- Event 1 salt inventory: candidate_found_check_required. This is an inventory only, not a recovery operation.
- Ed25519: 41 newly signed, 41 verified, 0 failed. Generated a new Ed25519 keypair. Protect the private key; do not commit it. Ed25519 signatures are separate sidecars; original certificate JSON files were not modified.
- Ed25519 proves integrity only from the signing time, not historical authenticity.
- Keep `certificates/private/` private and excluded from Git.

## Additional experiments not run
No new full training runs, random seeds, client counts, datasets, or unlearning baselines were launched by this script. They require explicit compute and must be reported only after their outputs exist. A reproducible experiment plan is included.
