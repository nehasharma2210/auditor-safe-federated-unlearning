# Synthetic certificate and registry benchmark

## Protocol

- Synthetic signed certificate records; no training data, client assignments,
  production keys, salts, or historical certificates are used.
- Event counts: 1000.
- Independent synthetic registry constructions per size: 2.
- Each timed run verifies certificate signatures and commitment openings,
  appends every event, verifies the full log against certificates and its
  signed checkpoint, and separately creates/verifies the checkpoint.
- Reported dispersion is the interquartile range across benchmark repetitions;
  this is a systems benchmark, not a population-level statistical experiment.

## Median results

| Events | Repeats | Append total, median [Q1, Q3] (s) | Verify chain, median [Q1, Q3] (s) | Certificate bytes | Signature-sidecar bytes | Registry bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 2 | 857.128957 [722.379528, 991.878387] | 0.541654 [0.494535, 0.588773] | 608893 | 403000 | 509893 |

`timings.png` and `storage.png` visualize the measured medians. These synthetic
microbenchmarks describe this machine and implementation only. They are not
model-training performance, a production workload, or a claim of scalability
beyond the tested sizes.
