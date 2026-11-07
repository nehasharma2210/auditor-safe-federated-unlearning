# Synthetic certificate and registry benchmark

## Protocol

- Synthetic signed certificate records; no training data, client assignments,
  production keys, salts, or historical certificates are used.
- Event counts: 1, 10, 50, 100.
- Independent synthetic registry constructions per size: 5.
- Each timed run verifies certificate signatures and commitment openings,
  appends every event, verifies the full log against certificates and its
  signed checkpoint, and separately creates/verifies the checkpoint.
- Reported dispersion is the interquartile range across benchmark repetitions;
  this is a systems benchmark, not a population-level statistical experiment.

## Median results

| Events | Repeats | Append all events (s) | Verify chain (s) | Certificate bytes | Signature-sidecar bytes | Registry bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 0.043089 | 0.028713 | 607 | 403 | 508 |
| 10 | 5 | 0.674443 | 0.030980 | 6071 | 4030 | 5081 |
| 50 | 5 | 4.580750 | 0.048371 | 30391 | 20150 | 25441 |
| 100 | 5 | 12.170653 | 0.075953 | 60792 | 40300 | 50892 |

`timings.png` and `storage.png` visualize the measured medians. These synthetic
microbenchmarks describe this machine and implementation only. They are not
model-training performance, a production workload, or a claim of scalability
beyond the tested sizes.
