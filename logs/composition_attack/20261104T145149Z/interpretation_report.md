# Multi-event certificate composition experiment

## Protocol

- Paired baseline/protected event records: 10.
- Baseline payloads with an explicit client-ID metric: 10 of 10. HMAC sidecars are excluded.
- Distinct-client label domain: 10.
- Sampling repetitions per size: 1000.
- Composition sizes: 1, 2, 3, 5, 10 distinct event records.
- Certificate-only inputs are parsed from JSON payloads; filenames and HMAC sidecars are excluded.
- Baseline identity predictions use a public `forget_client_id` metric, falling back to enumeration of the documented SHA-256 client hash.
- Protected-certificate-only predictions use a uniform random guess because the public certificate contains no identity or salt.
- The metadata-only attacker ranks baseline/protected event pairs using fields visible in both payloads; event IDs themselves are not assumed equal.
- The auxiliary attacker is given only the local legacy registry's event-sequence/client mapping.

The 95% intervals in the summary tables are empirical percentiles across repeated random event-subset/guess draws from this fixed artifact corpus. They quantify resampling/guess variability; they are not independent-training-seed confidence intervals and do not support generalization beyond these records.

## Client identity recovery

| k events | Attacker | Variant | Accuracy (mean) | SD | 95% resampling interval | Precision | Recall | F1 | ROC-AUC |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | auxiliary_registry | protected | 0.1890 | 0.3917 | [0.0000, 1.0000] | 0.1890 | 0.1890 | 0.1890 | NA |
| 1 | certificate_only | baseline | 1.0000 | 0.0000 | [1.0000, 1.0000] | 1.0000 | 1.0000 | 1.0000 | NA |
| 1 | certificate_only | protected | 0.1040 | 0.3054 | [0.0000, 1.0000] | 0.1040 | 0.1040 | 0.1040 | NA |
| 2 | auxiliary_registry | protected | 0.1880 | 0.2761 | [0.0000, 1.0000] | 0.1343 | 0.1423 | 0.1370 | 0.5463 |
| 2 | certificate_only | baseline | 1.0000 | 0.0000 | [1.0000, 1.0000] | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 2 | certificate_only | protected | 0.1055 | 0.2262 | [0.0000, 0.5000] | 0.0753 | 0.0793 | 0.0767 | 0.5008 |
| 3 | auxiliary_registry | protected | 0.1867 | 0.2105 | [0.0000, 0.6667] | 0.1197 | 0.1339 | 0.1244 | 0.5499 |
| 3 | certificate_only | baseline | 1.0000 | 0.0000 | [1.0000, 1.0000] | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 3 | certificate_only | protected | 0.0983 | 0.1687 | [0.0000, 0.3333] | 0.0615 | 0.0687 | 0.0638 | 0.5012 |
| 5 | auxiliary_registry | protected | 0.1880 | 0.1574 | [0.0000, 0.6000] | 0.1183 | 0.1438 | 0.1264 | 0.5497 |
| 5 | certificate_only | baseline | 1.0000 | 0.0000 | [1.0000, 1.0000] | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 5 | certificate_only | protected | 0.0936 | 0.1317 | [0.0000, 0.4000] | 0.0568 | 0.0706 | 0.0612 | 0.4974 |
| 10 | auxiliary_registry | protected | 0.1861 | 0.0867 | [0.1000, 0.4000] | 0.1249 | 0.1861 | 0.1429 | 0.5478 |
| 10 | certificate_only | baseline | 1.0000 | 0.0000 | [1.0000, 1.0000] | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 10 | certificate_only | protected | 0.1011 | 0.0942 | [0.0000, 0.3000] | 0.0655 | 0.1011 | 0.0759 | 0.5006 |

The baseline result is a direct disclosure measurement, not a learned attack. An exact identity field in an individual certificate leaves no additional recovery gain to attribute to composition. Protected-only identity recovery is not inferred from commitments; its random-guess results are a negative control.

## Metadata-only event linkage

| k event pairs | Status | Link accuracy | Precision | Recall | F1 | ROC-AUC | Random control | Shuffled control |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | NOT_MEASURED | NA | NA | NA | NA | NA | NA | NA |
| 2 | MEASURED | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.4840 | 0.5020 |
| 3 | MEASURED | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.3197 | 0.3363 |
| 5 | MEASURED | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.1960 | 0.1988 |
| 10 | MEASURED | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0954 | 0.1006 |

## Metric inference

- Baseline raw metric fields directly expose 150 event/metric values; extracting them exactly gives MAE 0 and exact recovery rate 1.0. All 10 of 10 baseline payloads directly expose a client-ID metric. This is direct disclosure, not inference.
- Protected metric inference is `NOT_MEASURED`: no salt, opening material, or privileged model access was used. The output contains commitments but no raw metric predictions.

## Auxiliary-information case

The local auxiliary registry contains 1 event-sequence/client mapping(s). Its results apply only to those mapped events; the mapping itself is not treated as generally public.

## Interpretation and limitations

- Each observed client contributes one event; repeated same-client events are unavailable.
- Repeated draws resample the finite observed event cohort and are not independent training seeds.
- Metadata linkage compares baseline and protected representations of the same event, not same-client linkage across independent events.
- The local registry auxiliary attack applies only to sequences present in that mapping.
- No repeated events for the same client are present, so same-client linkage across repeated unlearning events cannot be evaluated.
- The observed baseline direct identity field is already visible at k=1. These measurements do not show a new multi-event inference capability beyond that direct disclosure.
- A high cross-format linkage score links a baseline certificate to its protected counterpart; it is not evidence that multiple protected certificates reveal a client's identity.
- No private key, commitment salt, model weight, or raw client partition is used or written by this experiment.
