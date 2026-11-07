# Multi-event certificate composition experiment

## Protocol

- Paired baseline/protected event records: 10.
- Distinct-client label domain: 10.
- Sampling repetitions per size: 1000.
- Composition sizes: 1, 2, 3, 5, 10 distinct event records.
- Certificate-only inputs are parsed from JSON payloads; filenames and HMAC sidecars are excluded.
- Baseline identity predictions use a public `forget_client_id` metric, falling back to enumeration of the documented SHA-256 client hash.
- Protected-certificate-only predictions use a uniform random guess because the public certificate contains no identity or salt.
- The metadata-only attacker ranks baseline/protected event pairs using fields visible in both payloads; event IDs themselves are not assumed equal.
- The auxiliary attacker is given only the local legacy registry's event-sequence/client mapping.

The 95% intervals in the summary tables are empirical percentiles across repeated random event-subset/guess draws from this fixed artifact corpus. They are not independent-training-seed confidence intervals and do not support generalization beyond these records.

## Client identity recovery

| k events | Attacker | Variant | Accuracy (mean) | SD | 95% resampling interval | Precision | Recall | F1 | ROC-AUC |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | auxiliary_registry | protected | 0.2100 | 0.4075 | [0.0000, 1.0000] | 0.2100 | 0.2100 | 0.2100 | NA |
| 1 | certificate_only | baseline | 1.0000 | 0.0000 | [1.0000, 1.0000] | 1.0000 | 1.0000 | 1.0000 | NA |
| 1 | certificate_only | protected | 0.1030 | 0.3041 | [0.0000, 1.0000] | 0.1030 | 0.1030 | 0.1030 | NA |
| 10 | auxiliary_registry | protected | 0.1896 | 0.0903 | [0.1000, 0.4000] | 0.1257 | 0.1896 | 0.1443 | 0.5498 |
| 10 | certificate_only | baseline | 1.0000 | 0.0000 | [1.0000, 1.0000] | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 10 | certificate_only | protected | 0.0999 | 0.0956 | [0.0000, 0.3000] | 0.0654 | 0.0999 | 0.0756 | 0.4999 |
| 2 | auxiliary_registry | protected | 0.1785 | 0.2692 | [0.0000, 1.0000] | 0.1262 | 0.1347 | 0.1290 | 0.5467 |
| 2 | certificate_only | baseline | 1.0000 | 0.0000 | [1.0000, 1.0000] | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 2 | certificate_only | protected | 0.0945 | 0.2070 | [0.0000, 0.5000] | 0.0643 | 0.0695 | 0.0660 | 0.4958 |
| 3 | auxiliary_registry | protected | 0.1853 | 0.2138 | [0.0000, 0.6667] | 0.1213 | 0.1345 | 0.1256 | 0.5480 |
| 3 | certificate_only | baseline | 1.0000 | 0.0000 | [1.0000, 1.0000] | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 3 | certificate_only | protected | 0.1037 | 0.1734 | [0.0000, 0.6667] | 0.0655 | 0.0730 | 0.0680 | 0.5021 |
| 5 | auxiliary_registry | protected | 0.1936 | 0.1587 | [0.0000, 0.6000] | 0.1226 | 0.1488 | 0.1309 | 0.5522 |
| 5 | certificate_only | baseline | 1.0000 | 0.0000 | [1.0000, 1.0000] | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 5 | certificate_only | protected | 0.0946 | 0.1305 | [0.0000, 0.4000] | 0.0582 | 0.0718 | 0.0624 | 0.4968 |

The baseline result is a direct disclosure measurement, not a learned attack. An exact identity field in an individual certificate leaves no additional recovery gain to attribute to composition. Protected-only identity recovery is not inferred from commitments; its random-guess results are a negative control.

## Metadata-only event linkage

| k event pairs | Status | Link accuracy | Precision | Recall | F1 | ROC-AUC | Random control | Shuffled control |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | NOT_MEASURED | NA | NA | NA | NA | NA | NA | NA |
| 10 | MEASURED | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.1034 | 0.1008 |
| 2 | MEASURED | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.4770 | 0.4770 |
| 3 | MEASURED | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.3270 | 0.3223 |
| 5 | MEASURED | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.2046 | 0.2078 |

## Metric inference

- Baseline raw metric fields directly expose 150 event/metric values; extracting them exactly gives MAE 0 and exact recovery rate 1.0. This is direct disclosure, not inference.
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
