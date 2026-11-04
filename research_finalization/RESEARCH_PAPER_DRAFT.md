# Auditor-Safe Proof-of-Federated-Unlearning
## Disclosure and Integrity in Unlearning Certificates

> **Superseded archival draft — not authoritative.** This draft predates Event 1 salt reconciliation and the public-certificate composition study. Use the [final manuscript](../paper/FINAL_RESEARCH_PAPER.md) and [completion report](FINAL_COMPLETION_REPORT.md) for verified claims.

> **Research draft generated from the supplied experiment artifacts.** Replace author details, add verified citations, and review all methodological descriptions against the implementation before submission.

## Abstract
Federated unlearning allows a participant to request removal of its contribution from a collaboratively trained model. Verification certificates can help auditors assess whether a deletion request was processed, but detailed certificates may expose client identities and model-performance information. This study examines a minimally disclosing certificate design using opaque event identifiers, keyed client commitments, metric commitments, and certificate snapshot authentication. Experiments use CIFAR-10 with 10 IID clients and 10 deletion events. Each baseline certificate exposes 15 raw metric values, while the protected representation exposes zero raw metric values and carries 15 commitments. The historical registry-backed CSV records openings for 9 of 10 events; a separate preserved Event 1 salt candidate was verified against its protected certificate, client commitment, and all 15 baseline metrics. This candidate is exposed. All 10 actual baseline certificate JSON payloads directly disclose `forget_client_id`; HMAC sidecars are not certificate payloads. The loss-threshold membership-inference attack achieved mean ROC-AUC 0.4889 and mean accuracy 49.13%. The privileged model-access contribution-inference experiment achieved 100% Top-1 and Top-3 accuracy using model and client-partition access. A public-certificate experiment found baseline identity disclosure already at k=1 and protected-only guesses near the 10% random baseline. The signed event chain and checkpoint format is adversarially tested. These results do not prove forgetting or establish a formal privacy guarantee.

## 1. Introduction
Federated learning keeps raw client data local but does not automatically prevent information leakage through model updates, model outputs, or verification artifacts. When a client requests deletion, an auditor may need evidence that unlearning was performed. Publishing detailed certificates can create a second disclosure channel, particularly when multiple certificates are accumulated. This work studies the privacy–verifiability trade-off in federated-unlearning certificates.

## 2. Research question and contributions
**Research question:** Can an auditor verify that a client deletion event was processed while reducing the information disclosed through individual and composed verification certificates?

The implemented contributions are: (i) an empirical inventory of baseline certificate disclosures; (ii) a protected certificate representation that replaces raw metrics with keyed commitments; (iii) commitment-opening checks where issuer salts are available; (iv) model-access membership and contribution inference evaluations; (v) certificate ablation; and (vi) authenticated snapshot-integrity tests.

## 3. System and threat model
The documented pipeline uses CIFAR-10, 10 IID clients, local CNN training, FedAvg, training-history storage, FedEraser approximate unlearning, verification metrics, and baseline/protected certificates. The auditor may collect multiple certificates. Distinguish three adversaries: (a) certificate-only auditor, who sees certificates; (b) unlearned-model-access attacker, used in the loss-threshold MIA; and (c) stronger model-access attacker, who can access original and unlearned models plus client partitions for contribution inference. Results from (b) and (c) must not be presented as certificate-only leakage.

## 4. Protected certificate design
The baseline certificate contains raw verification metrics and an enumerable SHA-256 client identifier hash. The protected format suppresses raw metric values and uses keyed commitments, opaque event identifiers, and private issuer salt material. Commitments permit later opening by a party with the appropriate secret. They are not zero-knowledge proofs and do not provide differential privacy. HMAC authentication uses a shared secret; Ed25519 signatures provide a separate public-verification mechanism for exact certificate snapshots from the signing time onward.

## 5. Experimental setup
The current configuration documents CIFAR-10, 10 IID clients, seed 42, 10 FedAvg rounds, 2 local epochs, batch size 64, learning rate 0.02, and momentum 0.9. The final privacy study includes 10 distinct deletion events with sequences 1, 2, 3, 4, 5, 6, 7, 8, 9, 10. The supplied attack CSVs use per-event seeds; this is not equivalent to repeating the entire federated training pipeline under multiple independent seeds. All additional full-pipeline seeds and alternate client configurations remain future robustness experiments.

## 6. Results
### 6.1 Certificate exposure
Each baseline certificate exposes 15 raw metric values; each protected certificate exposes zero raw metric values and 15 commitments. The inventory for increasing composition sizes is:

| Events | Baseline raw metric values | Protected raw metric values | Protected commitments |
|---:|---:|---:|---:|
| 1 | 15 | 0 | 15 |
| 2 | 30 | 0 | 30 |
| 3 | 45 | 0 | 45 |
| 5 | 75 | 0 | 75 |
| 10 | 150 | 0 | 150 |

This is an exposure inventory, not itself an inference attack or proof that composition leakage is eliminated.

### 6.2 Commitment opening
The historical registry-backed CSV records openings for 9 of 10 events, and every recorded opening passed. That scan omits Event 1 because its salt candidate is outside the private SQLite registry. A separate preserved candidate was verified against Event 1's protected certificate, client commitment, and all 15 baseline metric commitments. It was not regenerated and is treated as exposed.

### 6.3 Membership inference
The loss-threshold MIA produced mean accuracy 49.13%, mean ROC-AUC 0.4889, and mean attack advantage 0.0174. ROC-AUC near 0.5 indicates that this particular attack did not distinguish members from non-members effectively under its evaluated threat model. It does not prove successful unlearning or general privacy.

### 6.4 Contribution inference
Under the stronger model-access scenario, mean Top-1 and Top-3 accuracy were both 100%. This threat model has access to original and unlearned models and client partitions; it is not a certificate-only attack.

### 6.5 Authentication and tampering
The current HMAC experiment reports 20 authenticated snapshots and detected 20 of 20 tested modifications. The Ed25519 extension signs exact certificate snapshots in detached sidecars. Neither mechanism establishes authenticity before initial signing; private keys must be protected. A public-key signature is preferable when independent auditors should verify without possessing a shared signing secret.

### 6.6 Ablation
The ablation study contains 50 records. 50 passed the structural sufficiency check, while 20 retained enough metrics and thresholds to independently recompute the published outcome. Structural validity must not be conflated with independent recomputability.

### 6.7 Public-certificate composition
The fixed ten-event experiment used 1,000 resampling draws at each \(k\in\{1,2,3,5,10\}\). Baseline identity recovery was 100% already at \(k=1\), because the payload directly discloses the identity. Protected-only identity recovery was 10.11% at \(k=10\), near the 10% random baseline. Cross-format baseline/protected event metadata linkage was 100% for \(k\ge2\); random and shuffled controls at \(k=10\) were 9.54% and 10.06%. These are repeated draws from a fixed corpus, not independent training seeds. The corpus contains one event per client, so repeated same-client composition was not measured.

## 7. Discussion
The results support a narrow conclusion: protected certificates omit raw metrics and avoid publishing the baseline's enumerable client hash, while all 10 actual baseline certificate payloads directly expose `forget_client_id`. The Event 1 candidate salt opens all 15 metric commitments but is available on disk and must be treated as exposed. Snapshot authentication and the signed event chain detect the tested modifications. Model-access contribution inference remains a separate privileged threat. Cross-format metadata matching does not establish same-client linkage across repeated protected events.

## 8. Limitations
1. The main study uses one documented CIFAR-10 / 10-IID-client configuration; broader generalization requires repeated full-pipeline seeds and alternate partitions.
2. The Event 1 salt candidate is accessible and therefore compromised; the historical registry-backed CSV omits it even though a separate verification opened all 15 metric commitments.
3. The MIA result applies only to the tested loss-threshold attack and threat model.
4. Contribution inference assumes privileged access to models and client partitions.
5. Keyed commitments are not differential privacy or zero-knowledge proofs.
6. HMAC and Ed25519 authenticate snapshots only from the time of signing; key compromise and issuer trust remain relevant.
7. A certificate that passes structural checks may still lack sufficient information for independent outcome recomputation.
8. Additional unlearning baselines and independent datasets have not been established by the supplied result artifacts.

## 9. Conclusion
This study presents an empirical investigation of disclosure and integrity in federated-unlearning certificates. The protected format suppresses raw metrics, but the available ten-event corpus shows direct identity disclosure in baseline payloads and perfect cross-format matching of event metadata. The protected-only identity control remains near chance. Authentication detects the tested snapshot modifications; none of the mechanisms proves actual forgetting. Repeated same-client events, independent seeds, additional datasets and baselines, and performance benchmarks remain future work.

## 10. Future work
Evaluate multiple independent end-to-end training seeds, non-IID client partitions, different client counts, additional unlearning baselines, and additional datasets. Consider formal privacy mechanisms only if their assumptions and utility costs can be specified and measured. Evaluate signature key rotation, revocation, trusted timestamping, and independent auditor verification.

## Reproducibility note
This draft was generated from the repository outputs present at finalization time. Verify each reported value against the final CSV/JSON files before submission. Add references from a verified literature search; no bibliography has been invented by this script.
