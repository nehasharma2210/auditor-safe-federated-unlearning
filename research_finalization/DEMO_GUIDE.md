# Final demonstration guide

1. Show the federated pipeline: 10 CIFAR-10 IID clients, FedAvg, and the FedEraser deletion workflow.
2. Show one baseline and one protected certificate side by side; point out raw metrics vs commitments.
3. Show the composition exposure table: 15 raw values/event vs zero protected raw values.
4. Show commitment opening for events with salts; explicitly disclose event 1 salt unavailable.
5. Show the MIA result and explain that AUC near 0.5 applies only to this attack/threat model.
6. Show contribution inference and explain its stronger model-access assumptions.
7. Show HMAC/Ed25519 snapshot verification and clarify signing-time provenance.
8. Show ablation: structural sufficiency is not the same as recomputing the outcome.
9. Close with limitations and planned robustness experiments.
