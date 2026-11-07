# Threat Model

## System participants

| Participant | Role | Data or authority held |
|---|---|---|
| Federated server | Orchestrates rounds, aggregates updates, and processes deletion requests | Global model, received updates, event state |
| Federated clients | Train locally and contribute updates | Private local dataset and local training state |
| Unlearning requester | Identifies a client contribution for removal | Authority to request deletion for that contribution |
| Certificate issuer | Produces the event certificate and cryptographic attestations | Signing key, commitment salts, authorized measurements |
| Independent auditor | Checks certificate integrity and authorized evidence | Public signing key, certificate, and explicitly released evidence |
| Potential adversary | Collects, modifies, correlates, or fabricates artifacts | Depends on the attacker case below |

## Protected assets

1. Client identity and the mapping between a client and its deletion event.
2. Client training examples, labels, and partitions.
3. Gradients, model updates, and training-history records.
4. Verification metrics and the evidence used to compute them.
5. Model weights and metadata that can enable inference or linkage.
6. Certificate contents, event identifiers, sequence numbers, and timestamps.
7. Ed25519 private signing keys, HMAC authentication keys, and commitment salts.

The public certificate format suppresses raw metrics and uses a keyed client
commitment, but it still exposes model and deletion-request hashes, event
metadata, a method label, and an outcome. These fields may be identifying or
linkable when combined with auxiliary information.

## Attacker cases

| Attacker | Available information | Capabilities and goal | Limitations and assumptions |
|---|---|---|---|
| Curious auditor | Public certificates and any evidence intentionally released | Infer client identity, performance, or linkage across events | Does not receive private salts, keys, raw client data, or model weights unless separately authorized |
| Malicious server | Training state, submitted updates, and certificates it can issue | Omit unlearning, falsify measurements, replay events, or issue a false PASS | Cryptographic signatures constrain post-signing edits, not a dishonest issuer's initial claims |
| Malicious client | Its own data, updates, requests, and certificates visible to it | Submit malformed inputs or attempt to influence the global model | Does not control the issuer's signing key or other clients' private data |
| Certificate collector | Public baseline and protected certificate JSON payloads | Read `forget_client_id` from all 10 actual baseline certificates, enumerate baseline client hashes, and correlate paired event metadata | The historical directory also contains 10 HMAC sidecars; sidecars are not certificate payloads. Cannot open protected keyed commitments without the corresponding salt |
| Cross-event linkage attacker | Multiple certificates, event sequences/timestamps, model hashes, and auxiliary data | Link certificates to one another or to known events | Opaque event IDs alone do not ensure unlinkability |
| Metadata-only composition attacker | Paired baseline/protected certificates and shared public metadata; repeated protected certificates | Match certificate variants or infer same-client linkage from event fields | The paired historical corpus links variants of one event. A 100-event low-data pilot, rerun after the seed-before-model fix, tested equality rules across separately trained models (balanced accuracy 0.50). It does not test sequential deletion from one checkpoint or stronger classifiers |
| Auxiliary-information attacker | Protected certificates plus an explicitly supplied registry mapping | Resolve protected event sequences covered by the mapping | The available local legacy registry covers one event; results do not generalize to arbitrary auxiliary data |
| Colluding participants | Union of the colluders' local information and any shared artifacts | Combine client, server, and auditor observations | Guarantees depend on which parties collude; no collusion-resistant proof system is implemented |
| Attacker with model access | One or more original, unlearned, or reference models; possibly outputs | Run membership, contribution, or model-inversion attacks | Results from this case are not certificate-only privacy results |
| Attacker with auxiliary information | Public client attributes, known participation, timing, or external datasets | Join auxiliary facts to certificate metadata | The project has not evaluated every auxiliary-information source |

## Trust and access assumptions

- The issuer protects the Ed25519 private key and commitment salts. The public
  key is distributed through an independently trusted channel.
- A signature authenticates the signed snapshot from signing time; it does not
  establish that the issuer's original measurements were truthful or that the
  certificate existed before it was signed.
- Commitment openings are disclosed only through an authorized release
  procedure. The offline commitment helper checks values but is not an
  authorization service.
- The reference-model verifier trusts the provenance of the supplied
  measurements and the retraining calibration. This repository does not
  implement a trusted execution environment, zero-knowledge proof, or
  verifiable training computation.
- Training and reference-model randomness, data partitioning, evaluator code,
  and model access must be recorded for an experiment to be reproducible.
- The research runner is CPU-only and restores Python, NumPy, and PyTorch CPU
  RNG state from restricted checkpoints. CUDA training is not implemented or
  claimed; GPU RNG state is not saved.

## Out-of-scope claims

This design does not claim differential privacy, zero knowledge, universal
unlinkability, resistance to every model-inversion attack, or a cryptographic
proof that a malicious server actually removed a client's influence.
