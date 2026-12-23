"""Unit tests for all review-driven fixes and new defense/verification modules."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from attacks.certificate_composition import (
    evaluate_ml_linkage_on_sequential_corpus,
    evaluate_stripped_baseline_and_commitment_audit,
    load_event_pairs,
)
from attacks.membership_inference import compare_mia_across_models
from certificates.commitments import verify_artifact_commitment
from certificates.protected_certificate import (
    generate_protected_certificate,
    harden_protected_certificate_metadata,
)
from certificates.registry_integrity import (
    append_registry_event,
    compute_merkle_root,
    create_registry_checkpoint,
    generate_merkle_inclusion_proof,
    verify_merkle_inclusion_proof,
    verify_registry_log,
)
from certificates.zk_threshold_proof import (
    create_authenticated_evaluation_zkp,
    prove_threshold_satisfaction,
    verify_authenticated_evaluation_zkp,
    verify_threshold_satisfaction,
)
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from data.partition import ClientPartition
from models.cnn import get_model
from unlearning.canary_test import (
    CanaryConfig,
    CanaryTrainDataset,
    build_canary_eval_dataset,
    evaluate_canary_forgetting,
)
from unlearning.dp_defense import (
    apply_gaussian_weight_perturbation,
    evaluate_restricted_api_privileged_attack,
    train_dp_fedavg_and_retrain,
)
from unlearning.federaser import (
    HistoricalUpdates,
    federaser_iterative_unlearn,
    reconstruct_federaser_state,
)
from unlearning.gradient_ascent import gradient_ascent_unlearn
from unlearning.verify_unlearning import compute_combined_forgetting_verdict
from attacks.membership_inference import (
    compare_mia_across_models,
    evaluate_distribution_indistinguishability,
)


class TestReviewFixes(unittest.TestCase):
    def test_artifact_commitment_roundtrip_and_metadata_hardening(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            orig = d / "orig.pt"
            unl = d / "unl.pt"
            req = d / "req.json"
            torch.manual_seed(1)
            torch.save(get_model(num_classes=10).state_dict(), orig)
            torch.manual_seed(2)
            torch.save(get_model(num_classes=10).state_dict(), unl)
            req.write_text('{"client_id": 0}', encoding="utf-8")

            cert, salt_hex = generate_protected_certificate(
                client_id=0,
                deletion_request_path=req,
                original_model_path=orig,
                unlearned_model_path=unl,
                verification_metrics={"forget_client_id": 0.0, "unlearned_global_accuracy": 0.68},
                method="federaser",
                event_sequence=1,
            )
            hardened = harden_protected_certificate_metadata(cert, salt_hex)
            self.assertNotIn("timestamp", hardened)
            self.assertIn("timestamp_bucket", hardened)
            self.assertNotIn("event_sequence", hardened)
            self.assertNotIn("original_model_hash", hardened)
            self.assertNotIn("unlearned_model_hash", hardened)
            self.assertNotIn("deletion_request_hash", hardened)
            self.assertNotIn("forget_client_id", hardened["metric_commitments"])
            salt_bytes = bytes.fromhex(salt_hex)
            self.assertTrue(
                verify_artifact_commitment(
                    "original_model_hash",
                    cert["original_model_hash"],
                    hardened["artifact_commitments"]["original_model_hash"],
                    salt_bytes,
                )
            )
            self.assertFalse(
                verify_artifact_commitment(
                    "original_model_hash",
                    cert["unlearned_model_hash"],
                    hardened["artifact_commitments"]["original_model_hash"],
                    salt_bytes,
                )
            )

    def test_real_certificate_audit_shows_hardening_and_metric_fingerprinting(self):
        pairs = load_event_pairs(
            PROJECT_ROOT / "certificates" / "baseline",
            PROJECT_ROOT / "certificates" / "protected",
            num_clients=10,
        )
        audit = evaluate_stripped_baseline_and_commitment_audit(
            pairs, num_clients=10, repetitions=200, seed=7
        )
        self.assertEqual(audit["stripped_baseline_sha256_enumeration_hits"], 10)
        self.assertEqual(audit["fully_stripped_baseline_unique_metric_vectors"], 10)
        self.assertEqual(audit["protected_raw_metric_vectors_exposed"], 0)
        self.assertEqual(audit["protected_unkeyed_enumeration_hits"], 0)
        self.assertEqual(audit["protected_wrong_salt_enumeration_hits"], 0)
        self.assertGreater(
            audit["metadata_linkage_before_vs_after_hardening"]["10"][
                "standard_protected_linkage_accuracy"
            ],
            0.99,
        )
        self.assertLess(
            audit["metadata_linkage_before_vs_after_hardening"]["10"][
                "hardened_protected_linkage_accuracy"
            ],
            0.25,
        )

    def test_federaser_safe_batchnorm_prevents_negative_running_var(self):
        torch.manual_seed(0)
        model = get_model(num_classes=10)
        w0 = {k: v.clone() for k, v in model.state_dict().items()}
        history = HistoricalUpdates()
        partitions = [
            ClientPartition(client_id=cid, indices=[cid], num_samples=10, class_distribution={0: 10})
            for cid in range(3)
        ]
        for rnd in range(1, 5):
            for cid in range(3):
                delta = {
                    k: (torch.full_like(v, -0.4) if k.endswith("running_var") else torch.zeros_like(v))
                    for k, v in w0.items()
                    if v.dtype.is_floating_point
                }
                history.save_update(cid, rnd, delta)

        remaining = partitions[1:]
        factors = {1: 0.2, 2: 0.2}
        safe_sd = reconstruct_federaser_state(
            w0, history, remaining, factors, [1, 2, 3, 4],
            preserve_step_norm=True, safe_batchnorm=True,
        )
        for k, v in safe_sd.items():
            if k.endswith("running_var"):
                self.assertGreater(float(v.min().item()), 0.0)

        probe_model = get_model(num_classes=10)
        probe_model.load_state_dict(safe_sd)
        probe_model.eval()
        out = probe_model(torch.randn(4, 3, 32, 32))
        self.assertTrue(torch.isfinite(out).all())

    def test_compare_mia_across_models_returns_all_three_roles(self):
        x_tr = torch.randn(20, 3, 32, 32)
        y_tr = torch.randint(0, 10, (20,))
        x_te = torch.randn(20, 3, 32, 32)
        y_te = torch.randint(0, 10, (20,))
        train_ds = TensorDataset(x_tr, y_tr)
        test_ds = TensorDataset(x_te, y_te)
        part = ClientPartition(client_id=0, indices=list(range(10)), num_samples=10, class_distribution={0: 10})
        cfg = {"num_classes": 10, "batch_size": 8}

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            paths = [d / "orig.pt", d / "unl.pt", d / "ret.pt"]
            for s, p in enumerate(paths):
                torch.manual_seed(s)
                torch.save(get_model(num_classes=10).state_dict(), p)
            res = compare_mia_across_models(
                paths[0], paths[1], paths[2], part, train_ds, test_ds, cfg, seed=42
            )
            self.assertIn("original", res["models"])
            self.assertIn("unlearned", res["models"])
            self.assertIn("retrain_never_seen", res["models"])

    def test_canary_dataset_gradient_ascent_resnet_and_dp_perturbation(self):
        x = torch.zeros(24, 3, 32, 32)
        y = torch.arange(24) % 10
        base_ds = TensorDataset(x, y)
        canary_cfg = CanaryConfig(trigger_size=4, trigger_value=3.0, target_class=9, poison_fraction=0.5, seed=1)
        wrapped = CanaryTrainDataset(base_ds, list(range(12)), canary_cfg)
        eval_ds = build_canary_eval_dataset(base_ds, canary_cfg, max_samples=10)
        self.assertGreater(len(wrapped.poisoned_indices), 0)
        self.assertGreater(len(eval_ds), 0)

        m = get_model(num_classes=10, arch="resnet_small")
        res_canary = evaluate_canary_forgetting(m, m, m, eval_ds, target_class=9, batch_size=8)
        self.assertIn("original_canary_asr", res_canary)

        parts = [
            ClientPartition(client_id=0, indices=list(range(12)), num_samples=12, class_distribution={0: 12}),
            ClientPartition(client_id=1, indices=list(range(12, 24)), num_samples=12, class_distribution={1: 12}),
        ]
        cfg = {"num_classes": 10, "batch_size": 8, "learning_rate": 0.01, "momentum": 0.0, "local_epochs": 1, "seed": 42}
        ga = gradient_ascent_unlearn(
            m, [parts[0]], [parts[1]], base_ds, base_ds, cfg,
            ascent_epochs=1, recovery_rounds=1, arch="resnet_small",
        )
        self.assertEqual(ga["method"], "gradient_ascent_recovery")
        perturbed = apply_gaussian_weight_perturbation(m.state_dict(), noise_std=0.05, seed=7)
        self.assertEqual(set(perturbed.keys()), set(m.state_dict().keys()))

        # Test iterative FedEraser + training-time DP + combined verdict
        w0 = {k: v.clone() for k, v in m.state_dict().items()}
        hist = HistoricalUpdates()
        for rnd in range(1, 3):
            for p in parts:
                delta = {
                    k: torch.zeros_like(v)
                    for k, v in w0.items()
                    if v.dtype.is_floating_point and not k.endswith(("running_mean", "running_var"))
                }
                hist.save_update(p.client_id, rnd, delta)
        it_res = federaser_iterative_unlearn(
            [0], w0, hist, parts, base_ds, base_ds, cfg,
            calibration_interval=1, calibration_epochs=1, arch="resnet_small",
        )
        self.assertEqual(it_res["method"], "federaser_iterative")

        dp_cfg = dict(cfg, num_rounds=1)
        dp_res = train_dp_fedavg_and_retrain(
            parts, base_ds, base_ds, dp_cfg,
            forget_client_id=0, clip_norm=1.0, noise_multiplier=0.5, seed=42, arch="resnet_small",
        )
        self.assertIn("privileged_top1_correct", dp_res)

        verdict = compute_combined_forgetting_verdict(
            unlearned_test_acc=0.80, retrain_test_acc=0.81, relative_state_distance=0.5,
            mia_auc_unlearned=0.50, mia_auc_retrain=0.49, canary_asr_unlearned=0.0, canary_asr_retrain=0.0,
        )
        self.assertEqual(verdict["verdict"], "CONSISTENT_WITH_RETRAINING")

        # Test ML linkage evaluator on synthetic repeated-client records
        seq_recs = []
        for idx in range(20):
            cid = idx % 2
            v2 = {
                "event_sequence": idx + 1,
                "method": "federaser",
                "verification_outcome": "PASS",
                "client_commitment": f"{idx:064x}",
                "original_model_hash": f"{(idx // 5):064x}",
                "timestamp": f"2026-11-0{(idx // 5) + 1}T00:00:00+00:00",
            }
            v21 = harden_protected_certificate_metadata(v2, f"{(idx + 1):064x}")
            seq_recs.append({"client_id": cid, "protected_v2": v2, "hardened_v21": v21})
        ml_res = evaluate_ml_linkage_on_sequential_corpus(seq_recs, seed=42)
        self.assertIn("hardened_v21", ml_res)

    def test_zk_threshold_proof_merkle_incremental_and_distribution_tests(self):
        # 1. Zero-knowledge threshold proof soundness & v2.2 embedding
        metrics = {
            "unlearned_global_accuracy": 0.72,
            "accuracy_drop": -0.01,
            "relative_l2_distance": 0.45,
        }
        policy = {
            "min_accuracy": 0.60,
            "max_accuracy_drop": 0.05,
            "max_relative_l2_distance": 1.25,
        }
        zk_bundle, _ = prove_threshold_satisfaction(metrics, policy, context_id="evt_zk_1")
        self.assertTrue(
            verify_threshold_satisfaction(zk_bundle, policy, context_id="evt_zk_1")["verified"]
        )
        # Strict threshold violation must fail
        strict_policy = dict(policy, min_accuracy=0.80)
        self.assertFalse(
            verify_threshold_satisfaction(zk_bundle, strict_policy, context_id="evt_zk_1")[
                "verified"
            ]
        )
        # Wrong context replay must fail
        self.assertFalse(
            verify_threshold_satisfaction(zk_bundle, policy, context_id="evt_other")["verified"]
        )

        # 1b. Authenticated evaluation binding for ZKP
        eval_sk = Ed25519PrivateKey.generate()
        auth_zk, _ = create_authenticated_evaluation_zkp(
            metrics,
            policy,
            context_id="evt_auth_1",
            evaluator_private_key=eval_sk,
            original_model_hash="a" * 64,
            unlearned_model_hash="b" * 64,
            reference_model_hash="c" * 64,
            eval_dataset_sha256="d" * 64,
        )
        self.assertTrue(
            verify_authenticated_evaluation_zkp(
                auth_zk,
                policy,
                eval_sk.public_key(),
                expected_context_id="evt_auth_1",
                expected_original_model_hash="a" * 64,
                expected_unlearned_model_hash="b" * 64,
                expected_reference_model_hash="c" * 64,
                expected_eval_dataset_sha256="d" * 64,
            )["verified"]
        )
        self.assertFalse(
            verify_authenticated_evaluation_zkp(
                auth_zk,
                policy,
                eval_sk.public_key(),
                expected_unlearned_model_hash="f" * 64,
            )["verified"]
        )
        other_sk = Ed25519PrivateKey.generate()
        self.assertFalse(
            verify_authenticated_evaluation_zkp(
                auth_zk, policy, other_sk.public_key()
            )["verified"]
        )

        # 2. Incremental O(1) registry append + Merkle O(log n) inclusion proof
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            log_path = d / "registry.jsonl"
            pk = Ed25519PrivateKey.generate()
            certs = []
            for seq in range(1, 6):
                c = {
                    "event_sequence": seq,
                    "event_id": f"{seq:032x}",
                    "metric": seq * 0.1,
                }
                certs.append(c)
                append_registry_event(log_path, c, pk, incremental=(seq > 1))
            state = verify_registry_log(log_path, pk.public_key())
            self.assertEqual(state["event_count"], 5)
            ckpt = create_registry_checkpoint(log_path, pk)
            with log_path.open("r", encoding="utf-8") as fh:
                import json as _json
                digests = [_json.loads(line)["certificate_sha256"] for line in fh]
            root = compute_merkle_root(digests)
            self.assertEqual(ckpt["merkle_root"], root)
            proof = generate_merkle_inclusion_proof(digests, 2)
            self.assertTrue(verify_merkle_inclusion_proof(digests[2], proof, root))
            self.assertFalse(verify_merkle_inclusion_proof(digests[1], proof, root))

        # 3. Statistical KS + JSD indistinguishability & server-momentum FedEraser
        x = torch.zeros(20, 3, 32, 32)
        y = torch.arange(20) % 10
        ds = TensorDataset(x, y)
        m1 = get_model(num_classes=10)
        m2 = get_model(num_classes=10)
        m2.load_state_dict(m1.state_dict())
        dist_stats = evaluate_distribution_indistinguishability(m1, m2, ds, list(range(10)), batch_size=8)
        self.assertAlmostEqual(dist_stats["mean_js_divergence"], 0.0, places=6)
        self.assertGreater(dist_stats["ks_pvalue"], 0.99)
        ver = compute_combined_forgetting_verdict(
            unlearned_test_acc=0.75,
            retrain_test_acc=0.75,
            relative_state_distance=0.2,
            mia_auc_unlearned=0.50,
            mia_auc_retrain=0.50,
            canary_asr_unlearned=0.0,
            canary_asr_retrain=0.0,
            ks_pvalue=dist_stats["ks_pvalue"],
            mean_js_divergence=dist_stats["mean_js_divergence"],
        )
        self.assertEqual(ver["verdict"], "CONSISTENT_WITH_RETRAINING")

        parts = [
            ClientPartition(client_id=0, indices=list(range(10)), num_samples=10, class_distribution={0: 10}),
            ClientPartition(client_id=1, indices=list(range(10, 20)), num_samples=10, class_distribution={1: 10}),
        ]
        w0 = {k: v.clone() for k, v in m1.state_dict().items()}
        hist = HistoricalUpdates()
        for rnd in range(1, 3):
            for p in parts:
                hist.save_update(p.client_id, rnd, {
                    k: torch.zeros_like(v)
                    for k, v in w0.items()
                    if v.dtype.is_floating_point and not k.endswith(("running_mean", "running_var"))
                })
        cfg = {"num_classes": 10, "batch_size": 8, "learning_rate": 0.02, "momentum": 0.9}
        mom_res = federaser_iterative_unlearn(
            [0], w0, hist, parts, ds, ds, cfg, calibration_interval=1, server_momentum=0.3
        )
        self.assertEqual(mom_res["method"], "federaser_momentum")

        # 4. Held-out canary location + restricted API evaluator
        held_cfg = CanaryConfig(trigger_size=4, trigger_value=2.0, target_class=8, poison_fraction=0.5, seed=9, location="top_left")
        held_eval = build_canary_eval_dataset(ds, held_cfg, max_samples=6)
        self.assertGreater(len(held_eval), 0)
        api_res = evaluate_restricted_api_privileged_attack(
            m1, m2, parts, ds, true_forget_client_id=0, query_budgets=(5,), seeds=(42,)
        )
        self.assertIn("zkp_certificate_only", api_res)
        self.assertAlmostEqual(api_res["zkp_certificate_only"]["5"]["top1_accuracy"], 0.5)

    def test_tabular_mlp_and_small_batch_safety(self):
        x = torch.randn(21, 16)
        y = torch.arange(21) % 3
        ds = TensorDataset(x, y)
        parts = [
            ClientPartition(client_id=0, indices=[0], num_samples=1, class_distribution={0: 1}),
            ClientPartition(client_id=1, indices=list(range(1, 11)), num_samples=10, class_distribution={1: 10}),
            ClientPartition(client_id=2, indices=list(range(11, 21)), num_samples=10, class_distribution={2: 10}),
        ]
        m = get_model(num_classes=3, arch="mlp", input_dim=16)
        w0 = {k: v.clone() for k, v in m.state_dict().items()}
        hist = HistoricalUpdates()
        for p in parts:
            hist.save_update(
                p.client_id,
                1,
                {
                    k: torch.zeros_like(v)
                    for k, v in w0.items()
                    if v.dtype.is_floating_point and not k.endswith(("running_mean", "running_var"))
                },
            )
        cfg = {"num_classes": 3, "input_dim": 16, "batch_size": 4, "learning_rate": 0.02, "momentum": 0.9}
        res = federaser_iterative_unlearn(
            [0], w0, hist, parts, ds, ds, cfg, calibration_interval=1, server_momentum=0.3, arch="mlp"
        )
        self.assertEqual(res["method"], "federaser_momentum")
        self.assertGreaterEqual(res["unlearned_global_accuracy"], 0.0)

    def test_ed25519_signing_works_on_hardened_v21_and_v22_certificates(self):
        from certificates.authentication import create_signature_record, verify_signature_record
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            orig = d / "orig.pt"
            unl = d / "unl.pt"
            req = d / "req.json"
            torch.manual_seed(3)
            torch.save(get_model(num_classes=2, arch="mlp", input_dim=8).state_dict(), orig)
            torch.save(get_model(num_classes=2, arch="mlp", input_dim=8).state_dict(), unl)
            req.write_text('{"client_id": 0}', encoding="utf-8")
            cert, salt_hex = generate_protected_certificate(
                client_id=0,
                deletion_request_path=req,
                original_model_path=orig,
                unlearned_model_path=unl,
                verification_metrics={"unlearned_global_accuracy": 0.90},
                method="federaser_momentum",
                event_sequence=1,
            )
            hardened = harden_protected_certificate_metadata(cert, salt_hex)
            key = Ed25519PrivateKey.generate()
            sig = create_signature_record(hardened, key)
            verify_signature_record(hardened, sig, key.public_key())


if __name__ == "__main__":
    unittest.main()
