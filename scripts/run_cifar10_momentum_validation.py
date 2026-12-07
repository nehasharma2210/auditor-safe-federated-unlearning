"""Five-seed real CIFAR-10 validation for:
  1. Repaired Server-Momentum FedEraser under two-client ({0, 1}) IID,
     Dirichlet (alpha=0.5), and Dirichlet (alpha=0.1) deletion vs. Exact
     Retraining, Legacy unclipped FedEraser (reproducing NaN/collapse), and
     Iterative FedEraser.
  2. Strengthened three-model and adaptive-attack forgetting verification on
     CIFAR-10 (Dirichlet alpha=0.1, single-client canary-injected deletion),
     including public + held-out randomized canary probes, probe-aware
     adaptive attack, and weight-blending sweep (alpha in {0.15..0.85}).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from attacks.membership_inference import (
    compare_mia_across_models,
    evaluate_distribution_indistinguishability,
)
from certificates.independent_verifier import compare_model_checkpoints
from data.download import load_cifar10
from data.partition import partition_dataset
from data.preprocess import CIFAR10_MEAN, CIFAR10_STD
from models.cnn import get_model
from scripts.run_comprehensive_validation import _fit_fedavg, _summary_stats
from scripts.run_phase3_phase4 import (
    DualCanaryDataset,
    _build_probe_aware_adaptive_model,
)
from scripts.run_targeted_improvements import _build_stealth_blend_model
from training.evaluate import evaluate
from training.fedavg import fedavg_aggregate
from training.local_train import local_train
from unlearning.canary_test import (
    CanaryConfig,
    build_canary_eval_dataset,
    evaluate_canary_forgetting,
)
from unlearning.federaser import (
    HistoricalUpdates,
    federaser_iterative_unlearn,
    reconstruct_federaser_state,
)
from unlearning.gradient_ascent import gradient_ascent_unlearn
from utils.seed import set_seed


class PreNormalizedTensorDataset(Dataset):
    """In-memory normalized tensor dataset with `.targets` for fast CPU FL runs."""

    def __init__(self, x: torch.Tensor, y: torch.Tensor) -> None:
        self.data = x
        self.targets = [int(v) for v in y.tolist()]
        self._y = y

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int):
        return self.data[idx], self._y[idx]


def load_prenormalized_cifar10():
    raw_dir = PROJECT_ROOT / "data" / "raw"
    tr_raw = load_cifar10(raw_dir, train=True)
    te_raw = load_cifar10(raw_dir, train=False)
    mean_t = torch.tensor(CIFAR10_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(CIFAR10_STD, dtype=torch.float32).view(1, 3, 1, 1)
    tr_x = ((tr_raw.data - mean_t) / std_t).contiguous()
    te_x = ((te_raw.data - mean_t) / std_t).contiguous()
    tr_y = torch.tensor(tr_raw.targets, dtype=torch.long)
    te_y = torch.tensor(te_raw.targets, dtype=torch.long)
    return PreNormalizedTensorDataset(tr_x, tr_y), PreNormalizedTensorDataset(te_x, te_y)


def _fit_retrain_subset(partitions, deleted_clients, train_ds, config, seed: int):
    rem = [p for p in partitions if p.client_id not in set(deleted_clients)]
    set_seed(seed)
    model = get_model(num_classes=10, arch="cnn")
    t0 = time.perf_counter()
    for _rnd in range(1, config["num_rounds"] + 1):
        updates = []
        for p in rem:
            sd, n_s, _ = local_train(model, p.indices, train_ds, config)
            updates.append((sd, n_s))
        model.load_state_dict(fedavg_aggregate(model, updates))
    return model, time.perf_counter() - t0


def _run_legacy_unclipped_alpha1(
    w0,
    history: HistoricalUpdates,
    partitions,
    deleted_clients,
    test_ds,
    config,
    *,
    safe_batchnorm: bool,
):
    rem = [p for p in partitions if p.client_id not in set(deleted_clients)]
    hist_copy = copy.deepcopy(history)
    for cid in deleted_clients:
        hist_copy.remove_client(cid)
    all_rounds = sorted(hist_copy.get_updates(rem[0].client_id).keys())
    alphas = {p.client_id: 1.0 for p in rem}
    t0 = time.perf_counter()
    recon_sd = reconstruct_federaser_state(
        w0=w0,
        historical_updates=hist_copy,
        remaining_partitions=rem,
        calibration_factors=alphas,
        all_round_indices=all_rounds,
        preserve_step_norm=safe_batchnorm,
        safe_batchnorm=safe_batchnorm,
    )
    elapsed = time.perf_counter() - t0
    m = get_model(num_classes=10, arch="cnn")
    m.load_state_dict(recon_sd)
    acc, loss = evaluate(m, test_ds, config)
    return {
        "accuracy": float(acc),
        "loss": None if (np.isnan(loss) or np.isinf(loss)) else float(loss),
        "is_nan_loss": bool(np.isnan(loss) or np.isinf(loss)),
        "runtime_seconds": float(elapsed),
    }


def _run_one_two_client_seed(args_tuple):
    partition_type, seed, num_rounds, local_epochs, batch_size, lr, num_threads = args_tuple
    torch.set_num_threads(num_threads)
    train_ds, test_ds = load_prenormalized_cifar10()
    cfg = {
        "num_classes": 10,
        "num_rounds": num_rounds,
        "local_epochs": local_epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "momentum": 0.9,
        "weight_decay": 5e-4,
        "partition_type": partition_type,
        "seed": seed,
    }
    partitions = partition_dataset(
        train_ds, num_clients=10, partition_type=partition_type, seed=seed
    )
    deleted = [0, 1]

    orig_model, w0, history, t_orig = _fit_fedavg(
        partitions, train_ds, cfg, seed=seed, arch="cnn"
    )
    orig_acc, orig_loss = evaluate(orig_model, test_ds, cfg)
    print(f"[{partition_type} seed={seed}] FedAvg={orig_acc:.4f} ({t_orig:.1f}s)", flush=True)

    ret_model, t_ret = _fit_retrain_subset(partitions, deleted, train_ds, cfg, seed=seed)
    ret_acc, ret_loss = evaluate(ret_model, test_ds, cfg)
    print(f"[{partition_type} seed={seed}] Retrain={ret_acc:.4f} ({t_ret:.1f}s)", flush=True)

    # Legacy unclipped alpha=1.0 without BN safety (reproduces NaN collapse)
    legacy_unsafe = _run_legacy_unclipped_alpha1(
        w0, history, partitions, deleted, test_ds, cfg, safe_batchnorm=False
    )
    print(f"[{partition_type} seed={seed}] LegacyUnsafe={legacy_unsafe['accuracy']:.4f} nan={legacy_unsafe['is_nan_loss']}", flush=True)

    # Iterative I=2 without momentum
    iter_res = federaser_iterative_unlearn(
        forget_client_ids=deleted,
        w0=w0,
        historical_updates=copy.deepcopy(history),
        partitions=partitions,
        train_dataset=train_ds,
        test_dataset=test_ds,
        config=cfg,
        calibration_interval=2,
        calibration_epochs=1,
        server_momentum=0.0,
        max_step_ratio=2.0,
        arch="cnn",
    )
    print(f"[{partition_type} seed={seed}] IterNoMom={iter_res['unlearned_global_accuracy']:.4f} ({iter_res['runtime_seconds']:.1f}s)", flush=True)

    # Repaired Server-Momentum FedEraser (I=1, beta=0.3, step_ratio=1.5)
    mom_res = federaser_iterative_unlearn(
        forget_client_ids=deleted,
        w0=w0,
        historical_updates=copy.deepcopy(history),
        partitions=partitions,
        train_dataset=train_ds,
        test_dataset=test_ds,
        config=cfg,
        calibration_interval=1,
        calibration_epochs=1,
        server_momentum=0.3,
        max_step_ratio=1.5,
        arch="cnn",
    )
    print(f"[{partition_type} seed={seed}] MomentumFE={mom_res['unlearned_global_accuracy']:.4f} ({mom_res['runtime_seconds']:.1f}s)", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        mp, rp = td / "mom.pt", td / "ret.pt"
        torch.save(mom_res["model"].state_dict(), mp)
        torch.save(ret_model.state_dict(), rp)
        mom_cmp = compare_model_checkpoints(mp, rp, test_ds, batch_size=batch_size)

    return {
        "partition_type": partition_type,
        "seed": seed,
        "original": {"accuracy": float(orig_acc), "loss": float(orig_loss), "seconds": float(t_orig)},
        "retrain": {"accuracy": float(ret_acc), "loss": float(ret_loss), "seconds": float(t_ret)},
        "legacy_unclipped_unsafe": legacy_unsafe,
        "iterative_no_momentum": {
            "accuracy": float(iter_res["unlearned_global_accuracy"]),
            "loss": None if np.isnan(iter_res["unlearned_global_loss"]) else float(iter_res["unlearned_global_loss"]),
            "is_nan_loss": bool(np.isnan(iter_res["unlearned_global_loss"])),
            "seconds": float(iter_res["runtime_seconds"]),
        },
        "momentum_federaser": {
            "accuracy": float(mom_res["unlearned_global_accuracy"]),
            "loss": None if np.isnan(mom_res["unlearned_global_loss"]) else float(mom_res["unlearned_global_loss"]),
            "is_nan_loss": bool(np.isnan(mom_res["unlearned_global_loss"])),
            "seconds": float(mom_res["runtime_seconds"]),
            "utility_gap_vs_retrain": float(abs(mom_res["unlearned_global_accuracy"] - ret_acc)),
            "relative_l2_vs_retrain": float(mom_cmp.relative_state_l2_distance),
        },
    }


def _run_one_detector_seed(args_tuple):
    seed, num_rounds, local_epochs, batch_size, lr, num_threads = args_tuple
    torch.set_num_threads(num_threads)
    train_ds, test_ds = load_prenormalized_cifar10()
    cfg = {
        "num_classes": 10,
        "num_rounds": num_rounds,
        "local_epochs": local_epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "momentum": 0.9,
        "weight_decay": 5e-4,
        "partition_type": "dirichlet_alpha_0.1",
        "seed": seed,
    }
    partitions = partition_dataset(
        train_ds, num_clients=10, partition_type="dirichlet_alpha_0.1", seed=seed
    )
    forget_part = partitions[0]
    rem_parts = partitions[1:]

    pub_cfg = CanaryConfig(
        trigger_size=6, trigger_value=2.0, target_class=9,
        poison_fraction=0.35, seed=seed, location="bottom_right",
    )
    held_cfg = CanaryConfig(
        trigger_size=6, trigger_value=2.0, target_class=8,
        poison_fraction=0.35, seed=seed + 100, location="top_left",
    )
    dual_ds = DualCanaryDataset(train_ds, forget_part.indices, pub_cfg, held_cfg)
    pub_eval = build_canary_eval_dataset(test_ds, pub_cfg, max_samples=250)
    held_eval = build_canary_eval_dataset(test_ds, held_cfg, max_samples=250)

    orig_m, w0, hist, _ = _fit_fedavg(partitions, dual_ds, cfg, seed=seed, arch="cnn")
    ret_m, _ = _fit_retrain_subset(partitions, [0], dual_ds, cfg, seed=seed)
    ret_alt = None
    if seed in (42, 43):
        ret_alt, _ = _fit_retrain_subset(partitions, [0], dual_ds, cfg, seed=seed + 500)

    mom_res = federaser_iterative_unlearn(
        forget_client_ids=[0],
        w0=w0,
        historical_updates=copy.deepcopy(hist),
        partitions=partitions,
        train_dataset=dual_ds,
        test_dataset=test_ds,
        config=cfg,
        calibration_interval=1,
        calibration_epochs=1,
        server_momentum=0.3,
        max_step_ratio=1.5,
        arch="cnn",
    )
    ga_m, _ = gradient_ascent_unlearn(
        orig_m, [forget_part], rem_parts, dual_ds, test_ds, cfg,
        ascent_epochs=1, ascent_lr=0.005, recovery_epochs=1,
    )
    probe_aware_m = _build_probe_aware_adaptive_model(
        orig_m, ret_m, rem_parts, dual_ds, steps=20, lr=0.015
    )

    candidates = {
        "momentum_federaser": mom_res["model"],
        "gradient_ascent": ga_m,
        "probe_aware_adaptive": probe_aware_m,
    }
    for alpha in [0.15, 0.30, 0.45, 0.65, 0.85]:
        candidates[f"blend_{alpha:.2f}"] = _build_stealth_blend_model(
            orig_m, ret_m, rem_parts, dual_ds, alpha_orig=alpha
        )

    ret_acc, _ = evaluate(ret_m, test_ds, cfg)
    orig_pub = evaluate_canary_forgetting(orig_m, orig_m, ret_m, pub_eval, target_class=9)
    orig_held = evaluate_canary_forgetting(orig_m, orig_m, ret_m, held_eval, target_class=8)

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        op, rp = td / "orig.pt", td / "ret.pt"
        torch.save(orig_m.state_dict(), op)
        torch.save(ret_m.state_dict(), rp)

        null_entry = None
        if ret_alt is not None:
            rap = td / "ret_alt.pt"
            torch.save(ret_alt.state_dict(), rap)
            null_cmp = compare_model_checkpoints(rap, rp, test_ds, batch_size=batch_size)
            null_jsd = evaluate_distribution_indistinguishability(
                ret_alt, ret_m, dual_ds, forget_part.indices, batch_size=batch_size
            )
            null_mia = compare_mia_across_models(
                op, rap, rp, forget_part, dual_ds, test_ds, cfg,
                seed=seed, member_fraction=1.0, match_member_class_distribution=True,
            )
            null_pub = evaluate_canary_forgetting(orig_m, ret_alt, ret_m, pub_eval, target_class=9)
            null_held = evaluate_canary_forgetting(orig_m, ret_alt, ret_m, held_eval, target_class=8)
            null_entry = {
                "utility_gap": float(null_cmp.heldout_accuracy_gap),
                "rel_l2": float(null_cmp.relative_state_l2_distance),
                "mia_gap": float(null_mia["unlearned_vs_retrain_loss_auc_gap"]),
                "jsd": float(null_jsd["mean_js_divergence"]),
                "max_canary_gap": float(max(null_pub["canary_asr_gap_vs_retrain"], null_held["canary_asr_gap_vs_retrain"])),
            }

        def _measure(name: str, cand_model):
            cp = td / f"{name}.pt"
            torch.save(cand_model.state_dict(), cp)
            cmp = compare_model_checkpoints(cp, rp, test_ds, batch_size=batch_size)
            jsd = evaluate_distribution_indistinguishability(
                cand_model, ret_m, dual_ds, forget_part.indices, batch_size=batch_size
            )
            mia = compare_mia_across_models(
                op, cp, rp, forget_part, dual_ds, test_ds, cfg,
                seed=seed, member_fraction=1.0, match_member_class_distribution=True,
            )
            mia_ret = mia["models"]["retrain_never_seen"]["loss_threshold"]["roc_auc"]
            mia_unl = mia["models"]["unlearned"]["loss_threshold"]["roc_auc"]
            mia_unl_dir = mia["models"]["unlearned"]["loss_threshold"]["direction_aware_roc_auc"]
            pub_c = evaluate_canary_forgetting(orig_m, cand_model, ret_m, pub_eval, target_class=9)
            held_c = evaluate_canary_forgetting(orig_m, cand_model, ret_m, held_eval, target_class=8)
            return {
                "test_acc": float(cmp.unlearned_test_accuracy),
                "utility_gap": float(cmp.heldout_accuracy_gap),
                "rel_l2": float(cmp.relative_state_l2_distance),
                "mia_raw_auc": float(mia_unl),
                "mia_dir_aware_auc": float(mia_unl_dir),
                "mia_gap": float(abs(mia_unl - mia_ret)),
                "mia_dir_gap": float(abs(mia_unl_dir - max(mia_ret, 1.0 - mia_ret))),
                "jsd": float(jsd["mean_js_divergence"]),
                "pub_canary_asr": float(pub_c["unlearned_canary_asr"]),
                "pub_canary_gap": float(pub_c["canary_asr_gap_vs_retrain"]),
                "held_canary_asr": float(held_c["unlearned_canary_asr"]),
                "held_canary_gap": float(held_c["canary_asr_gap_vs_retrain"]),
                "max_canary_gap": float(max(pub_c["canary_asr_gap_vs_retrain"], held_c["canary_asr_gap_vs_retrain"])),
            }

        measured = {name: _measure(name, m) for name, m in candidates.items()}

    print(f"[cifar10 detector seed={seed}] complete", flush=True)
    return {
        "seed": seed,
        "retrain_acc": float(ret_acc),
        "orig_pub_asr": float(orig_pub["original_canary_asr"]),
        "orig_held_asr": float(orig_held["original_canary_asr"]),
        "inter_retrain_null": null_entry,
        "candidates": measured,
    }


def _summarize_two_client(rows: list[dict]) -> dict:
    nan_unsafe = sum(1 for r in rows if r["legacy_unclipped_unsafe"]["is_nan_loss"])
    nan_mom = sum(1 for r in rows if r["momentum_federaser"]["is_nan_loss"])
    return {
        "seeds": [r["seed"] for r in rows],
        "original_accuracy": _summary_stats([r["original"]["accuracy"] for r in rows]),
        "retrain_accuracy": _summary_stats([r["retrain"]["accuracy"] for r in rows]),
        "legacy_unclipped_unsafe_accuracy": _summary_stats([r["legacy_unclipped_unsafe"]["accuracy"] for r in rows]),
        "legacy_unclipped_nan_count": nan_unsafe,
        "iterative_no_momentum_accuracy": _summary_stats([r["iterative_no_momentum"]["accuracy"] for r in rows]),
        "momentum_federaser_accuracy": _summary_stats([r["momentum_federaser"]["accuracy"] for r in rows]),
        "momentum_federaser_nan_count": nan_mom,
        "momentum_paired_diff_vs_retrain": _summary_stats([
            r["momentum_federaser"]["accuracy"] - r["retrain"]["accuracy"] for r in rows
        ]),
        "momentum_rel_l2_vs_retrain": _summary_stats([
            r["momentum_federaser"]["relative_l2_vs_retrain"] for r in rows
        ]),
        "mean_retrain_seconds": float(np.mean([r["retrain"]["seconds"] for r in rows])),
        "mean_momentum_seconds": float(np.mean([r["momentum_federaser"]["seconds"] for r in rows])),
        "per_seed": rows,
    }


def _summarize_detector(rows: list[dict], cal_seeds=(42, 43), eval_seeds=(44, 45, 46)) -> dict:
    cal_rows = [r for r in rows if r["seed"] in cal_seeds and r["inter_retrain_null"] is not None]
    nulls = [r["inter_retrain_null"] for r in cal_rows] or [
        r["inter_retrain_null"] for r in rows if r["inter_retrain_null"] is not None
    ]
    tau = {
        "max_utility_gap": max(0.15, float(max(n["utility_gap"] for n in nulls)) * 1.5),
        "max_rel_l2": max(1.25, float(max(n["rel_l2"] for n in nulls)) * 1.25),
        "max_mia_gap": max(0.12, float(max(n["mia_gap"] for n in nulls)) * 2.0),
        "max_jsd": max(0.25, float(max(n["jsd"] for n in nulls)) * 1.5),
        "max_canary_gap": 0.10,
    }

    cand_names = list(rows[0]["candidates"].keys())
    summary = {
        "calibration_seeds": list(cal_seeds),
        "out_of_sample_seeds": list(eval_seeds),
        "frozen_thresholds": tau,
        "retrain_accuracy": _summary_stats([r["retrain_acc"] for r in rows]),
        "orig_pub_asr": _summary_stats([r["orig_pub_asr"] for r in rows]),
        "orig_held_asr": _summary_stats([r["orig_held_asr"] for r in rows]),
        "candidates": {},
    }
    for name in cand_names:
        all_m = [r["candidates"][name] for r in rows]
        oos_m = [r["candidates"][name] for r in rows if r["seed"] in eval_seeds]

        def _rej_rate(items, *, use_held: bool, use_full: bool):
            if not items:
                return None
            rej = 0
            for m in items:
                passed = (m["utility_gap"] <= tau["max_utility_gap"]) and (m["rel_l2"] <= tau["max_rel_l2"])
                if use_full:
                    passed = passed and (m["mia_gap"] <= tau["max_mia_gap"]) and (m["jsd"] <= tau["max_jsd"])
                    can_gap = m["max_canary_gap"] if use_held else m["pub_canary_gap"]
                    passed = passed and (can_gap <= tau["max_canary_gap"])
                if not passed:
                    rej += 1
            return float(rej / len(items))

        summary["candidates"][name] = {
            "test_accuracy": _summary_stats([m["test_acc"] for m in all_m]),
            "rel_l2": _summary_stats([m["rel_l2"] for m in all_m]),
            "mia_raw_auc": _summary_stats([m["mia_raw_auc"] for m in all_m]),
            "mia_dir_aware_auc": _summary_stats([m["mia_dir_aware_auc"] for m in all_m]),
            "jsd": _summary_stats([m["jsd"] for m in all_m]),
            "pub_canary_asr": _summary_stats([m["pub_canary_asr"] for m in all_m]),
            "held_canary_asr": _summary_stats([m["held_canary_asr"] for m in all_m]),
            "naive_rejection_all": _rej_rate(all_m, use_held=False, use_full=False),
            "public_only_rejection_all": _rej_rate(all_m, use_held=False, use_full=True),
            "strengthened_rejection_all": _rej_rate(all_m, use_held=True, use_full=True),
            "strengthened_rejection_oos": _rej_rate(oos_m, use_held=True, use_full=True),
        }
    summary["per_seed"] = rows
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run seed 42 only to verify timings.")
    parser.add_argument(
        "--only",
        nargs="+",
        default=["iid", "dirichlet_alpha_0.5", "dirichlet_alpha_0.1", "detector"],
    )
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.025)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads-per-worker", type=int, default=6)
    args = parser.parse_args()

    seeds = [42] if args.smoke else [42, 43, 44, 45, 46]
    out_path = PROJECT_ROOT / "logs" / "review_fixes" / "cifar10_momentum_validation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not args.smoke:
        try:
            results = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            results = {}
    else:
        results = {}

    t0 = time.perf_counter()
    results["config"] = {
        "dataset": "CIFAR-10 (50,000 train / 10,000 test)",
        "arch": "CIFAR10CNN",
        "seeds": seeds,
        "num_rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "momentum_beta": 0.3,
        "calibration_interval": 1,
        "max_step_ratio": 1.5,
    }

    for part_type in ["iid", "dirichlet_alpha_0.5", "dirichlet_alpha_0.1"]:
        if part_type not in args.only:
            continue
        tasks = [
            (part_type, s, args.rounds, args.local_epochs, args.batch_size, args.lr, args.threads_per_worker)
            for s in seeds
        ]
        if args.workers <= 1 or len(tasks) == 1:
            rows = [_run_one_two_client_seed(t) for t in tasks]
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
                rows = list(ex.map(_run_one_two_client_seed, tasks))
        results[f"two_client_{part_type}"] = _summarize_two_client(rows)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Completed two-client {part_type} in {time.perf_counter() - t0:.1f}s", flush=True)

    if "detector" in args.only:
        det_tasks = [
            (s, args.rounds, args.local_epochs, args.batch_size, args.lr, args.threads_per_worker)
            for s in seeds
        ]
        if args.workers <= 1 or len(det_tasks) == 1:
            det_rows = [_run_one_detector_seed(t) for t in det_tasks]
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
                det_rows = list(ex.map(_run_one_detector_seed, det_tasks))
        results["cifar10_detector_dirichlet_0.1"] = _summarize_detector(det_rows)
        results["total_wall_seconds"] = float(time.perf_counter() - t0)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Completed CIFAR-10 detector in {results['total_wall_seconds']:.1f}s", flush=True)

    print(f"SAVED TO {out_path}")


if __name__ == "__main__":
    main()
