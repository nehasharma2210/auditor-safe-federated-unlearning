from __future__ import annotations

import json
import os
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

import scripts.run_full_research_pipeline as research_pipeline
from data.partition import ClientPartition, partition_dataset
from scripts.run_full_research_pipeline import (
    _atomic_torch_save,
    _cap_partition,
    _fit_fedavg,
    _load_training_checkpoint,
    _numpy_rng_state_for_checkpoint,
    _peak_rss_bytes,
    _seeded_config,
    _sha256_file,
    _t_interval,
    _validate_dataset_archive_sha256,
)
from unlearning.federaser import _calibration_factor


class ToyDataset:
    def __init__(self) -> None:
        self.targets = [label for label in range(4) for _ in range(100)]

    def __len__(self) -> int:
        return len(self.targets)


def test_dirichlet_partitions_are_reproducible_complete_and_disjoint():
    dataset = ToyDataset()
    first = partition_dataset(dataset, 5, "dirichlet_alpha_0.5", seed=17)
    second = partition_dataset(dataset, 5, "dirichlet_alpha_0.5", seed=17)

    assert [part.indices for part in first] == [part.indices for part in second]
    all_indices = [index for part in first for index in part.indices]
    assert sorted(all_indices) == list(range(len(dataset)))
    assert len(set(all_indices)) == len(dataset)
    assert all(part.num_samples > 0 for part in first)
    assert all(
        sum(part.class_distribution.values()) == part.num_samples
        for part in first
    )


def test_full_pipeline_accepts_explicit_seed_matrix(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        research_pipeline.sys,
        "argv",
        [
            "run_full_research_pipeline.py",
            "--full",
            "--seeds",
            "42",
            "43",
            "44",
            "45",
            "46",
        ],
    )

    args = research_pipeline._arguments()

    assert args.full
    assert args.seeds == [42, 43, 44, 45, 46]


def test_full_pipeline_rejects_seed_override_outside_full_mode(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        research_pipeline.sys,
        "argv",
        ["run_full_research_pipeline.py", "--pilot", "--seeds", "42"],
    )

    with pytest.raises(SystemExit):
        research_pipeline._arguments()


@pytest.mark.parametrize(
    ("cosine_similarity", "partition_type", "expected"),
    [
        (0.5, "iid", 0.9),
        (0.5, "dirichlet_alpha_0.5", 0.5),
        (-0.5, "dirichlet_alpha_0.1", 0.0),
        (1.5, "dirichlet_alpha_0.1", 1.0),
    ],
)
def test_federaser_calibration_factor_respects_partition_regime(
    cosine_similarity: float, partition_type: str, expected: float
):
    assert _calibration_factor(cosine_similarity, partition_type) == pytest.approx(
        expected
    )


def test_dirichlet_low_alpha_is_not_more_class_mixed_than_iid():
    dataset = ToyDataset()
    iid = partition_dataset(dataset, 5, "iid", seed=23)
    non_iid = partition_dataset(dataset, 5, "dirichlet_alpha_0.1", seed=23)

    def mean_client_class_concentration(partitions):
        scores = []
        for partition in partitions:
            counts = np.asarray(list(partition.class_distribution.values()))
            scores.append(float(np.square(counts / counts.sum()).sum()))
        return float(np.mean(scores))

    assert mean_client_class_concentration(non_iid) > mean_client_class_concentration(iid)


def test_sample_cap_preserves_exact_indices_and_label_counts():
    dataset = ToyDataset()
    partition = partition_dataset(dataset, 4, "iid", seed=5)[0]
    capped = _cap_partition(partition, 7, 9, dataset.targets)

    assert capped.num_samples == 7
    assert len(set(capped.indices)) == 7
    assert sum(capped.class_distribution.values()) == 7


def test_seeded_config_uses_cell_seed_without_mutating_base_config():
    base_config = {"seed": 42, "num_rounds": 10}

    seeded = _seeded_config(base_config, 123)

    assert seeded == {"seed": 123, "num_rounds": 10}
    assert base_config["seed"] == 42


def _fit_initial_model(
    seed: int, output_dir: Path
) -> dict[str, torch.Tensor]:
    result = _fit_fedavg(
        [],
        None,
        None,
        {"num_rounds": 0, "num_classes": 2},
        seed,
        output_dir,
        save_history=False,
        resume=False,
    )
    return torch.load(result["model_path"], map_location="cpu", weights_only=True)


def test_fedavg_initial_model_parameters_repeat_for_same_seed(tmp_path):
    first = _fit_initial_model(123, tmp_path / "first")
    second = _fit_initial_model(123, tmp_path / "second")

    assert first.keys() == second.keys()
    assert all(torch.equal(first[key], second[key]) for key in first)


def test_fedavg_initial_model_parameters_differ_for_different_seeds(tmp_path):
    first = _fit_initial_model(123, tmp_path / "first")
    second = _fit_initial_model(456, tmp_path / "second")

    assert any(not torch.equal(first[key], second[key]) for key in first)


def test_training_checkpoint_restores_all_rng_states(tmp_path):
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    checkpoint = {
        "completed_rounds": 0,
        "model_state": torch.nn.Linear(2, 2).state_dict(),
        "rounds": [],
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }
    expected_next_values = (
        random.random(),
        np.random.random(),
        torch.rand(1),
    )
    checkpoint_path = tmp_path / "training_state.pt"
    torch.save(checkpoint, checkpoint_path)

    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)
    _load_training_checkpoint(
        checkpoint_path, torch.nn.Linear(2, 2), None, tmp_path
    )
    actual_next_values = (
        random.random(),
        np.random.random(),
        torch.rand(1),
    )

    assert actual_next_values[0] == expected_next_values[0]
    assert actual_next_values[1] == expected_next_values[1]
    assert torch.equal(actual_next_values[2], expected_next_values[2])


def test_training_checkpoint_with_safe_numpy_rng_payload_restores_states(tmp_path):
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    checkpoint = {
        "completed_rounds": 0,
        "model_state": torch.nn.Linear(2, 2).state_dict(),
        "rounds": [],
        "python_rng_state": random.getstate(),
        "numpy_rng_state": _numpy_rng_state_for_checkpoint(),
        "torch_rng_state": torch.get_rng_state(),
    }
    expected_next_values = (
        random.random(),
        np.random.random(),
        torch.rand(1),
    )
    checkpoint_path = tmp_path / "training_state.pt"
    torch.save(checkpoint, checkpoint_path)

    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)
    _load_training_checkpoint(
        checkpoint_path, torch.nn.Linear(2, 2), None, tmp_path
    )
    actual_next_values = (
        random.random(),
        np.random.random(),
        torch.rand(1),
    )

    assert actual_next_values[0] == expected_next_values[0]
    assert actual_next_values[1] == expected_next_values[1]
    assert torch.equal(actual_next_values[2], expected_next_values[2])


def test_interrupted_round_resume_matches_uninterrupted_training(
    tmp_path, monkeypatch
):
    def make_model(num_classes: int):
        return torch.nn.Sequential(
            torch.nn.Flatten(), torch.nn.Linear(4, num_classes)
        )

    monkeypatch.setattr(research_pipeline, "get_model", make_model)
    train_dataset = TensorDataset(
        torch.arange(32, dtype=torch.float32).reshape(8, 1, 2, 2) / 32,
        torch.tensor([0, 1, 0, 1, 0, 1, 0, 1]),
    )
    partition = ClientPartition(
        client_id=0,
        indices=list(range(8)),
        num_samples=8,
        class_distribution={0: 4, 1: 4},
    )
    config = {
        "num_rounds": 2,
        "num_classes": 2,
        "local_epochs": 1,
        "batch_size": 2,
        "learning_rate": 0.1,
        "momentum": 0.0,
        "weight_decay": 0.0,
    }
    uninterrupted = _fit_fedavg(
        [partition],
        train_dataset,
        train_dataset,
        config,
        123,
        tmp_path / "uninterrupted",
        save_history=False,
        resume=False,
    )
    interrupted_dir = tmp_path / "interrupted"
    _fit_fedavg(
        [partition],
        train_dataset,
        train_dataset,
        {**config, "num_rounds": 1},
        123,
        interrupted_dir,
        save_history=False,
        resume=False,
    )
    resumed = _fit_fedavg(
        [partition],
        train_dataset,
        train_dataset,
        config,
        123,
        interrupted_dir,
        save_history=False,
        resume=True,
    )
    expected = torch.load(
        uninterrupted["model_path"], map_location="cpu", weights_only=True
    )
    actual = torch.load(
        resumed["model_path"], map_location="cpu", weights_only=True
    )

    assert resumed["completed_rounds"] == 2
    assert all(torch.equal(expected[key], actual[key]) for key in expected)


def test_atomic_checkpoint_save_preserves_previous_file_on_interruption(
    tmp_path, monkeypatch
):
    checkpoint_path = tmp_path / "training_state.pt"
    checkpoint_path.write_bytes(b"previous complete checkpoint")

    def fail_save(*_args, **_kwargs):
        raise OSError("simulated interrupted write")

    monkeypatch.setattr(research_pipeline.torch, "save", fail_save)
    with pytest.raises(OSError, match="simulated interrupted write"):
        _atomic_torch_save({"completed_rounds": 1}, checkpoint_path)

    assert checkpoint_path.read_bytes() == b"previous complete checkpoint"
    assert not list(tmp_path.glob("*.tmp"))


class _UnsafePicklePayload:
    def __reduce__(self):
        return print, ("unsafe checkpoint payload executed",)


def test_training_checkpoint_rejects_unallowlisted_pickle_payload(
    tmp_path, capsys
):
    checkpoint_path = tmp_path / "untrusted_training_state.pt"
    torch.save({"payload": _UnsafePicklePayload()}, checkpoint_path)

    with pytest.raises(ValueError, match="Unable to safely load"):
        _load_training_checkpoint(
            checkpoint_path, torch.nn.Linear(2, 2), None, tmp_path
        )

    assert "unsafe checkpoint payload executed" not in capsys.readouterr().out


def test_resume_validates_dataset_archive_sha256(tmp_path):
    dataset_archive = tmp_path / "cifar-10-python.tar.gz"
    dataset_archive.write_bytes(b"dataset archive")
    manifest = {"dataset_archive_sha256": _sha256_file(dataset_archive)}

    _validate_dataset_archive_sha256(manifest, dataset_archive)

    dataset_archive.write_bytes(b"changed dataset archive")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _validate_dataset_archive_sha256(manifest, dataset_archive)


def test_resume_requires_recorded_dataset_archive_sha256(tmp_path):
    dataset_archive = tmp_path / "cifar-10-python.tar.gz"
    dataset_archive.write_bytes(b"dataset archive")

    with pytest.raises(ValueError, match="manifest has no dataset archive SHA-256"):
        _validate_dataset_archive_sha256({}, dataset_archive)


def test_resume_pipeline_rejects_changed_archive_before_loading_data(
    tmp_path, monkeypatch
):
    project_root = tmp_path / "project"
    dataset_archive = project_root / "data" / "raw" / "cifar-10-python.tar.gz"
    dataset_archive.parent.mkdir(parents=True)
    dataset_archive.write_bytes(b"original dataset archive")
    expected_hash = _sha256_file(dataset_archive)
    dataset_archive.write_bytes(b"changed dataset archive")

    config_path = tmp_path / "config.yaml"
    config_path.write_text("data_dir: data/raw\n", encoding="utf-8")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    expected_settings = {
        "mode": "pilot",
        "config": {"data_dir": "data/raw"},
        "seeds": [42],
        "partition_types": ["iid"],
        "max_samples_per_client": None,
        "test_limit": None,
    }
    (run_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "settings": expected_settings,
                "dataset_archive_sha256": expected_hash,
            }
        ),
        encoding="utf-8",
    )
    args = SimpleNamespace(
        config=config_path,
        smoke_test=False,
        pilot=True,
        full=False,
        resume=run_dir,
        output_root=tmp_path / "outputs",
    )
    monkeypatch.setattr(research_pipeline, "PROJECT_ROOT", project_root)
    monkeypatch.setattr(research_pipeline, "_arguments", lambda: args)
    monkeypatch.setattr(
        research_pipeline,
        "load_cifar10",
        lambda *args, **kwargs: pytest.fail("Dataset loading must not start."),
    )

    with pytest.raises(ValueError, match="dataset archive SHA-256 mismatch"):
        research_pipeline.main()


def test_student_t_interval_is_undefined_for_single_run():
    result = _t_interval([0.75])

    assert result == {
        "n": 1,
        "mean": 0.75,
        "sample_sd": None,
        "ci95_t": None,
    }


def test_student_t_interval_uses_sample_standard_deviation():
    result = _t_interval([1.0, 3.0])

    assert result["mean"] == 2.0
    assert result["sample_sd"] == 2**0.5
    assert result["ci95_t"][0] < result["mean"] < result["ci95_t"][1]


def test_peak_rss_returns_a_positive_value_when_supported():
    peak_rss = _peak_rss_bytes()

    assert peak_rss is None or peak_rss > 0
    if os.name == "nt":
        assert peak_rss is not None
