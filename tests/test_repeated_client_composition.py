from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.run_repeated_client_composition import (
    _balanced_pair_trials,
    _composition_analysis,
    _pairwise_metadata_metrics,
    _stage_federaser_original_model,
    _wilson_interval,
)


def _pilot_records():
    return [
        {
            "seed": seed,
            "client_id": client_id,
            "client_commitment": f"commitment-{seed}-{client_id}",
            "original_model_hash": f"model-{seed}",
        }
        for seed in range(10)
        for client_id in range(10)
    ]


def test_wilson_interval_handles_empty_and_successful_trials():
    assert _wilson_interval(0, 0) is None
    interval = _wilson_interval(10, 100)
    assert interval is not None
    assert interval[0] < 0.1 < interval[1]


def test_federaser_original_checkpoint_is_staged_at_expected_path(tmp_path: Path):
    source = tmp_path / "source" / "model_state.pt"
    source.parent.mkdir()
    source.write_bytes(b"checkpoint")
    model_dir = tmp_path / "models"

    staged = _stage_federaser_original_model(source, model_dir)

    assert staged == model_dir / "global_model_final.pt"
    assert staged.read_bytes() == b"checkpoint"


def test_same_client_linkage_trials_match_model_cohort_metadata():
    for k in (2, 3, 5, 10):
        result = _balanced_pair_trials(
            _pilot_records(),
            k=k,
            repetitions=100,
            rng=np.random.default_rng(42 + k),
        )

        commitment = result["client_commitment_equality_rule"]
        model_hash = result["original_model_hash_equality_rule"]
        assert result["status"] == "MEASURED"
        assert result["repetitions_per_class"] == 100
        assert commitment["true_positive_rate"] == 0.0
        assert commitment["false_positive_rate"] == 0.0
        assert model_hash["true_positive_rate"] == 0.0
        assert model_hash["false_positive_rate"] == 0.0
        assert result["negative_definition"] == (
            "k distinct clients, one from each of the same k model seeds as "
            "the paired positive sample"
        )


def test_pairwise_model_hash_rule_links_cohorts_not_same_clients():
    result = _pairwise_metadata_metrics(
        _pilot_records(), "original_model_hash"
    )

    assert result["tp"] == 0
    assert result["fn"] == 450
    assert result["fp"] == 450
    assert result["tn"] == 4050
    assert result["false_positive_rate"] == 0.1
    assert result["balanced_accuracy"] == 0.45


def test_pairwise_fresh_commitments_do_not_link_same_clients():
    result = _pairwise_metadata_metrics(
        _pilot_records(), "client_commitment"
    )

    assert result["tp"] == 0
    assert result["fn"] == 450
    assert result["fp"] == 0
    assert result["tn"] == 4500
    assert result["balanced_accuracy"] == 0.5


def test_composition_analysis_states_repeat_unit_and_threat_boundaries():
    result = _composition_analysis(
        _pilot_records(),
        num_clients=10,
        repetitions=100,
        rng=np.random.default_rng(42),
    )

    assert result["study_design"] == {
        "event_count": 100,
        "client_count": 10,
        "independent_model_seed_count": 10,
        "fixed_client_partition_across_seeds": True,
        "one_deletion_per_client_per_model_seed": True,
        "sequential_redeletion_of_same_checkpoint": False,
    }
    assert result["threat_models"]["privileged_model_or_partition_access"].endswith(
        "pilot."
    )


def test_single_event_linkage_is_not_applicable():
    result = _balanced_pair_trials(
        _pilot_records(),
        k=1,
        repetitions=10,
        rng=np.random.default_rng(0),
    )
    assert result["status"] == "NOT_APPLICABLE"
