
"""
Compare FedEraser models against retraining references.

Scenarios:
A. Delete client 0, alpha = 1.0
B. Delete clients 0 and 1, alpha = 1.0
C. Delete clients 0 and 1, current alpha = 0.9

Metrics:
1. Global test accuracy
2. Global prediction agreement
3. Relative weight L2 distance
4. Per-client partition accuracy
5. Per-client prediction agreement

Evaluation uses deterministic transforms.
"""

import sys
import json
from pathlib import Path

import torch
import yaml

from torch.utils.data import DataLoader, Subset


# ============================================================
# PROJECT PATH
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# ============================================================
# PROJECT IMPORTS
# ============================================================

from data.download import load_cifar10
from data.preprocess import get_test_transform
from data.partition import load_partitions
from models.cnn import get_model


# ============================================================
# CONFIGURATION
# ============================================================

CONFIG_PATH = ROOT / "config" / "config.yaml"

with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

DATA_DIR = ROOT / config["data_dir"]
PARTITION_DIR = ROOT / config["partition_dir"]

MODEL_DIR = ROOT / config["model_save_dir"]

ABLATION_DIR = MODEL_DIR / "calibration_ablation"
REFERENCE_DIR = MODEL_DIR / "retraining_reference"

OUTPUT_DIR = ROOT / "logs" / "retraining_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "fedEraser_vs_retraining.json"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# LOAD MODEL
# ============================================================

def load_model(model_path):

    model = get_model().to(DEVICE)

    checkpoint = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=False
    )

    # Support different checkpoint formats.
    if isinstance(checkpoint, dict):

        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]

        elif "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]

        elif "model" in checkpoint and isinstance(
            checkpoint["model"], dict
        ):
            state_dict = checkpoint["model"]

        else:
            state_dict = checkpoint

    else:
        state_dict = checkpoint

    # Handle DataParallel checkpoints.
    if state_dict and all(
        key.startswith("module.") for key in state_dict
    ):
        state_dict = {
            key.replace("module.", "", 1): value
            for key, value in state_dict.items()
        }

    model.load_state_dict(state_dict)
    model.eval()

    return model


# ============================================================
# GET PREDICTIONS
# ============================================================

@torch.no_grad()
def get_predictions(model, dataset):

    loader = DataLoader(
        dataset,
        batch_size=128,
        shuffle=False,
        num_workers=0
    )

    predictions_list = []
    labels_list = []

    model.eval()

    for images, labels in loader:

        images = images.to(DEVICE)

        outputs = model(images)

        predictions = torch.argmax(outputs, dim=1)

        predictions_list.append(predictions.cpu())
        labels_list.append(labels.cpu())

    predictions = torch.cat(predictions_list)
    labels = torch.cat(labels_list)

    return predictions, labels


# ============================================================
# ACCURACY
# ============================================================

def calculate_accuracy(predictions, labels):

    return (
        predictions == labels
    ).float().mean().item()


# ============================================================
# PREDICTION AGREEMENT
# ============================================================

def calculate_agreement(predictions_a, predictions_b):

    return (
        predictions_a == predictions_b
    ).float().mean().item()


# ============================================================
# RELATIVE WEIGHT L2 DISTANCE
# ============================================================

def calculate_relative_weight_distance(
    candidate_model,
    reference_model
):

    candidate_state = candidate_model.state_dict()
    reference_state = reference_model.state_dict()

    difference_squared = 0.0
    reference_squared = 0.0

    for key in candidate_state:

        if not torch.is_floating_point(candidate_state[key]):
            continue

        candidate_weight = (
            candidate_state[key].detach().double().cpu()
        )

        reference_weight = (
            reference_state[key].detach().double().cpu()
        )

        difference_squared += torch.sum(
            (candidate_weight - reference_weight) ** 2
        ).item()

        reference_squared += torch.sum(
            reference_weight ** 2
        ).item()

    if reference_squared == 0:
        return None

    return (
        difference_squared ** 0.5
    ) / (
        reference_squared ** 0.5
    )


# ============================================================
# CLIENT-WISE EVALUATION
# ============================================================

def evaluate_client_partitions(
    candidate_model,
    reference_model,
    train_dataset,
    partitions
):

    client_results = {}

    for partition in partitions:

        client_id = partition.client_id
        indices = partition.indices

        client_dataset = Subset(
            train_dataset,
            indices
        )

        candidate_predictions, labels = get_predictions(
            candidate_model,
            client_dataset
        )

        reference_predictions, _ = get_predictions(
            reference_model,
            client_dataset
        )

        candidate_accuracy = calculate_accuracy(
            candidate_predictions,
            labels
        )

        reference_accuracy = calculate_accuracy(
            reference_predictions,
            labels
        )

        agreement = calculate_agreement(
            candidate_predictions,
            reference_predictions
        )

        client_results[str(client_id)] = {
            "num_samples": len(indices),

            "fedEraser_accuracy": candidate_accuracy,

            "retraining_accuracy": reference_accuracy,

            "prediction_agreement": agreement
        }

    return client_results


# ============================================================
# COMPARE ONE EXPERIMENT
# ============================================================

def compare_pair(
    scenario_name,
    candidate_path,
    reference_path,
    test_dataset,
    train_dataset,
    partitions
):

    print("\n" + "=" * 65)
    print("SCENARIO:", scenario_name)
    print("=" * 65)

    if not candidate_path.exists():
        raise FileNotFoundError(
            f"FedEraser checkpoint not found: {candidate_path}"
        )

    if not reference_path.exists():
        raise FileNotFoundError(
            f"Retraining checkpoint not found: {reference_path}"
        )

    # Load both models.
    candidate_model = load_model(candidate_path)
    reference_model = load_model(reference_path)

    # --------------------------------------------------------
    # Global test-set evaluation
    # --------------------------------------------------------

    candidate_predictions, labels = get_predictions(
        candidate_model,
        test_dataset
    )

    reference_predictions, _ = get_predictions(
        reference_model,
        test_dataset
    )

    candidate_accuracy = calculate_accuracy(
        candidate_predictions,
        labels
    )

    reference_accuracy = calculate_accuracy(
        reference_predictions,
        labels
    )

    global_agreement = calculate_agreement(
        candidate_predictions,
        reference_predictions
    )

    # --------------------------------------------------------
    # Model weight comparison
    # --------------------------------------------------------

    relative_distance = calculate_relative_weight_distance(
        candidate_model,
        reference_model
    )

    # --------------------------------------------------------
    # Client-wise evaluation
    # --------------------------------------------------------

    client_results = evaluate_client_partitions(
        candidate_model,
        reference_model,
        train_dataset,
        partitions
    )

    # --------------------------------------------------------
    # Store results
    # --------------------------------------------------------

    result = {

        "scenario": scenario_name,

        "candidate_model": str(candidate_path.relative_to(ROOT)),

        "reference_model": str(reference_path.relative_to(ROOT)),

        "global_test_accuracy": {

            "fedEraser": candidate_accuracy,

            "retraining": reference_accuracy
        },

        "global_prediction_agreement": global_agreement,

        "relative_weight_l2_distance": relative_distance,

        "client_partition_results": client_results
    }

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print(
        f"\nFedEraser test accuracy: "
        f"{candidate_accuracy * 100:.2f}%"
    )

    print(
        f"Retraining test accuracy: "
        f"{reference_accuracy * 100:.2f}%"
    )

    print(
        f"Global prediction agreement: "
        f"{global_agreement * 100:.2f}%"
    )

    print(
        f"Relative weight L2 distance: "
        f"{relative_distance}"
    )

    print("\nClient-wise results:")

    for client_id, metrics in client_results.items():

        print(
            f"Client {client_id}: "
            f"FedEraser = {metrics['fedEraser_accuracy']:.4f}, "
            f"Retraining = {metrics['retraining_accuracy']:.4f}, "
            f"Agreement = {metrics['prediction_agreement']:.4f}"
        )

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("FEDERATED UNLEARNING: FEDERASER VS RETRAINING")
    print("=" * 65)

    print("Device:", DEVICE)

    # --------------------------------------------------------
    # Load datasets with deterministic transforms
    # --------------------------------------------------------

    print("\nLoading CIFAR-10 datasets...")

    test_dataset = load_cifar10(
        DATA_DIR,
        train=False,
        transform=get_test_transform()
    )

    train_eval_dataset = load_cifar10(
        DATA_DIR,
        train=True,
        transform=get_test_transform()
    )

    # --------------------------------------------------------
    # Load original client partitions
    # --------------------------------------------------------

    print("Loading client partitions...")

    partitions = load_partitions(PARTITION_DIR)

    print("Number of clients:", len(partitions))

    # --------------------------------------------------------
    # Define experiments using actual filenames
    # --------------------------------------------------------

    scenarios = [

        {
            "name": "A_delete_client_0_alpha_1",

            "candidate": (
                ABLATION_DIR /
                "experiment_A_delete_0_alpha_1.pt"
            ),

            "reference": (
                REFERENCE_DIR /
                "retrain_excluding_client_0.pt"
            )
        },

        {
            "name": "B_delete_clients_0_1_alpha_1",

            "candidate": (
                ABLATION_DIR /
                "experiment_B_delete_0_1_alpha_1.pt"
            ),

            "reference": (
                REFERENCE_DIR /
                "retrain_excluding_clients_0_1.pt"
            )
        },

        {
            "name": "C_delete_clients_0_1_alpha_0.9",

            "candidate": (
                ABLATION_DIR /
                "experiment_C_delete_0_1_current_alpha.pt"
            ),

            "reference": (
                REFERENCE_DIR /
                "retrain_excluding_clients_0_1.pt"
            )
        }
    ]

    # --------------------------------------------------------
    # Run all comparisons
    # --------------------------------------------------------

    all_results = []

    for scenario in scenarios:

        result = compare_pair(

            scenario_name=scenario["name"],

            candidate_path=scenario["candidate"],

            reference_path=scenario["reference"],

            test_dataset=test_dataset,

            train_dataset=train_eval_dataset,

            partitions=partitions
        )

        all_results.append(result)

    # --------------------------------------------------------
    # Save final JSON
    # --------------------------------------------------------

    final_output = {

        "device": str(DEVICE),

        "number_of_scenarios": len(all_results),

        "evaluation": (
            "All comparisons use deterministic evaluation transforms."
        ),

        "results": all_results
    }

    with open(OUTPUT_FILE, "w") as f:

        json.dump(
            final_output,
            f,
            indent=4
        )

    print("\n" + "=" * 65)
    print("ALL COMPARISONS COMPLETED")
    print("=" * 65)

    print("\nResults saved at:")
    print(OUTPUT_FILE)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
