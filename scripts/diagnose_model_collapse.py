
"""
Model Collapse Diagnosis for Federated Unlearning

Models:
1. FedEraser: Delete clients 0 and 1, alpha = 1.0
2. FedEraser: Delete clients 0 and 1, alpha = 0.9
3. Retraining reference: Delete clients 0 and 1

Evaluation:
- Overall accuracy
- Predicted class distribution
- Confusion matrix
- Per-class precision, recall, F1
- Prediction entropy

All models are evaluated on the same CIFAR-10 test set.
"""

import sys
import json
import csv
from pathlib import Path

import torch
import yaml
import torch.nn.functional as F

from torch.utils.data import DataLoader


# ============================================================
# 1. PROJECT PATHS AND IMPORTS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.download import load_cifar10, get_class_names
from data.preprocess import get_test_transform
from models.cnn import get_model


# ============================================================
# 2. CONFIGURATION
# ============================================================

CONFIG_PATH = ROOT / "config" / "config.yaml"

with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

DATA_DIR = ROOT / config["data_dir"]
MODEL_DIR = ROOT / config["model_save_dir"]

ABLATION_DIR = MODEL_DIR / "calibration_ablation"
REFERENCE_DIR = MODEL_DIR / "retraining_reference"

OUTPUT_DIR = ROOT / "logs" / "model_collapse_diagnostics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_JSON = OUTPUT_DIR / "diagnostics.json"
OUTPUT_CSV = OUTPUT_DIR / "class_metrics.csv"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CLASS_NAMES = get_class_names()
NUM_CLASSES = len(CLASS_NAMES)

BATCH_SIZE = 128


# ============================================================
# 3. MODEL CHECKPOINT LOADING
# ============================================================

def load_model(model_path):

    if not model_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {model_path}"
        )

    print(f"\nLoading model: {model_path.name}")

    model = get_model().to(DEVICE)

    checkpoint = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=False
    )

    # Handle different checkpoint formats.
    if isinstance(checkpoint, dict):

        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]

        elif "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]

        elif (
            "model" in checkpoint
            and isinstance(checkpoint["model"], dict)
        ):
            state_dict = checkpoint["model"]

        else:
            state_dict = checkpoint

    else:
        state_dict = checkpoint

    # Handle DataParallel checkpoints.
    if state_dict and all(
        key.startswith("module.")
        for key in state_dict
    ):
        state_dict = {
            key.replace("module.", "", 1): value
            for key, value in state_dict.items()
        }

    model.load_state_dict(state_dict)
    model.eval()

    return model


# ============================================================
# 4. GET ALL PREDICTIONS
# ============================================================

@torch.no_grad()
def predict_dataset(model, dataset):

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    all_predictions = []
    all_labels = []
    all_probabilities = []

    model.eval()

    for images, labels in loader:

        images = images.to(DEVICE)

        outputs = model(images)

        probabilities = F.softmax(outputs, dim=1)

        predictions = torch.argmax(
            probabilities,
            dim=1
        )

        all_predictions.append(
            predictions.cpu()
        )

        all_labels.append(
            labels.cpu()
        )

        all_probabilities.append(
            probabilities.cpu()
        )

    predictions = torch.cat(all_predictions)
    labels = torch.cat(all_labels)
    probabilities = torch.cat(all_probabilities)

    return predictions, labels, probabilities


# ============================================================
# 5. CONFUSION MATRIX
# ============================================================

def calculate_confusion_matrix(predictions, labels):

    matrix = torch.bincount(
        labels * NUM_CLASSES + predictions,
        minlength=NUM_CLASSES * NUM_CLASSES
    )

    matrix = matrix.reshape(
        NUM_CLASSES,
        NUM_CLASSES
    )

    return matrix


# ============================================================
# 6. CLASS-WISE METRICS
# ============================================================

def calculate_class_metrics(confusion_matrix):

    metrics = {}

    for class_id, class_name in enumerate(CLASS_NAMES):

        true_positive = confusion_matrix[
            class_id, class_id
        ].item()

        actual_count = confusion_matrix[
            class_id, :
        ].sum().item()

        predicted_count = confusion_matrix[
            :, class_id
        ].sum().item()

        # Recall = TP / actual positives
        recall = (
            true_positive / actual_count
            if actual_count > 0 else 0.0
        )

        # Precision = TP / predicted positives
        precision = (
            true_positive / predicted_count
            if predicted_count > 0 else 0.0
        )

        # F1 = harmonic mean of precision and recall
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0 else 0.0
        )

        metrics[class_name] = {

            "true_samples": int(actual_count),

            "predicted_samples": int(predicted_count),

            "true_positive": int(true_positive),

            "precision": precision,

            "recall": recall,

            "f1_score": f1
        }

    return metrics


# ============================================================
# 7. PREDICTION DISTRIBUTION AND ENTROPY
# ============================================================

def calculate_prediction_distribution(predictions):

    counts = torch.bincount(
        predictions,
        minlength=NUM_CLASSES
    )

    total = counts.sum().item()

    percentages = counts.float() / total * 100

    distribution = {}

    for class_id, class_name in enumerate(CLASS_NAMES):

        distribution[class_name] = {

            "count": int(counts[class_id].item()),

            "percentage": float(
                percentages[class_id].item()
            )
        }

    # Normalized entropy:
    # H(p) / log(number of classes)
    probabilities = counts.float() / total

    nonzero_probabilities = probabilities[
        probabilities > 0
    ]

    entropy = -torch.sum(
        nonzero_probabilities *
        torch.log(nonzero_probabilities)
    ).item()

    normalized_entropy = entropy / torch.log(
        torch.tensor(float(NUM_CLASSES))
    ).item()

    # Effective number of predicted classes.
    effective_classes = torch.exp(
        torch.tensor(entropy)
    ).item()

    return {
        "distribution": distribution,

        "entropy": entropy,

        "normalized_entropy": normalized_entropy,

        "effective_number_of_classes": effective_classes,

        "number_of_classes_predicted": int(
            (counts > 0).sum().item()
        ),

        "majority_class": CLASS_NAMES[
            torch.argmax(counts).item()
        ],

        "majority_class_percentage": float(
            percentages.max().item()
        )
    }


# ============================================================
# 8. EVALUATE ONE MODEL
# ============================================================

def evaluate_model(
    model_name,
    model_path,
    test_dataset
):

    print("\n" + "=" * 70)
    print("MODEL:", model_name)
    print("=" * 70)

    model = load_model(model_path)

    predictions, labels, probabilities = predict_dataset(
        model,
        test_dataset
    )

    # Overall accuracy.
    accuracy = (
        predictions == labels
    ).float().mean().item()

    # Confusion matrix.
    confusion_matrix = calculate_confusion_matrix(
        predictions,
        labels
    )

    # Per-class performance.
    class_metrics = calculate_class_metrics(
        confusion_matrix
    )

    # Prediction distribution.
    prediction_stats = calculate_prediction_distribution(
        predictions
    )

    # Actual class distribution.
    actual_distribution = calculate_prediction_distribution(
        labels
    )

    # Average confidence.
    average_confidence = probabilities.max(
        dim=1
    ).values.mean().item()

    # Store results.
    result = {

        "model_name": model_name,

        "model_path": str(model_path.relative_to(ROOT)),

        "overall_accuracy": accuracy,

        "average_prediction_confidence": average_confidence,

        "prediction_statistics": prediction_stats,

        "actual_class_distribution": actual_distribution[
            "distribution"
        ],

        "class_metrics": class_metrics,

        "confusion_matrix": confusion_matrix.tolist()
    }

    # Print summary.
    print(
        f"\nOverall accuracy: {accuracy * 100:.2f}%"
    )

    print(
        f"Average confidence: {average_confidence:.4f}"
    )

    print(
        "\nClasses predicted:",
        prediction_stats["number_of_classes_predicted"]
    )

    print(
        "Majority predicted class:",
        prediction_stats["majority_class"]
    )

    print(
        "Majority class prediction percentage:",
        f"{prediction_stats['majority_class_percentage']:.2f}%"
    )

    print(
        "Normalized prediction entropy:",
        f"{prediction_stats['normalized_entropy']:.4f}"
    )

    print(
        "Effective number of predicted classes:",
        f"{prediction_stats['effective_number_of_classes']:.2f}"
    )

    # Print class-wise metrics.
    print("\nCLASS-WISE METRICS")

    print(
        f"{'Class':<15}"
        f"{'Predicted':<12}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'F1':<12}"
    )

    for class_name, metrics in class_metrics.items():

        print(
            f"{class_name:<15}"
            f"{metrics['predicted_samples']:<12}"
            f"{metrics['precision']:<12.4f}"
            f"{metrics['recall']:<12.4f}"
            f"{metrics['f1_score']:<12.4f}"
        )

    # Print confusion matrix.
    print("\nCONFUSION MATRIX")
    print("Rows = Actual classes | Columns = Predicted classes")

    print(" " * 13 + " ".join(
        f"{name[:3]:>5}" for name in CLASS_NAMES
    ))

    for i, class_name in enumerate(CLASS_NAMES):

        row = confusion_matrix[i].tolist()

        print(
            f"{class_name[:12]:<12} "
            + " ".join(
                f"{value:>5}" for value in row
            )
        )

    return result


# ============================================================
# 9. SAVE CLASS METRICS CSV
# ============================================================

def save_class_metrics_csv(all_results):

    with open(
        OUTPUT_CSV,
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "Model",
            "Class",
            "True Samples",
            "Predicted Samples",
            "Precision",
            "Recall",
            "F1 Score"
        ])

        for result in all_results:

            for class_name, metrics in (
                result["class_metrics"].items()
            ):

                writer.writerow([

                    result["model_name"],

                    class_name,

                    metrics["true_samples"],

                    metrics["predicted_samples"],

                    metrics["precision"],

                    metrics["recall"],

                    metrics["f1_score"]
                ])


# ============================================================
# 10. MAIN
# ============================================================

def main():

    print("=" * 70)
    print("FEDERATED UNLEARNING: MODEL COLLAPSE DIAGNOSTICS")
    print("=" * 70)

    print("Device:", DEVICE)

    print("\nLoading CIFAR-10 test dataset...")

    test_dataset = load_cifar10(
        DATA_DIR,
        train=False,
        transform=get_test_transform()
    )

    print("Test samples:", len(test_dataset))

    # --------------------------------------------------------
    # Model definitions
    # --------------------------------------------------------

    models = [

        {
            "name": "FedEraser_delete_0_1_alpha_1",

            "path": (
                ABLATION_DIR /
                "experiment_B_delete_0_1_alpha_1.pt"
            )
        },

        {
            "name": "FedEraser_delete_0_1_alpha_0.9",

            "path": (
                ABLATION_DIR /
                "experiment_C_delete_0_1_current_alpha.pt"
            )
        },

        {
            "name": "Retraining_delete_0_1",

            "path": (
                REFERENCE_DIR /
                "retrain_excluding_clients_0_1.pt"
            )
        }
    ]

    # --------------------------------------------------------
    # Evaluate all models
    # --------------------------------------------------------

    all_results = []

    for model_info in models:

        result = evaluate_model(
            model_name=model_info["name"],
            model_path=model_info["path"],
            test_dataset=test_dataset
        )

        all_results.append(result)

    # --------------------------------------------------------
    # Save JSON
    # --------------------------------------------------------

    final_results = {

        "dataset": "CIFAR-10",

        "number_of_test_samples": len(test_dataset),

        "number_of_classes": NUM_CLASSES,

        "device": str(DEVICE),

        "models": all_results
    }

    with open(OUTPUT_JSON, "w") as f:

        json.dump(
            final_results,
            f,
            indent=4
        )

    # --------------------------------------------------------
    # Save CSV
    # --------------------------------------------------------

    save_class_metrics_csv(all_results)

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("DIAGNOSTIC SUMMARY")
    print("=" * 70)

    for result in all_results:

        stats = result["prediction_statistics"]

        print(
            f"\n{result['model_name']}"
        )

        print(
            f"Accuracy: "
            f"{result['overall_accuracy'] * 100:.2f}%"
        )

        print(
            f"Predicted classes: "
            f"{stats['number_of_classes_predicted']}/10"
        )

        print(
            f"Normalized entropy: "
            f"{stats['normalized_entropy']:.4f}"
        )

        print(
            f"Majority prediction: "
            f"{stats['majority_class']} "
            f"({stats['majority_class_percentage']:.2f}%)"
        )

    print("\n" + "=" * 70)
    print("DIAGNOSTICS COMPLETED")
    print("=" * 70)

    print("\nJSON results:")
    print(OUTPUT_JSON)

    print("\nCSV results:")
    print(OUTPUT_CSV)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
