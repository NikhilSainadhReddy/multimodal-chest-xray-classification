
import argparse
import json
import os
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageOps
from torchvision import transforms

from models.multimodal_model import MultimodalModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]

LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Pneumonia",
    "No Finding",
]


# Dataset-specific settings.
# Dataset directories are configured through environment variables.
DATASET_CONFIG = {
    "MIMIC": {
        "data_dir": os.getenv("MIMIC_DATA_DIR"),
        "image_column": "dicom_id",
        "extension": ".jpg",
        "age_column": "anchor_age",
        "gender_column": "gender",
        "age_median": 51.0,
    },
    "NHI": {
        "data_dir": os.getenv("NHI_DATA_DIR"),
        "image_column": "Image Index",
        "extension": "",
        "age_column": "Patient Age",
        "gender_column": "Patient Gender",
        "age_median": 46.0,
    },
}


def get_dataset_config(dataset):
    """Resolve dataset paths from environment variables."""
    dataset = dataset.upper()

    if dataset not in DATASET_CONFIG:
        raise ValueError("Dataset must be MIMIC or NHI.")

    config = DATASET_CONFIG[dataset].copy()
    data_dir = config.pop("data_dir")

    if not data_dir:
        raise EnvironmentError(
            f"Set the {dataset}_DATA_DIR environment variable."
        )

    root = Path(data_dir)

    config["test_file"] = root / "training_ready" / "test.xlsx"
    config["image_dir"] = root / "top3_plus_no_finding_images"

    if not config["test_file"].is_file():
        raise FileNotFoundError(
            f"Test Excel file not found: {config['test_file']}"
        )

    if not config["image_dir"].is_dir():
        raise FileNotFoundError(
            f"Image directory not found: {config['image_dir']}"
        )

    return config


IMAGE_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def preprocess_image(image_path):
    """Apply the same image preprocessing used during training."""
    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image = ImageOps.pad(
            image,
            (224, 224),
            method=Image.Resampling.BICUBIC,
            color=(0, 0, 0),
        )
        tensor = IMAGE_TRANSFORM(image)

    return tensor.unsqueeze(0)


def encode_gender(gender):
    """Encode gender using the training pipeline's mapping."""
    gender = str(gender).strip().upper()

    mapping = {
        "F": 0.0,
        "FEMALE": 0.0,
        "M": 1.0,
        "MALE": 1.0,
        "U": 0.5,
        "UNKNOWN": 0.5,
    }

    if gender not in mapping:
        raise ValueError("Gender must be F, M, or U (unknown).")

    return mapping[gender]


def load_model(dataset, device):
    """Load the selected dataset's independently trained model."""
    dataset = dataset.upper()

    model_dir = (
        PROJECT_ROOT
        / "experiments"
        / "results"
        / dataset
        / "full"
        / "bce"
    )

    checkpoint_path = model_dir / "best_model.pth"
    thresholds_path = model_dir / "validation_thresholds.json"

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {checkpoint_path}"
        )

    if not thresholds_path.is_file():
        raise FileNotFoundError(
            f"Threshold file not found: {thresholds_path}"
        )

    model = MultimodalModel(
        pretrained=False,
        num_classes=len(LABELS),
        finetune_strategy="full",
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    with open(thresholds_path, "r", encoding="utf-8") as file:
        threshold_data = json.load(file)

    thresholds = {}

    for label in LABELS:
        if label not in threshold_data:
            raise ValueError(f"Missing threshold for {label}")

        thresholds[label] = float(
            threshold_data[label]["threshold"]
        )

    return model, thresholds


def find_test_record(dataset, image_path):
    """Find an image's actual record in the selected test Excel file."""
    dataset = dataset.upper()
    config = get_dataset_config(dataset)

    test_file = config["test_file"]

    image_path = Path(image_path).resolve()
    image_id = image_path.name

    if config["extension"]:
        image_id = image_path.stem

    df = pd.read_excel(test_file)

    matching_rows = df[
        df[config["image_column"]].astype(str) == image_id
    ]

    if matching_rows.empty:
        return None

    if len(matching_rows) > 1:
        raise ValueError(
            f"Multiple test records found for image: {image_id}"
        )

    record = matching_rows.iloc[0]

    actual_labels = {}

    for label in LABELS:
        value = record[label]

        if pd.isna(value) or value not in (0, 1, 0.0, 1.0):
            raise ValueError(
                f"Invalid ground-truth value for {label}: {value}"
            )

        actual_labels[label] = int(value)

    age_value = record[config["age_column"]]

    if pd.isna(age_value):
        age_value = config["age_median"]

    gender_value = record[config["gender_column"]]

    if pd.isna(gender_value):
        gender_value = "U"

    return {
        "age": float(age_value),
        "gender": str(gender_value),
        "labels": actual_labels,
    }


def predict(dataset, image_path, age, gender, device, compare=False):
    """Generate multilabel predictions and optional comparison."""
    dataset = dataset.upper()
    config = get_dataset_config(dataset)

    actual_record = None

    if compare:
        actual_record = find_test_record(dataset, image_path)

        if actual_record is None:
            raise ValueError(
                "Image was not found in the selected dataset's test split. "
                "Ground-truth comparison is only available for test images."
            )

        # Use actual demographics from the test record.
        age = actual_record["age"]
        gender = actual_record["gender"]

    if age is None:
        age = config["age_median"]

    if not 0 <= age <= 120:
        raise ValueError("Age must be between 0 and 120.")

    # Validate gender before inference.
    encoded_gender = encode_gender(gender)

    model, thresholds = load_model(dataset, device)

    image_tensor = preprocess_image(image_path).to(device)

    # Same demographic representation used during training.
    demographics = torch.tensor(
        [[age / 100.0, encoded_gender]],
        dtype=torch.float32,
        device=device,
    )

    with torch.inference_mode():
        logits = model(image_tensor, demographics)
        probabilities = torch.sigmoid(logits).squeeze(0)

    results = []

    for index, label in enumerate(LABELS):
        probability = float(probabilities[index].item())
        threshold = thresholds[label]

        prediction = int(probability >= threshold)

        result = {
            "label": label,
            "probability": probability,
            "threshold": threshold,
            "prediction": prediction,
        }

        if actual_record is not None:
            actual = actual_record["labels"][label]
            result["actual"] = actual
            result["correct"] = prediction == actual

        results.append(result)

    return results, age, gender


def save_predictions(
    save_path,
    dataset,
    image_path,
    age,
    gender,
    device,
    compare,
    results,
):
    """Save prediction results as a JSON file."""
    output_path = Path(save_path)

    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_data = {
        "dataset": dataset,
        "image_path": str(Path(image_path).resolve()),
        "age": age,
        "gender": str(gender),
        "device": str(device),
        "ground_truth_comparison": compare,
        "results": results,
    }

    if compare:
        correct = sum(result["correct"] for result in results)
        total = len(results)

        output_data["comparison_summary"] = {
            "correct_predictions": correct,
            "total_predictions": total,
            "label_wise_accuracy": correct / total,
        }

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(output_data, file, indent=4)

    print(f"\nPrediction results saved to: {output_path.resolve()}")


def main():
    parser = argparse.ArgumentParser(
        description="Multimodal chest X-ray finding prediction"
    )

    parser.add_argument(
        "--dataset",
        required=True,
        choices=["MIMIC", "NHI"],
        help="Select the independently trained dataset model.",
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to the chest X-ray image.",
    )

    parser.add_argument(
        "--age",
        type=float,
        default=None,
        help="Patient age. Defaults to dataset training median.",
    )

    parser.add_argument(
        "--gender",
        default="U",
        choices=["F", "M", "U", "f", "m", "u"],
        help="Patient gender: F, M, or U (unknown).",
    )

    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda"],
        help="Inference device.",
    )

    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare predictions with actual test-set labels.",
    )

    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Optional path to save prediction results as JSON.",
    )

    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested, but it is not available.")

    device = torch.device(args.device)

    results, used_age, used_gender = predict(
        dataset=args.dataset,
        image_path=args.image,
        age=args.age,
        gender=args.gender,
        device=device,
        compare=args.compare,
    )

    print("\n" + "=" * 85)
    print("MULTIMODAL CHEST X-RAY PREDICTION")
    print("=" * 85)
    print(f"Dataset model : {args.dataset}")
    print(f"Image         : {args.image}")
    print(f"Age used      : {used_age}")
    print(f"Gender        : {used_gender}")
    print(f"Device        : {device}")
    print("-" * 85)

    if args.compare:
        print(
            f"{'LABEL':<18} {'PROBABILITY':>12} "
            f"{'THRESHOLD':>12} {'PREDICTION':>12} "
            f"{'ACTUAL':>10} {'MATCH':>10}"
        )
    else:
        print(
            f"{'LABEL':<18} {'PROBABILITY':>12} "
            f"{'THRESHOLD':>12} {'PREDICTION':>14}"
        )

    print("-" * 85)

    for result in results:
        prediction_text = (
            "Positive" if result["prediction"] == 1 else "Negative"
        )

        if args.compare:
            actual_text = (
                "Positive" if result["actual"] == 1 else "Negative"
            )

            match_text = (
                "Correct" if result["correct"] else "Incorrect"
            )

            print(
                f"{result['label']:<18}"
                f"{result['probability']:>12.4f}"
                f"{result['threshold']:>12.4f}"
                f"{prediction_text:>12}"
                f"{actual_text:>10}"
                f"{match_text:>10}"
            )
        else:
            print(
                f"{result['label']:<18}"
                f"{result['probability']:>12.4f}"
                f"{result['threshold']:>12.4f}"
                f"{prediction_text:>14}"
            )

    if args.compare:
        correct = sum(result["correct"] for result in results)
        total = len(results)

        print("-" * 85)
        print(f"Correct label predictions: {correct}/{total}")
        print(f"Label-wise accuracy: {correct / total:.2%}")

    print("=" * 85)
    print("Research predictions only; not clinical diagnoses.")
    print("Labels are predicted independently.")
    print("=" * 85)

    if args.save:
        save_predictions(
            save_path=args.save,
            dataset=args.dataset,
            image_path=args.image,
            age=used_age,
            gender=used_gender,
            device=device,
            compare=args.compare,
            results=results,
        )


if __name__ == "__main__":
    main()
