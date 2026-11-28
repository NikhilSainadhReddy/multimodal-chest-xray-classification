# Multimodal Chest X-ray Inference Pipeline

## 1. Overview

This module provides an inference pipeline for multimodal chest X-ray finding classification using imaging and demographic information.

It supports two independently trained models:

- **MIMIC-CXR:** Uses the model trained on the MIMIC dataset.
- **NHI:** Uses the model trained on the NHI dataset.

Each model has its own trained checkpoint and validation-calibrated classification thresholds.

The system predicts four labels:

1. Atelectasis
2. Cardiomegaly
3. Pneumonia
4. No Finding

The task is formulated as multi-label classification, with each label predicted independently.

## 2. Model Architecture

The inference pipeline uses the trained multimodal architecture:

- Image encoder: DenseNet121
- Image feature projection: 1024 → 256
- Demographic encoder: 2 → 32 → 64
- Feature fusion: 320 → 128 → 64
- Classification head: 64 → 4

The model receives:

- A chest X-ray image.
- Patient age.
- Patient gender.

The output consists of four logits, converted into probabilities using the sigmoid function.

## 3. Project Structure

```text
inference/
├── __init__.py
├── predict.py
└── README.md

experiments/
├── results/
│   ├── MIMIC/full/bce/
│   │   ├── best_model.pth
│   │   └── validation_thresholds.json
│   └── NHI/full/bce/
│       ├── best_model.pth
│       └── validation_thresholds.json
└── predictions/
    ├── MIMIC_test_prediction.json
    └── NHI_test_prediction.json
```

## 4. Requirements

Install the required Python packages:

```bash
pip install torch torchvision pandas pillow openpyxl
```

Run commands from the project root directory.

## 5. Running Inference

### MIMIC

```bash
python -m inference.predict \
  --dataset MIMIC \
  --image "path/to/chest_xray.jpg" \
  --age 55 \
  --gender M \
  --device cpu
```

### NHI

```bash
python -m inference.predict \
  --dataset NHI \
  --image "path/to/chest_xray.png" \
  --age 55 \
  --gender F \
  --device cpu
```

If age is omitted, the training-set median age is used:

- MIMIC: 51
- NHI: 46

Gender encoding:

- Female: 0
- Male: 1
- Unknown: 0.5

## 6. Ground-Truth Comparison

For images belonging to the respective test split, use:

```bash
python -m inference.predict \
  --dataset MIMIC \
  --image "path/to/test_image.jpg" \
  --compare \
  --device cpu
```

The comparison retrieves the actual labels and demographics from the corresponding test Excel file.

It reports:

- Predicted probability.
- Classification threshold.
- Predicted label.
- Actual label.
- Whether the prediction matches the actual label.

The comparison feature is only available for images present in the selected test split.

## 7. Exporting Predictions

Use the `--save` argument to export predictions as JSON.

Example:

```bash
python -m inference.predict \
  --dataset MIMIC \
  --image "path/to/test_image.jpg" \
  --compare \
  --device cpu \
  --save "experiments/predictions/MIMIC_test_prediction.json"
```

The JSON contains:

- Dataset name.
- Image path.
- Demographic information.
- Predicted probabilities.
- Classification thresholds.
- Predicted labels.
- Actual labels, when comparison is enabled.
- Prediction correctness.
- Label-wise comparison summary.

## 8. Important Notes

- MIMIC and NHI models are loaded independently.
- Each model uses its own validation-calibrated thresholds.
- The inference preprocessing matches the preprocessing used during training.
- Predictions are generated independently for each label.
- The models are intended for research and experimentation, not clinical diagnosis.
- The models have not been clinically validated.
