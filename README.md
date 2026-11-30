# Multimodal Deep Learning for Chest X-ray Finding Classification

## 1. Overview

This project investigates the use of multimodal deep learning for automated chest X-ray finding classification by integrating medical images with patient demographic information.

Chest X-ray interpretation is an important component of clinical assessment. Deep learning models can extract radiological features from medical images, while demographic information provides additional patient context. Combining these modalities may provide a more informative representation for automated finding classification.

This research develops a multimodal neural network that combines:

- **Medical imaging:** Chest X-ray images.
- **Demographic information:** Patient age and gender.

The framework is evaluated independently on two publicly available chest X-ray datasets:

1. MIMIC-CXR
2. NHI X-ray Dataset

A separate model is trained and evaluated for each dataset. The original dataset label systems are retained independently, without label harmonization.

**Research objective:** To investigate multimodal feature integration and compare different image-encoder fine-tuning strategies for multi-label chest X-ray finding classification.

## 2. Research Scope

The project focuses on four selected output labels:

- Atelectasis
- Cardiomegaly
- Pneumonia
- No Finding

The task is formulated as **multi-label classification**, where each finding is independently predicted using a sigmoid activation function.

The project evaluates three image-encoder fine-tuning strategies:

1. Frozen: The pretrained image encoder remains frozen.
2. Partial: Selected deeper DenseNet121 layers are fine-tuned.
3. Full: The entire DenseNet121 image encoder is fine-tuned.

The MIMIC-CXR and NHI models are trained independently. No federated learning, inter-hospital parameter aggregation, or cross-dataset label harmonization is implemented.

## 3. System Architecture

The proposed architecture consists of four principal components:

1. Image feature extraction
2. Demographic feature extraction
3. Intermediate feature fusion
4. Multi-label classification

### 3.1 Image Encoder

A pretrained DenseNet121 architecture is used to extract visual representations from chest X-ray images.

- Input dimensions: 224 × 224 × 3
- Feature extraction backbone: DenseNet121
- Output feature dimension: 1024

The extracted image features are passed through a projection layer:

`1024 → 256`

### 3.2 Demographic Encoder

Patient age and gender are provided as demographic inputs.

The demographic representation contains two normalized features:

- Age divided by 100.
- Gender encoded as F = 0, M = 1, and unknown = 0.5.

The demographic encoder uses two fully connected layers:

`2 → 32 → 64`

### 3.3 Multimodal Fusion

The projected image representation and demographic representation are concatenated:

`256 + 64 = 320`

The fused representation passes through:

`320 → 128 → Dropout(0.3) → 64`

### 3.4 Classification Head

The final classification layer produces four independent logits:

`64 → 4`

A sigmoid activation converts these logits into independent probabilities.

Validation-selected thresholds are used to obtain binary predictions for each label.
<img width="1006" height="2268" alt="mermaid-diagram" src="https://github.com/user-attachments/assets/77b3176b-35a3-486c-b913-4c735c1bce46" />

## 4. Datasets

Two independent chest X-ray datasets are used.

| Characteristic         | MIMIC-CXR          | NHI                        |
| ---------------------- | ------------------ | -------------------------- |
| Original label system  | 13 CheXpert labels | 15 original finding labels |
| Image identifier       | `dicom_id`         | `Image Index`              |
| Selected output labels | 4                  | 4                          |
| Total prepared images  | 27,439             | 23,728                     |

The selected output labels are retained in their respective dataset-specific representations. Identical output names do not imply identical annotation procedures or semantic equivalence across datasets.

### 4.1 Dataset Splits

Patient-level train, validation, and test partitions were prepared.

| Dataset   |   Training | Validation |   Testing |      Total |
| --------- | ---------: | ---------: | --------: | ---------: |
| MIMIC-CXR |     19,180 |      4,124 |     4,135 |     27,439 |
| NHI       |     16,609 |      3,556 |     3,563 |     23,728 |
| **Total** | **35,789** |  **7,680** | **7,698** | **51,167** |

Patient-level separation was maintained to prevent patient overlap between partitions.

### 4.2 Demographic Information

Age and gender are incorporated as additional model inputs.

Training-set median age is used for missing age values:

- MIMIC-CXR: 51 years
- NHI: 46 years

The training-set median is reused for the validation and test partitions.

## 5. Image Preprocessing

The following preprocessing operations are applied:

1. Load chest X-ray images.
2. Convert images to RGB.
3. Resize and pad images to 224 × 224 pixels while preserving aspect ratio.
4. Convert images to tensors.
5. Normalize using ImageNet mean and standard deviation.

Normalization parameters:

- Mean: `[0.485, 0.456, 0.406]`
- Standard deviation: `[0.229, 0.224, 0.225]`

Demographic preprocessing:

- Age is normalized by dividing by 100.
- Gender is numerically encoded.
- Missing age values are imputed using the corresponding training-set median.
- Missing gender values are encoded as unknown.

The prepared datasets use binary multi-label targets.

## 6. Experimental Methodology

Six baseline experiments were conducted using three DenseNet121 fine-tuning strategies on each dataset.

| Experiment | Image encoder | Loss |
|---|---|---|
| Frozen | Frozen DenseNet121 | BCE |
| Partial | Partially fine-tuned DenseNet121 | BCE |
| Full | Fully fine-tuned DenseNet121 | BCE |

### 6.1 Training Configuration

The baseline experimental configuration includes:

- Backbone: DenseNet121 pretrained on ImageNet.
- Batch size: 8.
- Training epochs: 10.
- Optimizer: Adam.
- Image encoder learning rate: 1e-4.
- Other trainable layers learning rate: 1e-3.
- Weight decay: 1e-4.
- Loss function: Binary Cross-Entropy.
- Model selection: Lowest validation loss.

All completed baseline experiments were conducted using the same prepared data partitions and corresponding experimental configuration.

### 6.2 Fine-Tuning Strategies

**Frozen fine-tuning**

All DenseNet121 parameters are frozen. Only the projection, demographic encoder, fusion, and classification layers are trained.

**Partial fine-tuning**

The deeper DenseNet121 `denseblock4` and `norm5` components are trainable, while the remaining image encoder components are frozen.

**Full fine-tuning**

All DenseNet121 parameters are trainable, allowing the image encoder to adapt throughout training.

### 6.3 Model Selection and Checkpointing

Model selection is based on validation loss.

At the end of every training epoch, the model is evaluated using the validation partition. Whenever validation loss improves, the model checkpoint is updated.

Each checkpoint stores:

- Epoch number.
- Model state dictionary.
- Optimizer state dictionary.
- Best validation loss.

The training process completes the configured number of epochs. Early stopping is not implemented.

Training history is saved as `training_history.csv`, while training metrics are saved as `training_results.json`.

### 6.4 Validation Threshold Calibration

After training, label-specific classification thresholds are selected using the validation partition.

For each of the four labels:

1. Generate predicted probabilities using sigmoid activation.
2. Calculate the precision-recall curve.
3. Calculate F1-score for the available thresholds.
4. Select the threshold that maximizes validation F1.
5. If multiple thresholds have the same F1-score, select the highest threshold.

The selected thresholds and associated validation metrics are saved in:

`validation_thresholds.json`

Threshold selection is performed independently for each dataset.

### 6.5 Held-Out Test Evaluation

The selected best checkpoint is evaluated on the held-out test partition.

The baseline training script performs an initial test evaluation using its default classification threshold.

A separate calibrated evaluation workflow subsequently applies the thresholds selected on validation data to the test predictions.

Calibrated test results are saved separately as:

`calibrated_test_results.json`

The test partition is not used to select classification thresholds or training checkpoints.

### 6.6 Experiment Output Structure

Each experiment stores its outputs under:

```text
experiments/results/{DATASET}/{FINETUNE}/{LOSS}/
```

The files are generated by separate stages of the experimental workflow.

**Stage 1 — Baseline training**

Generated by `experiments/run_baseline.py`:

- `best_model.pth` — model checkpoint with the lowest validation loss.
- `training_history.csv` — epoch-wise training and validation losses.
- `training_results.json` — training results and checkpoint information.
- `test_results.json` — initial held-out test evaluation.

**Stage 2 — Threshold calibration**

Generated by `experiments/calibrate_thresholds.py`:

- `validation_thresholds.json` — label-specific thresholds selected using validation F1-score.

**Stage 3 — Calibrated test evaluation**

Generated by `experiments/evaluate_calibrated_test.py`:

- `calibrated_test_results.json` — held-out test metrics calculated using validation-selected thresholds.

The calibration and evaluation scripts currently select their dataset through their Python configuration rather than command-line arguments. The default dataset is NHI. For MIMIC, the corresponding dataset setting or function argument must be changed to `MIMIC`.

The available dataset identifiers are `MIMIC` and `NHI`. Fine-tuning strategies are `frozen`, `partial`, and `full`.
## 7. Experimental Results

The following table presents the completed baseline experiments.

### 7.1 MIMIC-CXR Results

| Fine-tuning strategy | Macro AUROC | Macro AUPRC |   Macro F1 | Balanced Accuracy |   Micro F1 |
| -------------------- | ----------: | ----------: | ---------: | ----------------: | ---------: |
| Frozen               |      0.7743 |      0.3903 |     0.4348 |            0.6423 |     0.7386 |
| Partial              |      0.7940 |      0.4187 |     0.4582 |            0.6544 |     0.7771 |
| Full                 |  **0.8211** |  **0.4531** | **0.4918** |        **0.6684** | **0.8073** |

The full fine-tuning strategy achieved the strongest aggregate performance across the reported MIMIC-CXR metrics.

### 7.2 NHI Results

| Fine-tuning strategy | Macro AUROC | Macro AUPRC |   Macro F1 | Balanced Accuracy |   Micro F1 |
| -------------------- | ----------: | ----------: | ---------: | ----------------: | ---------: |
| Frozen               |      0.7394 |      0.3240 |     0.3596 |        **0.6000** |     0.7302 |
| Partial              |      0.7352 |      0.3200 |     0.3466 |            0.5804 |     0.7565 |
| Full                 |  **0.7716** |  **0.3391** | **0.3640** |            0.5742 | **0.8539** |

The full fine-tuning strategy achieved the highest macro AUROC, macro AUPRC, macro F1, and micro F1 on NHI. Frozen fine-tuning achieved the highest balanced accuracy.
<img width="1400" height="1000" alt="mermaid-diagram (2)" src="https://github.com/user-attachments/assets/6660ba8a-c0dc-4e3d-8733-fa2b164e0db6" />
<img width="1400" height="1000" alt="mermaid-diagram (3)" src="https://github.com/user-attachments/assets/18f2611a-5113-4ef0-b599-76d6bae2d7b2" />
M represents MIMIC-CXR and N represents NHI. Frozen, Partial, and Full indicate the DenseNet121 fine-tuning strategies. All results are from the respective held-out test partitions.

### 7.3 Results Interpretation

The experiments indicate that fine-tuning the complete DenseNet121 encoder improved several aggregate evaluation metrics compared with the frozen and partially fine-tuned configurations.

However, performance differs across datasets and metrics. In particular, NHI shows a difference between micro F1 and macro F1, highlighting the importance of examining class-wise performance in imbalanced multi-label classification.

These results are specific to the prepared datasets, experimental configuration, and selected evaluation thresholds.

## 8. Inference Pipeline

A command-line inference pipeline is provided to generate predictions using either independently trained model.

The inference pipeline supports:

- MIMIC model inference.
- NHI model inference.
- Patient age and gender inputs.
- CPU and CUDA inference.
- Validation-calibrated thresholds.
- Optional comparison with ground-truth labels for test-set images.
- JSON prediction exports.

### 8.1 Environment Configuration

Set the dataset directory environment variables.

Git Bash:

```bash
export MIMIC_DATA_DIR="D:/output/mimic"
export NHI_DATA_DIR="D:/output/nhi"
```

Expected dataset directory structure:

```text
D:/output/
├── mimic/
│   ├── training_ready/
│   │   ├── train.xlsx
│   │   ├── validation.xlsx
│   │   └── test.xlsx
│   └── top3_plus_no_finding_images/
│
└── nhi/
    ├── training_ready/
    │   ├── train.xlsx
    │   ├── validation.xlsx
    │   └── test.xlsx
    └── top3_plus_no_finding_images/
```

### 8.2 MIMIC Inference

```bash
python -m inference.predict \
    --dataset MIMIC \
    --image "path/to/chest_xray.jpg" \
    --age 65 \
    --gender M
```

### 8.3 NHI Inference

```bash
python -m inference.predict \
    --dataset NHI \
    --image "path/to/chest_xray.png" \
    --age 81 \
    --gender M
```

### 8.4 Ground-Truth Comparison

For images belonging to the corresponding test partition:

```bash
python -m inference.predict \
    --dataset MIMIC \
    --image "path/to/test_image.jpg" \
    --compare
```

When `--compare` is specified, the pipeline retrieves the corresponding demographic information and actual labels from the test Excel file.

### 8.5 Save Prediction Results

```bash
python -m inference.predict \
    --dataset MIMIC \
    --image "path/to/chest_xray.jpg" \
    --age 65 \
    --gender M \
    --save experiments/predictions/example.json
```

The JSON output contains predicted probabilities, thresholds, binary predictions, and optional ground-truth comparison information.

## 9. Project Structure

```text
Multimodal-Federated-Learning/
│
├── data/
│   ├── dataset.py
│   └── loaders.py
│
├── models/
│   ├── multimodal_model.py
│   ├── losses.py
│   └── metrics.py
│
├── training/
│   ├── train.py
│   ├── evaluate.py
│   ├── optimizer.py
│   └── engine.py
│
├── experiments/
│   ├── run_baseline.py
│   ├── calibrate_thresholds.py
│   ├── evaluate_calibrated_test.py
│   ├── diagnose_predictions.py
│   └── results/
│       ├── MIMIC/
│       └── NHI/
│
├── inference/
│   ├── predict.py
│   ├── README.md
│   └── __init__.py
│
├── preprocessing/
│   └── dataset preparation and validation scripts
│
├── tests/
│
├── .gitignore
├── requirements.txt
└── README.md
```

## 10. Installation and Requirements

### 10.1 Python Environment

The development environment used:

- Python 3.10.11
- PyTorch 2.11.0
- Torchvision 0.26.0
- Pandas 2.1.1
- NumPy 1.26.4
- Pillow 10.4.0
- Scikit-learn 1.2.2
- Matplotlib 3.10.8

Install dependencies:

```bash
pip install -r requirements.txt
```

The provided requirements file specifies the CPU PyTorch build. For GPU training, install compatible PyTorch and Torchvision builds for the target CUDA environment.

### 10.2 Run a Baseline Experiment

For example, to run a MIMIC experiment:

```bash
python -m experiments.run_baseline \
    --dataset MIMIC \
    --epochs 10 \
    --loss bce \
    --finetune full
```

To run an NHI experiment:

```bash
python -m experiments.run_baseline \
    --dataset NHI \
    --epochs 10 \
    --loss bce \
    --finetune full
```

A smoke test can be executed using:

```bash
python -m experiments.run_baseline \
    --dataset MIMIC \
    --smoke-test
```

These commands describe how to execute the training pipeline; they are not instructions to reproduce the exact completed experimental results without matching the original environment and data.

## 11. Limitations

The following limitations should be considered when interpreting the experimental findings.

1. **Dataset-specific annotations:** MIMIC-CXR and NHI use different original annotation systems. Their labels have not been harmonized, and results should not be interpreted as a direct cross-dataset comparison of identical annotation targets.

2. **Class imbalance:** The selected findings have imbalanced distributions, which can affect precision, recall, and macro-level metrics.

3. **Uncertain labels:** Missing or uncertain labels were converted to zero during preprocessing. In MIMIC-CXR, this may introduce false-negative supervision.

4. **Demographic representation:** Only age and gender are included as demographic features. Other potentially relevant patient characteristics are not incorporated.

5. **Fusion contribution:** Image-only and demographics-only ablation experiments have not been completed. Consequently, the independent contribution of demographic information and the quantitative benefit of multimodal fusion have not been established.

6. **Threshold selection:** Classification thresholds were selected using validation-set F1 optimization. Other operating points may be more appropriate for specific clinical applications.

7. **Statistical uncertainty:** Confidence intervals and statistical significance testing have not been reported.

8. **Clinical validation:** The models have not undergone prospective clinical validation and must not be used for medical diagnosis or treatment decisions.

## 12. Reproducibility and Data Availability

The repository contains the model implementation, training pipeline, inference code, preprocessing scripts, experimental metrics, and training histories.

The following are not included in the Git repository:

- Original medical imaging datasets.
- Prepared patient-level dataset files.
- Model checkpoint files (`.pth`).
- Individual prediction exports.

Dataset access must be obtained separately from the respective dataset providers and must comply with their access requirements and data-use policies.

For inference, the trained checkpoints must be placed in the expected experiment directories:

```text
experiments/results/
├── MIMIC/
│   └── full/
│       └── bce/
│           ├── best_model.pth
│           └── validation_thresholds.json
│
└── NHI/
    └── full/
        └── bce/
            ├── best_model.pth
            └── validation_thresholds.json
```

The preprocessing scripts preserve the original development workflow and may require local path adjustments when used in another environment.

## 13. Research Disclaimer

This repository is intended for academic research and experimental evaluation of multimodal deep learning methods for chest X-ray finding classification.

The reported metrics represent performance on the prepared experimental test partitions. They do not establish clinical effectiveness, diagnostic reliability, or suitability for real-world medical decision-making.

**The models are research prototypes and are not intended for clinical diagnosis.**
