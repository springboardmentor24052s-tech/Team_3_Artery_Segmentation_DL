# Artery Segmentation and Stenosis Detection Using Advanced Deep Learning

## 1. Project Overview

Artery Segmentation and Stenosis Detection Using Advanced Deep Learning is a medical image processing project designed to analyze coronary angiography images using deep learning techniques.

The project focuses on two major tasks:

- **Artery Segmentation:** Identifying and segmenting artery structures from angiography images.
- **Stenosis Detection:** Identifying regions associated with arterial narrowing (stenosis).

A U-Net-based convolutional neural network is implemented as the baseline segmentation architecture.

The project uses the ARCADE (Automatic Region-based Coronary Artery Disease diagnostics using X-ray Angiography) dataset.

## 2. Project Objectives

- Understand and preprocess coronary angiography images.
- Prepare segmentation masks from COCO-format annotations.
- Develop a U-Net-based segmentation model.
- Perform artery syntax segmentation and stenosis segmentation.
- Evaluate segmentation performance using Dice Score, IoU, Precision, and Recall.
- Analyze model predictions and errors.
- Generate final results in CSV, JSON, and PDF formats.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Deep learning framework |
| U-Net | Image segmentation architecture |
| NumPy | Numerical operations |
| OpenCV | Image processing |
| Pillow | Image loading and manipulation |
| Pandas | Data analysis and result handling |
| Matplotlib | Visualization |
| Scikit-learn | Evaluation utilities |
| Scikit-image | Image processing |
| pycocotools | COCO annotation handling |
| ReportLab | PDF report generation |

## 4. Dataset Description

The project uses the ARCADE coronary angiography dataset.

The dataset contains angiography images and corresponding COCO-format annotations.

### Dataset Tasks

**Syntax Segmentation**

Identifies artery segments using multiple categories.

**Stenosis Segmentation**

Identifies regions annotated as stenosis.

### Dataset Structure

The expected dataset directory structure is:

```text
dataset/
└── arcade/
    ├── syntax/
    │   ├── train/
    │   │   ├── images/
    │   │   └── annotations/
    │   ├── val/
    │   │   ├── images/
    │   │   └── annotations/
    │   └── test/
    │       ├── images/
    │       └── annotations/
    │
    └── stenosis/
        ├── train/
        │   ├── images/
        │   └── annotations/
        ├── val/
        │   ├── images/
        │   └── annotations/
        └── test/
            ├── images/
            └── annotations/
```

**Note:** The dataset is not included in this GitHub repository because of its size. Download the dataset separately and place it in the expected directory structure.

## 5. Project Architecture

The project uses a U-Net architecture for semantic image segmentation.

U-Net consists of:

- Encoder: Extracts image features through convolution and downsampling.
- Bottleneck: Captures deeper image representations.
- Decoder: Reconstructs spatial information through upsampling.
- Skip Connections: Combine encoder and decoder features to preserve spatial details.
- Output Layer: Generates pixel-level segmentation predictions.

### Model Configuration

- Input channels: 1 (grayscale images)
- Architecture: U-Net
- Base channels: Configurable
- Syntax segmentation: 26 output classes
- Stenosis segmentation: 2 output classes

## 6. Project Directory Structure

```text
Team_3_Artery_Segmentation_DL/
│
├── app/                         # Mentor's existing application
│
├── artery_segmentation/
│   ├── __init__.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   └── arcade_dataset.py
│   │
│   ├── export/
│   │   ├── __init__.py
│   │   └── export_results.py
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   └── unet.py
│   │
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── dataset_loader.py
│   │   └── preprocessing.py
│   │
│   ├── segmentation/
│   │   └── __init__.py
│   │
│   └── training/
│       ├── __init__.py
│       ├── train.py
│       ├── losses.py
│       └── metrics.py
│
├── tests/
│   ├── test_unet.py
│   ├── test_metrics.py
│   ├── test_training_loss.py
│   └── ...
│
├── outputs/
│   └── reports/
│       ├── final_results.csv
│       ├── final_results.json
│       └── final_project_report.pdf
│
├── README.md
├── requirements.txt
└── .gitignore
```

## 7. Data Preprocessing

The preprocessing workflow includes:

1. Loading angiography images.
2. Reading COCO-format annotations.
3. Extracting image and annotation information.
4. Converting polygon annotations into segmentation masks.
5. Preparing images and masks for model training.
6. Resizing images and masks to the required input dimensions.
7. Normalizing image data.

Generated segmentation masks are stored under:

```text
outputs/masks/arcade/
├── syntax/
│   ├── train/
│   ├── val/
│   └── test/
│
└── stenosis/
    ├── train/
    ├── val/
    └── test/
```

Generated masks are excluded from Git because they can be recreated from the original dataset and annotations.

## 8. Model Training

The project implements a U-Net-based segmentation model using PyTorch.

### Syntax Segmentation

```powershell
python -m artery_segmentation.training.train --task syntax --epochs 5 --batch-size 2 --max-samples 100 --base-channels 16
```

### Stenosis Segmentation

```powershell
python -m artery_segmentation.training.train --task stenosis --epochs 10 --batch-size 2 --max-samples 300 --base-channels 16
```

Training parameters can be modified according to available computational resources.

**Note:** The dataset and trained checkpoints are not included in this repository. Training commands require the dataset to be downloaded and prepared first.

## 9. Model Evaluation

The segmentation model is evaluated using the following metrics:

- **Dice Score:** Measures the overlap between predicted and ground-truth segmentation masks.
- **Intersection over Union (IoU):** Measures the intersection divided by the union of predicted and actual regions.
- **Precision:** Measures the proportion of predicted positive pixels that are correct.
- **Recall:** Measures the proportion of actual positive pixels correctly identified.

Evaluation scripts are available in the `tests/` directory.

## 10. Visualization and Result Analysis

The project includes visualization and analysis scripts for examining segmentation outputs and model behavior.

These scripts support:

- Visual inspection of segmentation predictions.
- Comparison of predicted masks with ground-truth masks.
- Stenosis prediction visualization.
- Stenosis error analysis.
- Threshold comparison.
- Analysis of segmentation performance.

Visualization and analysis scripts include:

```text
tests/
├── evaluate_syntax.py
├── evaluate_stenosis.py
├── evaluate_stenosis_test.py
├── compare_stenosis_thresholds.py
├── analyze_stenosis_errors.py
├── visualize_stenosis_errors.py
├── visualize_stenosis_overlays.py
└── visualize_stenosis_predictions.py
```

Generated visualizations should be stored in the appropriate output directories when the corresponding scripts are executed.

## 11. Report Generation and Export

The project provides a report generation module to export experimental results.

The export module generates:

- `final_results.csv` – Tabular evaluation results.
- `final_results.json` – Structured evaluation results.
- `final_project_report.pdf` – Comprehensive project report.

Run the export module using:

```powershell
python -m artery_segmentation.export.export_results
```

The generated reports are stored in:

```text
outputs/reports/
```

The PDF report includes available evaluation results, analysis, visualizations, and project limitations.

## 12. Installation and Setup

### Step 1: Clone the Repository

```powershell
git clone https://github.com/springboardmentor24052s-tech/Team_3_Artery_Segmentation_DL.git
```

### Step 2: Navigate to the Project Directory

```powershell
cd Team_3_Artery_Segmentation_DL
```

### Step 3: Create a Virtual Environment

```powershell
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 6: Prepare the Dataset

Download the ARCADE dataset separately and arrange it according to the directory structure described above.

### Step 7: Run the Project

Use the training and export commands provided in the respective sections.

## 13. Testing

The following tests were executed successfully in the development environment:

```powershell
python -m compileall -q artery_segmentation tests
python tests/test_unet.py
python tests/test_training_loss.py
python tests/test_metrics.py
```

These tests verify:

- Python source compilation.
- U-Net model output dimensions.
- Syntax and stenosis loss calculations.
- Segmentation metric calculations.

Dataset-dependent tests require the original ARCADE dataset.

## 14. Current Limitations

- Syntax segmentation performance remains limited and requires further improvement.
- Stenosis segmentation results require additional validation on an independent test dataset.
- Stenosis severity grading has not been implemented.
- The project does not yet provide a complete clinical diagnostic system.
- Dataset files and trained model checkpoints are not included in the repository.
- Results should be treated as research outputs, not clinical diagnoses.

## 15. Future Enhancements

Possible future improvements include:

- Improving segmentation accuracy through advanced architectures.
- Handling class imbalance in syntax segmentation.
- Hyperparameter optimization.
- More extensive independent test-set evaluation.
- Stenosis severity assessment.
- Explainable AI techniques.
- Integration with a complete application interface.

## 16. Conclusion

This project establishes a deep learning workflow for coronary artery syntax segmentation and stenosis detection using angiography images.

It covers dataset exploration, preprocessing, annotation conversion, U-Net implementation, model training, evaluation, visualization, error analysis, and final report generation.

The implementation provides a foundation for further research and improvement in automated coronary angiography analysis.

---

**Project:** Artery Segmentation and Stenosis Detection Using Advanced Deep Learning  
**Dataset:** ARCADE  
**Framework:** PyTorch  
**Architecture:** U-Net  
**Language:** Python  
**Internship:** Infosys Springboard Virtual Internship 7.0
