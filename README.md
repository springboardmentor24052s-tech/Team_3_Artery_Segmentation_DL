Artery Segmentation and Stenosis Detection Using Deep Learning
A research prototype for segmenting artery structures and stenosis regions in X-ray angiography images using a U-Net-based semantic segmentation model and the ARCADE dataset.
Project scope
This project contains two separate segmentation tasks:
- Syntax segmentation: multiclass segmentation of artery segments. The model uses 26 output classes: background (0) and artery categories (1–25).
- Stenosis segmentation: binary segmentation of stenosis regions. The model uses 2 output classes: background (0) and stenosis (1).
The tasks use separate datasets, masks, model outputs, and checkpoints. Their category labels must not be mixed.
Technology
- Python
- PyTorch
- U-Net
- NumPy
- OpenCV
- Pillow
- Matplotlib
- ReportLab
Repository structure
Team_3_Artery_Segmentation_DL/
├── artery_segmentation/
│   ├── data/                 # ARCADE PyTorch dataset loader
│   ├── export/               # PDF, CSV and JSON report export
│   ├── models/               # U-Net architecture
│   ├── preprocessing/        # Image preprocessing and dataset utilities
│   ├── segmentation/         # Segmentation-related components
│   └── training/             # Training loop, losses and metrics
├── dataset/
│   └── arcade/               # Local ARCADE dataset (not included in Git)
├── outputs/
│   ├── checkpoints/          # Locally generated model checkpoints (not included in Git)
│   ├── masks/                # Generated segmentation masks (not included in Git)
│   ├── predictions/
│   ├── reports/              # Evaluation and exported reports
│   └── visualizations/
├── tests/                    # Dataset, training, evaluation and visualization scripts
├── requirements.txt
└── README.md
The exact contents of outputs/ depend on which scripts have been run.
Dataset setup
This project uses the ARCADE (Artery Challenge) dataset. Obtain the dataset from its authorized source and make sure its use complies with the dataset's license and terms. The dataset is not included in this repository.

Arrange the downloaded files in this structure:
dataset/arcade/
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
The annotation folders contain the corresponding COCO-format annotation JSON files. Use the project's mask-conversion script to create the training masks. The generated masks are expected under:
outputs/masks/arcade/{syntax,stenosis}/{train,val,test}/
Do not commit the dataset or generated masks unless your mentor specifically requests them and their redistribution is permitted.
Setup
Open PowerShell in the project directory.
1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
If PowerShell blocks activation, use Command Prompt or configure the execution policy according to your institution's guidance.
2. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
Install a PyTorch build compatible with your machine from the official PyTorch installation selector if the version in requirements.txt is not suitable for your hardware.
3. Prepare segmentation masks
After placing the ARCADE dataset in the expected folders, run:
python tests/convert_coco_to_masks.py
Then validate the generated masks:
python tests/visualize_generated_masks.py
Training
The training module supports the syntax and stenosis tasks. Example commands:
python -m artery_segmentation.training.train --task syntax --epochs 5 --batch-size 2 --max-samples 100 --base-channels 16
python -m artery_segmentation.training.train --task stenosis --epochs 10 --batch-size 2 --max-samples 300 --base-channels 16
These are example commands, not guaranteed optimal training settings. Training time and results depend on hardware, dataset availability, and configuration. The current development environment used CPU-based training.

Model checkpoints are written to outputs/checkpoints/.
Evaluation
Run the syntax validation evaluation:
python tests/evaluate_syntax.py
Run the stenosis evaluation or analysis scripts available in tests/ as needed. For example:
python tests/analyze_stenosis_errors.py
python tests/visualize_stenosis_predictions.py
Check the script names in tests/ before running a command if your local project version differs.
Report generation and export
After the required evaluation CSV files have been generated, create the final project report and exports:
python -m artery_segmentation.export.export_results
The export module generates:
- outputs/reports/final_project_report.pdf
- outputs/reports/final_results.csv
- outputs/reports/final_results.json
The PDF contains the project overview, available evaluation results, visual references, checkpoints information, and limitations.
Current experimental results and limitations
Syntax segmentation
The current syntax checkpoint was trained for 5 epochs using a 100-sample training subset and evaluated on 200 validation images.
Metric	Result
Foreground Dice	0.0051
Foreground IoU	0.0026
Macro Dice	0.0008
Macro IoU	0.0004
Precision	0.0027
Recall	0.0462


These results indicate that the current syntax model has very poor segmentation performance and is not suitable for clinical use. The model's predictions show substantial class imbalance and overprediction for some classes. The metrics are reported transparently rather than presented as a successful segmentation result.
Stenosis analysis
The project includes stenosis prediction visualizations and a per-image error-analysis CSV for 200 validation images. The error-analysis CSV is not, by itself, a complete independent test-set evaluation. Do not interpret it as proof of clinical accuracy.
General limitations
- This is an academic research prototype, not a medical device.
- Predictions must not be used for diagnosis, treatment decisions, or clinical decision-making.
- Results depend on the dataset, preprocessing, training subset, model configuration, and hardware.
- The current syntax segmentation performance is very low.
- Clinical validation, external dataset testing, and expert review have not been established.
- The current project does not provide clinically validated stenosis severity grading.
Reproducibility notes
- Keep the syntax and stenosis tasks separate.
- Preserve the original ARCADE category IDs when converting syntax annotations.
- Use nearest-neighbor interpolation when resizing categorical masks.
- Keep the dataset and model checkpoints in the local project environment unless repository maintainers approve storing them in Git or Git LFS.
- Record any changes to training parameters and evaluation thresholds when reporting results.
Academic use
This repository is intended for learning and academic project development. Cite the ARCADE dataset and any third-party tools or resources according to their respective terms.