import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

print("Project root:", PROJECT_ROOT)
print("Project root exists:", PROJECT_ROOT.exists())

from artery_segmentation.data.arcade_dataset import ARCADEDataset
from artery_segmentation.models.unet import UNet
DATASET_ROOT = PROJECT_ROOT / "dataset" / "arcade"
CHECKPOINT_PATH = PROJECT_ROOT / "outputs" / "checkpoints" / "stenosis_best.pth"

IMAGE_SIZE = (256, 256)
BATCH_SIZE = 2
THRESHOLD = 0.8

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------
# LOAD TEST DATASET
# --------------------------------------------------

test_dataset = ARCADEDataset(
    root_dir=DATASET_ROOT,
    task="stenosis",
    split="test",
    image_size=IMAGE_SIZE
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("\nSTENOSIS TEST EVALUATION")
print("---------------------------------------")
print(f"Device: {DEVICE}")
print(f"Test images: {len(test_dataset)}")
print(f"Threshold: {THRESHOLD}")


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE
)

model = UNet(
    in_channels=1,
    num_classes=2,
    base_channels=checkpoint["base_channels"]
).to(DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Checkpoint loaded successfully.")
print(f"Checkpoint epoch: {checkpoint['epoch']}")


# --------------------------------------------------
# TEST EVALUATION
# --------------------------------------------------

total_tp = 0
total_fp = 0
total_fn = 0
total_tn = 0

with torch.no_grad():

    for batch in test_loader:

        images = batch["image"].to(DEVICE)
        targets = batch["mask"].to(DEVICE)

        logits = model(images)
        probabilities = torch.softmax(logits, dim=1)

        predictions = (
            probabilities[:, 1, :, :] >= THRESHOLD
        )

        actual = targets == 1

        total_tp += torch.sum(predictions & actual).item()
        total_fp += torch.sum(predictions & ~actual).item()
        total_fn += torch.sum(~predictions & actual).item()
        total_tn += torch.sum(~predictions & ~actual).item()


# --------------------------------------------------
# CALCULATE METRICS
# --------------------------------------------------

epsilon = 1e-8

dice = (2 * total_tp) / (
    2 * total_tp + total_fp + total_fn + epsilon
)

iou = total_tp / (
    total_tp + total_fp + total_fn + epsilon
)

precision = total_tp / (
    total_tp + total_fp + epsilon
)

recall = total_tp / (
    total_tp + total_fn + epsilon
)

specificity = total_tn / (
    total_tn + total_fp + epsilon
)

accuracy = (total_tp + total_tn) / (
    total_tp + total_tn + total_fp + total_fn + epsilon
)


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

print("\nCONFUSION MATRIX COUNTS")
print("---------------------------------------")
print(f"True Positives  (TP): {total_tp}")
print(f"False Positives (FP): {total_fp}")
print(f"False Negatives (FN): {total_fn}")
print(f"True Negatives  (TN): {total_tn}")

print("\nFINAL TEST METRICS")
print("---------------------------------------")
print(f"Dice Score:   {dice:.4f}")
print(f"IoU Score:    {iou:.4f}")
print(f"Precision:    {precision:.4f}")
print(f"Recall:       {recall:.4f}")
print(f"Specificity:  {specificity:.4f}")
print(f"Accuracy:     {accuracy:.4f}")

print("\nTEST EVALUATION COMPLETED")
