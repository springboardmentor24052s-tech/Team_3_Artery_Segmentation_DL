
import sys
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from artery_segmentation.data.arcade_dataset import ARCADEDataset
from artery_segmentation.models.unet import UNet


# Configuration
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

THRESHOLD = 0.8
TASK = "stenosis"

CHECKPOINT_PATH = (
    PROJECT_ROOT / "outputs" / "checkpoints" / "stenosis_best.pth"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "outputs" / "reports" / "stenosis_error_analysis.csv"
)


def main():

    print("\nSTENOSIS ERROR ANALYSIS")
    print("=" * 50)

    # Load validation dataset
    dataset = ARCADEDataset(
        root_dir=PROJECT_ROOT / "dataset" / "arcade",
        task=TASK,
        split="val",
        image_size=(256, 256)
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )

    # Load checkpoint
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE
    )

    model = UNet(
        in_channels=1,
        num_classes=2,
        base_channels=checkpoint.get("base_channels", 16)
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Checkpoint loaded successfully.")
    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Validation images:", len(dataset))
    print("Threshold:", THRESHOLD)

    results = []

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0

    with torch.no_grad():

        for batch in loader:

            images = batch["image"].to(DEVICE)
            masks = batch["mask"].to(DEVICE)

            filename = batch["filename"][0]

            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)

            predicted = (
                probabilities[:, 1, :, :] >= THRESHOLD
            ).squeeze(0)

            actual = masks.squeeze(0) == 1

            predicted = predicted.bool()

            tp = int((predicted & actual).sum().item())
            fp = int((predicted & ~actual).sum().item())
            fn = int((~predicted & actual).sum().item())
            tn = int((~predicted & ~actual).sum().item())

            dice = (
                2 * tp / (2 * tp + fp + fn)
                if (2 * tp + fp + fn) > 0 else 0
            )

            precision = (
                tp / (tp + fp)
                if (tp + fp) > 0 else 0
            )

            recall = (
                tp / (tp + fn)
                if (tp + fn) > 0 else 0
            )

            results.append({
                "filename": filename,
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "TN": tn,
                "Dice": round(dice, 4),
                "Precision": round(precision, 4),
                "Recall": round(recall, 4)
            })

            total_tp += tp
            total_fp += fp
            total_fn += fn
            total_tn += tn

    # Sort images by false positives
    results.sort(
        key=lambda item: item["FP"],
        reverse=True
    )

    # Create output directory
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save CSV report
    with open(
        OUTPUT_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "filename", "TP", "FP", "FN", "TN",
                "Dice", "Precision", "Recall"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    # Print overall metrics
    total_dice = (
        2 * total_tp / (2 * total_tp + total_fp + total_fn)
    )

    total_precision = (
        total_tp / (total_tp + total_fp)
    )

    total_recall = (
        total_tp / (total_tp + total_fn)
    )

    print("\nOVERALL VALIDATION RESULTS")
    print("-" * 50)
    print("TP:", total_tp)
    print("FP:", total_fp)
    print("FN:", total_fn)
    print("TN:", total_tn)
    print("Dice:", round(total_dice, 4))
    print("Precision:", round(total_precision, 4))
    print("Recall:", round(total_recall, 4))

    print("\nTOP 10 IMAGES WITH MOST FALSE POSITIVES")
    print("-" * 50)

    for item in results[:10]:
        print(
            f"{item['filename']} | "
            f"FP: {item['FP']} | "
            f"Dice: {item['Dice']} | "
            f"Precision: {item['Precision']} | "
            f"Recall: {item['Recall']}"
        )

    print("\nAnalysis saved to:")
    print(OUTPUT_PATH)

    print("\nERROR ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
