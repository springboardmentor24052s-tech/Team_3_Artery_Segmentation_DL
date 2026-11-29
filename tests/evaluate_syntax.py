
import sys
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from artery_segmentation.data.arcade_dataset import ARCADEDataset
from artery_segmentation.models.unet import UNet


def evaluate_syntax():
    device = torch.device("cpu")

    num_classes = 26

    # Load validation dataset
    dataset = ARCADEDataset(
        root_dir=PROJECT_ROOT / "dataset" / "arcade",
        task="syntax",
        split="val",
        image_size=(256, 256)
    )

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0
    )

    # Load trained checkpoint
    checkpoint_path = (
        PROJECT_ROOT
        / "outputs"
        / "checkpoints"
        / "syntax_best.pth"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    model = UNet(
        in_channels=1,
        num_classes=num_classes,
        base_channels=checkpoint["base_channels"]
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Confusion matrix:
    # Rows = ground truth, columns = predictions
    confusion_matrix = torch.zeros(
        (num_classes, num_classes),
        dtype=torch.int64
    )

    print("\n========== SYNTAX EVALUATION ==========")
    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Validation images:", len(dataset))
    print("Number of classes:", num_classes)

    with torch.no_grad():
        for batch_index, batch in enumerate(loader):

            images = batch["image"].to(device)
            targets = batch["mask"].to(device)

            outputs = model(images)
            predictions = torch.argmax(outputs, dim=1)

            targets = targets.reshape(-1).long()
            predictions = predictions.reshape(-1).long()

            # Update confusion matrix
            indices = targets * num_classes + predictions

            batch_matrix = torch.bincount(
                indices,
                minlength=num_classes * num_classes
            ).reshape(num_classes, num_classes)

            confusion_matrix += batch_matrix

            if (batch_index + 1) % 20 == 0:
                print(
                    f"Evaluated {(batch_index + 1) * 2}"
                    f"/{len(dataset)} images"
                )

    # Calculate per-class metrics
    epsilon = 1e-8

    class_results = []

    total_tp = 0
    total_fp = 0
    total_fn = 0

    print("\n========== CLASS-WISE RESULTS ==========")

    print(
        f"{'Class':<10}"
        f"{'Target Pixels':<18}"
        f"{'Predicted Pixels':<20}"
        f"{'Dice':<12}"
        f"{'IoU':<12}"
    )

    for class_id in range(1, num_classes):

        tp = confusion_matrix[class_id, class_id].item()

        fp = (
            confusion_matrix[:, class_id].sum().item() - tp
        )

        fn = (
            confusion_matrix[class_id, :].sum().item() - tp
        )

        target_pixels = tp + fn
        predicted_pixels = tp + fp

        total_tp += tp
        total_fp += fp
        total_fn += fn

        if target_pixels + predicted_pixels == 0:
            dice = None
            iou = None
        else:
            dice = (
                2.0 * tp
                / (2.0 * tp + fp + fn + epsilon)
            )

            iou = (
                tp
                / (tp + fp + fn + epsilon)
            )

        class_results.append({
            "class_id": class_id,
            "target_pixels": target_pixels,
            "predicted_pixels": predicted_pixels,
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "dice": dice,
            "iou": iou
        })

        dice_text = "N/A" if dice is None else f"{dice:.4f}"
        iou_text = "N/A" if iou is None else f"{iou:.4f}"

        print(
            f"{class_id:<10}"
            f"{target_pixels:<18}"
            f"{predicted_pixels:<20}"
            f"{dice_text:<12}"
            f"{iou_text:<12}"
        )

    # Global foreground metrics
    foreground_dice = (
        2.0 * total_tp
        / (2.0 * total_tp + total_fp + total_fn + epsilon)
    )

    foreground_iou = (
        total_tp
        / (total_tp + total_fp + total_fn + epsilon)
    )

    precision = (
        total_tp / (total_tp + total_fp + epsilon)
    )

    recall = (
        total_tp / (total_tp + total_fn + epsilon)
    )

    # Macro average over classes with ground truth or predictions
    valid_dice = [
        item["dice"]
        for item in class_results
        if item["dice"] is not None
    ]

    valid_iou = [
        item["iou"]
        for item in class_results
        if item["iou"] is not None
    ]

    macro_dice = sum(valid_dice) / len(valid_dice) if valid_dice else 0.0
    macro_iou = sum(valid_iou) / len(valid_iou) if valid_iou else 0.0

    print("\n========== OVERALL RESULTS ==========")
    print(f"Foreground Dice: {foreground_dice:.4f}")
    print(f"Foreground IoU:  {foreground_iou:.4f}")
    print(f"Macro Dice:      {macro_dice:.4f}")
    print(f"Macro IoU:       {macro_iou:.4f}")
    print(f"Precision:       {precision:.4f}")
    print(f"Recall:          {recall:.4f}")

    # Prediction distribution
    print("\n========== PREDICTION DISTRIBUTION ==========")

    for class_id in range(num_classes):
        predicted_count = confusion_matrix[:, class_id].sum().item()
        target_count = confusion_matrix[class_id, :].sum().item()

        print(
            f"Class {class_id:2d}: "
            f"Predicted = {predicted_count:10d} | "
            f"Ground truth = {target_count:10d}"
        )

    # Save class-wise results
    report_dir = PROJECT_ROOT / "outputs" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    csv_path = report_dir / "syntax_validation_metrics.csv"

    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "class_id",
                "target_pixels",
                "predicted_pixels",
                "true_positive",
                "false_positive",
                "false_negative",
                "dice",
                "iou"
            ]
        )

        writer.writeheader()
        writer.writerows(class_results)

    print("\nClass-wise results saved to:")
    print(csv_path)

    print("\nSYNTAX EVALUATION COMPLETED")


if __name__ == "__main__":
    evaluate_syntax()
