
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from artery_segmentation.data.arcade_dataset import ARCADEDataset
from artery_segmentation.models.unet import UNet


def evaluate_thresholds():
    device = torch.device("cpu")

    dataset = ARCADEDataset(
        root_dir=PROJECT_ROOT / "dataset" / "arcade",
        task="stenosis",
        split="val",
        image_size=(256, 256)
    )

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False
    )

    checkpoint = torch.load(
        PROJECT_ROOT / "outputs/checkpoints/stenosis_best.pth",
        map_location=device
    )

    model = UNet(
        in_channels=1,
        num_classes=checkpoint["num_classes"],
        base_channels=checkpoint["base_channels"]
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    thresholds = [0.5, 0.6, 0.7, 0.8]

    results = {
        threshold: {
            "tp": 0,
            "fp": 0,
            "fn": 0
        }
        for threshold in thresholds
    }

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            targets = batch["mask"].to(device)

            probabilities = torch.softmax(
                model(images), dim=1
            )[:, 1]

            for threshold in thresholds:
                predictions = probabilities >= threshold

                tp = ((predictions == 1) & (targets == 1)).sum().item()
                fp = ((predictions == 1) & (targets == 0)).sum().item()
                fn = ((predictions == 0) & (targets == 1)).sum().item()

                results[threshold]["tp"] += tp
                results[threshold]["fp"] += fp
                results[threshold]["fn"] += fn

    print("\n========== THRESHOLD COMPARISON ==========")

    for threshold, values in results.items():
        tp = values["tp"]
        fp = values["fp"]
        fn = values["fn"]

        dice = (2 * tp) / (2 * tp + fp + fn + 1e-8)
        iou = tp / (tp + fp + fn + 1e-8)
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)

        print(f"\nThreshold: {threshold}")
        print(f"Dice:      {dice:.4f}")
        print(f"IoU:       {iou:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"TP: {tp} | FP: {fp} | FN: {fn}")


if __name__ == "__main__":
    evaluate_thresholds()
