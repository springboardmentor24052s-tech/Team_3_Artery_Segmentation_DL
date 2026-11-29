
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from artery_segmentation.data.arcade_dataset import ARCADEDataset
from artery_segmentation.models.unet import UNet


def evaluate_model():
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
        shuffle=False,
        num_workers=0
    )

    checkpoint_path = (
        PROJECT_ROOT / "outputs" / "checkpoints" / "stenosis_best.pth"
    )

    checkpoint = torch.load(checkpoint_path, map_location=device)

    model = UNet(
        in_channels=1,
        num_classes=checkpoint["num_classes"],
        base_channels=checkpoint["base_channels"]
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    true_positive = 0
    false_positive = 0
    false_negative = 0
    true_negative = 0

    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            images = batch["image"].to(device)
            targets = batch["mask"].to(device)

            outputs = model(images)
            predictions = torch.argmax(outputs, dim=1)

            true_positive += (
                (predictions == 1) & (targets == 1)
            ).sum().item()

            false_positive += (
                (predictions == 1) & (targets == 0)
            ).sum().item()

            false_negative += (
                (predictions == 0) & (targets == 1)
            ).sum().item()

            true_negative += (
                (predictions == 0) & (targets == 0)
            ).sum().item()

            if (batch_index + 1) % 20 == 0:
                print(
                    f"Evaluated {(batch_index + 1) * 2}"
                    f"/{len(dataset)} images"
                )

    epsilon = 1e-8

    dice = (
        2 * true_positive
        / (2 * true_positive + false_positive + false_negative + epsilon)
    )

    iou = (
        true_positive
        / (true_positive + false_positive + false_negative + epsilon)
    )

    precision = (
        true_positive
        / (true_positive + false_positive + epsilon)
    )

    recall = (
        true_positive
        / (true_positive + false_negative + epsilon)
    )

    accuracy = (
        (true_positive + true_negative)
        / (
            true_positive + true_negative
            + false_positive + false_negative + epsilon
        )
    )

    print("\n========== STENOSIS EVALUATION ==========")
    print("Validation images:", len(dataset))
    print("True Positive:", true_positive)
    print("False Positive:", false_positive)
    print("False Negative:", false_negative)
    print("True Negative:", true_negative)

    print("\nEvaluation Metrics")
    print(f"Dice Score:  {dice:.4f}")
    print(f"IoU Score:   {iou:.4f}")
    print(f"Precision:   {precision:.4f}")
    print(f"Recall:      {recall:.4f}")
    print(f"Accuracy:    {accuracy:.4f}")


if __name__ == "__main__":
    evaluate_model()
