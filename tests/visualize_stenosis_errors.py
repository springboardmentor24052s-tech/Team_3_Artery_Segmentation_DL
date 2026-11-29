
import sys
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from artery_segmentation.data.arcade_dataset import ARCADEDataset
from artery_segmentation.models.unet import UNet


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

THRESHOLD = 0.8

CHECKPOINT_PATH = (
    PROJECT_ROOT / "outputs/checkpoints/stenosis_best.pth"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "outputs/visualizations/stenosis_error_samples.png"
)


def main():

    # Images selected from error analysis
    selected_images = [
        "148.png",
        "104.png",
        "41.png",
        "76.png",
        "152.png",
        "168.png"
    ]

    dataset = ARCADEDataset(
        root_dir=PROJECT_ROOT / "dataset/arcade",
        task="stenosis",
        split="val",
        image_size=(256, 256)
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )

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

    selected_results = []

    with torch.no_grad():

        for batch in loader:

            filename = batch["filename"][0]

            if filename not in selected_images:
                continue

            image = batch["image"].to(DEVICE)
            target = batch["mask"].squeeze(0).numpy()

            output = model(image)

            probabilities = torch.softmax(output, dim=1)

            prediction = (
                probabilities[:, 1, :, :] >= THRESHOLD
            ).squeeze(0).cpu().numpy().astype(np.uint8)

            actual = (target == 1).astype(np.uint8)

            false_positive = (
                (prediction == 1) & (actual == 0)
            ).astype(np.uint8)

            false_negative = (
                (prediction == 0) & (actual == 1)
            ).astype(np.uint8)

            selected_results.append({
                "filename": filename,
                "image": batch["image"].squeeze().numpy(),
                "actual": actual,
                "prediction": prediction,
                "fp": false_positive,
                "fn": false_negative
            })

    if not selected_results:
        print("No selected images found.")
        return

    fig, axes = plt.subplots(
        len(selected_results),
        5,
        figsize=(16, 4 * len(selected_results))
    )

    if len(selected_results) == 1:
        axes = np.expand_dims(axes, axis=0)

    for index, result in enumerate(selected_results):

        axes[index, 0].imshow(
            result["image"],
            cmap="gray"
        )
        axes[index, 0].set_title(result["filename"])

        axes[index, 1].imshow(
            result["actual"],
            cmap="gray"
        )
        axes[index, 1].set_title("Ground Truth")

        axes[index, 2].imshow(
            result["prediction"],
            cmap="gray"
        )
        axes[index, 2].set_title("Prediction")

        axes[index, 3].imshow(
            result["fp"],
            cmap="Reds"
        )
        axes[index, 3].set_title("False Positives")

        axes[index, 4].imshow(
            result["fn"],
            cmap="Blues"
        )
        axes[index, 4].set_title("False Negatives")

        for axis in axes[index]:
            axis.axis("off")

    plt.tight_layout()

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    plt.savefig(
        OUTPUT_PATH,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print("Visualization saved to:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()

