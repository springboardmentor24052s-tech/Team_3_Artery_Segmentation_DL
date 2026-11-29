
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

SELECTED_IMAGES = [
    "104.png",
    "148.png",
    "152.png",
    "168.png",
    "41.png",
    "76.png"
]

CHECKPOINT_PATH = (
    PROJECT_ROOT / "outputs/checkpoints/stenosis_best.pth"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "outputs/visualizations/stenosis_overlays.png"
)


def create_overlay(image, ground_truth, prediction):

    base = np.stack([image] * 3, axis=-1)
    base = np.clip(base, 0, 1)

    overlay = base.copy()

    # Correct predictions: yellow
    true_positive = (ground_truth == 1) & (prediction == 1)
    overlay[true_positive] = [1, 1, 0]

    # False positives: red
    false_positive = (ground_truth == 0) & (prediction == 1)
    overlay[false_positive] = [1, 0, 0]

    # False negatives: blue
    false_negative = (ground_truth == 1) & (prediction == 0)
    overlay[false_negative] = [0, 0, 1]

    return overlay


def main():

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

    results = []

    with torch.no_grad():

        for batch in loader:

            filename = batch["filename"][0]

            if filename not in SELECTED_IMAGES:
                continue

            image_tensor = batch["image"].to(DEVICE)

            ground_truth = (
                batch["mask"].squeeze(0).numpy() == 1
            ).astype(np.uint8)

            output = model(image_tensor)

            probabilities = torch.softmax(output, dim=1)

            prediction = (
                probabilities[:, 1, :, :] >= THRESHOLD
            ).squeeze(0).cpu().numpy().astype(np.uint8)

            image = batch["image"].squeeze().numpy()

            overlay = create_overlay(
                image,
                ground_truth,
                prediction
            )

            results.append(
                (filename, image, ground_truth, prediction, overlay)
            )

    if not results:
        print("No selected images found.")
        return

    fig, axes = plt.subplots(
        len(results),
        4,
        figsize=(16, 4 * len(results))
    )

    if len(results) == 1:
        axes = np.expand_dims(axes, axis=0)

    for i, (filename, image, gt, pred, overlay) in enumerate(results):

        axes[i, 0].imshow(image, cmap="gray")
        axes[i, 0].set_title(filename + " - Original")

        axes[i, 1].imshow(image, cmap="gray")
        axes[i, 1].imshow(
            gt,
            cmap="Greens",
            alpha=0.7,
            vmin=0,
            vmax=1
        )
        axes[i, 1].set_title("Ground Truth Overlay")

        axes[i, 2].imshow(image, cmap="gray")
        axes[i, 2].imshow(
            pred,
            cmap="Reds",
            alpha=0.7,
            vmin=0,
            vmax=1
        )
        axes[i, 2].set_title("Prediction Overlay")

        axes[i, 3].imshow(overlay)
        axes[i, 3].set_title(
            "Errors: Yellow=TP, Red=FP, Blue=FN"
        )

        for ax in axes[i]:
            ax.axis("off")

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

    print("Overlay visualization saved to:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
