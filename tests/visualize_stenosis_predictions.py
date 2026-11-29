
import sys
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from artery_segmentation.data.arcade_dataset import ARCADEDataset
from artery_segmentation.models.unet import UNet


def visualize_predictions():
    device = torch.device("cpu")

    # Load validation dataset
    dataset = ARCADEDataset(
        root_dir=PROJECT_ROOT / "dataset" / "arcade",
        task="stenosis",
        split="val",
        image_size=(256, 256)
    )

    # Load trained checkpoint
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

    print("Checkpoint loaded successfully.")
    print("Validation samples:", len(dataset))

    # Display up to four validation samples
    num_samples = min(4, len(dataset))

    fig, axes = plt.subplots(
        num_samples, 4,
        figsize=(16, 4 * num_samples)
    )

    if num_samples == 1:
        axes = np.expand_dims(axes, axis=0)

    for index in range(num_samples):
        sample = dataset[index]

        image = sample["image"].unsqueeze(0).to(device)
        ground_truth = sample["mask"].numpy()

        with torch.no_grad():
            logits = model(image)
            probabilities = torch.softmax(logits, dim=1)
            predicted_mask = (
                probabilities[:, 1, :, :] >= 0.8
            ).squeeze(0).cpu().numpy().astype(np.uint8)

        stenosis_probability = probabilities[0, 1].cpu().numpy()

        print(f"\nSample {index + 1}: {sample['filename']}")
        print("Ground-truth stenosis pixels:",
              int(np.sum(ground_truth == 1)))
        print("Predicted stenosis pixels:",
              int(np.sum(predicted_mask == 1)))
        print("Maximum stenosis probability:",
              float(stenosis_probability.max()))

        original_image = image.squeeze().cpu().numpy()

        # Original image
        axes[index, 0].imshow(original_image, cmap="gray")
        axes[index, 0].set_title("Original Image")

        # Ground-truth mask
        axes[index, 1].imshow(ground_truth, cmap="gray", vmin=0, vmax=1)
        axes[index, 1].set_title("Ground Truth")

        # Predicted mask
        axes[index, 2].imshow(predicted_mask, cmap="gray", vmin=0, vmax=1)
        axes[index, 2].set_title("Predicted Mask")

        # Prediction overlay
        axes[index, 3].imshow(original_image, cmap="gray")
        axes[index, 3].imshow(
            predicted_mask,
            cmap="autumn",
            alpha=0.5,
            vmin=0,
            vmax=1
        )
        axes[index, 3].set_title("Prediction Overlay (Threshold 0.8)")

        for column in range(4):
            axes[index, column].axis("off")

    plt.tight_layout()

    output_dir = PROJECT_ROOT / "outputs" / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "stenosis_predictions.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.show()

    print("\nVisualization saved to:", output_path)


if __name__ == "__main__":
    visualize_predictions()
