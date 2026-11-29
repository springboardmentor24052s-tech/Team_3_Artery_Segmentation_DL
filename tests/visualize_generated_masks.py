
import json
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset" / "arcade"
MASK_DIR = ROOT / "outputs" / "masks" / "arcade"
OUTPUT_DIR = ROOT / "outputs" / "visualizations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def visualize_sample(task):

    split = "train"

    split_dir = DATASET_DIR / task / split
    json_path = split_dir / "annotations" / f"{split}.json"

    with open(json_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    # Count annotations for each image.
    annotation_counts = {}

    for annotation in data["annotations"]:
        image_id = annotation["image_id"]
        annotation_counts[image_id] = (
            annotation_counts.get(image_id, 0) + 1
        )

    if not annotation_counts:
        raise ValueError(f"No annotations found for {task}")

    # Select the image with the most annotations.
    selected_id = max(
        annotation_counts,
        key=annotation_counts.get
    )

    image_info = next(
        item for item in data["images"]
        if item["id"] == selected_id
    )

    filename = image_info["file_name"]

    image_path = split_dir / "images" / filename
    mask_path = MASK_DIR / task / split / (
        Path(filename).stem + ".png"
    )

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE
    )

    mask = cv2.imread(
        str(mask_path),
        cv2.IMREAD_UNCHANGED
    )

    if image is None or mask is None:
        raise FileNotFoundError(
            f"Could not load image or mask for {filename}"
        )

    if image.shape != mask.shape:
        raise ValueError("Image and mask dimensions do not match")

    masked = np.ma.masked_where(mask == 0, mask)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Original Angiography Image")

    if task == "syntax":

        axes[1].imshow(
            mask,
            cmap="tab20",
            vmin=0,
            vmax=25
        )
        axes[1].set_title("Multiclass Artery Mask")

        axes[2].imshow(image, cmap="gray")
        axes[2].imshow(
            masked,
            cmap="tab20",
            vmin=1,
            vmax=25,
            alpha=0.55
        )
        axes[2].set_title("Artery Mask Overlay")

    else:

        axes[1].imshow(mask, cmap="gray", vmin=0, vmax=1)
        axes[1].set_title("Binary Stenosis Mask")

        axes[2].imshow(image, cmap="gray")
        axes[2].imshow(
            masked,
            cmap="Reds",
            vmin=1,
            vmax=1,
            alpha=0.6
        )
        axes[2].set_title("Stenosis Mask Overlay")

    for axis in axes:
        axis.axis("off")

    plt.suptitle(
        f"{task.upper()} - {filename}",
        fontsize=14
    )

    plt.tight_layout()

    output_path = OUTPUT_DIR / f"{task}_mask_validation.png"

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print(f"\n{task.upper()} visualization generated")
    print("Image:", filename)
    print("Image shape:", image.shape)
    print("Mask shape:", mask.shape)
    print("Mask values:", np.unique(mask))
    print("Saved:", output_path)


if __name__ == "__main__":

    visualize_sample("syntax")
    visualize_sample("stenosis")

    print("\nVisual validation images generated successfully.")
