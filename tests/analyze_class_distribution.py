
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

TASKS = ["stenosis", "syntax"]
SPLITS = ["train", "val", "test"]

for task in TASKS:
    print("\n" + "=" * 55)
    print(f"{task.upper()} CLASS DISTRIBUTION")
    print("=" * 55)

    for split in SPLITS:
        mask_dir = (
            ROOT / "outputs" / "masks" / "arcade"
            / task / split
        )

        if not mask_dir.exists():
            print(f"Missing directory: {mask_dir}")
            continue

        pixel_counts = {}
        total_pixels = 0

        for mask_path in mask_dir.glob("*.png"):
            mask = np.array(
                Image.open(mask_path)
            )

            values, counts = np.unique(
                mask, return_counts=True
            )

            for value, count in zip(values, counts):
                pixel_counts[int(value)] = (
                    pixel_counts.get(int(value), 0)
                    + int(count)
                )

            total_pixels += mask.size

        print(f"\nSplit: {split}")
        print(f"Total pixels: {total_pixels:,}")

        for class_id in sorted(pixel_counts):
            count = pixel_counts[class_id]
            percentage = (
                count / total_pixels
            ) * 100

            if task == "stenosis":
                label = (
                    "Background" if class_id == 0
                    else "Stenosis"
                )
            else:
                label = (
                    "Background" if class_id == 0
                    else f"Artery class {class_id}"
                )

            print(
                f"{label:20s} | "
                f"Pixels: {count:12,} | "
                f"Percentage: {percentage:.4f}%"
            )
