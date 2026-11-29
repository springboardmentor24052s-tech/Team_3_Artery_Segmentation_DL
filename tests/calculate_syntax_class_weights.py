
from pathlib import Path
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MASK_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "masks"
    / "arcade"
    / "syntax"
    / "train"
)

NUM_CLASSES = 26
MAX_WEIGHT = 10.0

def main():
    mask_files = sorted(MASK_DIR.glob("*.png"))

    if not mask_files:
        raise FileNotFoundError(
            f"No training masks found in: {MASK_DIR}"
        )

    pixel_counts = np.zeros(NUM_CLASSES, dtype=np.int64)

    print("SYNTAX CLASS-WEIGHT ANALYSIS")
    print("=" * 55)
    print(f"Training masks found: {len(mask_files)}")

    for mask_path in mask_files:
        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_UNCHANGED
        )

        if mask is None:
            raise ValueError(f"Could not read {mask_path}")

        if mask.ndim != 2:
            raise ValueError(
                f"Expected a single-channel mask: {mask_path}"
            )

        if mask.min() < 0 or mask.max() >= NUM_CLASSES:
            raise ValueError(
                f"Invalid class ID in {mask_path}"
            )

        counts = np.bincount(
            mask.ravel(),
            minlength=NUM_CLASSES
        )

        pixel_counts += counts

    total_pixels = pixel_counts.sum()

    if np.any(pixel_counts[1:] == 0):
        missing = np.where(pixel_counts[1:] == 0)[0] + 1
        raise ValueError(
            f"Classes missing from training masks: {missing.tolist()}"
        )

    frequencies = pixel_counts / total_pixels

    # Inverse-square-root weighting for foreground classes.
    foreground_weights = 1.0 / np.sqrt(frequencies[1:])

    # Normalize foreground weights to have mean 1.
    foreground_weights /= foreground_weights.mean()

    # Prevent extremely rare classes from dominating training.
    foreground_weights = np.clip(
        foreground_weights,
        0.5,
        MAX_WEIGHT
    )

    # Give background a smaller weight than foreground classes.
    class_weights = np.concatenate(
        ([0.25], foreground_weights)
    )

    print("\nCLASS PIXEL DISTRIBUTION")
    print("-" * 55)

    for class_id in range(NUM_CLASSES):
        print(
            f"Class {class_id:2d} | "
            f"Pixels: {pixel_counts[class_id]:12,d} | "
            f"Frequency: {frequencies[class_id] * 100:8.5f}% | "
            f"Weight: {class_weights[class_id]:.4f}"
        )

    print("\nPYTHON CLASS WEIGHTS")
    print("-" * 55)
    print(class_weights.round(4).tolist())

    print("\nCLASS-WEIGHT CALCULATION COMPLETED")


if __name__ == "__main__":
    main()
