
import sys
from pathlib import Path
from collections import Counter

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from artery_segmentation.preprocessing.dataset_loader import ArteryDatasetLoader


IMAGE_DIR = PROJECT_ROOT / "dataset" / "images"
MASK_DIR = PROJECT_ROOT / "dataset" / "masks"

SUPPORTED_FORMATS = {
    ".png", ".jpg", ".jpeg",
    ".tif", ".tiff", ".bmp", ".nrrd"
}

# Set this according to your dataset's annotation format.
# For binary masks, use {0, 1}.
EXPECTED_MASK_VALUES = {0, 1}


def get_files(directory):
    """Collect supported files from a directory."""

    if not directory.exists():
        raise FileNotFoundError(
            f"Directory not found: {directory}"
        )

    return sorted(
        file for file in directory.iterdir()
        if file.is_file()
        and file.suffix.lower() in SUPPORTED_FORMATS
    )


def validate_dataset():

    print("\n========== ADVANCED DATASET VALIDATION ==========")

    try:
        loader = ArteryDatasetLoader(
            image_dir=IMAGE_DIR,
            mask_dir=MASK_DIR
        )

        image_files = get_files(IMAGE_DIR)
        mask_files = get_files(MASK_DIR)

    except Exception as error:
        print("Directory error:", error)
        return

    print("Total image files:", len(image_files))
    print("Total mask files:", len(mask_files))

    # Check duplicate filenames, ignoring extensions.
    image_counts = Counter(f.stem for f in image_files)
    mask_counts = Counter(f.stem for f in mask_files)

    duplicate_images = [
        name for name, count in image_counts.items()
        if count > 1
    ]

    duplicate_masks = [
        name for name, count in mask_counts.items()
        if count > 1
    ]

    print("\n1. DUPLICATE FILE CHECK")
    print("Duplicate image names:", duplicate_images)
    print("Duplicate mask names:", duplicate_masks)

    images_by_name = {
        file.stem: file for file in image_files
    }

    masks_by_name = {
        file.stem: file for file in mask_files
    }

    image_names = set(images_by_name)
    mask_names = set(masks_by_name)

    missing_masks = sorted(image_names - mask_names)
    missing_images = sorted(mask_names - image_names)

    print("\n2. MISSING FILE CHECK")
    print("Images without masks:", missing_masks)
    print("Masks without images:", missing_images)

    valid_pairs = 0
    corrupted_files = []
    dimension_errors = []
    empty_masks = []
    invalid_masks = []

    print("\n3. IMAGE AND MASK QUALITY CHECK")

    for name in sorted(image_names & mask_names):

        image_file = images_by_name[name]
        mask_file = masks_by_name[name]

        try:
            image = loader.load_image(image_file)
        except Exception as error:
            corrupted_files.append(
                f"Image: {image_file.name} ({error})"
            )
            continue

        try:
            mask = loader.load_image(mask_file)
        except Exception as error:
            corrupted_files.append(
                f"Mask: {mask_file.name} ({error})"
            )
            continue

        if image.ndim < 2 or mask.ndim < 2:
            dimension_errors.append(name)
            continue

        if image.shape[:2] != mask.shape[:2]:
            dimension_errors.append(name)
            continue

        if not np.all(np.isfinite(image)):
            corrupted_files.append(
                f"Invalid pixel values: {image_file.name}"
            )
            continue

        if not np.all(np.isfinite(mask)):
            corrupted_files.append(
                f"Invalid pixel values: {mask_file.name}"
            )
            continue

        if not np.any(mask):
            empty_masks.append(mask_file.name)

        unique_values = set(np.unique(mask).tolist())

        if not unique_values.issubset(EXPECTED_MASK_VALUES):
            invalid_masks.append(
                f"{mask_file.name}: {sorted(unique_values)}"
            )

        valid_pairs += 1

    print("\n4. VALIDATION SUMMARY")
    print("Matching image-mask pairs:", len(image_names & mask_names))
    print("Valid dimension pairs:", valid_pairs)
    print("Corrupted files:", len(corrupted_files))
    print("Dimension mismatches:", len(dimension_errors))
    print("Empty masks:", len(empty_masks))
    print("Invalid mask labels:", len(invalid_masks))

    print("\n5. DETAILED ISSUES")

    for issue in corrupted_files:
        print("CORRUPTED:", issue)

    for issue in dimension_errors:
        print("DIMENSION MISMATCH:", issue)

    for issue in empty_masks:
        print("EMPTY MASK:", issue)

    for issue in invalid_masks:
        print("INVALID MASK:", issue)

    if not any([
        missing_masks,
        missing_images,
        duplicate_images,
        duplicate_masks,
        corrupted_files,
        dimension_errors,
        empty_masks,
        invalid_masks
    ]):
        print("\nAll dataset quality checks passed.")

    else:
        print("\nDataset validation completed with warnings.")

    print("\n========== VALIDATION FINISHED ==========")


if __name__ == "__main__":
    validate_dataset()
