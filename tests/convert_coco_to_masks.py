
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset" / "arcade"
OUTPUT_DIR = ROOT / "outputs" / "masks" / "arcade"

TASKS = ["syntax", "stenosis"]
SPLITS = ["train", "val", "test"]

# Syntax: preserve artery category IDs.
# Stenosis: convert all stenosis annotations to binary value 1.


def convert_split(task, split):

    split_dir = DATASET_DIR / task / split
    image_dir = split_dir / "images"
    json_path = split_dir / "annotations" / f"{split}.json"

    output_dir = OUTPUT_DIR / task / split
    output_dir.mkdir(parents=True, exist_ok=True)

    if not json_path.exists():
        raise FileNotFoundError(f"Annotation file not found: {json_path}")

    with open(json_path, "r", encoding="utf-8") as file:
        coco_data = json.load(file)

    images = coco_data["images"]
    annotations = coco_data["annotations"]

    # Map image IDs to image metadata.
    image_map = {
        image["id"]: image
        for image in images
    }

    # Create an empty mask for every image.
    masks = {}
    polygon_counts = {}
    overlap_counts = {}

    for image_id, image_info in image_map.items():

        height = image_info["height"]
        width = image_info["width"]

        masks[image_id] = np.zeros(
            (height, width),
            dtype=np.uint8
        )

        polygon_counts[image_id] = 0
        overlap_counts[image_id] = np.zeros(
            (height, width),
            dtype=np.uint16
        )

    converted_annotations = 0
    skipped_annotations = 0

    for annotation in annotations:

        image_id = annotation["image_id"]
        category_id = annotation["category_id"]

        if image_id not in masks:
            skipped_annotations += 1
            continue

        # Syntax keeps the original category ID.
        # Stenosis uses binary foreground value 1.
        label_value = category_id if task == "syntax" else 1

        segmentation = annotation.get("segmentation", [])

        if not isinstance(segmentation, list):
            skipped_annotations += 1
            continue

        for polygon in segmentation:

            if not isinstance(polygon, list) or len(polygon) < 6:
                continue

            if len(polygon) % 2 != 0:
                continue

            points = np.array(
                polygon,
                dtype=np.float32
            ).reshape(-1, 2)

            points = np.rint(points).astype(np.int32)

            # Keep polygon coordinates within image boundaries.
            height, width = masks[image_id].shape

            points[:, 0] = np.clip(points[:, 0], 0, width - 1)
            points[:, 1] = np.clip(points[:, 1], 0, height - 1)

            points = points.reshape(-1, 1, 2)

            # Track overlapping polygon regions.
            polygon_mask = np.zeros(
                (height, width),
                dtype=np.uint8
            )

            cv2.fillPoly(polygon_mask, [points], 1)

            overlap_counts[image_id] += polygon_mask
            polygon_counts[image_id] += 1

            # Draw the polygon into the final mask.
            cv2.fillPoly(
                masks[image_id],
                [points],
                int(label_value)
            )

        converted_annotations += 1

    # Save one mask for every image.
    saved_masks = 0
    total_foreground_pixels = 0
    total_overlap_pixels = 0

    for image_id, image_info in image_map.items():

        filename = Path(image_info["file_name"]).stem + ".png"
        output_path = output_dir / filename

        mask = masks[image_id]

        if task == "stenosis":
            mask = (mask > 0).astype(np.uint8)

        if not cv2.imwrite(str(output_path), mask):
            raise IOError(f"Could not save mask: {output_path}")

        saved_masks += 1
        total_foreground_pixels += int(np.count_nonzero(mask))

        total_overlap_pixels += int(
            np.count_nonzero(overlap_counts[image_id] > 1)
        )

    print(f"\n{task.upper()} - {split.upper()}")
    print("-" * 45)
    print("Images processed:", len(images))
    print("Annotations processed:", converted_annotations)
    print("Annotations skipped:", skipped_annotations)
    print("Masks saved:", saved_masks)
    print("Foreground pixels:", total_foreground_pixels)
    print("Pixels covered by multiple polygons:", total_overlap_pixels)
    print("Output directory:", output_dir)

    # Verify saved mask dimensions and label values.
    sample_mask_path = next(output_dir.glob("*.png"), None)

    if sample_mask_path:
        sample_mask = cv2.imread(
            str(sample_mask_path),
            cv2.IMREAD_UNCHANGED
        )

        print("Sample mask shape:", sample_mask.shape)
        print("Sample mask dtype:", sample_mask.dtype)
        print("Sample mask values:", np.unique(sample_mask)[:30])


if __name__ == "__main__":

    for task in TASKS:
        for split in SPLITS:
            convert_split(task, split)

    print("\nAll dataset masks have been generated.")
