
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset" / "arcade"

TASKS = ["syntax", "stenosis"]
SPLITS = ["train", "val", "test"]


def inspect_dataset(task, split):
    json_path = (
        DATASET / task / split / "annotations" / f"{split}.json"
    )

    with open(json_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    print("\n" + "=" * 55)
    print(f"{task.upper()} - {split.upper()}")
    print("=" * 55)

    # Display category IDs and names
    print("\nCATEGORIES:")
    for category in data["categories"]:
        print(
            f"ID: {category['id']} | "
            f"Name: {category['name']}"
        )

    # Count annotations per category
    category_counts = Counter(
        annotation["category_id"]
        for annotation in data["annotations"]
    )

    print("\nANNOTATION COUNTS:")
    for category in data["categories"]:
        category_id = category["id"]
        count = category_counts.get(category_id, 0)

        print(
            f"{category['name']}: {count}"
        )

    # Inspect segmentation format
    print("\nSEGMENTATION FORMAT:")

    segmentation_types = Counter(
        type(annotation.get("segmentation")).__name__
        for annotation in data["annotations"]
    )
    print("Segmentation types:", segmentation_types)

    sample = data["annotations"][0]

    print("\nSAMPLE ANNOTATION:")
    print("Category ID:", sample["category_id"])
    print("Segmentation:", sample["segmentation"])
    print("Bounding box:", sample.get("bbox"))

    print("\nSAMPLE IMAGE:")
    image = data["images"][0]
    print("Filename:", image["file_name"])
    print("Width:", image["width"])
    print("Height:", image["height"])


if __name__ == "__main__":
    for task in TASKS:
        for split in SPLITS:
            inspect_dataset(task, split)
