
import json
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ANNOTATION_DIRS = [
    PROJECT_ROOT / "dataset/arcade/stenosis/train/annotations",
    PROJECT_ROOT / "dataset/arcade/stenosis/val/annotations",
    PROJECT_ROOT / "dataset/arcade/stenosis/test/annotations",
]


def audit_json(json_path):

    print("\nJSON FILE:", json_path.name)
    print("-" * 65)

    with open(json_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    images = data.get("images", [])
    annotations = data.get("annotations", [])
    categories = data.get("categories", [])

    print("Images:", len(images))
    print("Annotations:", len(annotations))

    # Display category definitions
    print("\nCATEGORY DEFINITIONS")

    category_names = {}

    for category in categories:
        category_id = category["id"]
        category_name = category.get("name", "Unknown")

        category_names[category_id] = category_name

        print(
            f"ID: {category_id} | "
            f"Name: {category_name}"
        )

    # Count annotations by category
    category_counts = Counter(
        annotation["category_id"]
        for annotation in annotations
    )

    print("\nANNOTATION COUNTS")

    for category_id, category_name in category_names.items():
        print(
            f"{category_id} - {category_name}: "
            f"{category_counts.get(category_id, 0)}"
        )

    # Inspect category 26
    print("\nCATEGORY 26 ANNOTATION DETAILS")

    stenosis_annotations = [
        annotation
        for annotation in annotations
        if annotation["category_id"] == 26
    ]

    print(
        "Total category 26 annotations:",
        len(stenosis_annotations)
    )

    image_lookup = {
        image["id"]: image
        for image in images
    }

    for annotation in stenosis_annotations[:5]:

        image_info = image_lookup.get(
            annotation["image_id"], {}
        )

        print("\nAnnotation ID:", annotation["id"])
        print("Image:", image_info.get("file_name"))
        print("Image dimensions:",
              image_info.get("width"),
              "x",
              image_info.get("height"))
        print("Bounding box:", annotation.get("bbox"))
        print("Area:", annotation.get("area"))
        print("Segmentation type:",
              type(annotation.get("segmentation")).__name__)

        segmentation = annotation.get("segmentation", [])

        if isinstance(segmentation, list):
            print(
                "Number of polygon segments:",
                len(segmentation)
            )

            if segmentation:
                print(
                    "First polygon coordinate count:",
                    len(segmentation[0])
                    if isinstance(segmentation[0], list)
                    else "RLE or unexpected format"
                )

    # Check polygon coordinates against image dimensions
    invalid_polygons = 0
    total_polygons = 0

    for annotation in stenosis_annotations:

        image_info = image_lookup.get(
            annotation["image_id"], {}
        )

        width = image_info.get("width")
        height = image_info.get("height")

        segmentation = annotation.get("segmentation", [])

        if not isinstance(segmentation, list):
            continue

        for polygon in segmentation:

            if not isinstance(polygon, list) or len(polygon) < 6:
                continue

            total_polygons += 1

            x_coordinates = polygon[0::2]
            y_coordinates = polygon[1::2]

            if (
                any(x < 0 or x > width for x in x_coordinates)
                or any(y < 0 or y > height for y in y_coordinates)
            ):
                invalid_polygons += 1

    print("\nPOLYGON COORDINATE CHECK")
    print("Total polygons:", total_polygons)
    print("Polygons outside image bounds:", invalid_polygons)


def main():

    print("=" * 65)
    print("ARCADE STENOSIS ANNOTATION AUDIT")
    print("=" * 65)

    for directory in ANNOTATION_DIRS:

        print("\nDATASET DIRECTORY:", directory)

        if not directory.exists():
            print("Directory not found.")
            continue

        json_files = list(directory.glob("*.json"))

        if not json_files:
            print("No JSON files found.")
            continue

        for json_path in json_files:
            audit_json(json_path)

    print("\nANNOTATION AUDIT COMPLETED")


if __name__ == "__main__":
    main()
