
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset" / "arcade"

TASKS = ["syntax", "stenosis"]
SPLITS = ["train", "val", "test"]


def check_matching(task, split):

    folder = DATASET / task / split

    image_dir = folder / "images"
    json_path = folder / "annotations" / f"{split}.json"

    with open(json_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    actual_images = {
        path.name for path in image_dir.glob("*.png")
    }

    annotated_images = {
        item["file_name"] for item in data["images"]
    }

    missing = annotated_images - actual_images
    unannotated = actual_images - annotated_images

    print(f"\n{task.upper()} - {split.upper()}")
    print("JSON image records:", len(data["images"]))
    print("PNG image files:", len(actual_images))
    print("Missing image files:", len(missing))
    print("Images absent from JSON:", len(unannotated))
    print("Annotations:", len(data["annotations"]))
    print("Categories:", len(data["categories"]))

    if missing:
        print("Missing examples:", list(missing)[:5])

    if unannotated:
        print("Unannotated examples:", list(unannotated)[:5])


if __name__ == "__main__":

    for task in TASKS:
        for split in SPLITS:
            check_matching(task, split)
