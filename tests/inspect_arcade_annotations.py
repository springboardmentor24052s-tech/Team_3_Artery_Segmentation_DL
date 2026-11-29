
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ANNOTATION_FILES = {
    "Syntax Train": PROJECT_ROOT / "dataset/arcade/syntax/train/annotations/train.json",
    "Syntax Validation": PROJECT_ROOT / "dataset/arcade/syntax/val/annotations/val.json",
    "Syntax Test": PROJECT_ROOT / "dataset/arcade/syntax/test/annotations/test.json",
    "Stenosis Train": PROJECT_ROOT / "dataset/arcade/stenosis/train/annotations/train.json",
    "Stenosis Validation": PROJECT_ROOT / "dataset/arcade/stenosis/val/annotations/val.json",
    "Stenosis Test": PROJECT_ROOT / "dataset/arcade/stenosis/test/annotations/test.json",
}


def inspect_annotation(name, file_path):

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    if not file_path.exists():
        print("Annotation file not found:", file_path)
        return

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        print("Top-level keys:", list(data.keys()))

        for key, value in data.items():

            if isinstance(value, list):
                print(f"{key}: {len(value)} records")

                if value:
                    print(f"First {key[:-1] if key.endswith('s') else key}:")
                    print(json.dumps(value[0], indent=2)[:2000])

            elif isinstance(value, dict):
                print(f"{key}: dictionary")
                print("Nested keys:", list(value.keys()))

            else:
                print(f"{key}: {value}")

    except Exception as error:
        print("Error reading JSON:", error)


if __name__ == "__main__":

    for name, path in ANNOTATION_FILES.items():
        inspect_annotation(name, path)
