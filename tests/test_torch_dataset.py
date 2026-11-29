
import sys
from pathlib import Path

# Add the project root to Python's import path.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader

from artery_segmentation.data.arcade_dataset import ARCADEDataset


DATASET_ROOT = ROOT / "dataset" / "arcade"


def test_task(task):

    dataset = ARCADEDataset(
        root_dir=DATASET_ROOT,
        task=task,
        split="train",
        image_size=(256, 256)
    )

    print("\nDataset length:", len(dataset))

    sample = dataset[0]

    image = sample["image"]
    mask = sample["mask"]

    print("Filename:", sample["filename"])
    print("Image tensor shape:", image.shape)
    print("Mask tensor shape:", mask.shape)
    print("Image dtype:", image.dtype)
    print("Mask dtype:", mask.dtype)
    print("Image minimum:", image.min().item())
    print("Image maximum:", image.max().item())
    print("Mask labels:", torch.unique(mask).tolist())

    assert image.shape == (1, 256, 256)
    assert mask.shape == (256, 256)

    assert image.dtype == torch.float32
    assert mask.dtype == torch.int64

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        num_workers=0
    )

    batch = next(iter(loader))

    print("\nBATCH TEST")
    print("Batch image shape:", batch["image"].shape)
    print("Batch mask shape:", batch["mask"].shape)
    print("Batch filenames:", batch["filename"])

    assert batch["image"].shape == (2, 1, 256, 256)
    assert batch["mask"].shape == (2, 256, 256)

    print(f"\n{task.upper()} DATASET TEST PASSED")


if __name__ == "__main__":

    test_task("syntax")
    test_task("stenosis")

    print("\nALL DATASET LOADER TESTS PASSED")
