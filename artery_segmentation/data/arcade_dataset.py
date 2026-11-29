
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class ARCADEDataset(Dataset):

    def __init__(
        self,
        root_dir,
        task="stenosis",
        split="train",
        image_size=(256, 256)
    ):

        self.root_dir = Path(root_dir)
        self.task = task.lower()
        self.split = split.lower()
        self.image_size = image_size

        if self.task not in ("syntax", "stenosis"):
            raise ValueError(
                "Task must be 'syntax' or 'stenosis'"
            )

        if self.split not in ("train", "val", "test"):
            raise ValueError(
                "Split must be 'train', 'val', or 'test'"
            )

        self.image_dir = (
            self.root_dir / self.task / self.split / "images"
        )

        # Project root is two levels above dataset/arcade.
        project_root = self.root_dir.parents[1]

        self.mask_dir = (
            project_root / "outputs" / "masks" / "arcade"
            / self.task / self.split
        )

        if not self.image_dir.exists():
            raise FileNotFoundError(
                f"Image directory not found: {self.image_dir}"
            )

        if not self.mask_dir.exists():
            raise FileNotFoundError(
                f"Mask directory not found: {self.mask_dir}"
            )

        self.image_files = sorted(
            self.image_dir.glob("*.png")
        )

        if not self.image_files:
            raise ValueError(
                f"No PNG images found in {self.image_dir}"
            )

        # Check that every image has a corresponding mask.
        self.samples = []

        for image_path in self.image_files:

            mask_path = self.mask_dir / image_path.name

            if not mask_path.exists():
                raise FileNotFoundError(
                    f"Mask missing for image: {image_path.name}"
                )

            self.samples.append((image_path, mask_path))

        print(f"\n{self.task.upper()} DATASET")
        print("Split:", self.split)
        print("Total image-mask pairs:", len(self.samples))
        print("Image size:", self.image_size)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, mask_path = self.samples[index]

        # Load original image as grayscale.
        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            raise ValueError(
                f"Unable to read image: {image_path}"
            )

        # Load generated segmentation mask.
        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_UNCHANGED
        )

        if mask is None:
            raise ValueError(
                f"Unable to read mask: {mask_path}"
            )

        if mask.ndim != 2:
            raise ValueError(
                f"Expected a single-channel mask: {mask_path}"
            )

        if image.shape != mask.shape:
            raise ValueError(
                f"Image-mask dimension mismatch: {image_path.name}"
            )

        # Resize image using linear interpolation.
        image = cv2.resize(
            image,
            self.image_size,
            interpolation=cv2.INTER_LINEAR
        )

        # Resize mask using nearest-neighbor interpolation.
        mask = cv2.resize(
            mask,
            self.image_size,
            interpolation=cv2.INTER_NEAREST
        )

        # Normalize image to the range [0, 1].
        image = image.astype(np.float32) / 255.0

        # Preserve class labels.
        mask = mask.astype(np.int64)

        if self.task == "syntax":

            if np.any(mask < 0) or np.any(mask > 25):
                raise ValueError(
                    f"Invalid Syntax labels in {mask_path.name}"
                )

        else:

            unique_values = np.unique(mask)

            if not np.all(np.isin(unique_values, [0, 1])):
                raise ValueError(
                    f"Invalid Stenosis labels in {mask_path.name}: "
                    f"{unique_values}"
                )

        # Image tensor shape: [1, Height, Width].
        image = torch.from_numpy(
            np.ascontiguousarray(image)
        ).unsqueeze(0)

        # Mask tensor shape: [Height, Width].
        mask = torch.from_numpy(
            np.ascontiguousarray(mask)
        ).long()

        return {
            "image": image,
            "mask": mask,
            "filename": image_path.name
        }
