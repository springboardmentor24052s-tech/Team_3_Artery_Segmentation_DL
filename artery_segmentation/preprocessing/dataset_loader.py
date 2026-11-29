
import os
import cv2
import numpy as np
import nrrd

from pathlib import Path
from PIL import Image


class ArteryDatasetLoader:

    def __init__(self, image_dir, mask_dir):

        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)

        self.supported_formats = (
            ".png", ".jpg", ".jpeg",
            ".tif", ".tiff", ".bmp", ".nrrd"
        )

    def get_files(self, directory):

        if not directory.exists():
            raise FileNotFoundError(
                f"Directory not found: {directory}"
            )

        return sorted([
            file for file in directory.iterdir()
            if file.is_file()
            and file.suffix.lower() in self.supported_formats
        ])

    def load_image(self, file_path):

        if file_path.suffix.lower() == ".nrrd":
            image, _ = nrrd.read(str(file_path))
            return image

        image = cv2.imread(
            str(file_path),
            cv2.IMREAD_UNCHANGED
        )

        if image is None:
            raise ValueError(
                f"Unable to load image: {file_path}"
            )

        return image

    def load_dataset(self):

        image_files = self.get_files(self.image_dir)
        mask_files = self.get_files(self.mask_dir)

        masks_by_name = {
            file.stem: file for file in mask_files
        }

        dataset = []

        for image_file in image_files:

            mask_file = masks_by_name.get(image_file.stem)

            if mask_file is None:
                print(
                    f"Warning: No mask found for "
                    f"{image_file.name}"
                )
                continue

            image = self.load_image(image_file)
            mask = self.load_image(mask_file)

            if image.shape[:2] != mask.shape[:2]:
                print(
                    f"Warning: Dimension mismatch: "
                    f"{image_file.name}"
                )
                continue

            dataset.append({
                "image": image,
                "mask": mask,
                "filename": image_file.name
            })

        return dataset

    def get_dataset_info(self, dataset):

        print("\nDATASET INFORMATION")
        print("-------------------")

        print("Total valid image-mask pairs:", len(dataset))

        if not dataset:
            print("No valid pairs found.")
            return

        print("Sample filename:", dataset[0]["filename"])
        print("Image shape:", dataset[0]["image"].shape)
        print("Mask shape:", dataset[0]["mask"].shape)
        print("Image dtype:", dataset[0]["image"].dtype)
        print("Mask dtype:", dataset[0]["mask"].dtype)
