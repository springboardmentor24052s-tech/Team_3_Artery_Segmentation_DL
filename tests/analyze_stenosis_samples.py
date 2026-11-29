
import sys
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]

mask_dir = (
    PROJECT_ROOT / "outputs" / "masks" /
    "arcade" / "stenosis" / "train"
)

mask_files = sorted(mask_dir.glob("*.png"))

positive_images = 0
empty_images = 0
pixel_counts = []

for mask_path in mask_files:
    mask = np.array(Image.open(mask_path))

    stenosis_pixels = int(np.sum(mask == 1))
    pixel_counts.append(stenosis_pixels)

    if stenosis_pixels > 0:
        positive_images += 1
    else:
        empty_images += 1

print("\n========== STENOSIS SAMPLE ANALYSIS ==========")
print("Total training masks:", len(mask_files))
print("Images containing stenosis:", positive_images)
print("Images without stenosis:", empty_images)

if pixel_counts:
    print("Average stenosis pixels per image:",
          round(np.mean(pixel_counts), 2))
    print("Maximum stenosis pixels in one image:",
          max(pixel_counts))
    print("Minimum stenosis pixels in one image:",
          min(pixel_counts))

    print("\nStenosis pixel distribution:")
    print("0 pixels:", sum(x == 0 for x in pixel_counts))
    print("1-100 pixels:", sum(1 <= x <= 100 for x in pixel_counts))
    print("101-1000 pixels:", sum(101 <= x <= 1000 for x in pixel_counts))
    print("More than 1000 pixels:", sum(x > 1000 for x in pixel_counts))
