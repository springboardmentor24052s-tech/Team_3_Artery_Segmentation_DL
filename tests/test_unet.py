
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from artery_segmentation.models.unet import UNet


def test_unet(task, num_classes):

    print(f"\nTesting {task.upper()} U-Net")

    model = UNet(
        in_channels=1,
        num_classes=num_classes,
        base_channels=16
    )

    # Simulate a batch of two 256x256 grayscale images.
    sample_input = torch.randn(2, 1, 256, 256)

    model.eval()

    with torch.no_grad():
        output = model(sample_input)

    print("Input shape:", sample_input.shape)
    print("Output shape:", output.shape)
    print("Output classes:", num_classes)

    expected_shape = (2, num_classes, 256, 256)

    assert output.shape == expected_shape

    print(f"{task.upper()} U-Net TEST PASSED")


if __name__ == "__main__":

    test_unet("syntax", 26)

    test_unet("stenosis", 2)

    print("\nALL U-NET TESTS PASSED")
