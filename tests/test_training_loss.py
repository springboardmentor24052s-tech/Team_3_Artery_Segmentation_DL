
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from artery_segmentation.training.losses import SegmentationLoss


def test_loss(task, num_classes):

    print(f"\nTesting {task.upper()} loss")

    # Simulated model output.
    predictions = torch.randn(
        2, num_classes, 256, 256,
        requires_grad=True
    )

    # Simulated segmentation labels.
    targets = torch.randint(
        0,
        num_classes,
        (2, 256, 256)
    )

    criterion = SegmentationLoss()

    loss = criterion(
        predictions,
        targets
    )

    print("Prediction shape:", predictions.shape)
    print("Target shape:", targets.shape)
    print("Loss value:", loss.item())

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.item() >= 0

    # Check that gradients can be calculated.
    loss.backward()

    assert predictions.grad is not None
    assert torch.isfinite(predictions.grad).all()

    print(f"{task.upper()} LOSS TEST PASSED")


if __name__ == "__main__":

    test_loss("syntax", 26)
    test_loss("stenosis", 2)

    print("\nALL LOSS FUNCTION TESTS PASSED")
