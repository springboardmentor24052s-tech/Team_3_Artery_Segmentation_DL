
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from artery_segmentation.training.metrics import calculate_segmentation_metrics


def test_perfect_prediction():
    print("\nTesting perfect prediction")

    targets = torch.tensor([
        [
            [0, 1, 1],
            [0, 2, 2],
            [0, 0, 0]
        ]
    ])

    # Create logits that perfectly predict the target
    predictions = torch.full(
        (1, 3, 3, 3), -10.0
    )

    for class_id in range(3):
        predictions[:, class_id][
            targets == class_id
        ] = 10.0

    results = calculate_segmentation_metrics(
        predictions, targets, num_classes=3
    )

    print("Dice Score:", results["dice"])
    print("IoU Score:", results["iou"])

    assert abs(results["dice"] - 1.0) < 1e-6
    assert abs(results["iou"] - 1.0) < 1e-6

    print("PERFECT PREDICTION TEST PASSED")


def test_incorrect_prediction():
    print("\nTesting incorrect prediction")

    targets = torch.tensor([
        [
            [0, 1],
            [1, 0]
        ]
    ])

    predictions = torch.zeros(1, 2, 2, 2)

    # Predict background for every pixel
    predictions[:, 0, :, :] = 10.0

    results = calculate_segmentation_metrics(
        predictions, targets, num_classes=2
    )

    print("Dice Score:", results["dice"])
    print("IoU Score:", results["iou"])

    assert results["dice"] == 0.0
    assert results["iou"] == 0.0

    print("INCORRECT PREDICTION TEST PASSED")


if __name__ == "__main__":
    test_perfect_prediction()
    test_incorrect_prediction()

    print("\nALL METRICS TESTS PASSED")
