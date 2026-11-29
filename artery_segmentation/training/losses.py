
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, predictions, targets):
        probabilities = F.softmax(predictions, dim=1)

        num_classes = predictions.shape[1]

        targets_one_hot = F.one_hot(
            targets.long(),
            num_classes=num_classes
        )

        targets_one_hot = targets_one_hot.permute(
            0, 3, 1, 2
        ).float()

        # Ignore background and calculate foreground Dice
        probabilities = probabilities[:, 1:, :, :]
        targets_one_hot = targets_one_hot[:, 1:, :, :]

        intersection = torch.sum(
            probabilities * targets_one_hot,
            dim=(0, 2, 3)
        )

        denominator = torch.sum(
            probabilities + targets_one_hot,
            dim=(0, 2, 3)
        )

        dice_score = (
            2.0 * intersection + self.smooth
        ) / (
            denominator + self.smooth
        )

        return 1.0 - dice_score.mean()


class SegmentationLoss(nn.Module):
    def __init__(
        self,
        ce_weight=1.0,
        dice_weight=2.0,
        class_weights=None
    ):
        super().__init__()

        self.dice_loss = DiceLoss()

        if class_weights is not None:
            class_weights = torch.tensor(
                class_weights,
                dtype=torch.float32
            )

        self.register_buffer("class_weights", class_weights)

        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def forward(self, predictions, targets):
        ce = F.cross_entropy(
            predictions,
            targets.long(),
            weight=self.class_weights
        )

        dice = self.dice_loss(predictions, targets)

        return (
            self.ce_weight * ce
            + self.dice_weight * dice
        )
