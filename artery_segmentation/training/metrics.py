
import torch


def calculate_segmentation_metrics(predictions, targets, num_classes):
    """
    Calculate foreground Dice Score and IoU.

    predictions: Model logits [B, C, H, W]
    targets: Ground-truth masks [B, H, W]
    """

    predicted_masks = torch.argmax(predictions, dim=1)

    predicted_masks = predicted_masks.reshape(-1)
    targets = targets.long().reshape(-1)

    dice_scores = []
    iou_scores = []

    class_metrics = {}

    # Exclude background class 0
    for class_id in range(1, num_classes):

        predicted_class = predicted_masks == class_id
        target_class = targets == class_id

        intersection = torch.logical_and(
            predicted_class, target_class
        ).sum().item()

        predicted_pixels = predicted_class.sum().item()
        target_pixels = target_class.sum().item()

        union = predicted_pixels + target_pixels - intersection

        # Ignore classes absent from both prediction and target
        if union == 0:
            continue

        dice = (
            2.0 * intersection
        ) / (
            predicted_pixels + target_pixels
        )

        iou = intersection / union

        dice_scores.append(dice)
        iou_scores.append(iou)

        class_metrics[class_id] = {
            "dice": dice,
            "iou": iou
        }

    mean_dice = (
        sum(dice_scores) / len(dice_scores)
        if dice_scores else 1.0
    )

    mean_iou = (
        sum(iou_scores) / len(iou_scores)
        if iou_scores else 1.0
    )

    return {
        "dice": mean_dice,
        "iou": mean_iou,
        "class_metrics": class_metrics
    }
