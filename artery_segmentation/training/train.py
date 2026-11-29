
import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from artery_segmentation.data.arcade_dataset import ARCADEDataset
from artery_segmentation.models.unet import UNet
from artery_segmentation.training.losses import SegmentationLoss
from artery_segmentation.training.metrics import calculate_segmentation_metrics


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0

    for batch_index, batch in enumerate(loader):
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        optimizer.zero_grad()

        predictions = model(images)
        loss = criterion(predictions, masks)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if (batch_index + 1) % 2 == 0:
            print(
                f"  Batch {batch_index + 1}/{len(loader)}"
                f" | Loss: {loss.item():.4f}"
            )

    return total_loss / len(loader)


def validate(model, loader, criterion, device, num_classes):
    model.eval()

    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)

            predictions = model(images)

            loss = criterion(predictions, masks)
            total_loss += loss.item()

            metrics = calculate_segmentation_metrics(
                predictions,
                masks,
                num_classes
            )

            total_dice += metrics["dice"]
            total_iou += metrics["iou"]

    batches = len(loader)

    return {
        "loss": total_loss / batches,
        "dice": total_dice / batches,
        "iou": total_iou / batches
    }


def train_model(task, epochs, batch_size, max_samples, base_channels):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    num_classes = 26 if task == "syntax" else 2

    print("\n" + "=" * 55)
    print(f"TRAINING TASK: {task.upper()}")
    print(f"Device: {device}")
    print(f"Number of classes: {num_classes}")
    print("=" * 55)

    dataset_root = ROOT / "dataset" / "arcade"

    train_dataset = ARCADEDataset(
        root_dir=dataset_root,
        task=task,
        split="train",
        image_size=(256, 256)
    )

    val_dataset = ARCADEDataset(
        root_dir=dataset_root,
        task=task,
        split="val",
        image_size=(256, 256)
    )

    if max_samples > 0:
        train_count = min(max_samples, len(train_dataset))
        val_count = min(max(1, max_samples // 4), len(val_dataset))

        train_dataset = Subset(
            train_dataset,
            range(train_count)
        )

        val_dataset = Subset(
            val_dataset,
            range(val_count)
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    model = UNet(
        in_channels=1,
        num_classes=num_classes,
        base_channels=base_channels
    ).to(device)

    if task == "stenosis":
        class_weights = [1.0, 10.0]
    elif task == "syntax":
        class_weights = [
            0.25,
            0.5,
            0.5,
            0.5,
            0.5,
            0.5,
            0.5,
            0.5,
            0.5,
            0.5,
            0.8124,
            1.8393,
            8.6134,
            0.5,
            0.7343,
            0.5,
            0.5,
            0.5841,
            0.9128,
            1.0980,
            0.5049,
            1.2740,
            1.1241,
            1.4859,
            0.7079,
            0.7277
        ]

    else:
        raise ValueError(f"Unsupported task: {task}")

    criterion = SegmentationLoss(class_weights=class_weights).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.0001
    )

    checkpoint_dir = ROOT / "outputs" / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    checkpoint_path = checkpoint_dir / f"{task}_best.pth"

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        validation_results = validate(
            model,
            val_loader,
            criterion,
            device,
            num_classes
        )

        val_loss = validation_results["loss"]

        print(f"\nTraining Loss:   {train_loss:.4f}")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Mean Dice Score: {validation_results['dice']:.4f}")
        print(f"Mean IoU Score:  {validation_results['iou']:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save(
                {
                    "task": task,
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "validation_loss": val_loss,
                    "validation_dice": validation_results["dice"],
                    "validation_iou": validation_results["iou"],
                    "num_classes": num_classes,
                    "base_channels": base_channels
                },
                checkpoint_path
            )

            print(f"\nBest model saved: {checkpoint_path}")

    print("\nTraining completed.")
    print(f"Best validation loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train U-Net on the ARCADE dataset"
    )

    parser.add_argument(
        "--task",
        choices=["syntax", "stenosis"],
        default="stenosis"
    )

    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--base-channels", type=int, default=16)

    args = parser.parse_args()

    train_model(
        task=args.task,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_samples=args.max_samples,
        base_channels=args.base_channels
    )
