"""Training pipeline for Baseline CNN and Transfer Learning models with AMP support."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from utils.data_prep import create_dataloaders
from utils.models import build_model, save_checkpoint, unfreeze_backbone


def _run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = False,
) -> tuple[float, float]:
    """Run one training or validation epoch and return (avg_loss, accuracy)."""
    is_train = optimizer is not None
    model.train(mode=is_train)

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)

            if is_train and optimizer is not None:
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        batch_size = labels.size(0)
        running_loss += float(loss.item()) * batch_size
        preds = logits.argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += batch_size

    avg_loss = running_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy


def train_model(
    arch: str = "efficientnet_b0",
    manifest_path: str | Path = "data/splits_manifest.csv",
    output_dir: str | Path = "models",
    results_dir: str | Path = "results",
    epochs: int = 8,
    freeze_epochs: int = 2,
    batch_size: int = 32,
    image_size: int = 224,
    lr: float = 3e-4,
    head_lr: float = 1e-3,
    weight_decay: float = 1e-4,
    num_workers: int = 2,
) -> dict[str, Any]:
    """Train a model on PlantVillage and save the best checkpoint + training history."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    loaders, class_names, split_counts = create_dataloaders(
        manifest_path=manifest_path,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    is_transfer = arch.lower() != "baseline_cnn"
    effective_freeze = freeze_epochs if is_transfer else 0

    model = build_model(
        arch=arch,
        num_classes=len(class_names),
        pretrained=is_transfer,
        freeze_backbone=(effective_freeze > 0),
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    # Optimizer for initial stage
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(
        trainable_params,
        lr=(head_lr if effective_freeze > 0 else lr),
        weight_decay=weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=max(epochs - effective_freeze, 1), eta_min=1e-6)

    history: list[dict[str, float | int]] = []
    best_val_acc = -1.0
    best_ckpt_path = Path(output_dir) / f"{arch}_best.pt"
    start_time = time.perf_counter()

    print(
        f"[{arch}] Starting training on {device} (AMP={use_amp}) | "
        f"classes={len(class_names)} | train={split_counts['train']} | val={split_counts['val']}"
    )

    for epoch in range(1, epochs + 1):
        # Transition from frozen head warmup to full fine-tuning
        if is_transfer and effective_freeze > 0 and epoch == effective_freeze + 1:
            print(f"[{arch}] Epoch {epoch}: Unfreezing backbone for end-to-end fine-tuning (lr={lr})")
            unfreeze_backbone(model, arch=arch, unfreeze_all=True)
            optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            scheduler = CosineAnnealingLR(
                optimizer, T_max=max(epochs - effective_freeze, 1), eta_min=1e-6
            )

        t0 = time.perf_counter()
        train_loss, train_acc = _run_epoch(
            model, loaders["train"], criterion, device, optimizer=optimizer, scaler=scaler, use_amp=use_amp
        )
        val_loss, val_acc = _run_epoch(
            model, loaders["val"], criterion, device, optimizer=None, scaler=None, use_amp=use_amp
        )
        if epoch > effective_freeze:
            scheduler.step()

        epoch_sec = time.perf_counter() - t0
        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 5),
            "val_loss": round(val_loss, 5),
            "val_acc": round(val_acc, 5),
            "epoch_sec": round(epoch_sec, 2),
        }
        history.append(record)
        print(
            f"[{arch}] Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc*100:.2f}% | "
            f"val_loss={val_loss:.4f} val_acc={val_acc*100:.2f}% | {epoch_sec:.1f}s"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(
                path=best_ckpt_path,
                model=model,
                arch=arch,
                class_names=class_names,
                image_size=image_size,
                metrics={"best_val_acc": round(best_val_acc, 5), "best_epoch": epoch},
            )

    total_sec = time.perf_counter() - start_time
    out_results = Path(results_dir)
    out_results.mkdir(parents=True, exist_ok=True)
    summary = {
        "arch": arch,
        "device": str(device),
        "epochs": epochs,
        "best_val_acc": round(best_val_acc, 5),
        "total_train_sec": round(total_sec, 2),
        "checkpoint": str(best_ckpt_path),
        "history": history,
    }
    (out_results / f"history_{arch}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{arch}] Finished in {total_sec:.1f}s | Best val_acc={best_val_acc*100:.2f}% -> {best_ckpt_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train plant disease classification model.")
    parser.add_argument("--arch", default="efficientnet_b0", choices=["baseline_cnn", "efficientnet_b0", "resnet50", "vgg16"])
    parser.add_argument("--manifest", default="data/splits_manifest.csv")
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--freeze-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    train_model(
        arch=args.arch,
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        results_dir=args.results_dir,
        epochs=args.epochs,
        freeze_epochs=args.freeze_epochs,
        batch_size=args.batch_size,
        image_size=args.image_size,
        lr=args.lr,
        head_lr=args.head_lr,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
