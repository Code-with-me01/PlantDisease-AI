"""Model architectures (Baseline CNN + Transfer Learning) and checkpoint utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torchvision import models

SUPPORTED_ARCHS = ("baseline_cnn", "efficientnet_b0", "resnet50", "vgg16")


class BaselineCNN(nn.Module):
    """Lightweight 4-block convolutional neural network for leaf disease classification."""

    def __init__(self, num_classes: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 224 -> 112
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 2: 112 -> 56
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 3: 56 -> 28
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 4: 28 -> 14
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_model(
    arch: str,
    num_classes: int,
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> nn.Module:
    """Instantiate a baseline CNN or transfer-learning backbone with a custom classifier head."""
    arch_key = arch.lower()
    if arch_key not in SUPPORTED_ARCHS:
        raise ValueError(f"Unsupported architecture '{arch}'. Choose from {SUPPORTED_ARCHS}.")

    if arch_key == "baseline_cnn":
        return BaselineCNN(num_classes=num_classes)

    if arch_key == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        if freeze_backbone:
            for param in model.features.parameters():
                param.requires_grad = False
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(in_features, num_classes),
        )
        return model

    if arch_key == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )
        return model

    # vgg16
    weights = models.VGG16_Weights.DEFAULT if pretrained else None
    model = models.vgg16(weights=weights)
    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False
    in_features = model.classifier[6].in_features
    model.classifier[6] = nn.Linear(in_features, num_classes)
    return model


def unfreeze_backbone(model: nn.Module, arch: str, unfreeze_all: bool = True) -> None:
    """Unfreeze backbone layers for end-to-end fine-tuning."""
    if unfreeze_all:
        for param in model.parameters():
            param.requires_grad = True
        return

    # Partial unfreeze: last stage only
    arch_key = arch.lower()
    if arch_key == "resnet50":
        for param in model.layer4.parameters():
            param.requires_grad = True
    elif arch_key == "efficientnet_b0":
        for param in model.features[-3:].parameters():
            param.requires_grad = True
    elif arch_key == "vgg16":
        for param in model.features[-6:].parameters():
            param.requires_grad = True


def get_target_layer(model: nn.Module, arch: str) -> nn.Module:
    """Return the final convolutional module to hook for Grad-CAM."""
    arch_key = arch.lower()
    if arch_key == "baseline_cnn":
        # Last Conv2d in features
        return model.features[12]
    if arch_key == "efficientnet_b0":
        return model.features[-1]
    if arch_key == "resnet50":
        return model.layer4[-1]
    if arch_key == "vgg16":
        return model.features[-3]
    raise ValueError(f"No Grad-CAM target layer configured for '{arch}'.")


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    arch: str,
    class_names: list[str],
    image_size: int = 224,
    metrics: dict[str, Any] | None = None,
) -> Path:
    """Save trained model weights and inference metadata separately from training scripts."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": arch,
        "num_classes": len(class_names),
        "class_names": class_names,
        "image_size": image_size,
        "metrics": metrics or {},
        "state_dict": model.state_dict(),
    }
    torch.save(payload, out_path)

    # Also write lightweight JSON sidecar for easy inspection
    sidecar = out_path.with_suffix(".json")
    sidecar.write_text(
        json.dumps(
            {
                "arch": arch,
                "num_classes": len(class_names),
                "class_names": class_names,
                "image_size": image_size,
                "metrics": metrics or {},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out_path


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a saved checkpoint and reconstruct the matching model in eval mode."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    arch = ckpt["arch"]
    class_names = ckpt["class_names"]
    model = build_model(arch=arch, num_classes=len(class_names), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt
