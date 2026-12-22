"""Grad-CAM (Gradient-weighted Class Activation Mapping) for model explainability."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    """Compute Grad-CAM heatmaps for any CNN or transfer-learning model."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handles: list[Any] = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        def forward_hook(_module: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
            self.activations = out.detach()

        def backward_hook(
            _module: nn.Module,
            _grad_in: tuple[torch.Tensor | None, ...],
            grad_out: tuple[torch.Tensor | None, ...],
        ) -> None:
            if grad_out and grad_out[0] is not None:
                self.gradients = grad_out[0].detach()

        self._handles.append(self.target_layer.register_forward_hook(forward_hook))
        self._handles.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self) -> None:
        """Detach registered forward/backward hooks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_idx: int | None = None,
    ) -> tuple[np.ndarray, int, torch.Tensor]:
        """Generate a normalized [0, 1] Grad-CAM heatmap and softmax probabilities.

        Args:
            input_tensor: Preprocessed image tensor of shape (1, C, H, W).
            class_idx: Target class index; defaults to argmax predicted class.

        Returns:
            heatmap: 2D numpy float32 array in [0, 1] matching input spatial size.
            target_idx: Class index used for Grad-CAM.
            probs: 1D softmax probability tensor of shape (num_classes,).
        """
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        # Ensure gradients flow cleanly even if caller is outside grad mode
        with torch.enable_grad():
            x = input_tensor.clone().detach().requires_grad_(True)
            logits = self.model(x)
            probs = F.softmax(logits, dim=1).squeeze(0).detach()

            if class_idx is None:
                class_idx = int(torch.argmax(probs).item())

            score = logits[0, class_idx]
            score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        # Global average pooling of gradients across spatial dimensions
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=(input_tensor.shape[2], input_tensor.shape[3]),
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam.squeeze().cpu().numpy().astype(np.float32)

        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)

        return cam_np, class_idx, probs


def overlay_heatmap(
    original_image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_JET,
) -> tuple[Image.Image, Image.Image]:
    """Create both a colorized heatmap image and an overlay blended with the leaf image."""
    orig_rgb = np.array(original_image.convert("RGB"))
    h, w = orig_rgb.shape[:2]

    heatmap_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)
    heatmap_uint8 = np.uint8(255 * np.clip(heatmap_resized, 0.0, 1.0))

    colored_bgr = cv2.applyColorMap(heatmap_uint8, colormap)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

    blended = (1.0 - alpha) * orig_rgb.astype(np.float32) + alpha * colored_rgb.astype(np.float32)
    blended_uint8 = np.uint8(np.clip(blended, 0, 255))

    return Image.fromarray(colored_rgb), Image.fromarray(blended_uint8)
