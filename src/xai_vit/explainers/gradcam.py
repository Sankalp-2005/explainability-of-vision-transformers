"""Grad-CAM with the specified ViT token-to-grid adaptation."""

from __future__ import annotations

import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torch import nn

from xai_vit.explainers.base import Explainer, validate_attribution_map


def vit_reshape(tensor: torch.Tensor) -> torch.Tensor:
    """Convert ViT tokens `(B, 197, 768)` to Grad-CAM feature maps `(B, 768, 14, 14)`."""

    if tensor.ndim != 3 or tensor.shape[1:] != (197, 768):
        raise ValueError(f"Expected ViT activations (B, 197, 768), got {tuple(tensor.shape)}")
    tokens = tensor[:, 1:, :].reshape(tensor.size(0), 14, 14, tensor.size(2))
    return tokens.permute(0, 3, 1, 2)


def _target_layer(model: nn.Module, target_layer: str) -> nn.Module:
    if target_layer != "blocks[-1].norm1":
        raise ValueError(
            "The frozen protocol supports only Grad-CAM target layer 'blocks[-1].norm1', "
            f"got {target_layer!r}"
        )
    try:
        return model.blocks[-1].norm1
    except (AttributeError, IndexError, TypeError) as exc:
        raise ValueError("Grad-CAM requires a ViT with blocks[-1].norm1") from exc


class GradCamExplainer(Explainer):
    """The specified un-smoothed Grad-CAM adaptation for ViT-B/16."""

    name = "gradcam"
    family = "gradient"
    class_specific = True

    def __init__(self, model: nn.Module, target_layer: str = "blocks[-1].norm1") -> None:
        self.model = model
        self.target_layer = target_layer
        self.cam = GradCAM(
            model=model,
            target_layers=[_target_layer(model, target_layer)],
            reshape_transform=vit_reshape,
        )

    def close(self) -> None:
        """Release forward/backward hooks installed by pytorch-grad-cam."""

        self.cam.activations_and_grads.release()

    def explain(self, x: torch.Tensor, target: int, x_raw: np.ndarray | None = None) -> np.ndarray:
        """Explain the target's pre-softmax logit as a `(224, 224)` Grad-CAM map."""

        del x_raw
        if tuple(x.shape) != (1, 3, 224, 224):
            raise ValueError(
                f"Grad-CAM expects x with shape (1, 3, 224, 224), got {tuple(x.shape)}"
            )
        output = self.cam(
            input_tensor=x,
            targets=[ClassifierOutputTarget(int(target))],
            aug_smooth=False,
            eigen_smooth=False,
        )
        return validate_attribution_map(output[0].astype(np.float32, copy=False))
