"""Chefer et al. transformer-attribution LRP for ViT-B/16."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

from xai_vit.explainers.base import Explainer, validate_attribution_map
from xai_vit.vendor.chefer.ViT_explanation_generator import LRP


class LRPExplainer(Explainer):
    """Non-negative Chefer transformer attribution with explicit target index."""

    name = "lrp"
    family = "gradient"
    class_specific = True

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.generator = LRP(model)

    def explain(self, x: torch.Tensor, target: int, x_raw: np.ndarray | None = None) -> np.ndarray:
        """Generate `(224, 224)` transformer attribution from a single normalized image."""

        del x_raw
        if tuple(x.shape) != (1, 3, 224, 224):
            raise ValueError(f"LRP expects x with shape (1, 3, 224, 224), got {tuple(x.shape)}")
        with torch.enable_grad():
            relevance = self.generator.generate_LRP(
                x, index=int(target), method="transformer_attribution", start_layer=0
            )
        if tuple(relevance.shape) != (1, 196):
            raise ValueError(f"Expected Chefer relevance (1, 196), got {tuple(relevance.shape)}")
        map_14 = relevance.reshape(1, 1, 14, 14)
        attribution = functional.interpolate(
            map_14, size=(224, 224), mode="bilinear", align_corners=False
        )[0, 0]
        output = validate_attribution_map(
            attribution.detach().to(dtype=torch.float32, device="cpu").numpy()
        )
        if np.any(output < 0):
            raise ValueError("Chefer transformer attribution must be non-negative")
        return output
