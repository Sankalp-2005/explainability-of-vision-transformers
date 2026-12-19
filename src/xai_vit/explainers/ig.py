"""Integrated Gradients over a ViT's pre-softmax target logit."""

from __future__ import annotations

import numpy as np
import torch
from captum.attr import IntegratedGradients
from torch import nn

from xai_vit.explainers.base import Explainer, validate_attribution_map


class IntegratedGradientsExplainer(Explainer):
    """Signed channel-summed Integrated Gradients with a shared normalized baseline."""

    name = "ig"
    family = "gradient"
    class_specific = True

    def __init__(
        self,
        model: nn.Module,
        *,
        baseline_value: float,
        n_steps: int,
        method: str,
        internal_batch_size: int,
    ) -> None:
        if n_steps < 1 or internal_batch_size < 1:
            raise ValueError("Integrated Gradients steps and internal batch size must be positive")
        self.model = model
        self.baseline_value = float(baseline_value)
        self.n_steps = n_steps
        self.method = method
        self.internal_batch_size = internal_batch_size
        self.integrated_gradients = IntegratedGradients(model)
        self.last_convergence_delta: float | None = None

    def explain(self, x: torch.Tensor, target: int, x_raw: np.ndarray | None = None) -> np.ndarray:
        """Explain the target logit using the one protocol baseline in normalized space."""

        del x_raw
        if tuple(x.shape) != (1, 3, 224, 224):
            raise ValueError(
                f"Integrated Gradients expects x with shape (1, 3, 224, 224), got {tuple(x.shape)}"
            )
        baseline = torch.full_like(x, self.baseline_value)
        with torch.enable_grad():
            attributes, delta = self.integrated_gradients.attribute(
                x,
                baselines=baseline,
                target=int(target),
                n_steps=self.n_steps,
                method=self.method,
                internal_batch_size=self.internal_batch_size,
                return_convergence_delta=True,
            )
        self.last_convergence_delta = float(delta.detach().reshape(-1)[0].cpu().item())
        attribution = attributes.sum(dim=1)[0].detach().to(dtype=torch.float32, device="cpu")
        return validate_attribution_map(attribution.numpy())
