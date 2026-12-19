"""P2 Integrated Gradients contract and completeness tests."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from xai_vit.config import ModelConfig
from xai_vit.explainers.ig import IntegratedGradientsExplainer
from xai_vit.model import load_backbone


class _SpatialLinearLogit(nn.Module):
    """Small random-weight logit model with an analytically complete IG path."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(7)
        self.weight = nn.Parameter(torch.randn(1, 3, 224, 224))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        score = (x * self.weight).sum(dim=(1, 2, 3), keepdim=False)
        return torch.cat((score.unsqueeze(1), torch.zeros_like(score).unsqueeze(1)), dim=1)


def test_integrated_gradients_returns_valid_signed_vit_map() -> None:
    model, _, device = load_backbone(ModelConfig(pretrained=False, device="cpu"))
    explainer = IntegratedGradientsExplainer(
        model,
        baseline_value=0.0,
        n_steps=4,
        method="gausslegendre",
        internal_batch_size=4,
    )

    attribution = explainer.explain(torch.randn(1, 3, 224, 224, device=device), target=0)

    assert attribution.shape == (224, 224)
    assert attribution.dtype == np.float32
    assert np.isfinite(attribution).all()
    assert not np.all(attribution == attribution.flat[0])
    assert explainer.last_convergence_delta is not None


def test_integrated_gradients_completeness_at_100_steps() -> None:
    model = _SpatialLinearLogit().eval()
    baseline_value = 0.0
    x = torch.randn(1, 3, 224, 224)
    explainer = IntegratedGradientsExplainer(
        model,
        baseline_value=baseline_value,
        n_steps=100,
        method="gausslegendre",
        internal_batch_size=32,
    )

    attribution = explainer.explain(x, target=0)
    baseline = torch.full_like(x, baseline_value)
    output_difference = float((model(x)[0, 0] - model(baseline)[0, 0]).item())
    relative_error = abs(float(attribution.sum()) - output_difference) / abs(output_difference)

    assert abs(output_difference) > 1e-6
    assert relative_error < 0.05
    assert abs(explainer.last_convergence_delta or 0.0) < 0.05 * abs(output_difference)

