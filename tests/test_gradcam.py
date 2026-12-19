"""P2 Grad-CAM contract tests with random ViT weights."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from xai_vit.config import ModelConfig
from xai_vit.explainers.gradcam import GradCamExplainer, vit_reshape
from xai_vit.model import load_backbone


def test_vit_reshape_maps_tokens_to_14_by_14_grid() -> None:
    tokens = torch.randn(2, 197, 768)

    output = vit_reshape(tokens)

    assert tuple(output.shape) == (2, 768, 14, 14)
    with pytest.raises(ValueError, match="Expected ViT activations"):
        vit_reshape(torch.randn(1, 196, 768))


def test_gradcam_returns_valid_map() -> None:
    model, _, device = load_backbone(ModelConfig(pretrained=False, device="cpu"))
    explainer = GradCamExplainer(model)

    attribution = explainer.explain(torch.randn(1, 3, 224, 224, device=device), target=0)

    assert attribution.shape == (224, 224)
    assert attribution.dtype == np.float32
    assert np.isfinite(attribution).all()
    assert not np.all(attribution == attribution.flat[0])
    explainer.close()

