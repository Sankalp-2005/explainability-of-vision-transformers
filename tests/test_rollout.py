"""P2 Attention Rollout contract and hook tests with random ViT weights."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from xai_vit.config import ModelConfig
from xai_vit.explainers.rollout import RolloutExplainer
from xai_vit.model import load_backbone


@pytest.fixture(scope="module")
def rollout_backbone() -> tuple[torch.nn.Module, torch.device]:
    model, _, device = load_backbone(ModelConfig(pretrained=False, device="cpu"))
    return model, device


def test_rollout_returns_valid_map_and_captures_post_softmax_attention(
    rollout_backbone: tuple[torch.nn.Module, torch.device],
) -> None:
    model, device = rollout_backbone
    explainer = RolloutExplainer(model)
    x = torch.randn(1, 3, 224, 224, device=device)

    attribution = explainer.explain(x, target=0)

    assert attribution.shape == (224, 224)
    assert attribution.dtype == np.float32
    assert np.isfinite(attribution).all()
    assert not np.all(attribution == attribution.flat[0])
    assert len(explainer.captured_attentions) == 12
    for attention in explainer.captured_attentions:
        assert tuple(attention.shape) == (1, 12, 197, 197)
        assert torch.allclose(
            attention.sum(dim=-1), torch.ones_like(attention.sum(dim=-1)), atol=1e-4, rtol=0.0
        )
    assert tuple(explainer.stages()) == ("L1", "L4", "L8", "L12", "final")
    explainer.close()
