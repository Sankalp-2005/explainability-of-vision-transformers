"""P2 Chefer LRP transfer and output-contract tests without downloaded weights."""

from __future__ import annotations

import numpy as np
import torch

from xai_vit.config import ModelConfig
from xai_vit.explainers.lrp import LRPExplainer
from xai_vit.model import load_model


def test_chefer_model_matches_timm_after_random_weight_transfer() -> None:
    timm_model, lrp_model, _ = load_model(ModelConfig(pretrained=False, device="cpu"))
    x = torch.randn(1, 3, 224, 224)

    # The vendored model registers relevance hooks during its forward pass, so
    # this comparison deliberately keeps grad mode enabled.
    timm_logits = timm_model(x)
    lrp_logits = lrp_model(x)

    assert float((timm_logits - lrp_logits).abs().max().detach()) < 1e-3
    assert torch.equal(timm_logits.argmax(dim=1), lrp_logits.argmax(dim=1))


def test_lrp_returns_valid_non_negative_map() -> None:
    _, lrp_model, _ = load_model(ModelConfig(pretrained=False, device="cpu"))
    explainer = LRPExplainer(lrp_model)
    x = torch.randn(1, 3, 224, 224)
    target = int(lrp_model(x).argmax(dim=1).item())

    attribution = explainer.explain(x, target)

    assert attribution.shape == (224, 224)
    assert attribution.dtype == np.float32
    assert np.isfinite(attribution).all()
    assert not np.all(attribution == attribution.flat[0])
    assert np.all(attribution >= 0)

