"""P2 random-reference reproducibility test."""

from __future__ import annotations

import numpy as np
import torch

from xai_vit.explainers.random_ref import RandomExplainer


def test_random_reference_is_seeded_per_image_index() -> None:
    first = RandomExplainer(seed=42)
    first.set_image_context("one", 4)
    second = RandomExplainer(seed=42)
    second.set_image_context("two", 4)
    third = RandomExplainer(seed=42)
    third.set_image_context("one", 5)
    x = torch.zeros((1, 3, 224, 224))

    first_map = first.explain(x, target=0)
    assert np.array_equal(first_map, second.explain(x, target=999))
    assert not np.array_equal(first_map, third.explain(x, target=0))
    assert first_map.shape == (224, 224)
    assert first_map.dtype == np.float32
