"""P2 KernelSHAP contract and deterministic shared-superpixel tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from xai_vit.explainers.shap_ import KernelShapExplainer


class _ColorScoreModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        red_score = x[:, 0, :112, :112].mean(dim=(1, 2)) * 6.0
        return torch.stack((torch.zeros_like(red_score), red_score), dim=1)


def _raw_image() -> np.ndarray:
    image = np.full((224, 224, 3), 0.5, dtype=np.float32)
    image[:112, :112] = (1.0, 0.0, 0.0)
    image[:112, 112:] = (0.0, 1.0, 0.0)
    image[112:, :112] = (0.0, 0.0, 1.0)
    image[112:, 112:] = (1.0, 1.0, 0.0)
    return image


def _explainer(cache: Path) -> KernelShapExplainer:
    return KernelShapExplainer(
        _ColorScoreModel().eval(),
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        baseline_value=0.0,
        n_segments=10,
        compactness=10,
        sigma=1,
        nsamples=20,
        batch_size=16,
        seed=42,
        segment_cache_dir=cache,
    )


def test_kernelshap_is_deterministic_and_returns_signed_map(tmp_path: Path) -> None:
    raw = _raw_image()
    x = torch.from_numpy(raw).permute(2, 0, 1).unsqueeze(0).sub(0.5).div(0.5)
    first = _explainer(tmp_path)
    first.set_image_context("record-1", 3)
    second = _explainer(tmp_path)
    second.set_image_context("record-1", 3)

    first_map = first.explain(x, target=1, x_raw=raw)
    second_map = second.explain(x, target=1, x_raw=raw)

    assert first_map.shape == (224, 224)
    assert first_map.dtype == np.float32
    assert np.isfinite(first_map).all()
    assert not np.all(first_map == first_map.flat[0])
    assert np.array_equal(first_map, second_map)
    assert "segments" in first.stages()

