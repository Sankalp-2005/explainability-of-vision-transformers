"""P2 LIME and shared SLIC segmentation tests without external data or weights."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from xai_vit.explainers.lime_ import LimeExplainer
from xai_vit.explainers.superpixels import load_or_create_segments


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


def test_shared_slic_segments_are_cached(tmp_path: Path) -> None:
    raw = _raw_image()
    first = load_or_create_segments(
        raw,
        n_segments=10,
        compactness=10,
        sigma=1,
        cache_dir=tmp_path,
        image_id="record-1",
    )
    second = load_or_create_segments(
        raw * 0.0,
        n_segments=10,
        compactness=10,
        sigma=1,
        cache_dir=tmp_path,
        image_id="record-1",
    )

    assert first.dtype == np.int16
    assert first.shape == (224, 224)
    assert np.array_equal(first, second)
    assert (tmp_path / "record-1.npy").is_file()


def test_live_segmentation_retries_when_slic_merges_the_entire_image(tmp_path: Path) -> None:
    noise = np.random.default_rng(0).random((224, 224, 3), dtype=np.float32)
    settings = dict(n_segments=50, compactness=10, sigma=1)
    assert np.unique(load_or_create_segments(noise, **settings)).size == 1

    retried = load_or_create_segments(
        noise, **settings, retry_single_region=True, cache_dir=tmp_path, image_id="live-input"
    )
    assert np.unique(retried).size > 1
    cached = load_or_create_segments(noise, **settings, cache_dir=tmp_path, image_id="live-input")
    np.testing.assert_array_equal(cached, retried)


def test_lime_is_deterministic_and_returns_signed_map(tmp_path: Path) -> None:
    raw = _raw_image()
    model = _ColorScoreModel().eval()
    arguments = dict(
        model=model,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        baseline_value=0.0,
        n_segments=10,
        compactness=10,
        sigma=1,
        num_samples=50,
        batch_size=16,
        seed=42,
        segment_cache_dir=Path(tmp_path),
    )
    first = LimeExplainer(**arguments)
    first.set_image_context("record-1", 3)
    second = LimeExplainer(**arguments)
    second.set_image_context("record-1", 3)
    x = torch.from_numpy(raw).permute(2, 0, 1).unsqueeze(0).sub(0.5).div(0.5)

    first_map = first.explain(x, target=1, x_raw=raw)
    second_map = second.explain(x, target=1, x_raw=raw)

    assert first_map.shape == (224, 224)
    assert first_map.dtype == np.float32
    assert np.isfinite(first_map).all()
    assert not np.all(first_map == first_map.flat[0])
    assert np.array_equal(first_map, second_map)
    assert "segments" in first.stages()
