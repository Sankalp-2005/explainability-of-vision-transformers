"""P3 Quantus adapter tests against a direct ViT-patch masking reference."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from xai_vit.evaluate.insertion_deletion import auc, curves, sampled_curves, target_probabilities
from xai_vit.evaluate.reference import curves_reference
from xai_vit.explainers.random_ref import RandomExplainer
from xai_vit.explainers.rollout import RolloutExplainer


class _SpatialScoreModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        red = x[:, 0, :112, :112].mean(dim=(1, 2))
        green = x[:, 1, 112:, :112].mean(dim=(1, 2))
        blue = x[:, 2, :, 112:].mean(dim=(1, 2))
        return torch.stack((2.0 * red - green, 2.0 * green + blue, red - 2.0 * blue), dim=1)


class _ToyAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn_drop = nn.Identity()


class _ToyBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = _ToyAttention()


class _ToyRolloutModel(nn.Module):
    """Minimal 12-layer model exposing the exact attention-hook interface."""

    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(_ToyBlock() for _ in range(12))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        positions = torch.linspace(-2.0, 2.0, 197, device=x.device, dtype=x.dtype)
        attention = torch.softmax(
            positions.reshape(1, 1, 1, 197).expand(x.shape[0], 12, 197, 197), dim=-1
        )
        for block in self.blocks:
            block.attn.attn_drop(attention)
        score = x.mean(dim=(1, 2, 3))
        return torch.stack((score, -score, score * 0.5), dim=1)


def _rollout_maps(x_batch: np.ndarray) -> np.ndarray:
    explainer = RolloutExplainer(_ToyRolloutModel().eval())
    try:
        return np.stack(
            [
                explainer.explain(torch.from_numpy(image).unsqueeze(0), target=0)
                for image in x_batch
            ],
            axis=0,
        )
    finally:
        explainer.close()


def _random_maps(x_batch: np.ndarray) -> np.ndarray:
    explainer = RandomExplainer(seed=42)
    maps = []
    for index, image in enumerate(x_batch):
        explainer.set_image_context(f"image-{index}", index)
        maps.append(explainer.explain(torch.from_numpy(image).unsqueeze(0), target=0))
    return np.stack(maps, axis=0)


def _assert_quantus_matches_reference(
    model: nn.Module,
    x: np.ndarray,
    targets: np.ndarray,
    attributions: np.ndarray,
    p0: np.ndarray,
) -> None:
    deletion, insertion = curves(
        model,
        x,
        targets,
        attributions,
        p0,
        baseline=0.0,
        device=torch.device("cpu"),
        batch_size=5,
    )
    reference_deletion, reference_insertion = curves_reference(
        model,
        x,
        targets,
        attributions,
        p0,
        baseline=0.0,
        device=torch.device("cpu"),
        batch_size=5,
    )

    assert deletion.shape == insertion.shape == (5, 197)
    assert np.allclose(deletion, reference_deletion, atol=1e-4)
    assert np.allclose(insertion, reference_insertion, atol=1e-4)


def test_quantus_curves_match_reference_for_rollout_and_random_on_five_images() -> None:
    generator = np.random.default_rng(12)
    x = generator.normal(size=(5, 3, 224, 224)).astype(np.float32)
    targets = np.array([0, 1, 2, 1, 0], dtype=np.int64)
    model = _SpatialScoreModel().eval()
    p0 = target_probabilities(model, x, targets, device=torch.device("cpu"), batch_size=5)

    _assert_quantus_matches_reference(model, x, targets, _rollout_maps(x), p0)
    _assert_quantus_matches_reference(model, x, targets, _random_maps(x), p0)


def test_curve_endpoints_and_normalised_auc() -> None:
    generator = np.random.default_rng(8)
    x = generator.normal(size=(5, 3, 224, 224)).astype(np.float32)
    targets = np.array([0, 1, 2, 1, 0], dtype=np.int64)
    attributions = generator.normal(size=(5, 224, 224)).astype(np.float32)
    model = _SpatialScoreModel().eval()
    p0 = target_probabilities(model, x, targets, device=torch.device("cpu"), batch_size=5)
    deletion, insertion = curves(
        model,
        x,
        targets,
        attributions,
        p0,
        baseline=0.0,
        device=torch.device("cpu"),
        batch_size=5,
    )

    assert np.array_equal(deletion[:, 0], p0)
    assert np.array_equal(insertion[:, -1], p0)
    assert np.allclose(deletion[:, -1], insertion[:, 0], atol=1e-5)
    assert np.all((0.0 <= auc(deletion)) & (auc(deletion) <= 1.0))
    assert np.all((0.0 <= auc(insertion)) & (auc(insertion) <= 1.0))


def test_interactive_checkpoints_match_full_perturbation_curves() -> None:
    rng = np.random.default_rng(17)
    inputs = rng.normal(size=(2, 3, 224, 224)).astype(np.float32)
    targets = np.array([0, 2])
    # Include a flat attribution to check how ties are ordered.
    maps = rng.normal(size=(2, 224, 224)).astype(np.float32)
    maps[1] = 0.0
    counts = np.array([0, 24, 49, 74, 98, 122, 147, 172, 196])
    model = _SpatialScoreModel().eval()
    device = torch.device("cpu")
    probabilities = target_probabilities(model, inputs, targets, device=device, batch_size=8)
    args = (model, inputs, targets, maps, probabilities)
    options = {"baseline": 0.0, "device": device, "batch_size": 8}

    full = curves(*args, **options)
    interactive = sampled_curves(*args, counts, **options)
    for full_direction, sampled_direction in zip(full, interactive, strict=True):
        np.testing.assert_allclose(sampled_direction, full_direction[:, counts], atol=1e-6)
