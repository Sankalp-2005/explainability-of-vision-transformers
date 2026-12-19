"""Plain patch-mask curves used only to validate the Quantus adapter."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from xai_vit.evaluate.insertion_deletion import patch_scores, target_probabilities


def _removal_curve(
    model: nn.Module,
    x_batch: np.ndarray,
    targets: np.ndarray,
    order: np.ndarray,
    probabilities: np.ndarray,
    *,
    baseline: float,
    device: torch.device,
    batch_size: int,
    patch_size: int,
) -> np.ndarray:
    current = np.asarray(x_batch, dtype=np.float32).copy()
    regions = order.shape[1]
    curve = np.empty((current.shape[0], regions + 1), dtype=np.float32)
    curve[:, 0] = probabilities
    grid_width = 224 // patch_size
    for step in range(regions):
        for image_index, patch_index in enumerate(order[:, step]):
            row, column = divmod(int(patch_index), grid_width)
            current[
                image_index,
                :,
                row * patch_size : (row + 1) * patch_size,
                column * patch_size : (column + 1) * patch_size,
            ] = baseline
        curve[:, step + 1] = target_probabilities(
            model, current, targets, device=device, batch_size=batch_size
        )
    return curve


def curves_reference(
    model: nn.Module,
    x_batch: np.ndarray,
    targets: np.ndarray,
    attributions: np.ndarray,
    probabilities: np.ndarray,
    *,
    baseline: float,
    device: torch.device,
    batch_size: int,
    patch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce MoRF deletion and reversed-LeRF insertion without Quantus."""

    x = np.asarray(x_batch, dtype=np.float32)
    target = np.asarray(targets, dtype=np.int64)
    p0 = np.asarray(probabilities, dtype=np.float32)
    scores = patch_scores(attributions, patch_size=patch_size)
    if x.shape != (scores.shape[0], 3, 224, 224) or target.shape != (x.shape[0],):
        raise ValueError("Reference inputs must share one batch dimension")
    if p0.shape != (x.shape[0],):
        raise ValueError("probabilities must have one value per input")
    deletion = _removal_curve(
        model,
        x,
        target,
        np.argsort(-scores, axis=1),
        p0,
        baseline=baseline,
        device=device,
        batch_size=batch_size,
        patch_size=patch_size,
    )
    least_first = _removal_curve(
        model,
        x,
        target,
        np.argsort(scores, axis=1),
        p0,
        baseline=baseline,
        device=device,
        batch_size=batch_size,
        patch_size=patch_size,
    )
    return deletion, least_first[:, ::-1].copy()
