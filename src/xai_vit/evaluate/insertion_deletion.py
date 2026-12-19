"""Quantus-backed ViT-patch insertion and deletion curves."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np
import torch
from scipy.integrate import trapezoid
from torch import nn

if TYPE_CHECKING:
    import quantus


def _region_count(patch_size: int) -> int:
    if patch_size < 1 or 224 % patch_size:
        raise ValueError("patch_size must be a positive divisor of 224")
    return (224 // patch_size) ** 2


def patch_scores(attributions: np.ndarray, *, patch_size: int = 16) -> np.ndarray:
    """Sum signed pixels into row-major, non-overlapping ViT patch scores."""
    maps = np.asarray(attributions, dtype=np.float32)
    if maps.ndim != 3 or maps.shape[1:] != (224, 224):
        raise ValueError(f"Expected attributions (N, 224, 224), got {maps.shape}")
    _region_count(patch_size)
    width = 224 // patch_size
    return maps.reshape(maps.shape[0], width, patch_size, width, patch_size).sum(
        axis=(2, 4)
    ).reshape(maps.shape[0], -1)


def _validate_inputs(
    x_batch: np.ndarray,
    targets: np.ndarray,
    attributions: np.ndarray,
    probabilities: np.ndarray,
    patch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(x_batch, dtype=np.float32)
    target = np.asarray(targets, dtype=np.int64)
    attribution = np.asarray(attributions, dtype=np.float32)
    p0 = np.asarray(probabilities, dtype=np.float32)
    _region_count(patch_size)
    if x.ndim != 4 or x.shape[1:] != (3, 224, 224):
        raise ValueError(f"Expected x_batch (N, 3, 224, 224), got {x.shape}")
    if attribution.shape != (x.shape[0], 224, 224):
        raise ValueError(
            "Expected attributions (N, 224, 224) matching x_batch, "
            f"got {attribution.shape}"
        )
    if target.shape != (x.shape[0],) or p0.shape != (x.shape[0],):
        raise ValueError("targets and probabilities must each have one value per input")
    if not (np.isfinite(x).all() and np.isfinite(attribution).all() and np.isfinite(p0).all()):
        raise ValueError("Evaluation inputs must be finite")
    return x, target, attribution, p0


def target_probabilities(
    model: nn.Module,
    x_batch: np.ndarray,
    targets: np.ndarray,
    *,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Return fp32 softmax probabilities for one specified class per image."""

    x = np.asarray(x_batch, dtype=np.float32)
    target = np.asarray(targets, dtype=np.int64)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if x.ndim != 4 or target.shape != (x.shape[0],):
        raise ValueError("x_batch and targets must have compatible batch dimensions")
    output: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, x.shape[0], batch_size):
            stop = min(start + batch_size, x.shape[0])
            inputs = torch.from_numpy(x[start:stop]).to(device=device, dtype=torch.float32)
            probabilities = torch.softmax(model(inputs), dim=1)
            indices = torch.as_tensor(target[start:stop], device=device, dtype=torch.long)
            output.append(probabilities.gather(1, indices[:, None]).squeeze(1).cpu().numpy())
    return np.concatenate(output).astype(np.float32, copy=False)


def _region_perturbation(
    order: str, *, patch_size: int, baseline: float
) -> quantus.RegionPerturbation:
    import quantus

    return quantus.RegionPerturbation(
        patch_size=patch_size,
        regions_evaluation=_region_count(patch_size),
        order=order,
        perturb_baseline=float(baseline),
        abs=False,
        normalise=False,
        return_aggregate=False,
        disable_warnings=True,
        display_progressbar=False,
    )


def curves(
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
    """Build protocol insertion/deletion probabilities from Quantus score drops.

    Quantus emits ``p0 - pk`` after each region perturbation. This adapter restores
    probability curves, inserts the unperturbed endpoint, and reverses LeRF to form
    insertion, exactly as specified by the locked protocol.
    """

    x, target, attribution, p0 = _validate_inputs(
        x_batch, targets, attributions, probabilities, patch_size
    )
    regions = _region_count(patch_size)
    output: dict[str, np.ndarray] = {}
    for order in ("morf", "lerf"):
        metric = _region_perturbation(order, patch_size=patch_size, baseline=baseline)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=(
                    "The settings for perturbing input e.g., 'perturb_func' didn't cause change"
                ),
            )
            drops = np.asarray(
                metric(
                    model=model,
                    x_batch=x,
                    y_batch=target,
                    a_batch=attribution,
                    channel_first=True,
                    softmax=True,
                    device=str(device),
                    batch_size=batch_size,
                ),
                dtype=np.float32,
            )
        if drops.shape != (x.shape[0], regions):
            raise ValueError(
                f"Quantus returned drops with shape {drops.shape}; expected {(x.shape[0], regions)}"
            )
        output[order] = np.concatenate((p0[:, None], p0[:, None] - drops), axis=1)
    deletion = output["morf"].astype(np.float32, copy=False)
    insertion = output["lerf"][:, ::-1].astype(np.float32, copy=False)
    return deletion, insertion


def auc(curve: np.ndarray, *, patch_size: int = 16) -> np.ndarray:
    """Integrate each 197-point probability curve over the fraction of patches."""

    values = np.asarray(curve, dtype=np.float32)
    regions = _region_count(patch_size)
    if values.ndim != 2 or values.shape[1] != regions + 1:
        raise ValueError(f"Expected curve (N, {regions + 1}), got {values.shape}")
    return np.asarray(trapezoid(values, dx=1.0 / regions, axis=1), dtype=np.float32)


def sampled_curves(
    model: nn.Module,
    x_batch: np.ndarray,
    targets: np.ndarray,
    attributions: np.ndarray,
    probabilities: np.ndarray,
    patch_counts: np.ndarray,
    *,
    baseline: float,
    device: torch.device,
    batch_size: int,
    patch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate selected points of the patch test in batches for interactive runs."""
    x, target, attribution, p0 = _validate_inputs(
        x_batch, targets, attributions, probabilities, patch_size
    )
    regions = _region_count(patch_size)
    counts = np.asarray(patch_counts)
    if (
        counts.ndim != 1 or counts.size < 2 or not np.issubdtype(counts.dtype, np.integer)
        or counts[0] != 0 or counts[-1] != regions or np.any(np.diff(counts) <= 0)
    ):
        raise ValueError("Patch counts must increase from zero to the full patch count")
    scores = patch_scores(attribution, patch_size=patch_size)
    deletion_order = np.argsort(-scores, axis=1)
    # Restore patches in the reverse of LeRF deletion, including its tie ordering.
    insertion_order = np.argsort(scores, axis=1)[:, ::-1]
    width = 224 // patch_size
    deletion = np.empty((x.shape[0], len(counts)), dtype=np.float32)
    insertion = np.empty_like(deletion)
    deletion[:, 0] = insertion[:, -1] = p0
    baseline_index = len(counts) - 2
    for i, image in enumerate(x):
        deletion_ranks = np.argsort(deletion_order[i])
        insertion_ranks = np.argsort(insertion_order[i])
        masks = np.concatenate((
            deletion_ranks >= counts[1:-1, None],
            np.zeros((1, regions), dtype=bool),
            insertion_ranks < counts[1:-1, None],
        )).reshape(-1, width, width)
        mask_pixels = masks.repeat(patch_size, axis=1).repeat(patch_size, axis=2)
        variants = np.where(mask_pixels[:, None, :, :], image, np.float32(baseline))
        measured = target_probabilities(
            model, variants, np.full(len(variants), target[i]), device=device, batch_size=batch_size
        )
        deletion[i, 1:] = measured[:baseline_index + 1]
        insertion[i, :-1] = measured[baseline_index:]
    return deletion, insertion
