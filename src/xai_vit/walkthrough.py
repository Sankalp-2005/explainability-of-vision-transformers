"""Reusable single-image attribution and evaluation for the walkthrough and demo.

The benchmark pipeline operates on a CSV-backed ImageNet cohort.  This module
keeps its one-image counterpart deliberately thin: it uses the same explainer
registry and Quantus-backed curve adapter, but returns in-memory artifacts for
F4 and the local presentation interface instead of writing benchmark result files.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, TypeAlias

import numpy as np
import torch
from PIL import Image
from scipy.integrate import trapezoid
from torch import nn

from xai_vit.config import AppConfig
from xai_vit.data import PreprocessedImage, Preprocessor
from xai_vit.evaluate.insertion_deletion import auc, curves, sampled_curves
from xai_vit.explainers.base import Explainer, validate_attribution_map
from xai_vit.explainers.registry import EXPLAINERS, available_names, create_explainer
from xai_vit.model import load_backbone, load_lrp_model

ImageInput: TypeAlias = str | Path | Image.Image
ProgressCallback: TypeAlias = Callable[[str, int, int], None]


@dataclass(frozen=True, slots=True)
class Prediction:
    """One class/probability entry from a single-image model prediction."""

    index: int
    probability: float


@dataclass(slots=True)
class WalkthroughEngine:
    """Long-lived model state shared across interactive single-image calls."""

    model: nn.Module
    lrp_model: nn.Module | None
    data_cfg: dict[str, Any]
    device: torch.device
    preprocessor: Preprocessor


@dataclass(slots=True)
class WalkthroughResult:
    """All artifacts needed to render F4 or the demo output for one image."""

    source_id: str
    input_rgb: np.ndarray
    x_raw: np.ndarray
    normalized_input: np.ndarray
    target_idx: int
    target_probability: float
    top5: tuple[Prediction, ...]
    maps: dict[str, np.ndarray]
    stages: dict[str, dict[str, np.ndarray]]
    deletion: dict[str, np.ndarray]
    insertion: dict[str, np.ndarray]
    deletion_auc: dict[str, float]
    insertion_auc: dict[str, float]
    runtime_s: dict[str, float]
    families: dict[str, str]
    data_cfg: dict[str, Any]
    device: str
    baseline_value: float = 0.0
    patch_size: int = 16
    curve_patch_counts: tuple[int, ...] | None = None


def _seed_everything(seed: int) -> None:
    """Match the benchmark's reproducibility policy without importing its CLI layer."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_walkthrough_engine(
    config: AppConfig, *, prefer_local_weights: bool = False
) -> WalkthroughEngine:
    """Load the frozen ViT and preprocessing. Build the LRP variant on demand."""

    model, data_cfg, device = load_backbone(
        config.model, prefer_local_weights=prefer_local_weights
    )
    return WalkthroughEngine(
        model=model,
        lrp_model=None,
        data_cfg=dict(data_cfg),
        device=device,
        preprocessor=Preprocessor(data_cfg),
    )


def _load_rgb(image: ImageInput) -> tuple[np.ndarray, Image.Image, str]:
    """Copy an image to RGB memory so a caller may safely close its source file."""

    if isinstance(image, Image.Image):
        rgb = image.convert("RGB").copy()
        label = "in_memory_image"
    else:
        path = Path(image)
        with Image.open(path) as opened:
            rgb = opened.convert("RGB").copy()
        label = str(path.resolve())
    pixels = np.asarray(rgb, dtype=np.uint8)
    if pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError(f"Expected an RGB image, got shape {pixels.shape}")
    return pixels, rgb, label


def _source_id(label: str, x_raw: np.ndarray) -> str:
    """Create a stable private cache key from the prepared input, not its file name."""

    digest = hashlib.sha256(np.ascontiguousarray(x_raw).tobytes()).hexdigest()[:16]
    stem = Path(label).stem if label != "in_memory_image" else "upload"
    safe_stem = "".join(character if character.isalnum() else "_" for character in stem)
    return f"walkthrough_{safe_stem[:48]}_{digest}"


def _select_methods(config: AppConfig, methods: Sequence[str] | None) -> list[str]:
    selected = (
        [*config.explain.methods, config.explain.reference] if methods is None else list(methods)
    )
    if not selected:
        raise ValueError("At least one explainer must be selected")
    if len(set(selected)) != len(selected):
        raise ValueError("Explainer names must not be repeated")
    unknown = set(selected) - set(available_names())
    if unknown:
        raise ValueError(
            f"Unknown explainer(s): {', '.join(sorted(unknown))}. "
            f"Choose from {', '.join(available_names())}"
        )
    return selected


def _predict(
    engine: WalkthroughEngine, prepared: PreprocessedImage
) -> tuple[tuple[Prediction, ...], np.ndarray]:
    """Predict top-five classes from exactly the normalized tensor sent to explainers."""

    x = prepared.x.to(device=engine.device, dtype=torch.float32)
    engine.model.eval()
    with torch.no_grad():
        probabilities = torch.softmax(engine.model(x), dim=1)[0]
    count = min(5, int(probabilities.numel()))
    values, indices = torch.topk(probabilities, k=count)
    top5 = tuple(
        Prediction(index=int(index.item()), probability=float(value.item()))
        for value, index in zip(values, indices, strict=True)
    )
    if not top5:  # pragma: no cover - a classifier with no logits is invalid.
        raise ValueError("Model produced no class probabilities")
    return top5, probabilities.cpu().numpy()


def _set_image_context(explainer: Explainer, image_id: str) -> None:
    setter = getattr(explainer, "set_image_context", None)
    if setter is not None:
        setter(image_id, 0)


def _close_explainer(explainer: Explainer) -> None:
    close = getattr(explainer, "close", None)
    if close is not None:
        close()


def _synchronise(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _copy_stages(explainer: Explainer) -> dict[str, np.ndarray]:
    """Copy optional display stages while guarding against malformed custom explainers."""

    output: dict[str, np.ndarray] = {}
    for name, value in explainer.stages().items():
        array = np.asarray(value)
        if array.shape != (224, 224) or not np.isfinite(array).all():
            raise ValueError(f"Walkthrough stage {name!r} must be finite with shape (224, 224)")
        output[str(name)] = array.copy()
    return output


def _validate_curves(
    deletion: np.ndarray, insertion: np.ndarray, p0: float, point_count: int
) -> None:
    if deletion.shape != (1, point_count) or insertion.shape != (1, point_count):
        raise ValueError(f"Single-image evaluation must produce two (1, {point_count}) curves")
    if not (np.isfinite(deletion).all() and np.isfinite(insertion).all()):
        raise ValueError("Single-image evaluation returned non-finite curves")
    if not np.isclose(float(deletion[0, 0]), p0, atol=1e-6):
        raise ValueError("Deletion curve does not start at the target probability")
    if not np.isclose(float(insertion[0, -1]), p0, atol=1e-6):
        raise ValueError("Insertion curve does not end at the target probability")
    if not np.isclose(float(deletion[0, -1]), float(insertion[0, 0]), atol=1e-5):
        raise ValueError("Deletion and insertion baseline endpoints do not agree")


def sampled_patch_counts(patch_size: int, intervals: int | None) -> tuple[int, ...] | None:
    """Return the measured patch counts, or None for the full protocol."""
    if patch_size < 1 or 224 % patch_size:
        raise ValueError("eval.patch_size must be a positive divisor of 224")
    regions = (224 // patch_size) ** 2
    if intervals is None or intervals >= regions:
        return None
    if intervals < 1:
        raise ValueError("curve_intervals must be positive")
    return tuple(map(int, np.rint(np.linspace(0, regions, intervals + 1))))


def run_walkthrough(
    config: AppConfig,
    image: ImageInput,
    *,
    methods: Sequence[str] | None = None,
    engine: WalkthroughEngine | None = None,
    segment_cache_dir: str | Path | None = None,
    target_idx: int | None = None,
    progress: ProgressCallback | None = None,
    curve_intervals: int | None = None,
    activity: Callable[[str, str], None] | None = None,
    retry_single_region: bool = False,
) -> WalkthroughResult:
    """Explain one RGB image and evaluate its method rankings.

    ``target_idx`` is optional because an uploaded image has no ImageNet ground-truth
    label; omission therefore follows the locked predicted-class policy.  The optional
    ``engine`` lets Streamlit cache model construction across runs.  The progress callback
    receives ``(method, completed_method_count, total_method_count)`` after each method's
    attribution and curve evaluation have completed.
    The default uses the full Quantus protocol. Interactive clients may opt into
    fewer measured curve points without changing prediction or attribution.
    """

    _seed_everything(config.seed)
    selected = _select_methods(config, methods)
    active_engine = load_walkthrough_engine(config) if engine is None else engine
    input_rgb, pil_image, source_label = _load_rgb(image)
    prepared = active_engine.preprocessor.preprocess(pil_image)
    source_id = _source_id(source_label, prepared.x_raw)
    top5, all_probabilities = _predict(active_engine, prepared)
    target = top5[0].index if target_idx is None else int(target_idx)
    class_count = len(all_probabilities)
    if not 0 <= target < class_count:
        raise ValueError(f"target_idx must be in [0, {class_count}), got {target}")

    x = prepared.x.to(device=active_engine.device, dtype=torch.float32)
    x_batch = x.detach().cpu().numpy().astype(np.float32, copy=False)
    targets = np.asarray([target], dtype=np.int64)
    probabilities = all_probabilities[targets]
    target_probability = float(probabilities[0])
    patch_size = config.eval.patch_size
    patch_counts = sampled_patch_counts(patch_size, curve_intervals)
    regions = (224 // patch_size) ** 2
    cache_dir = (
        Path(segment_cache_dir)
        if segment_cache_dir is not None
        else Path(config.paths.results) / "segments"
    )
    if retry_single_region and {"lime", "shap"}.intersection(selected):
        from xai_vit.explainers.superpixels import load_or_create_segments

        load_or_create_segments(
            prepared.x_raw,
            n_segments=config.lime.n_segments,
            compactness=config.lime.compactness,
            sigma=config.lime.sigma,
            cache_dir=cache_dir,
            image_id=source_id,
            retry_single_region=True,
        )
    maps: dict[str, np.ndarray] = {}
    stages: dict[str, dict[str, np.ndarray]] = {}
    deletion: dict[str, np.ndarray] = {}
    insertion: dict[str, np.ndarray] = {}
    deletion_auc: dict[str, float] = {}
    insertion_auc: dict[str, float] = {}
    runtime_s: dict[str, float] = {}

    for completed, method in enumerate(selected, start=1):
        if activity is not None:
            activity(method, "explaining")
        if method == "lrp" and active_engine.lrp_model is None:
            active_engine.lrp_model = load_lrp_model(
                config.model, active_engine.model, active_engine.device
            )
        explainer = create_explainer(
            method,
            config=config,
            model=active_engine.model,
            lrp_model=active_engine.lrp_model,
            data_cfg=active_engine.data_cfg,
            segment_cache_dir=cache_dir,
        )
        try:
            _set_image_context(explainer, source_id)
            _synchronise(active_engine.device)
            start = perf_counter()
            attribution = validate_attribution_map(explainer.explain(x, target, prepared.x_raw))
            _synchronise(active_engine.device)
            runtime_s[method] = perf_counter() - start
            maps[method] = attribution.copy()
            stages[method] = _copy_stages(explainer)
        finally:
            _close_explainer(explainer)

        if activity is not None:
            activity(method, "validating")
        curve_args = {
            "baseline": config.baseline.value,
            "device": active_engine.device,
            "batch_size": config.eval.batch_size,
            "patch_size": patch_size,
        }
        curve_inputs = (
            active_engine.model, x_batch, targets, maps[method][None, :, :], probabilities
        )
        if patch_counts is None:
            method_deletion, method_insertion = curves(*curve_inputs, **curve_args)
        else:
            method_deletion, method_insertion = sampled_curves(
                *curve_inputs, np.asarray(patch_counts), **curve_args
            )
        _validate_curves(
            method_deletion,
            method_insertion,
            target_probability,
            regions + 1 if patch_counts is None else len(patch_counts),
        )
        deletion[method] = method_deletion[0].copy()
        insertion[method] = method_insertion[0].copy()
        if patch_counts is None:
            deletion_auc[method] = float(auc(method_deletion, patch_size=patch_size)[0])
            insertion_auc[method] = float(auc(method_insertion, patch_size=patch_size)[0])
        else:
            fractions = np.asarray(patch_counts) / regions
            deletion_auc[method] = float(trapezoid(deletion[method], x=fractions))
            insertion_auc[method] = float(trapezoid(insertion[method], x=fractions))
        if progress is not None:
            progress(method, completed, len(selected))

    return WalkthroughResult(
        source_id=source_id,
        input_rgb=input_rgb,
        x_raw=prepared.x_raw.copy(),
        normalized_input=x_batch.copy(),
        target_idx=target,
        target_probability=target_probability,
        top5=top5,
        maps=maps,
        stages=stages,
        deletion=deletion,
        insertion=insertion,
        deletion_auc=deletion_auc,
        insertion_auc=insertion_auc,
        runtime_s=runtime_s,
        families={method: EXPLAINERS[method].family for method in selected},
        data_cfg=dict(active_engine.data_cfg),
        device=str(active_engine.device),
        baseline_value=float(config.baseline.value),
        patch_size=patch_size,
        curve_patch_counts=patch_counts,
    )
