"""The single configurable registry for the locked P2 explainer set."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TypeAlias

from torch import nn

from xai_vit.config import AppConfig
from xai_vit.explainers.base import Explainer
from xai_vit.explainers.gradcam import GradCamExplainer
from xai_vit.explainers.ig import IntegratedGradientsExplainer
from xai_vit.explainers.lime_ import LimeExplainer
from xai_vit.explainers.lrp import LRPExplainer
from xai_vit.explainers.random_ref import RandomExplainer
from xai_vit.explainers.rollout import RolloutExplainer
from xai_vit.explainers.shap_ import KernelShapExplainer

ExplainerType: TypeAlias = type[Explainer]

EXPLAINERS: dict[str, ExplainerType] = {
    "rollout": RolloutExplainer,
    "gradcam": GradCamExplainer,
    "ig": IntegratedGradientsExplainer,
    "lrp": LRPExplainer,
    "lime": LimeExplainer,
    "shap": KernelShapExplainer,
    "random": RandomExplainer,
}


def available_names() -> tuple[str, ...]:
    """Return the protocol order, including its random reference."""

    return tuple(EXPLAINERS)


def create_explainer(
    name: str,
    *,
    config: AppConfig,
    model: nn.Module,
    lrp_model: nn.Module | None,
    data_cfg: Mapping[str, object],
    segment_cache_dir: Path,
) -> Explainer:
    """Build exactly one configured explainer without hidden method parameters."""

    if name not in EXPLAINERS:
        raise ValueError(f"Unknown explainer {name!r}; choose from {', '.join(available_names())}")

    if name == "rollout":
        return RolloutExplainer(model)
    if name == "gradcam":
        return GradCamExplainer(model, target_layer=config.gradcam.target_layer)
    if name == "ig":
        return IntegratedGradientsExplainer(
            model,
            baseline_value=config.baseline.value,
            n_steps=config.ig.n_steps,
            method=config.ig.method,
            internal_batch_size=config.ig.internal_batch_size,
        )
    if name == "lrp":
        if lrp_model is None:
            raise ValueError("LRP requires the paired vendored Chefer model")
        return LRPExplainer(lrp_model)
    if name == "lime":
        return LimeExplainer(
            model,
            mean=tuple(float(value) for value in data_cfg["mean"]),
            std=tuple(float(value) for value in data_cfg["std"]),
            baseline_value=config.baseline.value,
            n_segments=config.lime.n_segments,
            compactness=config.lime.compactness,
            sigma=config.lime.sigma,
            num_samples=config.lime.num_samples,
            batch_size=config.lime.batch_size,
            seed=config.seed,
            segment_cache_dir=segment_cache_dir,
        )
    if name == "shap":
        return KernelShapExplainer(
            model,
            mean=tuple(float(value) for value in data_cfg["mean"]),
            std=tuple(float(value) for value in data_cfg["std"]),
            baseline_value=config.baseline.value,
            n_segments=config.lime.n_segments,
            compactness=config.lime.compactness,
            sigma=config.lime.sigma,
            nsamples=config.shap.nsamples,
            batch_size=config.shap.batch_size,
            seed=config.seed,
            segment_cache_dir=segment_cache_dir,
        )
    return RandomExplainer(seed=config.seed)
