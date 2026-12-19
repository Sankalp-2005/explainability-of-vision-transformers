"""Frozen ViT-B/16 loading with gradients retained for explainers."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import Any

import timm
import torch
from torch import nn

from xai_vit.config import ModelConfig


class ModelConfigurationError(ValueError):
    """Raised when the configured model or execution device is invalid."""


def resolve_device(requested: str) -> torch.device:
    """Resolve ``auto`` to CUDA when available and otherwise to CPU."""

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        device = torch.device(requested)
    except (RuntimeError, TypeError) as exc:
        raise ModelConfigurationError(f"Invalid model device: {requested!r}") from exc
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ModelConfigurationError("CUDA was requested but is not available")
    return device


def _disable_fused_attention() -> bool:
    """Disable timm's fused attention before a model materialises its blocks."""

    try:
        timm.layers.set_fused_attn(False)
    except AttributeError:  # pragma: no cover - legacy timm fallback is below.
        return False
    return True


def _disable_block_fused_attention(model: nn.Module) -> None:
    """Apply the documented block-level fallback and verify hook visibility."""

    blocks = getattr(model, "blocks", None)
    if blocks is None:
        raise ModelConfigurationError("Configured model has no transformer blocks")

    found_attention = False
    for block in blocks:
        attention = getattr(block, "attn", None)
        if attention is None or not hasattr(attention, "fused_attn"):
            continue
        found_attention = True
        attention.fused_attn = False
        if attention.fused_attn:
            raise ModelConfigurationError(
                "Could not disable fused attention on a transformer block"
            )
    if not found_attention:
        raise ModelConfigurationError("Configured model exposes no fused-attention controls")


def _validate_data_config(data_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Return a plain resolved preprocessing config with the fields the pipeline needs."""

    required = {"input_size", "interpolation", "mean", "std", "crop_pct"}
    missing = required - data_cfg.keys()
    if missing:
        raise ModelConfigurationError(
            f"Resolved timm preprocessing config is missing: {', '.join(sorted(missing))}"
        )

    normalized = dict(data_cfg)
    input_size = tuple(normalized["input_size"])
    mean = tuple(normalized["mean"])
    std = tuple(normalized["std"])
    if (
        len(input_size) != 3
        or input_size[0] != 3
        or any(not isinstance(value, int) for value in input_size)
    ):
        raise ModelConfigurationError(f"Invalid resolved input_size: {input_size!r}")
    if len(mean) != 3 or len(std) != 3:
        raise ModelConfigurationError(
            "Resolved preprocessing mean and std must have three channels"
        )
    if not all(isfinite(float(value)) for value in (*mean, *std)) or any(
        value == 0 for value in std
    ):
        raise ModelConfigurationError(
            "Resolved preprocessing mean/std must be finite with non-zero std"
        )
    if not isfinite(float(normalized["crop_pct"])) or float(normalized["crop_pct"]) <= 0:
        raise ModelConfigurationError("Resolved crop_pct must be a positive finite number")

    normalized["input_size"] = input_size
    normalized["mean"] = mean
    normalized["std"] = std
    return normalized


def _local_checkpoint(model_name: str) -> str | None:
    """Find the configured timm checkpoint on disk without a Hub request."""
    from huggingface_hub import try_to_load_from_cache

    config = timm.models.get_pretrained_cfg(model_name)
    if config is None or config.hf_hub_id is None or config.file:
        return None
    repo_id, _, revision = config.hf_hub_id.partition("@")
    filename = config.hf_hub_filename or "model.safetensors"
    path = try_to_load_from_cache(repo_id, filename, revision=revision or None)
    return path if isinstance(path, str) else None


def load_backbone(
    model_config: ModelConfig, *, prefer_local_weights: bool = False
) -> tuple[nn.Module, dict[str, Any], torch.device]:
    """Create the configured ViT in eval mode without disabling gradient tracking.

    The P2 LRP model is deliberately not constructed here: its vendored implementation
    is introduced with the LRP explainer. This P1 function is the common source for the
    timm checkpoint and its preprocessing configuration.
    """

    _disable_fused_attention()
    device = resolve_device(model_config.device)
    checkpoint = (
        _local_checkpoint(model_config.name)
        if model_config.pretrained and prefer_local_weights
        else None
    )
    model = timm.create_model(
        model_config.name,
        pretrained=model_config.pretrained,
        pretrained_cfg_overlay={"file": checkpoint, "source": ""} if checkpoint else None,
    )
    _disable_block_fused_attention(model)
    model = model.to(device)
    model.eval()
    data_cfg = _validate_data_config(timm.data.resolve_data_config({}, model=model))
    return model, data_cfg, device


def load_model(model_config: ModelConfig) -> tuple[nn.Module, nn.Module, dict[str, Any]]:
    """Load the paired timm and Chefer ViTs from one identical checkpoint state dict."""

    timm_model, data_cfg, device = load_backbone(model_config)
    return timm_model, load_lrp_model(model_config, timm_model, device), data_cfg


def load_lrp_model(
    model_config: ModelConfig, timm_model: nn.Module, device: torch.device
) -> nn.Module:
    """Build the LRP variant using the same frozen weights as the backbone."""
    from xai_vit.vendor.chefer.ViT_LRP import vit_base_patch16_224

    if model_config.name != "vit_base_patch16_224":
        raise ModelConfigurationError(
            "The vendored Chefer model is defined only for vit_base_patch16_224"
        )
    lrp_model = vit_base_patch16_224(pretrained=False).to(device).eval()
    missing, unexpected = lrp_model.load_state_dict(timm_model.state_dict(), strict=False)
    if missing or unexpected:
        raise ModelConfigurationError(
            f"Chefer/timm weight transfer failed: missing={missing}, unexpected={unexpected}"
        )
    return lrp_model


def parameter_count(model: nn.Module) -> int:
    """Return the model parameter count for reproducibility logging."""

    return sum(parameter.numel() for parameter in model.parameters())
