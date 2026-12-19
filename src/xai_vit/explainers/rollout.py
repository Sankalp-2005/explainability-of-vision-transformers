"""Attention Rollout for a timm ViT-B/16 backbone."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

from xai_vit.explainers.base import Explainer, validate_attribution_map


class RolloutExplainer(Explainer):
    """Class-agnostic attention rollout from post-softmax transformer attention."""

    name = "rollout"
    family = "attention"
    class_specific = False

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self._attentions: list[torch.Tensor] = []
        self._stage_maps: dict[str, np.ndarray] = {}
        blocks = getattr(model, "blocks", None)
        if blocks is None:
            raise ValueError("Attention Rollout requires a ViT with transformer blocks")
        self._hooks = [
            block.attn.attn_drop.register_forward_pre_hook(self._capture_attention)
            for block in blocks
        ]

    def _capture_attention(self, _: nn.Module, inputs: tuple[Any, ...]) -> None:
        if len(inputs) != 1 or not isinstance(inputs[0], torch.Tensor):
            raise ValueError("Attention dropout hook did not receive an attention tensor")
        attention = inputs[0].detach().to(device="cpu", dtype=torch.float32)
        expected_shape = (1, 12, 197, 197)
        if tuple(attention.shape) != expected_shape:
            raise ValueError(
                "Expected post-softmax attention with shape "
                f"{expected_shape}, got {tuple(attention.shape)}"
            )
        row_sums = attention.sum(dim=-1)
        if not torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-4, rtol=0.0):
            raise ValueError("Post-softmax attention rows must sum to one")
        self._attentions.append(attention)

    @property
    def captured_attentions(self) -> tuple[torch.Tensor, ...]:
        """Post-softmax attention tensors from the most recent explain call."""

        return tuple(self._attentions)

    def close(self) -> None:
        """Remove model hooks when this explainer is no longer needed."""

        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    def _map_from_rollout(self, rollout: torch.Tensor) -> np.ndarray:
        patch_map = rollout[0, 1:].reshape(1, 1, 14, 14)
        return (
            functional.interpolate(patch_map, size=(224, 224), mode="bilinear", align_corners=False)
            .squeeze()
            .numpy()
            .astype(np.float32, copy=False)
        )

    def explain(self, x: torch.Tensor, target: int, x_raw: np.ndarray | None = None) -> np.ndarray:
        """Return the class-agnostic CLS-to-patch Attention Rollout map."""

        del target, x_raw
        if tuple(x.shape) != (1, 3, 224, 224):
            raise ValueError(
                f"Attention Rollout expects x with shape (1, 3, 224, 224), got {tuple(x.shape)}"
            )
        self._attentions.clear()
        self._stage_maps = {}
        with torch.no_grad():
            self.model(x)
        if len(self._attentions) != len(self._hooks):
            raise ValueError(
                f"Captured {len(self._attentions)} attention tensors for {len(self._hooks)} blocks"
            )

        identity = torch.eye(197, dtype=torch.float32)
        rollout: torch.Tensor | None = None
        for layer_number, attention in enumerate(self._attentions, start=1):
            fused = attention.mean(dim=1).squeeze(0)
            augmented = 0.5 * fused + 0.5 * identity
            augmented = augmented / augmented.sum(dim=-1, keepdim=True)
            rollout = augmented if rollout is None else augmented @ rollout
            if layer_number in {1, 4, 8, 12}:
                self._stage_maps[f"L{layer_number}"] = self._map_from_rollout(rollout)

        if rollout is None:  # pragma: no cover - ViT block validation occurs in __init__.
            raise ValueError("No attention tensors were captured")
        attribution = validate_attribution_map(self._map_from_rollout(rollout))
        self._stage_maps["final"] = attribution
        return attribution

    def stages(self) -> dict[str, np.ndarray]:
        """Return L1/L4/L8/L12 and final rollout maps from the last invocation."""

        return dict(self._stage_maps)
