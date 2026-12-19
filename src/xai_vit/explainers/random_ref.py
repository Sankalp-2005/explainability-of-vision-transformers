"""Seeded random attribution reference used alongside the six explainers."""

from __future__ import annotations

import numpy as np
import torch

from xai_vit.explainers.base import Explainer, validate_attribution_map


class RandomExplainer(Explainer):
    """Generate the protocol's deterministic per-image random attribution map."""

    name = "random"
    family = "reference"
    class_specific = False

    def __init__(self, *, seed: int) -> None:
        self.seed = seed
        self._image_index = 0

    def set_image_context(self, image_id: str | None, image_index: int) -> None:
        """Set the record index that makes this reference reproducible."""

        del image_id
        if image_index < 0:
            raise ValueError("image_index must be non-negative")
        self._image_index = image_index

    def explain(
        self, x: torch.Tensor, target: int, x_raw: np.ndarray | None = None
    ) -> np.ndarray:
        """Return a class-agnostic `(224, 224)` uniform random map."""

        del x, target, x_raw
        generator = np.random.default_rng(self.seed + self._image_index)
        return validate_attribution_map(generator.random((224, 224)).astype(np.float32))
