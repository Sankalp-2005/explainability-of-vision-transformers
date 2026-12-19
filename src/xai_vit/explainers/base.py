"""Common contract for single-image attribution methods."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import torch


class Explainer(ABC):
    """Return one signed or non-negative 224-square attribution map per image."""

    name: str
    family: str
    class_specific: bool

    @abstractmethod
    def explain(self, x: torch.Tensor, target: int, x_raw: np.ndarray | None = None) -> np.ndarray:
        """Explain ``target`` from normalized ``x`` and return a `(224, 224)` map."""

    def stages(self) -> dict[str, np.ndarray]:
        """Return optional intermediate maps for the walkthrough figure."""

        return {}


def validate_attribution_map(attribution: np.ndarray) -> np.ndarray:
    """Enforce the shared output contract without changing attribution values."""

    output = np.asarray(attribution, dtype=np.float32)
    if output.shape != (224, 224):
        raise ValueError(f"Attribution must have shape (224, 224), got {output.shape}")
    if not np.isfinite(output).all():
        raise ValueError("Attribution contains non-finite values")
    if np.all(output == output.flat[0]):
        raise ValueError("Attribution must not be constant")
    return output
