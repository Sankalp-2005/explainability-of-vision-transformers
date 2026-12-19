"""LIME on cached SLIC superpixels in the checkpoint's raw pixel space."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from xai_vit.explainers.base import Explainer, validate_attribution_map
from xai_vit.explainers.superpixels import load_or_create_segments


class LimeExplainer(Explainer):
    """Signed LIME segment weights using the shared mid-gray masking baseline."""

    name = "lime"
    family = "perturbation"
    class_specific = True

    def __init__(
        self,
        model: nn.Module,
        *,
        mean: tuple[float, float, float],
        std: tuple[float, float, float],
        baseline_value: float,
        n_segments: int,
        compactness: float,
        sigma: float,
        num_samples: int,
        batch_size: int,
        seed: int,
        segment_cache_dir: str | Path | None = None,
    ) -> None:
        if num_samples < 1 or batch_size < 1:
            raise ValueError("LIME sample count and batch size must be positive")
        self.model = model
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.baseline_value = float(baseline_value)
        self.n_segments = n_segments
        self.compactness = compactness
        self.sigma = sigma
        self.num_samples = num_samples
        self.batch_size = batch_size
        self.seed = seed
        self.segment_cache_dir = segment_cache_dir
        raw_baseline = self.mean + self.baseline_value * self.std
        if not np.allclose(raw_baseline, raw_baseline[0]):
            raise ValueError("LIME hide_color must resolve to one scalar across all RGB channels")
        self.raw_baseline = float(raw_baseline[0])
        self._image_id: str | None = None
        self._image_index = 0
        self._last_segments: np.ndarray | None = None

    def set_image_context(self, image_id: str | None, image_index: int) -> None:
        """Set the pipeline record identity used for segment caching and the seeded call."""

        if image_index < 0:
            raise ValueError("image_index must be non-negative")
        self._image_id = image_id
        self._image_index = image_index

    def _device(self) -> torch.device:
        parameter = next(self.model.parameters(), None)
        return parameter.device if parameter is not None else torch.device("cpu")

    def _classifier_fn(self, images: np.ndarray) -> np.ndarray:
        raw = np.asarray(images, dtype=np.float32)
        if raw.ndim != 4 or raw.shape[1:] != (224, 224, 3):
            raise ValueError(f"LIME classifier expected (N, 224, 224, 3), got {raw.shape}")
        mean = torch.as_tensor(self.mean, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.as_tensor(self.std, dtype=torch.float32).view(1, 3, 1, 1)
        tensors = torch.from_numpy(raw).permute(0, 3, 1, 2)
        normalized = (tensors - mean) / std
        device = self._device()
        outputs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, normalized.shape[0], self.batch_size):
                logits = self.model(normalized[start : start + self.batch_size].to(device))
                outputs.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.concatenate(outputs, axis=0).astype(np.float32, copy=False)

    def segments(self, x_raw: np.ndarray) -> np.ndarray:
        """Obtain the cached per-image SLIC labels reused by SHAP and walkthrough figures."""

        segments = load_or_create_segments(
            x_raw,
            n_segments=self.n_segments,
            compactness=self.compactness,
            sigma=self.sigma,
            cache_dir=self.segment_cache_dir,
            image_id=self._image_id,
        )
        self._last_segments = segments
        return segments

    def explain(self, x: torch.Tensor, target: int, x_raw: np.ndarray | None = None) -> np.ndarray:
        """Return signed per-superpixel LIME weights expanded to the image grid."""

        del x
        if x_raw is None:
            raise ValueError("LIME requires x_raw in pixel space")
        segments = self.segments(x_raw)
        from lime.lime_image import LimeImageExplainer

        explainer = LimeImageExplainer(random_state=self.seed)
        explanation = explainer.explain_instance(
            np.asarray(x_raw, dtype=np.float32),
            self._classifier_fn,
            labels=(int(target),),
            top_labels=None,
            hide_color=self.raw_baseline,
            num_samples=self.num_samples,
            batch_size=self.batch_size,
            segmentation_fn=lambda _: segments,
            random_seed=self.seed + self._image_index,
        )
        weights = explanation.local_exp.get(int(target))
        if weights is None:
            raise ValueError(f"LIME did not produce weights for target class {target}")
        attribution = np.zeros(segments.shape, dtype=np.float32)
        for segment_id, weight in weights:
            attribution[segments == segment_id] = np.float32(weight)
        return validate_attribution_map(attribution)

    def stages(self) -> dict[str, np.ndarray]:
        """Expose the shared superpixel stage for F4."""

        return {} if self._last_segments is None else {"segments": self._last_segments.copy()}
