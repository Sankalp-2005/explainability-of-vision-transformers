"""KernelSHAP over the exact cached SLIC superpixels used by LIME."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from xai_vit.explainers.base import Explainer, validate_attribution_map
from xai_vit.explainers.superpixels import load_or_create_segments


class KernelShapExplainer(Explainer):
    """Signed target-probability KernelSHAP values expanded from shared superpixels."""

    name = "shap"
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
        nsamples: int,
        batch_size: int,
        seed: int,
        segment_cache_dir: str | Path | None = None,
    ) -> None:
        if nsamples < 1 or batch_size < 1:
            raise ValueError("KernelSHAP sample count and batch size must be positive")
        self.model = model
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.baseline_value = float(baseline_value)
        self.n_segments = n_segments
        self.compactness = compactness
        self.sigma = sigma
        self.nsamples = nsamples
        self.batch_size = batch_size
        self.seed = seed
        self.segment_cache_dir = segment_cache_dir
        raw_baseline = self.mean + self.baseline_value * self.std
        if not np.allclose(raw_baseline, raw_baseline[0]):
            raise ValueError("KernelSHAP absent value must resolve to a scalar RGB baseline")
        self.raw_baseline = float(raw_baseline[0])
        self._image_id: str | None = None
        self._image_index = 0
        self._last_segments: np.ndarray | None = None

    def set_image_context(self, image_id: str | None, image_index: int) -> None:
        """Set the pipeline record identity used for SLIC caching and seeded coalitions."""

        if image_index < 0:
            raise ValueError("image_index must be non-negative")
        self._image_id = image_id
        self._image_index = image_index

    def _device(self) -> torch.device:
        parameter = next(self.model.parameters(), None)
        return parameter.device if parameter is not None else torch.device("cpu")

    def _probabilities(self, images: np.ndarray) -> np.ndarray:
        raw = np.asarray(images, dtype=np.float32)
        if raw.ndim != 4 or raw.shape[1:] != (224, 224, 3):
            raise ValueError(f"KernelSHAP classifier expected (N, 224, 224, 3), got {raw.shape}")
        mean = torch.as_tensor(self.mean, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.as_tensor(self.std, dtype=torch.float32).view(1, 3, 1, 1)
        normalized = (torch.from_numpy(raw).permute(0, 3, 1, 2) - mean) / std
        device = self._device()
        outputs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, normalized.shape[0], self.batch_size):
                logits = self.model(normalized[start : start + self.batch_size].to(device))
                outputs.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.concatenate(outputs, axis=0).astype(np.float32, copy=False)

    def segments(self, x_raw: np.ndarray) -> np.ndarray:
        """Obtain the same cached SLIC labels used by the LIME method."""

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

    @staticmethod
    def _phi(values: object, region_count: int) -> np.ndarray:
        candidate = values[0] if isinstance(values, list) and len(values) == 1 else values
        output = np.asarray(candidate, dtype=np.float32).squeeze()
        if output.ndim != 1 or output.shape[0] != region_count:
            raise ValueError(
                "Unexpected KernelSHAP return shape; expected one value per superpixel, "
                f"got {np.asarray(candidate).shape} for {region_count} regions"
            )
        return output

    def explain(
        self, x: torch.Tensor, target: int, x_raw: np.ndarray | None = None
    ) -> np.ndarray:
        """Explain one target probability through binary superpixel coalitions."""

        del x
        if x_raw is None:
            raise ValueError("KernelSHAP requires x_raw in pixel space")
        raw = np.asarray(x_raw, dtype=np.float32)
        segments = self.segments(raw)
        segment_ids = np.unique(segments)
        region_count = len(segment_ids)
        lookup = np.full(int(segment_ids[-1]) + 1, -1, dtype=np.int32)
        lookup[segment_ids] = np.arange(region_count)
        region_indices = lookup[segments]
        # ``segment_ids`` came from this map, so a miss is defensive only.
        if np.any(region_indices < 0):  # pragma: no cover
            raise ValueError("Could not map superpixel labels to coalition positions")

        def coalition_probability(coalitions: np.ndarray) -> np.ndarray:
            matrix = np.asarray(coalitions, dtype=np.float32)
            if matrix.ndim != 2 or matrix.shape[1] != region_count:
                raise ValueError(
                    f"Expected binary coalitions (N, {region_count}), got {matrix.shape}"
                )
            keep = matrix[:, region_indices] > 0.5
            images = np.where(keep[..., None], raw[None, :, :, :], self.raw_baseline).astype(
                np.float32, copy=False
            )
            return self._probabilities(images)[:, int(target)]

        np.random.seed(self.seed + self._image_index)
        import shap

        explainer = shap.KernelExplainer(coalition_probability, np.zeros((1, region_count)))
        phi = self._phi(
            explainer.shap_values(np.ones((1, region_count)), nsamples=self.nsamples, silent=True),
            region_count,
        )
        attribution = np.zeros(segments.shape, dtype=np.float32)
        for region_index, segment_id in enumerate(segment_ids):
            attribution[segments == segment_id] = phi[region_index]
        return validate_attribution_map(attribution)

    def stages(self) -> dict[str, np.ndarray]:
        """Expose shared superpixels for the walkthrough figure."""

        return {} if self._last_segments is None else {"segments": self._last_segments.copy()}

