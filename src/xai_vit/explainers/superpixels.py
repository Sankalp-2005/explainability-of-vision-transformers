"""Shared, cacheable SLIC superpixels for LIME and KernelSHAP."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import numpy as np
from lime.wrappers.scikit_image import SegmentationAlgorithm

_SegmentKey = tuple[str, int, float, float]
_memory_cache: ContextVar[dict[_SegmentKey, np.ndarray] | None] = ContextVar(
    "walkthrough_segments", default=None
)


@contextmanager
def memory_segment_cache() -> Iterator[None]:
    """Share temporary segmentation between explainers without a disk write."""
    token = _memory_cache.set({})
    try:
        yield
    finally:
        _memory_cache.reset(token)


def _validate_raw_image(x_raw: np.ndarray) -> np.ndarray:
    image = np.asarray(x_raw, dtype=np.float32)
    if image.shape != (224, 224, 3):
        raise ValueError(f"Expected raw image (224, 224, 3), got {image.shape}")
    if not np.isfinite(image).all() or image.min() < 0.0 or image.max() > 1.0:
        raise ValueError("Raw image must contain finite pixel values in [0, 1]")
    return image


def _validate_segments(segments: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    output = np.asarray(segments)
    if output.shape != image_shape:
        raise ValueError(f"Expected superpixels {image_shape}, got {output.shape}")
    if not np.issubdtype(output.dtype, np.integer) or np.any(output < 0):
        raise ValueError("Superpixel labels must be non-negative integers")
    if output.max(initial=0) > np.iinfo(np.int16).max:
        raise ValueError("Superpixel labels exceed int16 storage")
    return output.astype(np.int16, copy=False)


def _fallback_image_id(x_raw: np.ndarray) -> str:
    return hashlib.sha1(x_raw.tobytes()).hexdigest()[:16]


def load_or_create_segments(
    x_raw: np.ndarray,
    *,
    n_segments: int,
    compactness: float,
    sigma: float,
    cache_dir: str | Path | None = None,
    image_id: str | None = None,
    retry_single_region: bool = False,
) -> np.ndarray:
    """Return deterministic SLIC labels, loading/saving the protocol cache when configured."""

    image = _validate_raw_image(x_raw)
    if n_segments < 1:
        raise ValueError("n_segments must be positive")
    cache_path: Path | None = None
    memory = _memory_cache.get()
    key = None
    if memory is not None:
        key = (image_id or _fallback_image_id(image), n_segments, compactness, sigma)
        if key in memory:
            return memory[key]
    elif cache_dir is not None:
        resolved_id = image_id or _fallback_image_id(image)
        cache_path = Path(cache_dir) / f"{resolved_id}.npy"
        if cache_path.is_file():
            return _validate_segments(np.load(cache_path, allow_pickle=False), image.shape[:2])

    segmenter = SegmentationAlgorithm(
        "slic", n_segments=n_segments, compactness=compactness, sigma=sigma
    )
    segments = _validate_segments(segmenter(image), image.shape[:2])
    if retry_single_region and n_segments > 1 and segments.min() == segments.max():
        # A single region gives both perturbation methods a spatially uniform map.
        # Adaptive SLIC varies the compactness per region on highly textured images.
        adaptive_segmenter = SegmentationAlgorithm(
            "slic", n_segments=n_segments, compactness=compactness, sigma=sigma, slic_zero=True
        )
        segments = _validate_segments(adaptive_segmenter(image), image.shape[:2])
    if memory is not None and key is not None:
        memory[key] = segments
    elif cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache_path.with_suffix(f"{cache_path.suffix}.tmp")
        with temporary.open("wb") as handle:
            np.save(handle, segments, allow_pickle=False)
        temporary.replace(cache_path)
    return segments
