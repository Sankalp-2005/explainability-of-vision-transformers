"""Render the single-image F4 walkthrough from in-memory shared-core artifacts."""

# ruff: noqa: I001

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib
import numpy as np

from xai_vit.viz import METHOD_ORDER, SIGNED_METHODS, overlay_attribution
from xai_vit.walkthrough import WalkthroughResult

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt  # noqa: E402


_FRAME_PERCENTAGES = (0, 20, 40, 60, 80, 100)


def _ordered_methods(methods: Sequence[str]) -> list[str]:
    """Keep walkthrough files and charts in the study's stable method order."""

    remaining = set(methods)
    ordered = [method for method in METHOD_ORDER if method in remaining]
    ordered.extend(sorted(remaining - set(ordered)))
    return ordered


def _raw_image(value: np.ndarray, *, name: str) -> np.ndarray:
    image = np.asarray(value)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"{name} must be an HWC RGB image, got {image.shape}")
    if not np.isfinite(image).all():
        raise ValueError(f"{name} must contain only finite values")
    if image.dtype == np.uint8:
        return image.astype(np.float32) / 255.0
    image = image.astype(np.float32, copy=False)
    if image.min() < 0.0 or image.max() > 1.0:
        raise ValueError(f"{name} float values must be in [0, 1]")
    return image


def _attribution(value: np.ndarray, *, method: str) -> np.ndarray:
    map_values = np.asarray(value, dtype=np.float32)
    if map_values.shape != (224, 224):
        raise ValueError(f"{method} attribution must have shape (224, 224), got {map_values.shape}")
    if not np.isfinite(map_values).all():
        raise ValueError(f"{method} attribution must be finite")
    return map_values


def _save(figure: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return path


def _single_image(path: Path, image: np.ndarray, title: str) -> Path:
    figure, axis = plt.subplots(figsize=(5.0, 5.0), layout="constrained")
    axis.imshow(image)
    axis.set_title(title)
    axis.set_axis_off()
    return _save(figure, path)


def _patch_grid(path: Path, raw: np.ndarray, patch_size: int) -> Path:
    if patch_size < 1 or 224 % patch_size:
        raise ValueError("Walkthrough patch size must be a positive divisor of 224")
    grid_size = 224 // patch_size
    figure, axis = plt.subplots(figsize=(5.2, 5.2), layout="constrained")
    axis.imshow(raw)
    for position in range(0, 225, patch_size):
        axis.axhline(position - 0.5, color="white", linewidth=0.35, alpha=0.8)
        axis.axvline(position - 0.5, color="white", linewidth=0.35, alpha=0.8)
    axis.set_title(f"{grid_size} × {grid_size} ViT patch grid ({patch_size} px regions)")
    axis.set_axis_off()
    return _save(figure, path)


def _map_overlay(
    path: Path, raw: np.ndarray, attribution: np.ndarray, title: str, signed: bool
) -> Path:
    figure, axis = plt.subplots(figsize=(5.0, 5.0), layout="constrained")
    axis.imshow(overlay_attribution(raw, attribution, signed=signed))
    axis.set_title(title)
    axis.set_axis_off()
    return _save(figure, path)


def _segments(result: WalkthroughResult) -> np.ndarray | None:
    for method in ("lime", "shap"):
        stage = result.stages.get(method, {}).get("segments")
        if stage is not None:
            segments = np.asarray(stage)
            if segments.shape != (224, 224) or not np.isfinite(segments).all():
                raise ValueError("Superpixel stage must be finite with shape (224, 224)")
            return segments
    return None


def _raw_baseline(result: WalkthroughResult) -> np.ndarray:
    """Resolve the display-space baseline from the shared preprocessing metadata."""

    try:
        mean = np.asarray(result.data_cfg["mean"], dtype=np.float32)
        std = np.asarray(result.data_cfg["std"], dtype=np.float32)
    except KeyError as exc:
        raise ValueError("Walkthrough data_cfg must include mean and std") from exc
    if (
        mean.shape != (3,)
        or std.shape != (3,)
        or not np.isfinite(mean).all()
        or not np.isfinite(std).all()
    ):
        raise ValueError("Walkthrough mean and std must be finite RGB triples")
    baseline_value = float(getattr(result, "baseline_value", 0.0))
    if not np.isfinite(baseline_value):
        raise ValueError("Walkthrough baseline value must be finite")
    return np.clip(mean + baseline_value * std, 0.0, 1.0)


def _mask_for_percent(attribution: np.ndarray, percent: int, patch_size: int) -> np.ndarray:
    if patch_size < 1 or 224 % patch_size:
        raise ValueError("Walkthrough patch size must be a positive divisor of 224")
    grid_size = 224 // patch_size
    patch_scores = attribution.reshape(grid_size, patch_size, grid_size, patch_size).sum(
        axis=(1, 3)
    )
    order = np.argsort(-patch_scores.reshape(-1), kind="stable")
    region_count = order.size
    selected = int(round(percent * region_count / 100.0))
    patches = np.zeros(region_count, dtype=bool)
    patches[order[:selected]] = True
    return np.repeat(
        np.repeat(patches.reshape(grid_size, grid_size), patch_size, axis=0), patch_size, axis=1
    )


def _perturbation_strip(
    path: Path,
    raw: np.ndarray,
    attribution: np.ndarray,
    baseline: np.ndarray,
    *,
    method: str,
    direction: str,
    patch_size: int,
) -> Path:
    if direction not in {"deletion", "insertion"}:
        raise ValueError(f"Unknown walkthrough direction: {direction}")
    figure, axes = plt.subplots(
        1, len(_FRAME_PERCENTAGES), figsize=(14.0, 2.8), layout="constrained"
    )
    for axis, percent in zip(axes, _FRAME_PERCENTAGES, strict=True):
        selected = _mask_for_percent(attribution, percent, patch_size)
        if direction == "deletion":
            frame = np.where(selected[..., None], baseline, raw)
        else:
            frame = np.where(selected[..., None], raw, baseline)
        axis.imshow(frame)
        axis.set_title(f"{percent}%")
        axis.set_axis_off()
    wording = "removed" if direction == "deletion" else "inserted"
    figure.suptitle(f"{method}: most supportive ViT patches {wording}")
    return _save(figure, path)


def _curve(value: np.ndarray, *, method: str, direction: str, point_count: int) -> np.ndarray:
    curve = np.asarray(value, dtype=np.float32).reshape(-1)
    if curve.shape != (point_count,) or not np.isfinite(curve).all():
        raise ValueError(
            f"{direction} curve for {method} must be finite with shape ({point_count},)"
        )
    return curve


def _curves_figure(
    result: WalkthroughResult, methods: Sequence[str], path: Path, patch_size: int
) -> Path:
    point_count = (224 // patch_size) ** 2 + 1
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), layout="constrained")
    x_values = np.linspace(0.0, 1.0, point_count)
    for axis, curves_by_method, title, note in (
        (axes[0], result.deletion, "Deletion", "lower is better"),
        (axes[1], result.insertion, "Insertion", "higher is better"),
    ):
        for method in methods:
            if method not in curves_by_method:
                raise ValueError(f"Walkthrough has no {title.lower()} curve for {method}")
            curve = _curve(
                curves_by_method[method],
                method=method,
                direction=title.lower(),
                point_count=point_count,
            )
            axis.plot(
                x_values,
                curve,
                label="random (reference)" if method == "random" else method,
                linestyle="--" if method == "random" else "-",
                linewidth=2,
            )
        axis.set_title(f"{title} ({note})")
        axis.set_xlabel("Fraction of 196 ViT patches")
        axis.set_ylabel("Explained-class softmax probability")
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1.0)
        axis.grid(alpha=0.25)
        axis.legend(fontsize="small")
    return _save(figure, path)


def render_walkthrough(result: WalkthroughResult, out: str | Path) -> list[Path]:
    """Write F4's per-stage PNGs for the selected methods of one walkthrough result."""

    output_dir = Path(out)
    output_dir.mkdir(parents=True, exist_ok=True)
    input_rgb = _raw_image(result.input_rgb, name="input_rgb")
    raw = _raw_image(result.x_raw, name="x_raw")
    if raw.shape != (224, 224, 3):
        raise ValueError(f"x_raw must have shape (224, 224, 3), got {raw.shape}")
    patch_size = int(result.patch_size)
    if patch_size < 1 or 224 % patch_size:
        raise ValueError("Walkthrough patch size must be a positive divisor of 224")
    normalized = np.asarray(result.normalized_input, dtype=np.float32)
    if normalized.shape != (1, 3, 224, 224) or not np.isfinite(normalized).all():
        raise ValueError("normalized_input must be finite with shape (1, 3, 224, 224)")

    maps = {method: _attribution(value, method=method) for method, value in result.maps.items()}
    if not maps:
        raise ValueError("Walkthrough has no selected attribution maps")
    methods = _ordered_methods(list(maps))
    written = [
        _single_image(output_dir / "01_input.png", input_rgb, "Original input"),
        _single_image(
            output_dir / "02_preprocessed_224.png", raw, "Checkpoint resize/crop (224 × 224)"
        ),
        _patch_grid(output_dir / "03_patch_grid.png", raw, patch_size),
    ]

    rollout_stages: Mapping[str, np.ndarray] = result.stages.get("rollout", {})
    if "rollout" in maps:
        for layer in ("L1", "L4", "L8", "L12"):
            if layer in rollout_stages:
                stage = _attribution(rollout_stages[layer], method=f"rollout {layer}")
                written.append(
                    _map_overlay(
                        output_dir / f"04_rollout_{layer}.png",
                        raw,
                        stage,
                        f"Attention Rollout {layer}",
                        signed=False,
                    )
                )
        final = rollout_stages.get("final", maps["rollout"])
        written.append(
            _map_overlay(
                output_dir / "04_rollout_final.png",
                raw,
                _attribution(final, method="rollout final"),
                "Attention Rollout final",
                signed=False,
            )
        )

    map_outputs = {
        "gradcam": ("05_gradcam.png", "Grad-CAM"),
        "ig": ("06_ig_signed.png", "Integrated Gradients (signed)"),
        "lrp": ("07_lrp.png", "Chefer LRP"),
        "lime": ("09_lime.png", "LIME (signed)"),
        "shap": ("10_shap.png", "KernelSHAP (signed)"),
    }
    for method, (filename, title) in map_outputs.items():
        if method in maps:
            written.append(
                _map_overlay(
                    output_dir / filename,
                    raw,
                    maps[method],
                    title,
                    signed=method in SIGNED_METHODS,
                )
            )

    superpixels = _segments(result)
    if {"lime", "shap"}.intersection(maps) and superpixels is None:
        raise ValueError(
            "LIME or KernelSHAP was selected but its shared superpixel stage is absent"
        )
    if superpixels is not None:
        figure, axis = plt.subplots(figsize=(5.0, 5.0), layout="constrained")
        axis.imshow(superpixels, cmap="tab20", interpolation="nearest")
        axis.set_title("Shared LIME / KernelSHAP SLIC superpixels")
        axis.set_axis_off()
        written.append(_save(figure, output_dir / "08_superpixels.png"))

    baseline = _raw_baseline(result)
    for method in methods:
        if method not in result.deletion or method not in result.insertion:
            raise ValueError(f"Walkthrough has no complete insertion/deletion curves for {method}")
        written.extend(
            (
                _perturbation_strip(
                    output_dir / f"11_deletion_strip_{method}.png",
                    raw,
                    maps[method],
                    baseline,
                    method=method,
                    direction="deletion",
                    patch_size=patch_size,
                ),
                _perturbation_strip(
                    output_dir / f"12_insertion_strip_{method}.png",
                    raw,
                    maps[method],
                    baseline,
                    method=method,
                    direction="insertion",
                    patch_size=patch_size,
                ),
            )
        )
    written.append(_curves_figure(result, methods, output_dir / "13_curves.png", patch_size))
    return written
