"""Static figures for the cached ViT explanation experiment outputs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from hashlib import sha256
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.patches import Patch

METHOD_ORDER = ("rollout", "gradcam", "ig", "lrp", "lime", "shap", "random")
SIGNED_METHODS = frozenset({"ig", "lime", "shap"})
FAMILY_BY_METHOD = {
    "rollout": "attention",
    "gradcam": "gradient",
    "ig": "gradient",
    "lrp": "gradient",
    "lime": "perturbation",
    "shap": "perturbation",
    "random": "reference",
}
FAMILY_COLOURS = {
    "attention": "#4c78a8",
    "gradient": "#f58518",
    "perturbation": "#54a24b",
    "reference": "#7f7f7f",
}


def _base_path(destination: str | Path) -> Path:
    path = Path(destination)
    if path.suffix:
        path = path.with_suffix("")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _save_figure(figure: plt.Figure, destination: str | Path) -> tuple[Path, Path]:
    base = _base_path(destination)
    png = base.with_suffix(".png")
    pdf = base.with_suffix(".pdf")
    figure.savefig(png, dpi=200, bbox_inches="tight")
    figure.savefig(pdf, bbox_inches="tight")
    plt.close(figure)
    return png, pdf


def _ordered_names(names: Sequence[str]) -> list[str]:
    remaining = set(names)
    ordered = [name for name in METHOD_ORDER if name in remaining]
    ordered.extend(sorted(remaining - set(ordered)))
    return ordered


def _as_raw_image(image: np.ndarray) -> np.ndarray:
    raw = np.asarray(image, dtype=np.float32)
    if raw.ndim != 3 or raw.shape[2] != 3:
        raise ValueError(f"Expected raw HWC RGB image, got {raw.shape}")
    if not np.isfinite(raw).all() or raw.min() < 0.0 or raw.max() > 1.0:
        raise ValueError("Raw image must be finite and in [0, 1]")
    return raw


def _as_map(attribution: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    values = np.asarray(attribution, dtype=np.float32)
    if values.shape != image_shape:
        raise ValueError(f"Expected attribution shape {image_shape}, got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("Attribution map must be finite")
    return values


def overlay_attribution(
    image: np.ndarray,
    attribution: np.ndarray,
    *,
    signed: bool,
    alpha: float = 0.5,
) -> np.ndarray:
    """Overlay one map without changing its values or normalising experiment inputs."""

    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    raw = _as_raw_image(image)
    values = _as_map(attribution, raw.shape[:2])
    if signed:
        bound = float(np.max(np.abs(values)))
        normaliser = (
            Normalize(0.0, 1.0)
            if bound == 0.0
            else TwoSlopeNorm(vmin=-bound, vcenter=0.0, vmax=bound)
        )
        cmap = matplotlib.colormaps["coolwarm"]
    else:
        lower, upper = float(values.min()), float(values.max())
        normaliser = Normalize(0.0, 1.0) if lower == upper else Normalize(lower, upper)
        cmap = matplotlib.colormaps["inferno"]
    heat = cmap(normaliser(values))[..., :3].astype(np.float32, copy=False)
    return ((1.0 - alpha) * raw + alpha * heat).astype(np.float32, copy=False)


def save_qualitative_grid(
    examples: Sequence[tuple[str, np.ndarray, Mapping[str, np.ndarray]]],
    destination: str | Path,
    *,
    methods: Sequence[str] = METHOD_ORDER,
    alpha: float = 0.5,
) -> tuple[Path, Path]:
    """Save F1: input plus method overlays for up to eight fixed example images."""

    selected = tuple(methods)
    if not examples or len(examples) > 8:
        raise ValueError("F1 requires between one and eight fixed example images")
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("methods must be non-empty and contain no duplicates")
    figure, axes = plt.subplots(
        len(examples),
        len(selected) + 1,
        figsize=(2.2 * (len(selected) + 1), 2.2 * len(examples)),
        squeeze=False,
        layout="constrained",
    )
    for row, (image_id, image, maps) in enumerate(examples):
        raw = _as_raw_image(image)
        axes[row, 0].imshow(raw)
        axes[row, 0].set_ylabel(image_id, rotation=0, ha="right", va="center")
        for column, method in enumerate(selected, start=1):
            if method not in maps:
                raise ValueError(f"Missing {method!r} attribution for example {image_id!r}")
            axes[row, column].imshow(
                overlay_attribution(raw, maps[method], signed=method in SIGNED_METHODS, alpha=alpha)
            )
        for axis in axes[row]:
            axis.set_axis_off()
    for column, title in enumerate(("input", *selected)):
        axes[0, column].set_title(title)
    return _save_figure(figure, destination)


def _derived_seed(seed: int, *parts: str) -> int:
    payload = "\0".join((str(seed), *parts)).encode("utf-8")
    return int.from_bytes(sha256(payload).digest()[:8], byteorder="little", signed=False)


def mean_curve_ci(
    curves: np.ndarray,
    *,
    n_boot: int,
    alpha: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return mean and percentile bootstrap confidence bands for batched curves."""

    values = np.asarray(curves, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 2:
        raise ValueError("curves must have shape (N, points) with at least two points")
    if not np.isfinite(values).all():
        raise ValueError("curves must be finite")
    if n_boot < 1 or not 0.0 < alpha < 1.0:
        raise ValueError("n_boot must be positive and alpha must be in (0, 1)")
    mean = values.mean(axis=0)
    if values.shape[0] == 1:
        return mean, mean.copy(), mean.copy()

    generator = np.random.default_rng(seed)
    estimates = np.empty((n_boot, values.shape[1]), dtype=np.float64)
    max_working_elements = 16_000_000
    batch_size = max(1, min(n_boot, max_working_elements // values.size))
    for start in range(0, n_boot, batch_size):
        stop = min(start + batch_size, n_boot)
        indices = generator.integers(0, values.shape[0], size=(stop - start, values.shape[0]))
        estimates[start:stop] = values[indices].mean(axis=1)
    lower, upper = np.quantile(estimates, (alpha / 2.0, 1.0 - alpha / 2.0), axis=0)
    return mean, lower, upper


def _family(method: str, families: Mapping[str, str] | None) -> str:
    if families is not None and method in families:
        return families[method]
    return FAMILY_BY_METHOD.get(method, "reference")


def _colour(method: str, families: Mapping[str, str] | None) -> str:
    return FAMILY_COLOURS.get(_family(method, families), FAMILY_COLOURS["reference"])


def save_mean_curve_figure(
    curves_by_method: Mapping[str, Mapping[str, np.ndarray]],
    destination: str | Path,
    *,
    families: Mapping[str, str] | None = None,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[Path, Path]:
    """Save F2: mean deletion and insertion curves with bootstrap confidence bands."""

    if not curves_by_method:
        raise ValueError("At least one method's curves are required")
    methods = _ordered_names(list(curves_by_method))
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    directions = (("deletion", "Deletion probability", "lower is better"),
                  ("insertion", "Insertion probability", "higher is better"))
    expected_points: int | None = None
    for axis, (direction, title, direction_note) in zip(axes, directions, strict=True):
        for method in methods:
            method_curves = curves_by_method[method]
            if direction not in method_curves:
                raise ValueError(f"Missing {direction!r} curves for method {method!r}")
            values = np.asarray(method_curves[direction], dtype=np.float32)
            if expected_points is None:
                expected_points = values.shape[1] if values.ndim == 2 else None
            if values.ndim != 2 or values.shape[1] != expected_points:
                raise ValueError("Every method and direction must share one curve-point count")
            mean, lower, upper = mean_curve_ci(
                values,
                n_boot=n_boot,
                alpha=alpha,
                seed=_derived_seed(seed, method, direction),
            )
            x_values = np.linspace(0.0, 1.0, values.shape[1])
            colour = _colour(method, families)
            line_style = "--" if method == "random" else "-"
            label = "random (reference)" if method == "random" else method
            axis.plot(x_values, mean, color=colour, linestyle=line_style, linewidth=2, label=label)
            axis.fill_between(x_values, lower, upper, color=colour, alpha=0.16, linewidth=0)
        axis.set_title(f"{title} ({direction_note})")
        axis.set_xlabel("Fraction of ViT patches")
        axis.set_ylabel("Explained-class softmax probability")
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1.0)
        axis.grid(alpha=0.25)
        axis.legend(fontsize="small")
    return _save_figure(figure, destination)


def _summary_index(
    rows: Sequence[Mapping[str, Any]], metrics: Sequence[str]
) -> dict[str, dict[str, Mapping[str, Any]]]:
    output: dict[str, dict[str, Mapping[str, Any]]] = {metric: {} for metric in metrics}
    for row in rows:
        metric = row.get("metric")
        method = row.get("method")
        if metric not in output or not isinstance(method, str) or not method:
            continue
        if method in output[metric]:
            raise ValueError(f"Duplicate summary row for {method}/{metric}")
        for key in ("mean", "ci_low", "ci_high", "family"):
            if key not in row:
                raise ValueError(f"Summary row for {method}/{metric} lacks {key!r}")
        output[metric][method] = row
    if any(not values for values in output.values()):
        raise ValueError("No summary data was supplied for every requested metric")
    return output


def save_auc_bar_figure(
    summary: Sequence[Mapping[str, Any]],
    destination: str | Path,
    *,
    metrics: Sequence[str] = ("deletion_auc", "insertion_auc", "ins_minus_del"),
) -> tuple[Path, Path]:
    """Save F3: AUC summary bars with bootstrap intervals coloured by method family."""

    metric_names = tuple(metrics)
    if not metric_names or len(set(metric_names)) != len(metric_names):
        raise ValueError("metrics must be non-empty and contain no duplicates")
    indexed = _summary_index(list(summary), metric_names)
    shared_methods = set.intersection(*(set(indexed[metric]) for metric in metric_names))
    methods = _ordered_names(sorted(shared_methods))
    if not methods:
        raise ValueError("No method is represented for every requested metric")

    figure, axes = plt.subplots(
        1,
        len(metric_names),
        figsize=(4.6 * len(metric_names), 4.8),
        layout="constrained",
    )
    axes_array = np.atleast_1d(axes)
    titles = {
        "deletion_auc": "Deletion AUC (lower is better)",
        "insertion_auc": "Insertion AUC (higher is better)",
        "ins_minus_del": "Insertion − deletion AUC",
    }
    for axis, metric in zip(axes_array, metric_names, strict=True):
        records = [indexed[metric][method] for method in methods]
        means = np.asarray([float(record["mean"]) for record in records], dtype=np.float64)
        low = np.asarray([float(record["ci_low"]) for record in records], dtype=np.float64)
        high = np.asarray([float(record["ci_high"]) for record in records], dtype=np.float64)
        if not (np.isfinite(means).all() and np.isfinite(low).all() and np.isfinite(high).all()):
            raise ValueError("Summary values must be finite")
        if np.any(low > means) or np.any(high < means):
            raise ValueError("Confidence intervals must enclose their means")
        colours = [
            FAMILY_COLOURS.get(str(record["family"]), FAMILY_COLOURS["reference"])
            for record in records
        ]
        x_values = np.arange(len(methods))
        axis.bar(
            x_values,
            means,
            color=colours,
            yerr=np.vstack((means - low, high - means)),
            capsize=3,
        )
        axis.set_xticks(x_values, methods, rotation=40, ha="right")
        axis.set_ylabel("AUC")
        axis.set_title(titles.get(metric, metric))
        axis.grid(axis="y", alpha=0.25)
    families = []
    for method in methods:
        family = str(indexed[metric_names[0]][method]["family"])
        if family not in families:
            families.append(family)
    figure.legend(
        handles=[
            Patch(color=FAMILY_COLOURS.get(family, FAMILY_COLOURS["reference"]), label=family)
            for family in families
        ],
        loc="upper center",
        ncol=len(families),
    )
    return _save_figure(figure, destination)
