"""Validated, presentation-only artifacts for fast local Recent-image examples.

The benchmark owns ``results/``.  This module deliberately writes outside that
tree so a prepared demo can never be confused with a benchmark observation.
Each archive contains a complete :class:`~xai_vit.walkthrough.WalkthroughResult`
and is keyed by decoded RGB pixels, the resolved configuration, ordered methods,
and target policy.  A cache mismatch is a miss, never a silent approximation.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from base64 import b64encode
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image

from xai_vit.config import AppConfig
from xai_vit.evaluate.insertion_deletion import patch_scores
from xai_vit.explainers.base import validate_attribution_map
from xai_vit.explainers.registry import EXPLAINERS, available_names
from xai_vit.reproducibility import config_sha256
from xai_vit.walkthrough import (
    ImageInput,
    Prediction,
    WalkthroughEngine,
    WalkthroughResult,
    run_walkthrough,
    sampled_patch_counts,
)

CACHE_SCHEMA_VERSION = 1
WEB_PAYLOAD_SCHEMA_VERSION = 1
GALLERY_ARTIFACT_KIND = "presentation_demo_gallery"
DEFAULT_GALLERY_ID = "original-cat"
FAST_LIVE_METHODS = ("rollout", "gradcam")
SLOW_LIVE_METHODS = frozenset(("lime", "shap"))

# These browser-only milestones reveal real recorded perturbation outcomes in
# a compact guided audit.  They deliberately reuse the saved 197-point curves
# rather than invoking a model while a presentation is running.
TRACE_CHALLENGE_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
TRACE_CONSENSUS_TOP_FRACTION = 0.20

WEB_METHOD_LABELS = {
    "rollout": "Attention Rollout",
    "gradcam": "Grad-CAM",
    "ig": "Integrated Gradients",
    "lrp": "Transformer LRP",
    "lime": "LIME",
    "shap": "KernelSHAP",
}
WEB_METHOD_EXPLANATIONS = {
    "rollout": (
        "Tracks how attention propagates through the transformer. It is class-agnostic, "
        "so it shows where the model attends overall."
    ),
    "gradcam": (
        "Uses gradients for the predicted class to identify feature locations that most "
        "influence the final score."
    ),
    "ig": (
        "Accumulates the predicted-class gradient from a neutral baseline to the image, "
        "revealing supporting and opposing evidence."
    ),
    "lrp": (
        "Back-propagates relevance for the predicted class through the transformer to show "
        "where its score is assigned."
    ),
    "lime": (
        "Perturbs coherent image regions and fits a local explanation of how those regions "
        "change the predicted-class probability."
    ),
    "shap": (
        "Estimates each image region's contribution to the predicted-class probability across "
        "different region combinations."
    ),
}
WEB_FAMILY_LABELS = {
    "attention": "Attention",
    "gradient": "Gradient & relevance",
    "perturbation": "Perturbation",
    "reference": "Reference",
}

_GALLERY_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
_ARCHIVE_FIELDS = frozenset(
    {
        "archive_key",
        "baseline_value",
        "cache_schema_version",
        "config_sha256",
        "data_cfg_json",
        "deletion",
        "deletion_auc",
        "device",
        "families_json",
        "image_sha256",
        "input_rgb",
        "insertion",
        "insertion_auc",
        "maps",
        "methods",
        "normalized_input",
        "patch_size",
        "runtime_s",
        "source_id",
        "stages_json",
        "target_idx",
        "target_policy",
        "target_probability",
        "top5_indices",
        "top5_probabilities",
        "x_raw",
    }
)


@dataclass(frozen=True, slots=True)
class CacheIdentity:
    """The exact invocation represented by one walkthrough archive."""

    key: str
    image_sha256: str
    config_sha256: str
    methods: tuple[str, ...]
    target_policy: str
    target_idx: int | None
    baseline_value: float
    patch_size: int
    curve_patch_counts: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class CacheWrite:
    """A completed gallery precomputation and whether it reused an archive."""

    result: WalkthroughResult
    path: Path
    reused: bool


def default_cache_root() -> Path:
    """Return the project-local cache root, intentionally outside ``results/``."""

    return Path(__file__).resolve().parents[2] / "demo_cache"


def _decoded_rgb(image: ImageInput) -> np.ndarray:
    """Read a stable RGB pixel buffer without depending on file encoding metadata."""

    if isinstance(image, Image.Image):
        rgb = image.convert("RGB").copy()
    else:
        with Image.open(Path(image)) as opened:
            rgb = opened.convert("RGB").copy()
    pixels = np.asarray(rgb, dtype=np.uint8)
    if pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError(f"Demo cache expects an RGB image, got shape {pixels.shape}")
    return np.ascontiguousarray(pixels)


def _hash_rgb(pixels: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(b"xai_vit_demo_cache_rgb_v1\x00")
    digest.update(np.asarray(pixels.shape, dtype="<i8").tobytes())
    digest.update(np.ascontiguousarray(pixels).tobytes())
    return digest.hexdigest()


def image_sha256(image: ImageInput) -> str:
    """Fingerprint decoded RGB pixels, so image re-encodes share a valid cache."""

    return _hash_rgb(_decoded_rgb(image))


def _normalise_methods(config: AppConfig, methods: Sequence[str] | None) -> tuple[str, ...]:
    selected = tuple(
        [*config.explain.methods, config.explain.reference] if methods is None else methods
    )
    if not selected:
        raise ValueError("At least one explainer must be selected")
    if len(set(selected)) != len(selected):
        raise ValueError("Explainer names must not be repeated")
    unknown = set(selected) - set(available_names())
    if unknown:
        raise ValueError(
            f"Unknown explainer(s): {', '.join(sorted(unknown))}. "
            f"Choose from {', '.join(available_names())}"
        )
    return selected


def cache_identity(
    config: AppConfig,
    image: ImageInput,
    methods: Sequence[str] | None = None,
    *,
    target_idx: int | None = None,
    curve_intervals: int | None = None,
) -> CacheIdentity:
    """Return a strict identity for one full walkthrough invocation."""

    if target_idx is not None and int(target_idx) < 0:
        raise ValueError("target_idx must be non-negative")
    selected = _normalise_methods(config, methods)
    target_policy = "predicted" if target_idx is None else "explicit"
    baseline_value = float(config.baseline.value)
    patch_size = int(config.eval.patch_size)
    if patch_size < 1 or 224 % patch_size:
        raise ValueError("eval.patch_size must be a positive divisor of 224")
    resolved_config = config_sha256(config)
    resolved_image = image_sha256(image)
    payload = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "image_sha256": resolved_image,
        "config_sha256": resolved_config,
        "methods": list(selected),
        "target_policy": target_policy,
        "target_idx": None if target_idx is None else int(target_idx),
        "baseline_value": baseline_value,
        "patch_size": patch_size,
    }
    counts = sampled_patch_counts(patch_size, curve_intervals)
    if counts is not None:
        payload["curve_patch_counts"] = counts
    key = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return CacheIdentity(
        key=key,
        image_sha256=resolved_image,
        config_sha256=resolved_config,
        methods=selected,
        target_policy=target_policy,
        target_idx=None if target_idx is None else int(target_idx),
        baseline_value=baseline_value,
        patch_size=patch_size,
        curve_patch_counts=counts,
    )


def has_expensive_live_method(methods: Sequence[str]) -> bool:
    """Whether a live request includes a deliberately opt-in CPU-heavy method."""

    return bool(set(methods) & SLOW_LIVE_METHODS)


def _shared_web_samples(config: AppConfig) -> int | None:
    """Return a public slider value only when both perturbation methods share it."""

    lime_samples = int(config.lime.num_samples)
    shap_samples = int(config.shap.nsamples)
    if lime_samples < 1 or lime_samples != shap_samples:
        return None
    return lime_samples


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _cache_root(root: str | Path | None) -> Path:
    return default_cache_root() if root is None else Path(root)


def upload_archive_path(root: Path, identity: CacheIdentity) -> Path:
    return root / "uploads" / identity.image_sha256 / f"{identity.key}.npz"


def _validate_gallery_id(gallery_id: str) -> str:
    if not _GALLERY_ID.fullmatch(gallery_id):
        raise ValueError("gallery_id may contain only letters, digits, underscores, and hyphens")
    return gallery_id


def _gallery_archive_path(root: Path, gallery_id: str, identity: CacheIdentity) -> Path:
    return root / "gallery" / _validate_gallery_id(gallery_id) / f"{identity.key}.npz"


def _web_payload_path(root: Path, gallery_id: str, identity: CacheIdentity) -> Path:
    """Return the sidecar payload path for one curated presentation result."""

    return root / "web" / _validate_gallery_id(gallery_id) / f"{identity.key}.json"


def _png_data_uri(image: np.ndarray) -> str:
    """Encode one uint8 RGB browser image without relying on a live web renderer."""

    pixels = np.asarray(image)
    if pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.dtype != np.uint8:
        raise ValueError("Web payload images must be uint8 RGB arrays")
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")


def _web_label(index: int) -> str:
    """Resolve a readable ImageNet label while retaining a safe fallback."""

    try:
        from timm.data import ImageNetInfo

        description = ImageNetInfo().index_to_description(int(index))
    except (AttributeError, ImportError, IndexError, KeyError):
        description = "ImageNet class"
    return f"{int(index)}: {description}"


def _normalised_preview(result: WalkthroughResult) -> np.ndarray:
    """Reconstruct the 224px model input for the product workspace."""

    tensor = np.asarray(result.normalized_input, dtype=np.float32)
    mean = np.asarray(result.data_cfg["mean"], dtype=np.float32)
    std = np.asarray(result.data_cfg["std"], dtype=np.float32)
    pixels = np.clip(tensor[0].transpose(1, 2, 0) * std + mean, 0.0, 1.0)
    return np.round(pixels * 255.0).astype(np.uint8)


def _trace_patch_order(attribution: np.ndarray, *, patch_size: int) -> list[int]:
    """Return the benchmark's signed, row-major patch order for a browser audit."""

    values = validate_attribution_map(np.asarray(attribution))
    if patch_size < 1 or 224 % patch_size:
        raise ValueError("Walkthrough patch size must be a positive divisor of 224")
    scores = patch_scores(values[None], patch_size=patch_size)[0]
    # This is intentionally the same descending signed ordering as the
    # reference insertion/deletion implementation.
    return [int(index) for index in np.argsort(-scores).tolist()]


def _trace_baseline_rgb(result: WalkthroughResult) -> list[int]:
    """Convert the shared normalized masking baseline into model-view RGB."""

    mean = np.asarray(result.data_cfg["mean"], dtype=np.float32)
    std = np.asarray(result.data_cfg["std"], dtype=np.float32)
    if mean.shape != (3,) or std.shape != (3,):
        raise ValueError("Walkthrough preprocessing must provide three-channel mean and std")
    pixels = np.clip(mean + float(result.baseline_value) * std, 0.0, 1.0)
    return [int(value) for value in np.round(pixels * 255.0).astype(np.uint8).tolist()]


def _trace_milestones(region_count: int) -> list[dict[str, float | int]]:
    """Choose exact patch counts for the guided counterfactual reveal."""

    if region_count < 1:
        raise ValueError("Walkthrough must contain at least one ViT patch")
    counts = tuple(int(round(fraction * region_count)) for fraction in TRACE_CHALLENGE_FRACTIONS)
    if counts[0] != 0 or counts[-1] != region_count or len(set(counts)) != len(counts):
        raise ValueError("TRACE milestone fractions do not resolve to unique patch counts")
    return [
        {"fraction": float(count / region_count), "patch_count": int(count)} for count in counts
    ]


def _trace_curve_values(
    values: np.ndarray, milestones: Sequence[dict[str, float | int]], *, point_counts: Sequence[int]
) -> list[float]:
    """Extract finite recorded probabilities at the fixed trace milestones."""

    curve = np.asarray(values, dtype=np.float32)
    if curve.shape != (len(point_counts),) or not np.isfinite(curve).all():
        raise ValueError("Walkthrough curve is invalid for TRACE milestone extraction")
    index = {count: position for position, count in enumerate(point_counts)}
    return [float(curve[index[int(milestone["patch_count"])]]) for milestone in milestones]


def build_trace_payload(result: WalkthroughResult, methods: Sequence[str]) -> dict[str, object]:
    """Build compact, factual inputs for the guided TRACE audit experience.

    The browser receives the exact patch ranking and probabilities already used
    in the saved walkthrough.  It can therefore render a visual evidence
    challenge from the model-view preview without loading a model or inventing
    a new score at presentation time.
    """

    patch_size = int(result.patch_size)
    if patch_size < 1 or 224 % patch_size:
        raise ValueError("Walkthrough patch size must be a positive divisor of 224")
    rows = 224 // patch_size
    region_count = rows * rows
    counts = result.curve_patch_counts or range(region_count + 1)
    milestones = [
        item for item in _trace_milestones(region_count) if item["patch_count"] in counts
    ]
    orders = {
        method: _trace_patch_order(result.maps[method], patch_size=patch_size)
        for method in methods
    }
    challenge_methods: dict[str, dict[str, object]] = {}
    for method in methods:
        challenge_methods[method] = {
            "patch_order": orders[method],
            "deletion_probabilities": _trace_curve_values(
                result.deletion[method], milestones, point_counts=counts
            ),
            "insertion_probabilities": _trace_curve_values(
                result.insertion[method], milestones, point_counts=counts
            ),
        }

    eligible_methods = [
        method for method in methods if bool(EXPLAINERS[method].class_specific)
    ]
    top_patch_count = max(1, int(np.ceil(region_count * TRACE_CONSENSUS_TOP_FRACTION)))
    agreement = np.zeros(region_count, dtype=np.int16)
    for method in eligible_methods:
        agreement[np.asarray(orders[method][:top_patch_count], dtype=np.int64)] += 1

    best_deletion_method = min(methods, key=lambda method: result.deletion_auc[method])
    best_insertion_method = max(methods, key=lambda method: result.insertion_auc[method])
    return {
        "token_grid": {
            "rows": rows,
            "columns": rows,
            "patch_size": patch_size,
            "patch_count": region_count,
        },
        "challenge": {
            "baseline_rgb": _trace_baseline_rgb(result),
            "milestones": milestones,
            "methods": challenge_methods,
        },
        "consensus": {
            "top_fraction": TRACE_CONSENSUS_TOP_FRACTION,
            "top_patch_count": top_patch_count,
            "eligible_methods": eligible_methods,
            "agreement_counts": [int(value) for value in agreement.tolist()],
            "max_agreement": int(agreement.max()),
        },
        "verdict": {
            "available_method_count": len(methods),
            "class_specific_method_count": len(eligible_methods),
            "best_deletion_method": best_deletion_method,
            "best_insertion_method": best_insertion_method,
            "shared_top_patch_count": int(np.count_nonzero(agreement >= 2)),
        },
    }


def _web_payload(result: WalkthroughResult, *, samples: int) -> dict[str, object]:
    """Render a compact browser payload at preparation time, never request time."""

    from xai_vit.viz import SIGNED_METHODS, overlay_attribution

    methods = tuple(method for method in result.maps if method in WEB_METHOD_LABELS)
    rendered_methods: list[dict[str, object]] = []
    for method in methods:
        overlay = overlay_attribution(
            result.x_raw,
            result.maps[method],
            signed=method in SIGNED_METHODS,
        )
        rendered_methods.append(
            {
                "name": method,
                "label": WEB_METHOD_LABELS[method],
                "family": WEB_FAMILY_LABELS.get(
                    result.families[method], result.families[method]
                ),
                "description": WEB_METHOD_EXPLANATIONS[method],
                "signed": method in SIGNED_METHODS,
                "overlay": _png_data_uri(np.round(overlay * 255.0).astype(np.uint8)),
                "deletion_auc": float(result.deletion_auc[method]),
                "insertion_auc": float(result.insertion_auc[method]),
                "runtime_s": float(result.runtime_s[method]),
            }
        )
    point_count = len(next(iter(result.deletion.values())))
    return {
        "schema_version": WEB_PAYLOAD_SCHEMA_VERSION,
        "samples": samples,
        "normalized_preview": _png_data_uri(_normalised_preview(result)),
        "prediction": {
            "label": _web_label(result.target_idx),
            "probability": float(result.target_probability),
            "top5": [
                {
                    "label": _web_label(prediction.index),
                    "probability": float(prediction.probability),
                }
                for prediction in result.top5
            ],
        },
        "methods": rendered_methods,
        "curves": {
            "x": [float(value) for value in np.linspace(0.0, 1.0, point_count)],
            "deletion": {
                method: [float(value) for value in result.deletion[method]] for method in methods
            },
            "insertion": {
                method: [float(value) for value in result.insertion[method]] for method in methods
            },
        },
        # Optional and additive: v1 readers may ignore TRACE while newer
        # product surfaces can provide a guided, truthful analysis reveal.
        "trace": build_trace_payload(result, methods),
    }


def _write_web_payload(
    root: Path,
    gallery_id: str,
    identity: CacheIdentity,
    result: WalkthroughResult,
    *,
    samples: int,
) -> Path:
    """Atomically write the browser-ready sidecar for one validated result."""

    destination = _web_payload_path(root, gallery_id, identity)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.stem}.{uuid4().hex}.tmp.json")
    try:
        temporary.write_text(
            json.dumps(
                _web_payload(result, samples=samples),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination


def _scalar(archive: np.lib.npyio.NpzFile, field: str) -> object:
    value = np.asarray(archive[field])
    if value.shape != ():
        raise ValueError(f"Demo cache field {field!r} must be a scalar")
    return value.item()


def _scalar_string(archive: np.lib.npyio.NpzFile, field: str) -> str:
    value = _scalar(archive, field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Demo cache field {field!r} must be a non-empty string")
    return value


def _scalar_float(archive: np.lib.npyio.NpzFile, field: str) -> float:
    value = float(_scalar(archive, field))
    if not np.isfinite(value):
        raise ValueError(f"Demo cache field {field!r} must be finite")
    return value


def _scalar_int(archive: np.lib.npyio.NpzFile, field: str) -> int:
    value = _scalar(archive, field)
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"Demo cache field {field!r} must be an integer")
    return int(value)


def _string_vector(archive: np.lib.npyio.NpzFile, field: str) -> tuple[str, ...]:
    values = np.asarray(archive[field])
    if values.ndim != 1 or values.dtype.kind not in {"U", "S"}:
        raise ValueError(f"Demo cache field {field!r} must be a string vector")
    return tuple(str(value) for value in values.tolist())


def _json_scalar(archive: np.lib.npyio.NpzFile, field: str) -> object:
    try:
        return json.loads(_scalar_string(archive, field))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Demo cache field {field!r} is not valid JSON") from exc


def _numeric_array(
    archive: np.lib.npyio.NpzFile,
    field: str,
    *,
    shape: tuple[int, ...],
    dtype: np.dtype[object],
) -> np.ndarray:
    value = np.asarray(archive[field])
    if value.shape != shape or value.dtype != dtype or not np.isfinite(value).all():
        raise ValueError(f"Demo cache field {field!r} has an invalid shape, dtype, or value")
    return value.copy()


def _stage_field(method_index: int, stage_index: int) -> str:
    return f"stage_{method_index:02d}_{stage_index:02d}"


def _valid_data_cfg(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError("Demo cache preprocessing config must be an object")
    output = dict(value)
    for field in ("mean", "std"):
        channels = output.get(field)
        if not isinstance(channels, (list, tuple)) or len(channels) != 3:
            raise ValueError(f"Demo cache preprocessing config requires a three-channel {field}")
        if not np.isfinite(np.asarray(channels, dtype=np.float64)).all():
            raise ValueError(f"Demo cache preprocessing config has non-finite {field}")
    return output


def _stage_layout_and_arrays(
    result: WalkthroughResult, methods: tuple[str, ...]
) -> tuple[dict[str, list[str]], dict[str, np.ndarray]]:
    layout: dict[str, list[str]] = {}
    arrays: dict[str, np.ndarray] = {}
    for method_index, method in enumerate(methods):
        raw_stages = result.stages.get(method, {})
        if not isinstance(raw_stages, dict):
            raise ValueError(f"Walkthrough stages for {method} must be a dictionary")
        names = sorted(str(name) for name in raw_stages)
        if len(set(names)) != len(names):
            raise ValueError(f"Walkthrough stages for {method} have duplicate names")
        layout[method] = names
        for stage_index, name in enumerate(names):
            value = np.asarray(raw_stages[name])
            if (
                value.shape != (224, 224)
                or not np.issubdtype(value.dtype, np.number)
                or not np.isfinite(value).all()
            ):
                raise ValueError(
                    f"Walkthrough stage {method}/{name} must be a finite numeric (224, 224) array"
                )
            arrays[_stage_field(method_index, stage_index)] = value.copy()
    return layout, arrays


def _archive_payload(
    identity: CacheIdentity, result: WalkthroughResult
) -> dict[str, np.ndarray]:
    methods = identity.methods
    patch_size = int(result.patch_size)
    if patch_size < 1 or 224 % patch_size:
        raise ValueError("Walkthrough patch size must be a positive divisor of 224")
    if patch_size != identity.patch_size:
        raise ValueError("Walkthrough patch size does not match the resolved cache configuration")
    counts = identity.curve_patch_counts
    if result.curve_patch_counts != counts:
        raise ValueError("Walkthrough sampling does not match the archive identity")
    points = (224 // patch_size) ** 2 + 1 if counts is None else len(counts)
    input_rgb = np.asarray(result.input_rgb)
    if input_rgb.ndim != 3 or input_rgb.shape[2] != 3 or input_rgb.dtype != np.uint8:
        raise ValueError("Walkthrough input_rgb must be a uint8 RGB image")
    x_raw = np.asarray(result.x_raw, dtype=np.float32)
    normalized = np.asarray(result.normalized_input, dtype=np.float32)
    if (
        x_raw.shape != (224, 224, 3)
        or not np.isfinite(x_raw).all()
        or x_raw.min() < 0.0
        or x_raw.max() > 1.0
    ):
        raise ValueError("Walkthrough x_raw must be finite (224, 224, 3) RGB in [0, 1]")
    if normalized.shape != (1, 3, 224, 224) or not np.isfinite(normalized).all():
        raise ValueError("Walkthrough normalized_input must be finite (1, 3, 224, 224)")
    maps = np.stack(
        [validate_attribution_map(np.asarray(result.maps[method])) for method in methods], axis=0
    )
    deletion = np.stack(
        [np.asarray(result.deletion[method], dtype=np.float32) for method in methods], axis=0
    )
    insertion = np.stack(
        [np.asarray(result.insertion[method], dtype=np.float32) for method in methods], axis=0
    )
    if deletion.shape != (len(methods), points) or insertion.shape != (len(methods), points):
        raise ValueError("Walkthrough curves have an unexpected point count")
    if not (np.isfinite(deletion).all() and np.isfinite(insertion).all()):
        raise ValueError("Walkthrough curves must be finite")
    target_probability = float(result.target_probability)
    if not 0.0 <= target_probability <= 1.0:
        raise ValueError("Walkthrough target probability must lie in [0, 1]")
    if not (
        np.allclose(deletion[:, 0], target_probability, atol=1e-6)
        and np.allclose(insertion[:, -1], target_probability, atol=1e-6)
        and np.allclose(deletion[:, -1], insertion[:, 0], atol=1e-5)
    ):
        raise ValueError("Walkthrough curve endpoints do not satisfy the shared protocol")
    deletion_auc = np.asarray([result.deletion_auc[method] for method in methods], dtype=np.float64)
    insertion_auc = np.asarray(
        [result.insertion_auc[method] for method in methods], dtype=np.float64
    )
    runtime_s = np.asarray([result.runtime_s[method] for method in methods], dtype=np.float64)
    if (
        not np.isfinite(deletion_auc).all()
        or not np.isfinite(insertion_auc).all()
        or not np.isfinite(runtime_s).all()
        or (runtime_s < 0.0).any()
    ):
        raise ValueError("Walkthrough metrics and runtimes must be finite")
    families = {method: result.families.get(method) for method in methods}
    if any(families[method] != EXPLAINERS[method].family for method in methods):
        raise ValueError("Walkthrough family labels do not match the explainer registry")
    if not result.top5:
        raise ValueError("Walkthrough must include top-five predictions")
    top5_indices = np.asarray([prediction.index for prediction in result.top5], dtype=np.int64)
    top5_probabilities = np.asarray(
        [prediction.probability for prediction in result.top5], dtype=np.float64
    )
    if (
        (top5_indices < 0).any()
        or not np.isfinite(top5_probabilities).all()
        or (top5_probabilities < 0.0).any()
        or (top5_probabilities > 1.0).any()
        or not np.all(np.diff(top5_probabilities) <= 1e-8)
    ):
        raise ValueError("Walkthrough top-five predictions are invalid")
    if int(result.target_idx) < 0 or not str(result.source_id).strip():
        raise ValueError("Walkthrough target and source ID must be valid")
    data_cfg = _valid_data_cfg(json.loads(json.dumps(result.data_cfg, default=str)))
    baseline_value = float(result.baseline_value)
    if not np.isfinite(baseline_value):
        raise ValueError("Walkthrough baseline must be finite")
    if baseline_value != identity.baseline_value:
        raise ValueError("Walkthrough baseline does not match the resolved cache configuration")
    if (
        identity.target_policy == "predicted"
        and int(result.target_idx) != int(result.top5[0].index)
    ):
        raise ValueError("Predicted-target walkthrough must explain the top prediction")
    if identity.target_policy == "explicit" and int(result.target_idx) != identity.target_idx:
        raise ValueError("Walkthrough target does not match the explicit cache target")
    stages, stage_arrays = _stage_layout_and_arrays(result, methods)
    payload: dict[str, np.ndarray] = {
        "archive_key": np.asarray(identity.key),
        "baseline_value": np.asarray(baseline_value, dtype=np.float64),
        "cache_schema_version": np.asarray(CACHE_SCHEMA_VERSION, dtype=np.int64),
        "config_sha256": np.asarray(identity.config_sha256),
        "data_cfg_json": np.asarray(json.dumps(data_cfg, sort_keys=True, separators=(",", ":"))),
        "deletion": deletion.astype(np.float32, copy=False),
        "deletion_auc": deletion_auc,
        "device": np.asarray(str(result.device)),
        "families_json": np.asarray(json.dumps(families, sort_keys=True, separators=(",", ":"))),
        "image_sha256": np.asarray(identity.image_sha256),
        "input_rgb": input_rgb.copy(),
        "insertion": insertion.astype(np.float32, copy=False),
        "insertion_auc": insertion_auc,
        "maps": maps.astype(np.float32, copy=False),
        "methods": np.asarray(methods),
        "normalized_input": normalized,
        "patch_size": np.asarray(patch_size, dtype=np.int64),
        "runtime_s": runtime_s,
        "source_id": np.asarray(str(result.source_id)),
        "stages_json": np.asarray(json.dumps(stages, sort_keys=True, separators=(",", ":"))),
        "target_idx": np.asarray(int(result.target_idx), dtype=np.int64),
        "target_policy": np.asarray(identity.target_policy),
        "target_probability": np.asarray(target_probability, dtype=np.float64),
        "top5_indices": top5_indices,
        "top5_probabilities": top5_probabilities,
        "x_raw": x_raw,
    }
    payload.update(stage_arrays)
    return payload


def _write_archive(path: Path, identity: CacheIdentity, result: WalkthroughResult) -> Path:
    payload = _archive_payload(identity, result)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}.{uuid4().hex}.tmp.npz")
    try:
        np.savez_compressed(temporary, **payload)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


def _read_archive(path: Path, identity: CacheIdentity) -> WalkthroughResult | None:
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as archive:
            if not _ARCHIVE_FIELDS.issubset(archive.files):
                return None
            if _scalar_int(archive, "cache_schema_version") != CACHE_SCHEMA_VERSION:
                return None
            if (
                _scalar_string(archive, "archive_key") != identity.key
                or _scalar_string(archive, "config_sha256") != identity.config_sha256
                or _scalar_string(archive, "image_sha256") != identity.image_sha256
                or _scalar_string(archive, "target_policy") != identity.target_policy
            ):
                return None
            methods = _string_vector(archive, "methods")
            if methods != identity.methods:
                return None
            stages_value = _json_scalar(archive, "stages_json")
            if not isinstance(stages_value, dict) or set(stages_value) != set(methods):
                return None
            expected_fields = set(_ARCHIVE_FIELDS)
            stages: dict[str, dict[str, np.ndarray]] = {}
            for method_index, method in enumerate(methods):
                names = stages_value[method]
                if (
                    not isinstance(names, list)
                    or any(not isinstance(name, str) or not name for name in names)
                    or len(set(names)) != len(names)
                    or names != sorted(names)
                ):
                    return None
                stages[method] = {}
                for stage_index, name in enumerate(names):
                    field = _stage_field(method_index, stage_index)
                    expected_fields.add(field)
                    value = np.asarray(archive[field])
                    if (
                        value.shape != (224, 224)
                        or not np.issubdtype(value.dtype, np.number)
                        or not np.isfinite(value).all()
                    ):
                        return None
                    stages[method][name] = value.copy()
            if set(archive.files) != expected_fields:
                return None
            patch_size = _scalar_int(archive, "patch_size")
            if patch_size < 1 or 224 % patch_size or patch_size != identity.patch_size:
                return None
            counts = identity.curve_patch_counts
            points = (224 // patch_size) ** 2 + 1 if counts is None else len(counts)
            input_rgb = np.asarray(archive["input_rgb"])
            if input_rgb.ndim != 3 or input_rgb.shape[2] != 3 or input_rgb.dtype != np.uint8:
                return None
            x_raw = _numeric_array(
                archive, "x_raw", shape=(224, 224, 3), dtype=np.dtype(np.float32)
            )
            if x_raw.min() < 0.0 or x_raw.max() > 1.0:
                return None
            normalized_input = _numeric_array(
                archive,
                "normalized_input",
                shape=(1, 3, 224, 224),
                dtype=np.dtype(np.float32),
            )
            maps_value = _numeric_array(
                archive, "maps", shape=(len(methods), 224, 224), dtype=np.dtype(np.float32)
            )
            maps = {
                method: validate_attribution_map(maps_value[index])
                for index, method in enumerate(methods)
            }
            deletion_value = _numeric_array(
                archive, "deletion", shape=(len(methods), points), dtype=np.dtype(np.float32)
            )
            insertion_value = _numeric_array(
                archive, "insertion", shape=(len(methods), points), dtype=np.dtype(np.float32)
            )
            deletion_auc = _numeric_array(
                archive, "deletion_auc", shape=(len(methods),), dtype=np.dtype(np.float64)
            )
            insertion_auc = _numeric_array(
                archive, "insertion_auc", shape=(len(methods),), dtype=np.dtype(np.float64)
            )
            runtime_s = _numeric_array(
                archive, "runtime_s", shape=(len(methods),), dtype=np.dtype(np.float64)
            )
            if (runtime_s < 0.0).any():
                return None
            target_probability = _scalar_float(archive, "target_probability")
            if not 0.0 <= target_probability <= 1.0:
                return None
            if not (
                np.allclose(deletion_value[:, 0], target_probability, atol=1e-6)
                and np.allclose(insertion_value[:, -1], target_probability, atol=1e-6)
                and np.allclose(deletion_value[:, -1], insertion_value[:, 0], atol=1e-5)
            ):
                return None
            families_value = _json_scalar(archive, "families_json")
            if not isinstance(families_value, dict):
                return None
            families = {method: str(families_value.get(method, "")) for method in methods}
            if any(families[method] != EXPLAINERS[method].family for method in methods):
                return None
            data_cfg = _valid_data_cfg(_json_scalar(archive, "data_cfg_json"))
            top5_indices = np.asarray(archive["top5_indices"])
            top5_probabilities = np.asarray(archive["top5_probabilities"])
            if (
                top5_indices.ndim != 1
                or top5_indices.size < 1
                or top5_indices.dtype != np.int64
                or (top5_indices < 0).any()
                or top5_probabilities.shape != top5_indices.shape
                or top5_probabilities.dtype != np.float64
                or not np.isfinite(top5_probabilities).all()
                or (top5_probabilities < 0.0).any()
                or (top5_probabilities > 1.0).any()
                or not np.all(np.diff(top5_probabilities) <= 1e-8)
            ):
                return None
            top5 = tuple(
                Prediction(index=int(index), probability=float(probability))
                for index, probability in zip(top5_indices, top5_probabilities, strict=True)
            )
            target_idx = _scalar_int(archive, "target_idx")
            if target_idx < 0:
                return None
            if identity.target_policy == "predicted" and target_idx != top5[0].index:
                return None
            if identity.target_policy == "explicit" and target_idx != identity.target_idx:
                return None
            baseline_value = _scalar_float(archive, "baseline_value")
            if baseline_value != identity.baseline_value:
                return None
            source_id = _scalar_string(archive, "source_id")
            device = _scalar_string(archive, "device")
    except (
        EOFError,
        KeyError,
        OSError,
        TypeError,
        ValueError,
        zipfile.BadZipFile,
    ):
        return None
    return WalkthroughResult(
        source_id=source_id,
        input_rgb=input_rgb.copy(),
        x_raw=x_raw,
        normalized_input=normalized_input,
        target_idx=target_idx,
        target_probability=target_probability,
        top5=top5,
        maps=maps,
        stages=stages,
        deletion={method: deletion_value[index].copy() for index, method in enumerate(methods)},
        insertion={method: insertion_value[index].copy() for index, method in enumerate(methods)},
        deletion_auc={method: float(deletion_auc[index]) for index, method in enumerate(methods)},
        insertion_auc={method: float(insertion_auc[index]) for index, method in enumerate(methods)},
        runtime_s={method: float(runtime_s[index]) for index, method in enumerate(methods)},
        families=families,
        data_cfg=data_cfg,
        device=device,
        baseline_value=baseline_value,
        patch_size=patch_size,
        curve_patch_counts=counts,
    )


def save_upload_cache(
    config: AppConfig,
    image: ImageInput,
    result: WalkthroughResult,
    methods: Sequence[str],
    *,
    root: str | Path | None = None,
    target_idx: int | None = None,
    curve_intervals: int | None = None,
) -> Path:
    """Atomically cache one completed user upload without adding it to the gallery."""

    identity = cache_identity(
        config, image, methods, target_idx=target_idx, curve_intervals=curve_intervals
    )
    return _write_archive(upload_archive_path(_cache_root(root), identity), identity, result)


def load_upload_cache(
    config: AppConfig,
    image: ImageInput,
    methods: Sequence[str],
    *,
    root: str | Path | None = None,
    target_idx: int | None = None,
    curve_intervals: int | None = None,
) -> WalkthroughResult | None:
    """Load an exact user-upload cache hit, rejecting every mismatch or corrupt file."""

    identity = cache_identity(
        config, image, methods, target_idx=target_idx, curve_intervals=curve_intervals
    )
    return _read_archive(upload_archive_path(_cache_root(root), identity), identity)


def load_saved_upload(path: Path) -> WalkthroughResult | None:
    """Open a saved prediction using its recorded protocol, without loading a model."""

    try:
        with np.load(path, allow_pickle=False) as archive:
            patch_size = _scalar_int(archive, "patch_size")
            if patch_size < 1 or 224 % patch_size:
                return None
            full_count = (224 // patch_size) ** 2 + 1
            point_count = archive["deletion"].shape[1]
            if not 2 <= point_count <= full_count:
                return None
            counts = (
                None if point_count == full_count
                else sampled_patch_counts(patch_size, point_count - 1)
            )
            identity = CacheIdentity(
                key=path.stem,
                image_sha256=path.parent.name,
                config_sha256=_scalar_string(archive, "config_sha256"),
                methods=_string_vector(archive, "methods"),
                target_policy="predicted",
                target_idx=None,
                baseline_value=_scalar_float(archive, "baseline_value"),
                patch_size=patch_size,
                curve_patch_counts=counts,
            )
        return _read_archive(path, identity)
    except (EOFError, IndexError, KeyError, OSError, TypeError, ValueError, zipfile.BadZipFile):
        return None


def subset_walkthrough_result(
    result: WalkthroughResult, methods: Sequence[str]
) -> WalkthroughResult:
    """Copy a cached full profile into a presentation-safe requested method subset."""

    selected = tuple(methods)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("A non-empty unique method selection is required")
    if set(selected) - set(result.maps):
        raise ValueError("Cached walkthrough does not contain every selected method")
    return WalkthroughResult(
        source_id=result.source_id,
        input_rgb=result.input_rgb.copy(),
        x_raw=result.x_raw.copy(),
        normalized_input=result.normalized_input.copy(),
        target_idx=result.target_idx,
        target_probability=result.target_probability,
        top5=tuple(result.top5),
        maps={method: result.maps[method].copy() for method in selected},
        stages={
            method: {name: value.copy() for name, value in result.stages.get(method, {}).items()}
            for method in selected
        },
        deletion={method: result.deletion[method].copy() for method in selected},
        insertion={method: result.insertion[method].copy() for method in selected},
        deletion_auc={method: result.deletion_auc[method] for method in selected},
        insertion_auc={method: result.insertion_auc[method] for method in selected},
        runtime_s={method: result.runtime_s[method] for method in selected},
        families={method: result.families[method] for method in selected},
        data_cfg=dict(result.data_cfg),
        device=result.device,
        baseline_value=result.baseline_value,
        patch_size=result.patch_size,
        curve_patch_counts=result.curve_patch_counts,
    )


def _manifest_path(root: Path) -> Path:
    return root / "manifest.v1.json"


def _empty_manifest() -> dict[str, object]:
    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "artifact_kind": GALLERY_ARTIFACT_KIND,
        "benchmark_excluded": True,
        "not_for_quantitative_reporting": True,
        "entries": [],
    }


def _read_manifest(root: Path) -> dict[str, object]:
    path = _manifest_path(root)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return _empty_manifest()
    if not isinstance(value, dict):
        return _empty_manifest()
    if (
        value.get("schema_version") != CACHE_SCHEMA_VERSION
        or value.get("artifact_kind") != GALLERY_ARTIFACT_KIND
        or value.get("benchmark_excluded") is not True
        or value.get("not_for_quantitative_reporting") is not True
        or not isinstance(value.get("entries"), list)
    ):
        return _empty_manifest()
    return value


def _write_manifest(root: Path, manifest: dict[str, object]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    destination = _manifest_path(root)
    temporary = destination.with_name(f"{destination.stem}.{uuid4().hex}.tmp.json")
    try:
        temporary.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def _relative_archive_path(root: Path, path: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def _gallery_source(path: Path, project_root: Path) -> tuple[Path, str]:
    source = path.resolve()
    forbidden = (project_root / "data").resolve(), (project_root / "results").resolve()
    if any(source.is_relative_to(location) for location in forbidden):
        raise ValueError("Gallery sources must not resolve under data/ or results/")
    samples_root = (project_root / "samples").resolve()
    if not source.is_relative_to(samples_root):
        raise ValueError("Gallery sources must be curated non-benchmark files under samples/")
    return source, source.relative_to(project_root).as_posix()


def _display_metadata(value: str | None, *, field: str, maximum_length: int) -> str | None:
    """Return compact optional display metadata suitable for the public manifest."""

    if value is None:
        return None
    normalized = " ".join(value.split())
    if not normalized:
        raise ValueError(f"{field} must not be blank")
    if len(normalized) > maximum_length:
        raise ValueError(f"{field} must be at most {maximum_length} characters")
    return normalized


def _gallery_entry(
    *,
    gallery_id: str,
    source: Path,
    source_relative_path: str,
    identity: CacheIdentity,
    result: WalkthroughResult,
    archive: Path,
    web_payload: Path | None,
    web_samples: int | None,
    root: Path,
    display_name: str | None,
    description: str | None,
) -> dict[str, object]:
    entry: dict[str, object] = {
        "gallery_id": gallery_id,
        "artifact_kind": GALLERY_ARTIFACT_KIND,
        "benchmark_excluded": True,
        "not_for_quantitative_reporting": True,
        "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "source": {
            "kind": "bundled_sample",
            "relative_path": source_relative_path,
            "decoded_rgb_sha256": identity.image_sha256,
            "file_sha256": _file_sha256(source),
            "provenance": "curated_non_benchmark_demo_asset",
        },
        "config_sha256": identity.config_sha256,
        "methods": list(identity.methods),
        "target_policy": identity.target_policy,
        "target_index": result.target_idx,
        "target_probability": result.target_probability,
        "top5": [
            {"index": prediction.index, "probability": prediction.probability}
            for prediction in result.top5
        ],
        "protocol": {
            "baseline_value": result.baseline_value,
            "patch_size": result.patch_size,
        },
        "archive": {
            "cache_schema_version": CACHE_SCHEMA_VERSION,
            "cache_key": identity.key,
            "relative_path": _relative_archive_path(root, archive),
            "sha256": _file_sha256(archive),
        },
    }
    if web_payload is not None:
        entry["web_payload"] = {
            "schema_version": WEB_PAYLOAD_SCHEMA_VERSION,
            "relative_path": _relative_archive_path(root, web_payload),
            "sha256": _file_sha256(web_payload),
        }
        if web_samples is not None:
            entry["web_payload"]["samples"] = web_samples
    if display_name is not None:
        entry["display_name"] = display_name
    if description is not None:
        entry["description"] = description
    return entry


def _upsert_gallery_entry(root: Path, entry: dict[str, object]) -> None:
    manifest = _read_manifest(root)
    raw_entries = manifest["entries"]
    assert isinstance(raw_entries, list)  # Kept true by _read_manifest.
    gallery_id = entry["gallery_id"]
    archive = entry["archive"]
    assert isinstance(archive, dict)
    key = archive["cache_key"]
    manifest["entries"] = [
        candidate
        for candidate in raw_entries
        if not (
            isinstance(candidate, dict)
            and candidate.get("gallery_id") == gallery_id
            and isinstance(candidate.get("archive"), dict)
            and candidate["archive"].get("cache_key") == key
        )
    ]
    entries = manifest["entries"]
    assert isinstance(entries, list)
    entries.append(entry)
    _write_manifest(root, manifest)


def precompute_gallery_cache(
    config: AppConfig,
    image: str | Path,
    *,
    methods: Sequence[str] | None = None,
    root: str | Path | None = None,
    gallery_id: str = DEFAULT_GALLERY_ID,
    display_name: str | None = None,
    description: str | None = None,
    project_root: str | Path | None = None,
    engine: WalkthroughEngine | None = None,
    progress: Callable[[str, int, int], None] | None = None,
    target_idx: int | None = None,
) -> CacheWrite:
    """Build (or safely reuse) a complete curated gallery profile before a demo.

    Gallery inputs are deliberately restricted to ``samples/`` so benchmark data
    cannot be placed in the presentation manifest accidentally.
    """

    display_name = _display_metadata(
        display_name, field="display_name", maximum_length=120
    )
    description = _display_metadata(description, field="description", maximum_length=280)
    cache_root = _cache_root(root)
    source_root = (
        default_cache_root().parent if project_root is None else Path(project_root).resolve()
    )
    source, source_relative_path = _gallery_source(Path(image), source_root)
    identity = cache_identity(config, source, methods, target_idx=target_idx)
    validated_gallery_id = _validate_gallery_id(gallery_id)
    archive = _gallery_archive_path(cache_root, validated_gallery_id, identity)
    result = _read_archive(archive, identity)
    reused = result is not None
    if result is None:
        result = run_walkthrough(
            config,
            source,
            methods=identity.methods,
            engine=engine,
            segment_cache_dir=cache_root / "segments",
            target_idx=target_idx,
            progress=progress,
        )
        _write_archive(archive, identity, result)
    web_samples = _shared_web_samples(config)
    web_payload = (
        _write_web_payload(
            cache_root,
            validated_gallery_id,
            identity,
            result,
            samples=web_samples,
        )
        if web_samples is not None
        else None
    )
    _upsert_gallery_entry(
        cache_root,
        _gallery_entry(
            gallery_id=validated_gallery_id,
            source=source,
            source_relative_path=source_relative_path,
            identity=identity,
            result=result,
            archive=archive,
            web_payload=web_payload,
            web_samples=web_samples,
            root=cache_root,
            display_name=display_name,
            description=description,
        ),
    )
    return CacheWrite(result=result, path=archive, reused=reused)


def _safe_archive_path(root: Path, relative_path: object) -> Path | None:
    if not isinstance(relative_path, str):
        return None
    relative = Path(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        return None
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError:
        return None
    return candidate


def load_gallery_cache(
    config: AppConfig,
    image: ImageInput,
    methods: Sequence[str],
    *,
    root: str | Path | None = None,
    target_idx: int | None = None,
) -> WalkthroughResult | None:
    """Load a matching curated profile and return only the selected method subset.

    The manifest and archive checksum are both verified.  A missing, stale, or
    malformed gallery item returns ``None`` so the UI can ask for precomputation
    rather than performing surprising multi-minute work during a presentation.
    """

    cache_root = _cache_root(root)
    selected = _normalise_methods(config, methods)
    requested = cache_identity(config, image, selected, target_idx=target_idx)
    manifest = _read_manifest(cache_root)
    raw_entries = manifest["entries"]
    assert isinstance(raw_entries, list)  # Kept true by _read_manifest.
    for entry in reversed(raw_entries):
        if not isinstance(entry, dict):
            continue
        source = entry.get("source")
        archive = entry.get("archive")
        stored_methods = entry.get("methods")
        if (
            entry.get("artifact_kind") != GALLERY_ARTIFACT_KIND
            or entry.get("benchmark_excluded") is not True
            or entry.get("not_for_quantitative_reporting") is not True
            or entry.get("config_sha256") != requested.config_sha256
            or entry.get("target_policy") != requested.target_policy
            or not isinstance(source, dict)
            or source.get("kind") != "bundled_sample"
            or source.get("decoded_rgb_sha256") != requested.image_sha256
            or not isinstance(stored_methods, list)
            or not isinstance(archive, dict)
        ):
            continue
        profile = tuple(str(method) for method in stored_methods)
        if (
            not profile
            or len(set(profile)) != len(profile)
            or set(profile) - set(available_names())
            or not set(selected).issubset(profile)
        ):
            continue
        identity = cache_identity(config, image, profile, target_idx=target_idx)
        if archive.get("cache_schema_version") != CACHE_SCHEMA_VERSION or archive.get(
            "cache_key"
        ) != identity.key:
            continue
        path = _safe_archive_path(cache_root, archive.get("relative_path"))
        expected_hash = archive.get("sha256")
        if path is None or not isinstance(expected_hash, str) or not path.is_file():
            continue
        try:
            if _file_sha256(path) != expected_hash:
                continue
        except OSError:
            continue
        result = _read_archive(path, identity)
        if result is not None:
            return subset_walkthrough_result(result, selected)
    return None
