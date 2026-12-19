"""Protocol stages shared by the CLI, benchmark, and later demo application."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections.abc import Iterable
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from xai_vit.config import AppConfig
from xai_vit.data import (
    DataUnavailableError,
    ImageRecord,
    Preprocessor,
    discover_imagenet_val,
    read_subsample,
    require_complete_imagenet,
    stratified_subsample,
    write_subsample,
)
from xai_vit.evaluate.insertion_deletion import auc, curves, target_probabilities
from xai_vit.evaluate.stats import compute_statistics
from xai_vit.explainers.base import Explainer, validate_attribution_map
from xai_vit.explainers.registry import EXPLAINERS, available_names, create_explainer
from xai_vit.model import load_backbone, load_model, parameter_count
from xai_vit.reproducibility import config_sha256, write_run_metadata
from xai_vit.viz import save_auc_bar_figure, save_mean_curve_figure, save_qualitative_grid
from xai_vit.walkthrough import run_walkthrough
from xai_vit.walkthrough_viz import render_walkthrough


def seed_everything(seed: int) -> None:
    """Seed all local random sources used by the reproducible pipeline."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _results_dir(config: AppConfig) -> Path:
    destination = Path(config.paths.results)
    destination.mkdir(parents=True, exist_ok=True)
    return destination


def create_subsample(config: AppConfig) -> Path:
    """Create the configured stratified validation CSV from supplied ImageNet data."""

    if not config.data.imagenet_root:
        raise DataUnavailableError(
            "data.imagenet_root is not configured. Supply ImageNet locally; it is never downloaded."
        )
    records = discover_imagenet_val(config.data.imagenet_root)
    require_complete_imagenet(records)
    selected = stratified_subsample(records, config.data.n_per_class, config.seed)
    destination = write_subsample(selected, _results_dir(config) / "subsample.csv")
    print(f"Wrote {len(selected)} stratified ImageNet records to {destination}")
    return destination


def _prediction_rows(
    records: Iterable[ImageRecord], config: AppConfig
) -> tuple[list[dict[str, str | int | float | bool]], int]:
    model, data_cfg, device = load_backbone(config.model)
    preprocessor = Preprocessor(data_cfg)
    print(f"Loaded {parameter_count(model):,} parameters on {device}")
    print(f"Resolved preprocessing: {data_cfg}")

    rows: list[dict[str, str | int | float | bool]] = []
    pending_records: list[ImageRecord] = []
    pending_inputs: list[torch.Tensor] = []

    def flush() -> None:
        if not pending_records:
            return
        inputs = torch.cat(pending_inputs, dim=0).to(device=device, dtype=torch.float32)
        with torch.no_grad():
            probabilities = torch.softmax(model(inputs), dim=1)
        for record, image_probabilities in zip(pending_records, probabilities, strict=True):
            pred_idx = int(image_probabilities.argmax().item())
            rows.append(
                {
                    "image_id": record.image_id,
                    "pred_idx": pred_idx,
                    "pred_prob": float(image_probabilities[pred_idx].item()),
                    "gt_idx": record.gt_idx,
                    "correct": pred_idx == record.gt_idx,
                }
            )
        pending_records.clear()
        pending_inputs.clear()

    for record in records:
        pending_records.append(record)
        pending_inputs.append(preprocessor.load_and_preprocess(record.path).x)
        if len(pending_records) == config.eval.batch_size:
            flush()
    flush()
    return rows, parameter_count(model)


def generate_predictions(config: AppConfig, n_images: int | None = None) -> Path:
    """Run frozen top-1 prediction for a cached subsample and write its CSV contract."""

    seed_everything(config.seed)
    records = read_subsample(_results_dir(config) / "subsample.csv")
    if n_images is not None:
        records = records[:n_images]
    if not records:
        raise DataUnavailableError("The subsample CSV contains no images")

    rows, _ = _prediction_rows(records, config)
    destination = _results_dir(config) / "predictions.csv"
    fields = ("image_id", "pred_idx", "pred_prob", "gt_idx", "correct")
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    accuracy = sum(bool(row["correct"]) for row in rows) / len(rows)
    print(f"Top-1 accuracy on {len(rows)} images: {accuracy:.2%}")
    return destination


_PREDICTION_FIELDS = ("image_id", "pred_idx", "pred_prob", "gt_idx", "correct")
_RUNTIME_FIELDS = ("image_id", "runtime_s")
_IG_DELTA_FIELDS = ("image_id", "convergence_delta", "abs_convergence_delta")
_METRIC_FIELDS = (
    "image_id",
    "method",
    "family",
    "pred_idx",
    "p0",
    "p_baseline",
    "deletion_auc",
    "insertion_auc",
    "ins_minus_del",
    "runtime_s",
)
_SUMMARY_FIELDS = (
    "cohort",
    "method",
    "family",
    "metric",
    "n",
    "mean",
    "std",
    "median",
    "ci_low",
    "ci_high",
)
_PAIRWISE_FIELDS = (
    "cohort",
    "metric",
    "method_a",
    "method_b",
    "n",
    "wilcoxon_statistic",
    "p_value",
    "p_value_holm",
    "median_difference",
)
_RANK_FIELDS = ("cohort", "metric", "method", "n", "mean_rank", "median_rank")


def _read_prediction_rows(path: Path) -> dict[str, dict[str, str]]:
    """Read the prediction contract into a lookup keyed by ImageNet image ID."""

    try:
        handle = path.open(encoding="utf-8", newline="")
    except OSError as exc:
        raise DataUnavailableError(f"Predictions CSV not found: {path}") from exc
    with handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != _PREDICTION_FIELDS:
            raise DataUnavailableError(f"Unexpected predictions CSV schema in {path}")
        rows = {row["image_id"]: row for row in reader}
    if not rows:
        raise DataUnavailableError(f"Predictions CSV contains no records: {path}")
    return rows


def _prediction_lookup(config: AppConfig, records: list[ImageRecord]) -> dict[str, dict[str, str]]:
    """Use P1 predictions or create the complete P1 artifact when it is absent."""

    destination = _results_dir(config) / "predictions.csv"
    try:
        predictions = _read_prediction_rows(destination)
    except DataUnavailableError as exc:
        if destination.exists():
            raise exc
        generate_predictions(config)
        predictions = _read_prediction_rows(destination)
    missing = [record.image_id for record in records if record.image_id not in predictions]
    if missing:
        raise DataUnavailableError(
            "Predictions CSV does not cover the selected subsample records; rerun "
            "'xai-vit run-all' or 'xai-vit explain' without a partial artifact. "
            f"Missing {len(missing)} IDs."
        )
    return predictions


def _select_explainers(config: AppConfig, methods: list[str] | None) -> list[str]:
    """Resolve the protocol default set or a validated explicit CLI subset."""

    selected = [*config.explain.methods, config.explain.reference] if methods is None else methods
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


def _target_for_record(
    config: AppConfig, predictions: dict[str, dict[str, str]], record: ImageRecord
) -> int:
    return (
        int(predictions[record.image_id]["pred_idx"])
        if config.explain.target == "predicted"
        else record.gt_idx
    )


def _map_path(results_dir: Path, method: str, image_id: str) -> Path:
    return results_dir / "attributions" / method / f"{image_id}.npy"


def _map_metadata_path(path: Path) -> Path:
    return path.with_suffix(".json")


def _map_cache_key(
    config: AppConfig, method: str, record: ImageRecord, image_index: int, target: int
) -> str:
    """Fingerprint the exact explainer invocation that owns one map cache entry."""

    try:
        status = record.path.stat()
    except OSError as exc:
        raise DataUnavailableError(f"Cannot stat attribution image: {record.path}") from exc
    config_values = config.as_dict()
    method_settings: dict[str, Any] = {
        "gradcam": config_values["gradcam"],
        "ig": config_values["ig"],
        "lime": config_values["lime"],
        "shap": {"lime": config_values["lime"], "shap": config_values["shap"]},
    }
    payload = {
        "schema": 1,
        "method": method,
        "model": config_values["model"],
        "target_policy": config.explain.target,
        "target": int(target),
        "baseline": config.baseline.value,
        "seed": config.seed,
        "image_index": image_index,
        "method_settings": method_settings.get(method, {}),
        "source": {
            "image_id": record.image_id,
            "path": str(record.path),
            "size": status.st_size,
            "mtime_ns": status.st_mtime_ns,
        },
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _load_cached_map(path: Path, cache_key: str | None = None) -> np.ndarray | None:
    """Return a valid cache entry, or ``None`` when it must be regenerated."""

    if not path.is_file():
        return None
    try:
        attribution = validate_attribution_map(np.load(path, allow_pickle=False))
        if cache_key is None:
            return attribution
        metadata = json.loads(_map_metadata_path(path).read_text(encoding="utf-8"))
        if metadata != {"schema": 1, "cache_key": cache_key}:
            return None
        return attribution
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def _require_cached_map(path: Path, cache_key: str | None = None) -> np.ndarray:
    attribution = _load_cached_map(path, cache_key)
    if attribution is None:
        raise DataUnavailableError(f"Missing or stale attribution cache: {path}")
    return attribution


def _atomic_save_array(path: Path, array: np.ndarray) -> None:
    """Persist an array atomically so interrupted P2 runs remain resumable."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}.tmp.npy")
    np.save(temporary, array)
    temporary.replace(path)


def _write_map_metadata(path: Path, cache_key: str) -> None:
    """Write a map sidecar after its atomic array is safely visible."""

    metadata_path = _map_metadata_path(path)
    temporary = metadata_path.with_name(f"{metadata_path.stem}.tmp.json")
    temporary.write_text(
        json.dumps({"schema": 1, "cache_key": cache_key}, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(metadata_path)


def _atomic_save_map(path: Path, array: np.ndarray, cache_key: str) -> None:
    """Persist a map and matching cache-key sidecar without trusting partial writes."""

    _atomic_save_array(path, array)
    _write_map_metadata(path, cache_key)


def _read_csv_by_id(path: Path, fields: tuple[str, ...]) -> dict[str, dict[str, str]]:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != fields:
            return {}
        return {row["image_id"]: row for row in reader}


def _write_csv_by_id(path: Path, fields: tuple[str, ...], rows: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}.tmp.csv")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for image_id in sorted(rows):
            writer.writerow(rows[image_id])
    temporary.replace(path)


def _set_image_context(explainer: Explainer, image_id: str, index: int) -> None:
    setter = getattr(explainer, "set_image_context", None)
    if setter is not None:
        setter(image_id, index)


def _synchronise(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _close_explainer(explainer: Explainer) -> None:
    close = getattr(explainer, "close", None)
    if close is not None:
        close()


def _curve_path(results_dir: Path, method: str, chunk_index: int) -> Path:
    return results_dir / "curves" / method / f"chunk_{chunk_index:03d}.npz"


def _curve_cache_key(
    config: AppConfig,
    data_cfg: dict[str, Any],
    records: list[ImageRecord],
    targets: np.ndarray,
    maps: np.ndarray,
) -> str:
    """Fingerprint the model/evaluation inputs so stale curve chunks are never reused."""

    if maps.shape != (len(records), 224, 224):
        raise ValueError("Curve cache maps must match the record batch")
    source_files = []
    for record in records:
        try:
            status = record.path.stat()
        except OSError as exc:
            raise DataUnavailableError(f"Cannot stat evaluation image: {record.path}") from exc
        source_files.append(
            {
                "image_id": record.image_id,
                "path": str(record.path),
                "size": status.st_size,
                "mtime_ns": status.st_mtime_ns,
            }
        )
    payload = {
        "schema": 1,
        "model": config.as_dict()["model"],
        "baseline": config.baseline.value,
        "target_policy": config.explain.target,
        "patch_size": config.eval.patch_size,
        "preprocessing": data_cfg,
        "source_files": source_files,
        "targets": np.asarray(targets, dtype=np.int64).tolist(),
        "attribution_sha256": [
            hashlib.sha256(np.ascontiguousarray(map).tobytes()).hexdigest() for map in maps
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _load_cached_curves(
    path: Path, image_ids: list[str], regions: int, cache_key: str
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return one valid cached curve chunk, otherwise require regeneration."""

    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != {"image_id", "deletion", "insertion", "cache_key"}:
                return None
            cached_key = str(archive["cache_key"].item())
            cached_ids = archive["image_id"].astype(str).tolist()
            deletion = np.asarray(archive["deletion"], dtype=np.float32)
            insertion = np.asarray(archive["insertion"], dtype=np.float32)
        expected_shape = (len(image_ids), regions + 1)
        if (
            cached_key != cache_key
            or cached_ids != image_ids
            or deletion.shape != expected_shape
            or insertion.shape != expected_shape
        ):
            return None
        if not (np.isfinite(deletion).all() and np.isfinite(insertion).all()):
            return None
        return deletion, insertion
    except (OSError, ValueError, KeyError):
        return None


def _atomic_save_curves(
    path: Path,
    image_ids: list[str],
    deletion: np.ndarray,
    insertion: np.ndarray,
    cache_key: str,
) -> None:
    """Persist a curve chunk atomically for safe P3 resumption."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}.tmp.npz")
    np.savez_compressed(
        temporary,
        image_id=np.asarray(image_ids, dtype=str),
        deletion=np.asarray(deletion, dtype=np.float32),
        insertion=np.asarray(insertion, dtype=np.float32),
        cache_key=np.asarray(cache_key),
    )
    temporary.replace(path)


def _read_metrics(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != _METRIC_FIELDS:
            return {}
        return {(row["image_id"], row["method"]): row for row in reader}


def _write_metrics(path: Path, rows: dict[tuple[str, str], dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}.tmp.csv")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_METRIC_FIELDS)
        writer.writeheader()
        for key in sorted(rows):
            writer.writerow(rows[key])
    temporary.replace(path)


def _write_csv_rows(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    """Write a fixed-schema report table atomically in deterministic row order."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}.tmp.csv")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in fields})
    temporary.replace(path)


def _report_metric_rows(
    results_dir: Path, selected: list[str], predictions: dict[str, dict[str, str]]
) -> tuple[list[dict[str, str]], list[str]]:
    """Load reportable metrics and require one complete common cohort across methods."""

    rows = _read_metrics(results_dir / "metrics_per_image.csv")
    grouped: dict[str, dict[str, dict[str, str]]] = {method: {} for method in selected}
    for (image_id, method), row in rows.items():
        if method in grouped:
            grouped[method][image_id] = row
    missing_methods = [method for method, method_rows in grouped.items() if not method_rows]
    if missing_methods:
        raise DataUnavailableError(
            "Metrics are missing for configured method(s): " + ", ".join(missing_methods)
        )
    expected_ids = set(next(iter(grouped.values())))
    if not expected_ids:
        raise DataUnavailableError("metrics_per_image.csv contains no reportable image rows")
    for method, method_rows in grouped.items():
        observed = set(method_rows)
        if observed != expected_ids:
            raise DataUnavailableError(
                "Report statistics require every configured method to cover the same images; "
                f"{method} is missing {len(expected_ids - observed)} and has "
                f"{len(observed - expected_ids)} extra IDs."
            )
    missing_predictions = expected_ids - set(predictions)
    if missing_predictions:
        raise DataUnavailableError(
            f"Predictions CSV does not cover {len(missing_predictions)} report metric image IDs."
        )
    image_ids = sorted(expected_ids)
    materialised = [grouped[method][image_id] for method in selected for image_id in image_ids]
    return materialised, image_ids


def _frozen_invocation(results_dir: Path) -> dict[str, Any] | None:
    """Load the frozen invocation that owns a results directory, when present."""

    path = results_dir / "run_meta.json"
    if not path.is_file():
        return None
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataUnavailableError(f"Invalid run metadata: {path}") from exc
    if not isinstance(manifest, dict):
        raise DataUnavailableError(f"Run metadata must be a JSON object: {path}")
    frozen = manifest.get("frozen_run", manifest)
    if not isinstance(frozen, dict):
        raise DataUnavailableError(f"Frozen invocation metadata is invalid: {path}")
    return frozen


def _validate_frozen_invocation(
    config: AppConfig, frozen: dict[str, Any], selected: list[str], n_images: int, *, context: str
) -> None:
    if frozen.get("config_sha256") != config_sha256(config):
        raise DataUnavailableError(
            f"{context} config does not match the frozen attribution invocation; "
            "use the same config."
        )
    if frozen.get("methods") != selected:
        raise DataUnavailableError(
            f"{context} methods do not match the frozen attribution invocation; "
            "regenerate all maps."
        )
    if frozen.get("n_images") != n_images:
        raise DataUnavailableError(
            f"{context} image count does not match the frozen attribution invocation."
        )


def _validate_report_manifest(
    config: AppConfig, results_dir: Path, selected: list[str], image_ids: list[str]
) -> None:
    """Reject reports that mix a cached cohort with a different frozen invocation."""

    frozen = _frozen_invocation(results_dir)
    if frozen is None:
        return
    _validate_frozen_invocation(config, frozen, selected, len(image_ids), context="Report")


def _curve_arrays_for_report(
    results_dir: Path, selected: list[str], image_ids: list[str], point_count: int
) -> dict[str, dict[str, np.ndarray]]:
    """Collect complete cached curve chunks in a stable image order for F2."""

    expected = set(image_ids)
    output: dict[str, dict[str, np.ndarray]] = {}
    for method in selected:
        chunks = sorted((results_dir / "curves" / method).glob("chunk_*.npz"))
        if not chunks:
            raise DataUnavailableError(f"No cached curves found for {method}")
        per_image: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for path in chunks:
            try:
                with np.load(path, allow_pickle=False) as archive:
                    required = {"image_id", "deletion", "insertion", "cache_key"}
                    if set(archive.files) != required:
                        raise ValueError("unexpected archive schema")
                    chunk_ids = archive["image_id"].astype(str).tolist()
                    deletion = np.asarray(archive["deletion"], dtype=np.float32)
                    insertion = np.asarray(archive["insertion"], dtype=np.float32)
            except (OSError, ValueError, KeyError) as exc:
                raise DataUnavailableError(f"Invalid cached curve chunk: {path}") from exc
            if deletion.shape != insertion.shape or deletion.ndim != 2:
                raise DataUnavailableError(f"Invalid deletion/insertion arrays in {path}")
            if deletion.shape[0] != len(chunk_ids) or deletion.shape[1] != point_count:
                raise DataUnavailableError(
                    f"Unexpected curve dimensions in {path}: {deletion.shape}"
                )
            if not (np.isfinite(deletion).all() and np.isfinite(insertion).all()):
                raise DataUnavailableError(f"Non-finite curve values in {path}")
            for index, image_id in enumerate(chunk_ids):
                if image_id in per_image:
                    raise DataUnavailableError(f"Duplicate curve for {method}/{image_id}")
                per_image[image_id] = (deletion[index], insertion[index])
        if set(per_image) != expected:
            raise DataUnavailableError(
                f"Cached {method} curves do not match report metrics: missing "
                f"{len(expected - set(per_image))}, extra {len(set(per_image) - expected)}."
            )
        output[method] = {
            "deletion": np.stack([per_image[image_id][0] for image_id in image_ids]),
            "insertion": np.stack([per_image[image_id][1] for image_id in image_ids]),
        }
    return output


def _report_examples(
    config: AppConfig,
    records: list[ImageRecord],
    image_ids: list[str],
    selected: list[str],
    results_dir: Path,
    data_cfg: dict[str, Any],
    predictions: dict[str, dict[str, str]],
) -> list[tuple[str, np.ndarray, dict[str, np.ndarray]]]:
    """Load the first eight stable report examples in raw image and map space."""

    by_id = {record.image_id: (index, record) for index, record in enumerate(records)}
    preprocessor = Preprocessor(data_cfg)
    examples: list[tuple[str, np.ndarray, dict[str, np.ndarray]]] = []
    for image_id in image_ids[:8]:
        entry = by_id.get(image_id)
        if entry is None:
            raise DataUnavailableError(f"No subsample record exists for report image {image_id}")
        image_index, record = entry
        target = _target_for_record(config, predictions, record)
        maps: dict[str, np.ndarray] = {}
        for method in selected:
            maps[method] = _require_cached_map(
                _map_path(results_dir, method, image_id),
                _map_cache_key(config, method, record, image_index, target),
            )
        examples.append((image_id, preprocessor.load_and_preprocess(record.path).x_raw, maps))
    return examples


def _sample_cat_path() -> Path:
    return Path(__file__).resolve().parents[2] / "samples" / "cat.jpg"


def _sample_cat_cache_path(results_dir: Path) -> Path:
    return results_dir / "walkthrough" / "sample_cat_f1.npz"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sample_cat_cache_key(config: AppConfig, selected: list[str], cat_path: Path) -> str:
    payload = {
        "schema": 1,
        "config_sha256": config_sha256(config),
        "methods": selected,
        "image_sha256": _file_sha256(cat_path),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _normalise_cached_data_cfg(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("Cached walkthrough preprocessing config must be an object")
    output = dict(value)
    for key in ("input_size", "mean", "std"):
        if key in output:
            output[key] = tuple(output[key])
    return output


def _load_sample_cat_cache(
    results_dir: Path, config: AppConfig, selected: list[str], cat_path: Path
) -> tuple[tuple[str, np.ndarray, dict[str, np.ndarray]], dict[str, Any]] | None:
    """Return a same-config cached cat panel so F1 does not recompute the P6 image."""

    path = _sample_cat_cache_path(results_dir)
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as archive:
            required = {"cache_key", "data_cfg", "maps", "methods", "x_raw"}
            if set(archive.files) != required:
                return None
            cache_key = str(archive["cache_key"].item())
            methods = archive["methods"].astype(str).tolist()
            raw = np.asarray(archive["x_raw"], dtype=np.float32)
            maps = np.asarray(archive["maps"], dtype=np.float32)
            data_cfg = _normalise_cached_data_cfg(json.loads(str(archive["data_cfg"].item())))
    except (OSError, ValueError, KeyError, json.JSONDecodeError, TypeError):
        return None
    if (
        cache_key != _sample_cat_cache_key(config, selected, cat_path)
        or methods != selected
        or raw.shape != (224, 224, 3)
        or maps.shape != (len(selected), 224, 224)
        or not (np.isfinite(raw).all() and np.isfinite(maps).all())
        or raw.min() < 0.0
        or raw.max() > 1.0
    ):
        return None
    try:
        validated_maps = {
            method: validate_attribution_map(maps[index]) for index, method in enumerate(selected)
        }
    except ValueError:
        return None
    return (
        "sample_cat",
        raw,
        validated_maps,
    ), data_cfg


def _save_sample_cat_cache(
    results_dir: Path, config: AppConfig, selected: list[str], cat_path: Path, result: Any
) -> None:
    """Persist F1's non-benchmark cat maps for a matching later report invocation."""

    maps = [validate_attribution_map(result.maps[method]) for method in selected]
    raw = np.asarray(result.x_raw, dtype=np.float32)
    if raw.shape != (224, 224, 3) or not np.isfinite(raw).all() or raw.min() < 0 or raw.max() > 1:
        raise ValueError("Sample-cat raw image must be finite (224, 224, 3) RGB in [0, 1]")
    path = _sample_cat_cache_path(results_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}.tmp.npz")
    np.savez_compressed(
        temporary,
        cache_key=np.asarray(_sample_cat_cache_key(config, selected, cat_path)),
        data_cfg=np.asarray(json.dumps(result.data_cfg, sort_keys=True, default=str)),
        methods=np.asarray(selected),
        maps=np.stack(maps, axis=0),
        x_raw=raw,
    )
    temporary.replace(path)


def _sample_cat_report_example(
    config: AppConfig, selected: list[str]
) -> tuple[tuple[str, np.ndarray, dict[str, np.ndarray]], dict[str, Any]]:
    """Generate the required non-benchmark cat panel through the shared P6 core."""

    cat_path = _sample_cat_path()
    if not cat_path.is_file():
        raise DataUnavailableError(f"F1 requires the bundled sample cat image: {cat_path}")
    cached = _load_sample_cat_cache(_results_dir(config), config, selected, cat_path)
    if cached is not None:
        return cached
    result = run_walkthrough(config, cat_path, methods=selected)
    missing = set(selected) - set(result.maps)
    if missing:
        raise ValueError(
            "Sample-cat walkthrough did not return every F1 map: " + ", ".join(sorted(missing))
        )
    _save_sample_cat_cache(_results_dir(config), config, selected, cat_path, result)
    return ("sample_cat", result.x_raw, dict(result.maps)), dict(result.data_cfg)


def explain_images(
    config: AppConfig,
    methods: list[str] | None = None,
    n_images: int | None = None,
    resume: bool = False,
) -> None:
    """Generate cached P2 attribution maps and their explain-only runtimes."""

    seed_everything(config.seed)
    results_dir = _results_dir(config)
    records = read_subsample(results_dir / "subsample.csv")
    if n_images is not None:
        records = records[:n_images]
    if not records:
        raise DataUnavailableError("The subsample CSV contains no images")
    selected = _select_explainers(config, methods)
    if resume:
        frozen = _frozen_invocation(results_dir)
        if frozen is not None:
            _validate_frozen_invocation(
                config,
                frozen,
                selected,
                len(records),
                context="Resume",
            )
    write_run_metadata(
        config,
        results_dir=results_dir,
        stage="explain",
        n_images=len(records),
        methods=selected,
    )
    predictions = _prediction_lookup(config, records)

    pending_by_method = {
        method: [
            (index, record)
            for index, record in enumerate(records)
            if not (
                resume
                and _load_cached_map(
                    _map_path(results_dir, method, record.image_id),
                    _map_cache_key(
                        config,
                        method,
                        record,
                        index,
                        _target_for_record(config, predictions, record),
                    ),
                )
                is not None
            )
        ]
        for method in selected
    }
    if not any(pending_by_method.values()):
        print("All requested attribution maps are already cached.")
        return

    requires_lrp = bool(pending_by_method.get("lrp"))
    if requires_lrp:
        model, lrp_model, data_cfg = load_model(config.model)
        parameter = next(model.parameters(), None)
        device = parameter.device if parameter is not None else torch.device("cpu")
    else:
        model, data_cfg, device = load_backbone(config.model)
        lrp_model = None
    preprocessor = Preprocessor(data_cfg)
    segment_cache_dir = results_dir / "segments"

    for method in selected:
        pending = pending_by_method[method]
        if not pending:
            print(f"{method}: all {len(records)} maps cached")
            continue
        method_dir = results_dir / "attributions" / method
        runtime_path = method_dir / "_runtime.csv"
        runtimes = _read_csv_by_id(runtime_path, _RUNTIME_FIELDS)
        delta_path = method_dir / "_convergence.csv"
        deltas = _read_csv_by_id(delta_path, _IG_DELTA_FIELDS) if method == "ig" else {}
        explainer = create_explainer(
            method,
            config=config,
            model=model,
            lrp_model=lrp_model,
            data_cfg=data_cfg,
            segment_cache_dir=segment_cache_dir,
        )
        try:
            for index, record in pending:
                processed = preprocessor.load_and_preprocess(record.path)
                x = processed.x.to(device=device, dtype=torch.float32)
                target = _target_for_record(config, predictions, record)
                _set_image_context(explainer, record.image_id, index)
                _synchronise(device)
                started = perf_counter()
                attribution = explainer.explain(x, target=target, x_raw=processed.x_raw)
                _synchronise(device)
                runtime_s = perf_counter() - started
                attribution = validate_attribution_map(attribution)
                _atomic_save_map(
                    _map_path(results_dir, method, record.image_id),
                    attribution,
                    _map_cache_key(config, method, record, index, target),
                )
                runtimes[record.image_id] = {
                    "image_id": record.image_id,
                    "runtime_s": f"{runtime_s:.9f}",
                }
                if method == "ig":
                    delta = getattr(explainer, "last_convergence_delta", None)
                    if delta is None:
                        raise ValueError("Integrated Gradients did not report a convergence delta")
                    deltas[record.image_id] = {
                        "image_id": record.image_id,
                        "convergence_delta": f"{float(delta):.9g}",
                        "abs_convergence_delta": f"{abs(float(delta)):.9g}",
                    }
                print(f"{method}: {record.image_id} in {runtime_s:.2f}s")
                _write_csv_by_id(runtime_path, _RUNTIME_FIELDS, runtimes)
                if method == "ig":
                    _write_csv_by_id(delta_path, _IG_DELTA_FIELDS, deltas)
        finally:
            _close_explainer(explainer)


def evaluate_images(
    config: AppConfig,
    methods: list[str] | None = None,
    n_images: int | None = None,
) -> None:
    """Evaluate cached maps with Quantus RegionPerturbation in resumable chunks."""

    seed_everything(config.seed)
    results_dir = _results_dir(config)
    records = read_subsample(results_dir / "subsample.csv")
    if n_images is not None:
        records = records[:n_images]
    if not records:
        raise DataUnavailableError("The subsample CSV contains no images")
    selected = _select_explainers(config, methods)
    frozen = _frozen_invocation(results_dir)
    if frozen is not None:
        _validate_frozen_invocation(
            config,
            frozen,
            selected,
            len(records),
            context="Evaluation",
        )
    predictions = _prediction_lookup(config, records)
    if config.eval.patch_size < 1 or 224 % config.eval.patch_size:
        raise ValueError("eval.patch_size must be a positive divisor of 224")
    if config.eval.chunk < 1:
        raise ValueError("eval.chunk must be positive")
    regions = (224 // config.eval.patch_size) ** 2

    for method in selected:
        missing = [
            record.image_id
            for index, record in enumerate(records)
            if _load_cached_map(
                _map_path(results_dir, method, record.image_id),
                _map_cache_key(
                    config,
                    method,
                    record,
                    index,
                    _target_for_record(config, predictions, record),
                ),
            )
            is None
        ]
        if missing:
            raise DataUnavailableError(
                f"{method} attribution cache is incomplete; generate maps before evaluation. "
                f"Missing {len(missing)} IDs."
            )

    model, data_cfg, device = load_backbone(config.model)
    preprocessor = Preprocessor(data_cfg)
    metric_rows = _read_metrics(results_dir / "metrics_per_image.csv")
    runtime_by_method = {
        method: _read_csv_by_id(
            results_dir / "attributions" / method / "_runtime.csv", _RUNTIME_FIELDS
        )
        for method in selected
    }

    for chunk_index, start in enumerate(range(0, len(records), config.eval.chunk)):
        chunk_records = records[start : start + config.eval.chunk]
        image_ids = [record.image_id for record in chunk_records]
        targets = np.asarray(
            [_target_for_record(config, predictions, record) for record in chunk_records],
            dtype=np.int64,
        )
        x_batch = np.concatenate(
            [preprocessor.load_and_preprocess(record.path).x.numpy() for record in chunk_records],
            axis=0,
        ).astype(np.float32, copy=False)
        probabilities: np.ndarray | None = None

        for method in selected:
            path = _curve_path(results_dir, method, chunk_index)
            maps = np.stack(
                [
                    _require_cached_map(
                        _map_path(results_dir, method, record.image_id),
                        _map_cache_key(
                            config,
                            method,
                            record,
                            start + row_index,
                            int(targets[row_index]),
                        ),
                    )
                    for row_index, record in enumerate(chunk_records)
                ],
                axis=0,
            )
            cache_key = _curve_cache_key(config, data_cfg, chunk_records, targets, maps)
            cached = _load_cached_curves(path, image_ids, regions, cache_key)
            if cached is None:
                if probabilities is None:
                    probabilities = target_probabilities(
                        model,
                        x_batch,
                        targets,
                        device=device,
                        batch_size=config.eval.batch_size,
                    )
                deletion, insertion = curves(
                    model,
                    x_batch,
                    targets,
                    maps,
                    probabilities,
                    baseline=config.baseline.value,
                    device=device,
                    batch_size=config.eval.batch_size,
                    patch_size=config.eval.patch_size,
                )
                _atomic_save_curves(path, image_ids, deletion, insertion, cache_key)
                print(f"{method}: wrote {path}")
            else:
                deletion, insertion = cached

            if not np.array_equal(deletion[:, 0], insertion[:, -1]):
                raise ValueError("Curve p0 endpoints do not agree")
            if not np.allclose(deletion[:, -1], insertion[:, 0], atol=1e-5):
                raise ValueError("Curve baseline endpoints do not agree")
            deletion_auc = auc(deletion, patch_size=config.eval.patch_size)
            insertion_auc = auc(insertion, patch_size=config.eval.patch_size)
            runtimes = runtime_by_method[method]
            for row_index, record in enumerate(chunk_records):
                runtime = runtimes.get(record.image_id)
                if runtime is None:
                    raise DataUnavailableError(
                        f"Missing explain runtime for {method}/{record.image_id}; "
                        "regenerate attribution."
                    )
                p0 = float(deletion[row_index, 0])
                del_auc = float(deletion_auc[row_index])
                ins_auc = float(insertion_auc[row_index])
                metric_rows[(record.image_id, method)] = {
                    "image_id": record.image_id,
                    "method": method,
                    "family": EXPLAINERS[method].family,
                    "pred_idx": predictions[record.image_id]["pred_idx"],
                    "p0": f"{p0:.9g}",
                    "p_baseline": f"{float(deletion[row_index, -1]):.9g}",
                    "deletion_auc": f"{del_auc:.9g}",
                    "insertion_auc": f"{ins_auc:.9g}",
                    "ins_minus_del": f"{ins_auc - del_auc:.9g}",
                    "runtime_s": runtime["runtime_s"],
                }

    _write_metrics(results_dir / "metrics_per_image.csv", metric_rows)
    for method in selected:
        method_rows = [metric_rows[(record.image_id, method)] for record in records]
        deletion_mean = float(np.mean([float(row["deletion_auc"]) for row in method_rows]))
        insertion_mean = float(np.mean([float(row["insertion_auc"]) for row in method_rows]))
        print(
            f"{method}: mean deletion AUC={deletion_mean:.6f}; "
            f"mean insertion AUC={insertion_mean:.6f}"
        )


def build_report(config: AppConfig) -> None:
    """Write reproducible tables and F1–F3 from a complete cached evaluation cohort."""

    seed_everything(config.seed)
    results_dir = _results_dir(config)
    selected = _select_explainers(config, None)
    records = read_subsample(results_dir / "subsample.csv")
    predictions = _prediction_lookup(config, records)
    metric_rows, image_ids = _report_metric_rows(results_dir, selected, predictions)
    _validate_report_manifest(config, results_dir, selected, image_ids)

    all_summary, all_pairwise, all_ranks = compute_statistics(
        metric_rows,
        n_boot=config.stats.n_boot,
        alpha=config.stats.alpha,
        seed=config.stats.seed,
    )
    summary_rows: list[dict[str, Any]] = [{"cohort": "all", **row} for row in all_summary]
    pairwise_rows: list[dict[str, Any]] = [{"cohort": "all", **row} for row in all_pairwise]
    rank_rows: list[dict[str, Any]] = [{"cohort": "all", **row} for row in all_ranks]

    correct_ids = {
        image_id
        for image_id in image_ids
        if predictions[image_id]["correct"].strip().lower() == "true"
    }
    if correct_ids:
        correct_rows = [row for row in metric_rows if row["image_id"] in correct_ids]
        correct_summary, correct_pairwise, correct_ranks = compute_statistics(
            correct_rows,
            n_boot=config.stats.n_boot,
            alpha=config.stats.alpha,
            seed=config.stats.seed,
        )
        summary_rows.extend({"cohort": "correct_only", **row} for row in correct_summary)
        pairwise_rows.extend({"cohort": "correct_only", **row} for row in correct_pairwise)
        rank_rows.extend({"cohort": "correct_only", **row} for row in correct_ranks)

    summary_rows.sort(key=lambda row: (str(row["cohort"]), str(row["metric"]), str(row["method"])))
    pairwise_rows.sort(
        key=lambda row: (
            str(row["cohort"]),
            str(row["metric"]),
            str(row["method_a"]),
            str(row["method_b"]),
        )
    )
    rank_rows.sort(key=lambda row: (str(row["cohort"]), str(row["metric"]), str(row["method"])))
    points = (224 // config.eval.patch_size) ** 2 + 1
    curves_by_method = _curve_arrays_for_report(results_dir, selected, image_ids, points)
    cat_example, data_cfg = _sample_cat_report_example(config, selected)
    examples = [
        cat_example,
        *_report_examples(
            config, records, image_ids[:7], selected, results_dir, data_cfg, predictions
        ),
    ]

    _write_csv_rows(results_dir / "summary.csv", _SUMMARY_FIELDS, summary_rows)
    _write_csv_rows(results_dir / "pairwise_tests.csv", _PAIRWISE_FIELDS, pairwise_rows)
    _write_csv_rows(results_dir / "ranks.csv", _RANK_FIELDS, rank_rows)
    figures_dir = results_dir / "figures"
    save_qualitative_grid(examples, figures_dir / "F1_qualitative_grid", methods=selected)
    save_mean_curve_figure(
        curves_by_method,
        figures_dir / "F2_mean_curves",
        families={method: EXPLAINERS[method].family for method in selected},
        n_boot=config.stats.n_boot,
        alpha=config.stats.alpha,
        seed=config.stats.seed,
    )
    save_auc_bar_figure(
        [row for row in summary_rows if row["cohort"] == "all"],
        figures_dir / "F3_auc_bars",
    )
    print(f"Wrote report tables and F1–F3 for {len(image_ids)} images to {results_dir}")


def create_walkthrough(config: AppConfig, image: Path, out: Path) -> None:
    """Generate the F4 artifact set for one image via the shared demo/benchmark machinery."""

    result = run_walkthrough(config, image)
    paths = render_walkthrough(result, out)
    if image.resolve() == _sample_cat_path().resolve():
        _save_sample_cat_cache(
            _results_dir(config),
            config,
            _select_explainers(config, None),
            _sample_cat_path(),
            result,
        )
    print(f"Wrote {len(paths)} walkthrough files for {image} to {out}")


def run_all(config: AppConfig) -> None:
    """Run the non-interactive benchmark stages through report generation."""

    create_subsample(config)
    generate_predictions(config)
    explain_images(config, resume=True)
    evaluate_images(config)
    build_report(config)
