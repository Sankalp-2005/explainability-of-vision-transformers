"""Local product web application for Explainability of Vision Transformers.

The first page deliberately imports no model or explainer code.  It serves a
small static product experience immediately while the model warms in the background.
Recent images use the same public API and result screen as uploads.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import logging
import math
import re
import shutil
import threading
import zipfile
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from secrets import token_urlsafe
from tempfile import NamedTemporaryFile
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

METHODS = ("rollout", "gradcam", "ig", "lrp", "lime", "shap")
METHOD_LABELS = {
    "rollout": "Attention Rollout",
    "gradcam": "Grad-CAM",
    "ig": "Integrated Gradients",
    "lrp": "Transformer LRP",
    "lime": "LIME",
    "shap": "KernelSHAP",
}
METHOD_EXPLANATIONS = {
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
FAMILY_LABELS = {
    "attention": "Attention",
    "gradient": "Gradient & relevance",
    "perturbation": "Perturbation",
    "reference": "Reference",
}
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_PREPARED_PAYLOAD_BYTES = 12 * 1024 * 1024
WEB_PAYLOAD_SCHEMA_VERSION = 1
LIVE_CURVE_INTERVALS = 8
HISTORY_FALLBACK_SECONDS = 15
_UPLOAD_ID = re.compile(r"upload-([a-f0-9]{64})\Z")
_ARCHIVE_FILE = re.compile(r"[a-f0-9]{64}\.npz\Z")
_SAMPLE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
_SAMPLE_TITLES = {
    "original-cat": "Cat",
    "golden-retriever-garden": "Dog",
    "red-sports-car-coast": "Car",
    "scarlet-macaw-branch": "Macaw",
    "passenger-airliner-sky": "Airliner",
    "pineapple-kitchen-table": "Pineapple",
}
logger = logging.getLogger(__name__)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


@dataclass(slots=True)
class RecentImage:
    """Safe presentation metadata for one local recent image."""

    identifier: str
    title: str
    subtitle: str
    source: Path
    created_at: str
    source_sha256: str | None = None
    payload_path: Path | None = None
    payload_sha256: str | None = None
    prepared_samples: int | None = None
    available_methods: tuple[str, ...] = ()
    decoded_sha256: str | None = None


@dataclass(slots=True)
class SavedUpload:
    identifier: str
    title: str
    created_at: str
    archive: Path
    samples: int | None
    methods: tuple[str, ...]

    @property
    def thumbnail_url(self) -> str:
        return f"/api/recent/{self.identifier}/image"


@dataclass(slots=True)
class PreparedProductResult:
    """Browser-ready data prepared before the presentation, with no model state."""

    payload: dict[str, Any]
    original_url: str


@dataclass(slots=True)
class StoredResult:
    """One in-memory explanation result, never exposed as a raw Python object."""

    result: Any
    title: str
    methods: tuple[str, ...]
    recent_id: str | None = None
    samples: int | None = None


@dataclass(slots=True)
class AnalysisJob:
    """Progress state for one user-initiated live analysis."""

    identifier: str
    title: str
    methods: tuple[str, ...]
    samples: int
    status: str = "queued"
    completed: int = 0
    total: int = 0
    active_method: str | None = None
    phase: str | None = None
    result_id: str | None = None
    error: str | None = None
    recent_id: str | None = None
    history_warning: str | None = None
    history_future: Future[None] | None = None


@dataclass(slots=True)
class ProductState:
    """Local state for the shared model, serial analysis and background saves."""

    project_root: Path
    lock: threading.RLock = field(default_factory=threading.RLock)
    engine_lock: threading.Lock = field(default_factory=threading.Lock)
    executor: ThreadPoolExecutor = field(
        default_factory=lambda: ThreadPoolExecutor(max_workers=1, thread_name_prefix="xai-live")
    )
    history_executor: ThreadPoolExecutor = field(
        default_factory=lambda: ThreadPoolExecutor(max_workers=1, thread_name_prefix="xai-history")
    )
    pending_saves: dict[str, tuple[Callable[[], None], threading.Timer]] = field(
        default_factory=dict
    )
    engine: Any = None
    jobs: dict[str, AnalysisJob] = field(default_factory=dict)
    results: dict[str, StoredResult] = field(default_factory=dict)
    prepared_payloads: dict[tuple[str, int, str], dict[str, Any]] = field(default_factory=dict)
    source_hash_matches: dict[tuple[str, int, int, str], bool] = field(default_factory=dict)


def _safe_relative_sample(project_root: Path, raw_path: object) -> Path | None:
    """Resolve a manifest path only when it stays within the public sample folder."""

    if not isinstance(raw_path, str):
        return None
    relative = Path(raw_path)
    if relative.is_absolute() or ".." in relative.parts:
        return None
    samples_root = (project_root / "samples").resolve()
    candidate = (project_root / relative).resolve()
    try:
        candidate.relative_to(samples_root)
    except ValueError:
        return None
    if not candidate.is_file() or candidate.suffix.lower() not in IMAGE_SUFFIXES:
        return None
    return candidate


def _safe_prepared_payload(project_root: Path, raw_path: object) -> Path | None:
    """Resolve a manifest payload only when it stays in the local presentation folder."""

    if not isinstance(raw_path, str):
        return None
    relative = Path(raw_path)
    if relative.is_absolute() or ".." in relative.parts or relative.suffix.lower() != ".json":
        return None
    payload_root = (project_root / "demo_cache").resolve()
    candidate = (payload_root / relative).resolve()
    try:
        candidate.relative_to(payload_root)
    except ValueError:
        return None
    try:
        is_usable = candidate.is_file() and candidate.stat().st_size <= MAX_PREPARED_PAYLOAD_BYTES
    except OSError:
        return None
    if not is_usable:
        return None
    return candidate


def _sha256_text(value: object) -> str | None:
    if not isinstance(value, str) or len(value) != 64:
        return None
    try:
        int(value, 16)
    except ValueError:
        return None
    return value.lower()


def _payload_reference(project_root: Path, value: object) -> tuple[Path | None, str | None]:
    """Extract an optional, hashed browser payload reference from a manifest entry."""

    if not isinstance(value, dict) or value.get("schema_version") != WEB_PAYLOAD_SCHEMA_VERSION:
        return None, None
    expected_sha256 = _sha256_text(value.get("sha256"))
    if expected_sha256 is None:
        return None, None
    path = _safe_prepared_payload(project_root, value.get("relative_path"))
    return path, expected_sha256 if path is not None else None


def _prepared_samples(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and 50 <= value <= 1_000:
        return value
    return None


def _friendly_title(path: Path) -> str:
    """Turn a sample filename into a concise fallback card title."""

    words = path.stem.replace("_", " ").replace("-", " ").split()
    return " ".join(word.capitalize() for word in words) or "Recent image"


def _read_recent_manifest(project_root: Path) -> dict[str, Any] | None:
    manifest_path = project_root.resolve() / "demo_cache" / "manifest.v1.json"
    try:
        if manifest_path.resolve() != manifest_path:
            return None
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(manifest, dict) and isinstance(manifest.get("entries"), list):
        return manifest
    return None


def _recent_images(project_root: Path) -> list[RecentImage]:
    """Read safe, user-facing recent-image records without importing the XAI stack."""
    manifest = _read_recent_manifest(project_root)
    if manifest is None:
        return []
    seen: set[str] = set()
    recent: list[RecentImage] = []
    for entry in manifest["entries"]:
        if not isinstance(entry, dict):
            continue
        identifier = entry.get("gallery_id")
        source = entry.get("source")
        if not (
            isinstance(identifier, str) and _SAMPLE_ID.fullmatch(identifier)
            and isinstance(source, dict)
        ):
            continue
        if identifier in seen:
            continue
        path = _safe_relative_sample(project_root, source.get("relative_path"))
        if path is None:
            continue
        title = entry.get("display_name")
        subtitle = entry.get("description")
        source_sha256 = _sha256_text(source.get("file_sha256"))
        payload_reference = entry.get("web_payload")
        payload_path, payload_sha256 = _payload_reference(project_root, payload_reference)
        prepared_samples = (
            _prepared_samples(payload_reference.get("samples"))
            if payload_path is not None and isinstance(payload_reference, dict)
            else None
        )
        # Only describe methods as immediately available when this entry has a
        # browser-ready result.  A manifest may also describe an image intended
        # for a live run; presenting its partial metadata here would make the
        # selection UI promise a result it cannot serve immediately.
        entry_methods = entry.get("methods")
        available: list[str] = []
        if payload_path is not None and isinstance(entry_methods, list):
            for method in entry_methods:
                if isinstance(method, str) and method in METHODS and method not in available:
                    available.append(method)
        available_methods = tuple(available)
        display_title = (
            title.strip()
            if isinstance(title, str) and title.strip()
            else _friendly_title(path)
        )
        recent.append(
            RecentImage(
                identifier=identifier,
                title=_SAMPLE_TITLES.get(identifier, display_title),
                subtitle=(
                    subtitle.strip()
                    if isinstance(subtitle, str) and subtitle.strip()
                    else "Explore what the model saw and why it predicted this image."
                ),
                source=path,
                created_at=str(entry.get("created_at_utc", "")),
                source_sha256=source_sha256,
                payload_path=payload_path,
                payload_sha256=payload_sha256,
                prepared_samples=prepared_samples,
                available_methods=available_methods,
                decoded_sha256=_sha256_text(source.get("decoded_rgb_sha256")),
            )
        )
        seen.add(identifier)
    return sorted(recent, key=lambda item: item.created_at, reverse=True)


def _find_recent(project_root: Path, identifier: str) -> RecentImage:
    for item in _recent_images(project_root):
        if item.identifier == identifier:
            return item
    raise HTTPException(status_code=404, detail="Image not found")


def _upload_directory(root: Path, identifier: str) -> Path | None:
    match = _UPLOAD_ID.fullmatch(identifier)
    if match is None:
        return None
    uploads = root.resolve() / "demo_cache" / "uploads"
    directory = uploads / match[1]
    return directory if directory.resolve() == directory else None


def _saved_upload(root: Path, identifier: str) -> SavedUpload | None:
    directory = _upload_directory(root, identifier)
    if directory is None:
        return None
    try:
        record = json.loads((directory / "recent.json").read_text(encoding="utf-8"))
        name = record["archive"]
        title = record["title"]
        created_at = record["created_at"]
        methods = _parse_methods(record["methods"])
    except (OSError, ValueError, KeyError, TypeError, HTTPException):
        return None
    if not isinstance(name, str) or _ARCHIVE_FILE.fullmatch(name) is None:
        return None
    archive = directory / name
    if archive.resolve() != archive or not archive.is_file():
        return None
    if not isinstance(title, str) or not isinstance(created_at, str):
        return None
    return SavedUpload(
        identifier, title, created_at, archive, _prepared_samples(record.get("samples")), methods
    )


def _write_recent_file(path: Path, payload: bytes) -> None:
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _sample_prediction_dirs(root: Path, item: RecentImage) -> list[Path]:
    """Find prediction directories owned by this sample, leaving shared inputs alone."""
    cache_root = root.resolve() / "demo_cache"
    folders = ("gallery", "web", "recent-samples")
    paths = [cache_root / folder / item.identifier for folder in folders]
    if item.decoded_sha256 is not None:
        shared = any(
            other.identifier != item.identifier and other.decoded_sha256 == item.decoded_sha256
            for other in _recent_images(root)
        )
        old_archive = _upload_directory(root, f"upload-{item.decoded_sha256}")
        if not shared and old_archive is not None and not (old_archive / "recent.json").exists():
            paths.append(old_archive)
    return [path for path in paths if path.resolve() == path and path.is_dir()]


def _publish_upload(
    archive: Path, image: Any, title: str, samples: int | None, methods: tuple[str, ...],
    *, created_at: str | None = None,
) -> None:
    thumbnail = archive.with_name("thumbnail.jpg")
    if not thumbnail.is_file():
        preview = image.copy()
        preview.thumbnail((640, 640))
        buffer = io.BytesIO()
        preview.save(buffer, format="JPEG", quality=88)
        _write_recent_file(thumbnail, buffer.getvalue())
    record = {
        "archive": archive.name,
        "title": title,
        "created_at": created_at or datetime.now(UTC).isoformat(),
        "samples": samples,
        "methods": list(methods),
    }
    _write_recent_file(archive.with_name("recent.json"), json.dumps(record).encode("utf-8"))


def _recover_recent_uploads(state: ProductState) -> None:
    """Index older uploads during startup, leaving the main page free to load."""
    root = state.project_root
    uploads = root / "demo_cache" / "uploads"
    bundled = {item.decoded_sha256 for item in _recent_images(root)}
    for directory in uploads.glob("*"):
        identifier = f"upload-{directory.name}"
        if _upload_directory(root, identifier) is None or directory.name in bundled:
            continue
        if _saved_upload(root, identifier) is not None:
            continue
        try:
            archives = sorted(
                (path for path in directory.glob("*.npz")
                 if _ARCHIVE_FILE.fullmatch(path.name) and path.resolve() == path),
                key=lambda path: path.stat().st_mtime_ns,
                reverse=True,
            )
            if not archives:
                continue
            from PIL import Image

            from xai_vit.demo_cache import load_saved_upload

            for archive in archives:
                result = load_saved_upload(archive)
                if result is None or not result.source_id.startswith("walkthrough_upload_"):
                    continue
                methods = tuple(method for method in result.maps if method in METHODS)
                if not methods:
                    continue
                with state.lock:
                    _publish_upload(
                        archive, Image.fromarray(result.input_rgb),
                        f"Recovered upload {directory.name[:6]}", None, methods,
                        created_at=datetime.fromtimestamp(archive.stat().st_mtime, UTC).isoformat(),
                    )
                break
        except (OSError, ValueError):
            logger.exception("Could not recover a saved upload from %s", directory.name)


def _parse_methods(raw: object) -> tuple[str, ...]:
    """Validate the six public explanation choices supplied by the browser."""

    value = raw
    if isinstance(raw, str):
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = [part.strip() for part in raw.split(",") if part.strip()]
    if not isinstance(value, list) or not value:
        raise HTTPException(status_code=422, detail="Choose at least one explanation method")
    methods = tuple(str(method) for method in value)
    if len(set(methods)) != len(methods) or set(methods) - set(METHODS):
        raise HTTPException(status_code=422, detail="The requested explanation methods are invalid")
    return methods


def _parse_samples(samples: int) -> int:
    if not 50 <= samples <= 1_000:
        raise HTTPException(status_code=422, detail="Samples must be between 50 and 1,000")
    return samples


def _core_config(project_root: Path, samples: int) -> Any:
    """Import the core lazily and create one isolated live-analysis configuration."""

    import sys

    source = project_root / "src"
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from xai_vit.config import load_config

    config = copy.deepcopy(load_config(project_root / "configs" / "demo.yaml"))
    config.lime.num_samples = samples
    config.shap.nsamples = samples
    return config


def _prepared_result(
    state: ProductState, item: RecentImage, methods: tuple[str, ...], samples: int
) -> Any | None:
    """Return a matching browser payload without importing the XAI runtime."""

    if not _source_matches_manifest(state, item):
        return None
    payload = _load_prepared_payload(state, item, samples)
    if payload is None:
        return None
    available = {
        record.get("name")
        for record in payload["methods"]
        if isinstance(record, dict) and isinstance(record.get("name"), str)
    }
    if not set(methods).issubset(available):
        return None
    return PreparedProductResult(
        payload=payload,
        original_url="/media/" + item.source.relative_to(state.project_root).as_posix(),
    )


def _source_matches_manifest(state: ProductState, item: RecentImage) -> bool:
    """Confirm a Recent image still matches the source recorded during preparation."""

    if item.source_sha256 is None:
        return False
    try:
        stat = item.source.stat()
        key = str(item.source), stat.st_mtime_ns, stat.st_size, item.source_sha256
        with state.lock:
            cached = state.source_hash_matches.get(key)
        if cached is not None:
            return cached
        digest = hashlib.sha256()
        with item.source.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError:
        return False
    matches = digest.hexdigest() == item.source_sha256
    with state.lock:
        state.source_hash_matches[key] = matches
    return matches


def _valid_prepared_payload(payload: object, samples: int) -> bool:
    """Accept only the small, self-contained product payload schema we emit."""

    if not isinstance(payload, dict):
        return False
    if (
        payload.get("schema_version") != WEB_PAYLOAD_SCHEMA_VERSION
        or payload.get("samples") != samples
    ):
        return False
    normalized_preview = payload.get("normalized_preview")
    prediction = payload.get("prediction")
    methods = payload.get("methods")
    curves = payload.get("curves")
    if not isinstance(normalized_preview, str) or not normalized_preview.startswith(
        "data:image/png;base64,"
    ):
        return False
    if not isinstance(prediction, dict) or not isinstance(prediction.get("label"), str):
        return False
    if not _finite_number(prediction.get("probability")):
        return False
    if not isinstance(prediction.get("top5"), list) or not isinstance(methods, list) or not methods:
        return False
    if not isinstance(curves, dict) or not isinstance(curves.get("x"), list):
        return False
    deletion = curves.get("deletion")
    insertion = curves.get("insertion")
    if not isinstance(deletion, dict) or not isinstance(insertion, dict):
        return False
    names: set[str] = set()
    point_count = len(curves["x"])
    if point_count < 2 or not all(_finite_number(value) for value in curves["x"]):
        return False
    for record in methods:
        if not isinstance(record, dict):
            return False
        name = record.get("name")
        if not isinstance(name, str) or name not in METHODS or name in names:
            return False
        if not isinstance(record.get("overlay"), str) or not record["overlay"].startswith(
            "data:image/png;base64,"
        ):
            return False
        if not all(
            _finite_number(record.get(field))
            for field in ("deletion_auc", "insertion_auc", "runtime_s")
        ):
            return False
        if not all(
            isinstance(record.get(field), str) for field in ("label", "family", "description")
        ):
            return False
        if not isinstance(record.get("signed"), bool):
            return False
        if not isinstance(deletion.get(name), list) or not isinstance(insertion.get(name), list):
            return False
        if len(deletion[name]) != point_count or len(insertion[name]) != point_count:
            return False
        if not all(_finite_number(value) for value in deletion[name] + insertion[name]):
            return False
        names.add(name)
    trace = payload.get("trace")
    if trace is not None and not _valid_trace_payload(trace, names):
        return False
    return True


def _finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _bounded_int(value: object, minimum: int, maximum: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and minimum <= value <= maximum


def _trace_grid_patch_count(value: object) -> int | None:
    """Validate the fixed visual-token grid used by an optional guided audit."""

    if not isinstance(value, dict):
        return None
    rows = value.get("rows")
    columns = value.get("columns")
    patch_size = value.get("patch_size")
    patch_count = value.get("patch_count")
    if not (
        _bounded_int(rows, 1, 64)
        and _bounded_int(columns, 1, 64)
        and _bounded_int(patch_size, 1, 512)
        and _bounded_int(patch_count, 1, 4_096)
        and rows * columns == patch_count
    ):
        return None
    return patch_count


def _valid_trace_payload(value: object, method_names: set[str]) -> bool:
    """Validate optional guided-audit data without changing the base result contract.

    Older prepared result sidecars intentionally omit ``trace``.  When a trace
    is present, it is restricted to compact numeric/token metadata and the
    already-selected method names, so a malformed sidecar cannot become an
    arbitrary browser response.
    """

    if not isinstance(value, dict):
        return False
    grid = value.get("token_grid")
    patch_count = _trace_grid_patch_count(grid) if grid is not None else None

    challenge = value.get("challenge")
    if challenge is not None:
        if patch_count is None or not isinstance(challenge, dict):
            return False
        baseline_rgb = challenge.get("baseline_rgb")
        milestones = challenge.get("milestones")
        method_data = challenge.get("methods")
        if not (
            isinstance(baseline_rgb, list)
            and len(baseline_rgb) == 3
            and all(
                _finite_number(channel) and 0.0 <= float(channel) <= 255.0
                for channel in baseline_rgb
            )
            and isinstance(milestones, list)
            and 2 <= len(milestones) <= 12
            and isinstance(method_data, dict)
            and method_data
        ):
            return False
        last_fraction = -1.0
        last_patch_count = -1
        for milestone in milestones:
            if not isinstance(milestone, dict):
                return False
            fraction = milestone.get("fraction")
            changed_patches = milestone.get("patch_count")
            if not (
                _finite_number(fraction)
                and 0.0 <= float(fraction) <= 1.0
                and _bounded_int(changed_patches, 0, patch_count)
                and float(fraction) >= last_fraction
                and changed_patches >= last_patch_count
            ):
                return False
            last_fraction = float(fraction)
            last_patch_count = changed_patches
        for method, record in method_data.items():
            if method not in method_names or not isinstance(record, dict):
                return False
            patch_order = record.get("patch_order")
            deletion = record.get("deletion_probabilities")
            insertion = record.get("insertion_probabilities")
            if not (
                isinstance(patch_order, list)
                and len(patch_order) == patch_count
                and sorted(patch_order) == list(range(patch_count))
                and isinstance(deletion, list)
                and isinstance(insertion, list)
                # The guided view uses a compact subset of the real curve at
                # its declared visual milestones, rather than duplicating all
                # 197 points already present in ``curves``.
                and len(deletion) == len(milestones)
                and len(insertion) == len(milestones)
                and all(
                    _finite_number(probability) and 0.0 <= float(probability) <= 1.0
                    for probability in deletion
                )
                and all(
                    _finite_number(probability) and 0.0 <= float(probability) <= 1.0
                    for probability in insertion
                )
            ):
                return False

    consensus = value.get("consensus")
    if consensus is not None:
        if patch_count is None or not isinstance(consensus, dict):
            return False
        top_fraction = consensus.get("top_fraction")
        top_patch_count = consensus.get("top_patch_count")
        eligible_methods = consensus.get("eligible_methods")
        agreement_counts = consensus.get("agreement_counts")
        max_agreement = consensus.get("max_agreement")
        if not (
            _finite_number(top_fraction)
            and 0.0 <= float(top_fraction) <= 1.0
            and _bounded_int(top_patch_count, 0, patch_count)
            and isinstance(eligible_methods, list)
            and len(set(eligible_methods)) == len(eligible_methods)
            and all(
                isinstance(method, str) and method in method_names for method in eligible_methods
            )
            and isinstance(agreement_counts, list)
            and len(agreement_counts) == patch_count
            and all(_bounded_int(count, 0, len(eligible_methods)) for count in agreement_counts)
            and _bounded_int(max_agreement, 0, len(eligible_methods))
            and max_agreement == max(agreement_counts, default=0)
        ):
            return False

    verdict = value.get("verdict")
    if verdict is not None:
        if patch_count is None or not isinstance(verdict, dict):
            return False
        available_count = verdict.get("available_method_count")
        class_specific_count = verdict.get("class_specific_method_count")
        deletion_method = verdict.get("best_deletion_method")
        insertion_method = verdict.get("best_insertion_method")
        shared_count = verdict.get("shared_top_patch_count")
        if not (
            _bounded_int(available_count, 0, len(method_names))
            and _bounded_int(class_specific_count, 0, available_count)
            and (deletion_method is None or deletion_method in method_names)
            and (insertion_method is None or insertion_method in method_names)
            and _bounded_int(shared_count, 0, patch_count)
        ):
            return False
    return True


def _load_prepared_payload(
    state: ProductState, item: RecentImage, samples: int
) -> dict[str, Any] | None:
    """Read and memoize a verified Recent-images payload using only the standard library."""

    if item.payload_path is None or item.payload_sha256 is None:
        return None
    try:
        stat = item.payload_path.stat()
        if stat.st_size > MAX_PREPARED_PAYLOAD_BYTES:
            return None
        key = item.identifier, stat.st_mtime_ns, item.payload_sha256
        with state.lock:
            cached = state.prepared_payloads.get(key)
        if cached is not None:
            return cached if _valid_prepared_payload(cached, samples) else None
        raw = item.payload_path.read_bytes()
    except OSError:
        return None
    if hashlib.sha256(raw).hexdigest() != item.payload_sha256:
        return None
    try:
        payload = json.loads(raw)
    except (TypeError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not _valid_prepared_payload(payload, samples):
        return None
    with state.lock:
        state.prepared_payloads[key] = payload
    return payload


def _engine_for(state: ProductState, config: Any) -> Any:
    """Load the model once, reusing the startup instance for live jobs."""

    with state.engine_lock:
        if state.engine is None:
            from xai_vit.walkthrough import load_walkthrough_engine

            state.engine = load_walkthrough_engine(config, prefer_local_weights=True)
        return state.engine


def _warm_engine(state: ProductState) -> None:
    try:
        import torch

        from xai_vit.model import load_lrp_model

        config = _core_config(state.project_root, 200)
        engine = _engine_for(state, config)
        with torch.inference_mode():
            sample = torch.zeros((1, *engine.data_cfg["input_size"]), device=engine.device)
            engine.model(sample)
        engine.lrp_model = load_lrp_model(config.model, engine.model, engine.device)
        logger.info("Vision Transformer and LRP models are ready")
    except Exception:
        logger.exception("Startup model warmup failed. A live analysis can retry model loading")


def _begin_history_save(state: ProductState, job: AnalysisJob) -> Future[None] | None:
    with state.lock:
        pending = state.pending_saves.pop(job.identifier, None)
        if pending is not None:
            save, timer = pending
            timer.cancel()
            job.history_future = state.history_executor.submit(save)
        return job.history_future


def _progress_callback(job: AnalysisJob, state: ProductState) -> Callable[[str, int, int], None]:
    def report(method: str, completed: int, total: int) -> None:
        with state.lock:
            job.active_method = method
            job.completed = completed
            job.total = total
            job.status = "running"

    return report


def _store_result(
    state: ProductState, result: Any, title: str, methods: tuple[str, ...],
    *, recent_id: str | None = None, samples: int | None = None,
) -> str:
    identifier = token_urlsafe(12)
    with state.lock:
        state.results[identifier] = StoredResult(
            result=result,
            title=title,
            methods=methods,
            recent_id=recent_id,
            samples=samples,
        )
    return identifier


def _run_live_job(
    state: ProductState,
    job: AnalysisJob,
    image_factory: Callable[[], Any],
) -> None:
    """Execute a long-running live walkthrough off the event loop."""

    try:
        with state.lock:
            job.status = "running"
            job.phase = "preparing"
            job.total = len(job.methods)
        config = _core_config(state.project_root, job.samples)
        image = image_factory()
        from xai_vit.demo_cache import (
            cache_identity,
            load_upload_cache,
            save_upload_cache,
            upload_archive_path,
        )
        from xai_vit.walkthrough import run_walkthrough

        cache_root = state.project_root / "demo_cache"
        archive = None
        save_to_recent = job.recent_id is None or _UPLOAD_ID.fullmatch(job.recent_id) is not None
        if save_to_recent:
            identity = cache_identity(
                config, image, job.methods, curve_intervals=LIVE_CURVE_INTERVALS
            )
            archive = upload_archive_path(cache_root, identity)
            with state.lock:
                job.recent_id = f"upload-{identity.image_sha256}"
        else:
            cache_root = cache_root / "recent-samples" / job.recent_id

        def activity(method: str, phase: str) -> None:
            with state.lock:
                job.active_method = method
                job.phase = phase

        result = load_upload_cache(
            config,
            image,
            job.methods,
            root=cache_root,
            curve_intervals=LIVE_CURVE_INTERVALS,
        )
        needs_archive = result is None
        if needs_archive:
            engine = _engine_for(state, config)
            if {"lime", "shap"}.intersection(job.methods):
                from xai_vit.explainers.superpixels import memory_segment_cache

                segments = memory_segment_cache()
            else:
                segments = nullcontext()
            with segments:
                result = run_walkthrough(
                    config,
                    image,
                    methods=job.methods,
                    engine=engine,
                    progress=_progress_callback(job, state),
                    activity=activity,
                    curve_intervals=LIVE_CURVE_INTERVALS,
                    retry_single_region=True,
                )

        finished_at = datetime.now(UTC).isoformat()

        def persist() -> None:
            try:
                saved_archive = archive
                if needs_archive:
                    saved_archive = save_upload_cache(
                        config, image, result, job.methods, root=cache_root,
                        curve_intervals=LIVE_CURVE_INTERVALS,
                    )
                if save_to_recent and saved_archive is not None and job.recent_id is not None:
                    with state.lock:
                        previous = _saved_upload(state.project_root, job.recent_id)
                        if previous is None or previous.created_at <= finished_at:
                            _publish_upload(
                                saved_archive, image, job.title, job.samples, job.methods,
                                created_at=finished_at,
                            )
            except Exception:
                logger.exception("Could not save Recent Images entry for job %s", job.identifier)
                if save_to_recent:
                    with state.lock:
                        job.history_warning = "The analysis could not be saved to Recent Images."

        with state.lock:
            job.result_id = _store_result(
                state, result, job.title, job.methods, recent_id=job.recent_id, samples=job.samples
            )
            if needs_archive or save_to_recent:
                # Save abandoned results too, even if no browser acknowledges the display.
                timer = threading.Timer(HISTORY_FALLBACK_SECONDS, _begin_history_save, (state, job))
                timer.daemon = True
                state.pending_saves[job.identifier] = persist, timer
                timer.start()
            job.completed = job.total
            job.status = "complete"
    except Exception:
        logger.exception("Live analysis failed for job %s", job.identifier)
        with state.lock:
            job.status = "error"
            job.error = "The analysis could not complete. Please try another image or method set."


def _png_data_uri(image: Any, *, max_side: int | None = None) -> str:
    from base64 import b64encode

    from PIL import Image

    buffer = io.BytesIO()
    preview = Image.fromarray(image)
    if max_side is not None:
        preview.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    preview.save(buffer, format="PNG", compress_level=1)
    return "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")


def _normalised_preview(result: Any) -> Any:
    import numpy as np

    tensor = np.asarray(result.normalized_input, dtype=np.float32)
    mean = np.asarray(result.data_cfg["mean"], dtype=np.float32)
    std = np.asarray(result.data_cfg["std"], dtype=np.float32)
    pixels = np.clip(tensor[0].transpose(1, 2, 0) * std + mean, 0.0, 1.0)
    return np.round(pixels * 255.0).astype(np.uint8)


def _label(index: int) -> str:
    try:
        from timm.data import ImageNetInfo

        description = ImageNetInfo().index_to_description(index)
    except (AttributeError, IndexError, KeyError):
        description = "ImageNet class"
    return f"{index}: {description}"


def _insights(result: Any, methods: tuple[str, ...]) -> list[dict[str, str]]:
    deletion_leader = min(methods, key=lambda method: result.deletion_auc[method])
    insertion_leader = max(methods, key=lambda method: result.insertion_auc[method])
    labels = {method: METHOD_LABELS[method] for method in methods}
    return [
        {
            "title": "Prediction evidence",
            "body": (
                f"{_label(result.target_idx)} is the explained prediction. Bright regions show "
                "where a method found evidence for that prediction; signed maps can also show "
                "evidence against it."
            ),
        },
        {
            "title": "Faithfulness at a glance",
            "body": (
                f"On this image and shared perturbation test, {labels[deletion_leader]} has the "
                f"lowest deletion AUC ({result.deletion_auc[deletion_leader]:.3f}) and "
                f"{labels[insertion_leader]} has the highest insertion AUC "
                f"({result.insertion_auc[insertion_leader]:.3f})."
            ),
        },
        {
            "title": "Use explanations carefully",
            "body": (
                "These maps describe model evidence under one fixed evaluation protocol. They are "
                "not a ground-truth account of every visual feature in the image."
            ),
        },
    ]


def _prepared_insights(
    prediction: dict[str, Any], selected_methods: list[dict[str, Any]]
) -> list[dict[str, str]]:
    deletion_leader = min(selected_methods, key=lambda method: float(method["deletion_auc"]))
    insertion_leader = max(selected_methods, key=lambda method: float(method["insertion_auc"]))
    return [
        {
            "title": "Prediction evidence",
            "body": (
                f"{prediction['label']} is the explained prediction. Bright regions show "
                "where a method found evidence for that prediction; signed maps can also show "
                "evidence against it."
            ),
        },
        {
            "title": "Faithfulness at a glance",
            "body": (
                f"On this image and shared perturbation test, {deletion_leader['label']} has "
                f"the lowest deletion AUC ({float(deletion_leader['deletion_auc']):.3f}) and "
                f"{insertion_leader['label']} has the highest insertion AUC "
                f"({float(insertion_leader['insertion_auc']):.3f})."
            ),
        },
        {
            "title": "Use explanations carefully",
            "body": (
                "These maps describe model evidence under one fixed evaluation protocol. They are "
                "not a ground-truth account of every visual feature in the image."
            ),
        },
    ]


def _prepared_trace_for_selection(
    trace: object,
    selected_methods: tuple[str, ...],
    selected_records: list[dict[str, Any]],
) -> dict[str, object] | None:
    """Return the optional guided-audit data for exactly the selected methods.

    The sidecar may contain more methods than the user asked to inspect.  The
    response narrows its counterfactual paths and recalculates agreement from
    those real patch orderings, rather than leaking a verdict from an unseen
    method into the current audit.
    """

    if not isinstance(trace, dict):
        return None
    grid = trace.get("token_grid")
    patch_count = _trace_grid_patch_count(grid)
    if patch_count is None or not isinstance(grid, dict):
        return None
    rendered: dict[str, object] = {"token_grid": copy.deepcopy(grid)}
    challenge = trace.get("challenge")
    selected_challenge: dict[str, dict[str, Any]] = {}
    if isinstance(challenge, dict) and isinstance(challenge.get("methods"), dict):
        method_data = challenge["methods"]
        selected_challenge = {
            method: copy.deepcopy(method_data[method])
            for method in selected_methods
            if isinstance(method_data.get(method), dict)
        }
        if selected_challenge:
            rendered["challenge"] = {
                "baseline_rgb": copy.deepcopy(challenge.get("baseline_rgb")),
                "milestones": copy.deepcopy(challenge.get("milestones")),
                "methods": selected_challenge,
            }

    consensus = trace.get("consensus")
    agreement_counts: list[int] | None = None
    if isinstance(consensus, dict) and selected_challenge:
        raw_eligible = consensus.get("eligible_methods")
        eligible = (
            [method for method in raw_eligible if method in selected_challenge]
            if isinstance(raw_eligible, list)
            else []
        )
        top_patch_count = int(consensus.get("top_patch_count", 0))
        agreement_counts = [0] * patch_count
        for method in eligible:
            patch_order = selected_challenge[method]["patch_order"]
            for patch in patch_order[:top_patch_count]:
                agreement_counts[patch] += 1
        rendered["consensus"] = {
            "top_fraction": consensus["top_fraction"],
            "top_patch_count": top_patch_count,
            "eligible_methods": eligible,
            "agreement_counts": agreement_counts,
            "max_agreement": max(agreement_counts, default=0),
        }

    if selected_records:
        deletion_leader = min(selected_records, key=lambda method: float(method["deletion_auc"]))
        insertion_leader = max(selected_records, key=lambda method: float(method["insertion_auc"]))
        rendered["verdict"] = {
            "available_method_count": len(selected_records),
            "class_specific_method_count": sum(
                record.get("name") != "rollout" for record in selected_records
            ),
            "best_deletion_method": deletion_leader["name"],
            "best_insertion_method": insertion_leader["name"],
            "shared_top_patch_count": (
                sum(count >= 2 for count in agreement_counts)
                if agreement_counts is not None
                else 0
            ),
        }
    return rendered


def _serialise_prepared_result(
    stored: StoredResult, prepared: PreparedProductResult, result_id: str
) -> dict[str, object]:
    """Subset a preparation-time payload into the same response shape as live results."""

    payload = prepared.payload
    records = {
        record["name"]: record
        for record in payload["methods"]
        if isinstance(record, dict) and isinstance(record.get("name"), str)
    }
    selected = [records[method] for method in stored.methods]
    curves = payload["curves"]
    deletion = curves["deletion"]
    insertion = curves["insertion"]
    prediction = payload["prediction"]
    if not isinstance(prediction, dict):
        raise HTTPException(status_code=422, detail="Prepared analysis data is invalid")
    response: dict[str, object] = {
        "result_id": result_id,
        "title": stored.title,
        "original_url": prepared.original_url,
        "normalized_preview": payload["normalized_preview"],
        "prediction": prediction,
        "insights": _prepared_insights(prediction, selected),
        "methods": selected,
        "curves": {
            "x": curves["x"],
            "deletion": {method: deletion[method] for method in stored.methods},
            "insertion": {method: insertion[method] for method in stored.methods},
        },
        "download_url": f"/api/results/{result_id}/download",
        "report_url": f"/api/results/{result_id}/report",
    }
    trace = _prepared_trace_for_selection(payload.get("trace"), stored.methods, selected)
    if trace is not None:
        response["trace"] = trace
    return response


def _get_stored_result(state: ProductState, result_id: str) -> StoredResult:
    with state.lock:
        stored = state.results.get(result_id)
    if stored is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    return stored


def _serialise_result(state: ProductState, result_id: str) -> dict[str, object]:
    return _serialise_stored_result(_get_stored_result(state, result_id), result_id)


def _serialise_stored_result(stored: StoredResult, result_id: str) -> dict[str, object]:
    """Turn one validated core result into concise browser-ready product data."""

    result = stored.result
    if isinstance(result, PreparedProductResult):
        return _serialise_prepared_result(stored, result, result_id)

    import numpy as np

    from xai_vit.viz import SIGNED_METHODS, overlay_attribution

    rendered_methods: list[dict[str, object]] = []
    for method in stored.methods:
        overlay = overlay_attribution(
            result.x_raw,
            result.maps[method],
            signed=method in SIGNED_METHODS,
        )
        rendered_methods.append(
            {
                "name": method,
                "label": METHOD_LABELS[method],
                "family": FAMILY_LABELS.get(result.families[method], result.families[method]),
                "description": METHOD_EXPLANATIONS[method],
                "overlay": _png_data_uri(np.round(overlay * 255.0).astype(np.uint8)),
                "signed": method in SIGNED_METHODS,
                "deletion_auc": round(float(result.deletion_auc[method]), 4),
                "insertion_auc": round(float(result.insertion_auc[method]), 4),
                "runtime_s": round(float(result.runtime_s[method]), 2),
            }
        )
    counts = result.curve_patch_counts
    regions = (224 // result.patch_size) ** 2
    fractions = (
        np.linspace(0.0, 1.0, len(next(iter(result.deletion.values()))))
        if counts is None
        else np.asarray(counts) / regions
    )
    response = {
        "result_id": result_id,
        "title": stored.title,
        "original_url": _png_data_uri(np.asarray(result.input_rgb, dtype=np.uint8), max_side=960),
        "normalized_preview": _png_data_uri(_normalised_preview(result)),
        "prediction": {
            "label": _label(result.target_idx),
            "probability": round(float(result.target_probability), 4),
            "top5": [
                {
                    "label": _label(prediction.index),
                    "probability": round(float(prediction.probability), 4),
                }
                for prediction in result.top5
            ],
        },
        "insights": _insights(result, stored.methods),
        "methods": rendered_methods,
        "curves": {
            "x": [round(float(value), 6) for value in fractions],
            "sampled": counts is not None,
            "deletion": {
                method: [round(float(value), 6) for value in result.deletion[method]]
                for method in stored.methods
            },
            "insertion": {
                method: [round(float(value), 6) for value in result.insertion[method]]
                for method in stored.methods
            },
        },
        "download_url": f"/api/results/{result_id}/download",
        "report_url": f"/api/results/{result_id}/report",
    }
    if counts is not None:
        from xai_vit.demo_cache import build_trace_payload

        response["trace"] = build_trace_payload(result, stored.methods)
    return response


def _download_zip(state: ProductState, result_id: str) -> bytes:
    stored = _get_stored_result(state, result_id)
    if isinstance(stored.result, PreparedProductResult):
        return _download_prepared_zip(stored)

    import numpy as np
    from PIL import Image

    from xai_vit.viz import SIGNED_METHODS, overlay_attribution

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for method in stored.methods:
            overlay = overlay_attribution(
                stored.result.x_raw,
                stored.result.maps[method],
                signed=method in SIGNED_METHODS,
            )
            png = io.BytesIO()
            Image.fromarray(np.round(overlay * 255.0).astype(np.uint8)).save(png, format="PNG")
            archive.writestr(f"{method}_overlay.png", png.getvalue())
    return buffer.getvalue()


def _download_prepared_zip(stored: StoredResult) -> bytes:
    """Build an overlay download from browser-ready PNG data without XAI imports."""

    from base64 import b64decode

    prepared = stored.result
    if not isinstance(prepared, PreparedProductResult):
        raise HTTPException(status_code=422, detail="Prepared analysis data is invalid")
    records = {
        record["name"]: record
        for record in prepared.payload["methods"]
        if isinstance(record, dict) and isinstance(record.get("name"), str)
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for method in stored.methods:
            overlay = records[method]["overlay"]
            if not isinstance(overlay, str):
                raise HTTPException(status_code=422, detail="Prepared image data is invalid")
            try:
                encoded = overlay.split(",", maxsplit=1)[1]
                png = b64decode(encoded, validate=True)
            except (IndexError, ValueError) as exc:
                raise HTTPException(
                    status_code=422, detail="Prepared image data is invalid"
                ) from exc
            archive.writestr(f"{method}_overlay.png", png)
    return buffer.getvalue()


def _report_original_image(project_root: Path, url: str) -> bytes:
    from base64 import b64decode

    if url.startswith("/media/"):
        path = _safe_relative_sample(project_root, url.removeprefix("/media/"))
        if path is None:
            raise HTTPException(status_code=404, detail="Original image not found")
        return path.read_bytes()

    prefix, _, png = url.partition(",")
    if prefix != "data:image/png;base64" or not png:
        raise ValueError("Invalid original image for evidence report")
    return b64decode(png, validate=True)


def _job_payload(job: AnalysisJob) -> dict[str, object]:
    return {
        "id": job.identifier,
        "status": job.status,
        "completed": job.completed,
        "total": job.total,
        "active_method": job.active_method,
        "phase": job.phase if job.status == "running" else None,
        "result_url": f"/api/jobs/{job.identifier}/result" if job.result_id else None,
        "error": job.error,
        "history_warning": job.history_warning,
    }


def _new_job(
    state: ProductState, title: str, methods: tuple[str, ...], samples: int,
    *, recent_id: str | None = None,
) -> AnalysisJob:
    job = AnalysisJob(
        identifier=token_urlsafe(12),
        title=title,
        methods=methods,
        samples=samples,
        recent_id=recent_id,
    )
    with state.lock:
        state.jobs[job.identifier] = job
    return job


def _pil_from_bytes(payload: bytes) -> Any:
    from PIL import Image

    with Image.open(io.BytesIO(payload)) as opened:
        return opened.convert("RGB").copy()


def _pil_from_path(path: Path) -> Any:
    from PIL import Image

    with Image.open(path) as opened:
        return opened.convert("RGB").copy()


def create_app(project_root: Path | None = None, state: ProductState | None = None) -> FastAPI:
    """Create the local FastAPI application and warm the model on startup."""

    root = _project_root() if project_root is None else Path(project_root).resolve()
    active_state = ProductState(root) if state is None else state
    web_root = Path(__file__).resolve().parent / "web"
    index = web_root / "index.html"
    history_recovery: Future[None] | None = None

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        nonlocal history_recovery
        if (root / "configs" / "demo.yaml").is_file():
            active_state.executor.submit(_warm_engine, active_state)
        if (root / "demo_cache" / "uploads").is_dir():
            history_recovery = active_state.history_executor.submit(
                _recover_recent_uploads, active_state
            )
        try:
            yield
        finally:
            active_state.executor.shutdown(wait=True, cancel_futures=True)
            with active_state.lock:
                for identifier in list(active_state.pending_saves):
                    _begin_history_save(active_state, active_state.jobs[identifier])
            active_state.history_executor.shutdown(wait=True)

    app = FastAPI(
        title="Explainability of Vision Transformers",
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )
    app.state.product = active_state
    app.mount("/assets", StaticFiles(directory=web_root / "assets", check_dir=False), name="assets")

    @app.get("/", response_class=HTMLResponse)
    def landing() -> Response:
        if not index.is_file():
            return HTMLResponse("<h1>Explainability of Vision Transformers</h1>", status_code=503)
        return FileResponse(index)

    @app.get("/api/recent")
    def recent_images(response: Response) -> dict[str, list[dict[str, object]]]:
        response.headers["Cache-Control"] = "no-store"
        if history_recovery is not None:
            try:
                history_recovery.result()
            except Exception:
                logger.exception("Could not recover older uploads")
        items: list[dict[str, object]] = []
        with active_state.lock:
            for item in _recent_images(root):
                record: dict[str, object] = {
                    "id": item.identifier,
                    "title": item.title,
                    "subtitle": item.subtitle,
                    "thumbnail_url": "/media/" + item.source.relative_to(root).as_posix(),
                    "created_at": item.created_at,
                    "can_delete": True,
                }
                if item.prepared_samples is not None:
                    record["recommended_samples"] = item.prepared_samples
                if item.available_methods:
                    record["available_methods"] = list(item.available_methods)
                items.append(record)
            for directory in (root / "demo_cache" / "uploads").glob("*"):
                saved = _saved_upload(root, f"upload-{directory.name}")
                if saved is None:
                    continue
                record = {
                    "id": saved.identifier,
                    "title": saved.title,
                    "thumbnail_url": saved.thumbnail_url,
                    "created_at": saved.created_at,
                    "available_methods": list(saved.methods),
                    "can_delete": True,
                }
                if saved.samples is not None:
                    record["recommended_samples"] = saved.samples
                items.append(record)
        items.sort(key=lambda item: str(item["created_at"]), reverse=True)
        return {"items": items}

    @app.get("/api/recent/{identifier}/image")
    def recent_upload_image(identifier: str) -> Response:
        with active_state.lock:
            saved = _saved_upload(root, identifier)
            if saved is None:
                raise HTTPException(status_code=404, detail="Image not found")
            thumbnail = saved.archive.with_name("thumbnail.jpg")
            try:
                if thumbnail.resolve() != thumbnail:
                    raise FileNotFoundError
                payload = thumbnail.read_bytes()
            except OSError as exc:
                raise HTTPException(status_code=404, detail="Image not found") from exc
        return Response(payload, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.delete("/api/recent/{identifier}", status_code=204)
    def delete_recent(identifier: str) -> Response:
        staged: list[tuple[Path, Path]] = []
        with active_state.lock:
            manifest = None
            related_ids = {identifier}
            if _UPLOAD_ID.fullmatch(identifier):
                saved = _saved_upload(root, identifier)
                if saved is None:
                    raise HTTPException(status_code=404, detail="Saved upload not found")
                directories = [saved.archive.parent]
            else:
                sample = _find_recent(root, identifier)
                manifest = _read_recent_manifest(root)
                if manifest is None:
                    raise HTTPException(status_code=404, detail="Image not found")
                manifest["entries"] = [
                    entry for entry in manifest["entries"]
                    if not isinstance(entry, dict) or entry.get("gallery_id") != identifier
                ]
                directories = _sample_prediction_dirs(root, sample)
                if sample.decoded_sha256 is not None:
                    related_ids.add(f"upload-{sample.decoded_sha256}")
            if any(
                job.recent_id in related_ids and (
                    job.status in {"queued", "running"}
                    or job.identifier in active_state.pending_saves
                    or (job.history_future is not None and not job.history_future.done())
                )
                for job in active_state.jobs.values()
            ):
                raise HTTPException(status_code=409, detail="Wait for the analysis to finish")
            # Stage the files first so a failed manifest write can restore the record.
            try:
                for directory in directories:
                    discarded = directory.with_name(f".deleted-{token_urlsafe(12)}")
                    directory.rename(discarded)
                    staged.append((directory, discarded))
                if manifest is not None:
                    _write_recent_file(
                        root / "demo_cache" / "manifest.v1.json",
                        json.dumps(manifest, indent=2).encode("utf-8") + b"\n",
                    )
            except OSError as exc:
                for directory, discarded in reversed(staged):
                    try:
                        discarded.rename(directory)
                    except OSError:
                        logger.exception("Could not restore prediction files for %s", identifier)
                raise HTTPException(status_code=500, detail="Could not delete analysis") from exc
            for key in list(active_state.prepared_payloads):
                if key[0] == identifier:
                    del active_state.prepared_payloads[key]
            for result_id, stored in list(active_state.results.items()):
                if stored.recent_id == identifier:
                    del active_state.results[result_id]
            for job_id, job in list(active_state.jobs.items()):
                if job.recent_id == identifier:
                    del active_state.jobs[job_id]
        cleanup_failed = False
        for _, discarded in staged:
            try:
                shutil.rmtree(discarded)
            except OSError:
                cleanup_failed = True
                logger.exception("Could not remove deleted prediction files for %s", identifier)
        if cleanup_failed:
            raise HTTPException(
                status_code=500,
                detail="Removed from Recent Images, but some files could not be deleted",
            )
        return Response(status_code=204)

    @app.get("/media/{relative_path:path}")
    def media(relative_path: str) -> Response:
        path = _safe_relative_sample(root, relative_path)
        if path is None:
            raise HTTPException(status_code=404, detail="Image not found")
        return FileResponse(path)

    @app.get("/api/recent/{identifier}/analysis")
    def recent_analysis(identifier: str, methods: str, samples: int = 200) -> dict[str, object]:
        selected = _parse_methods(methods)
        sample_count = _parse_samples(samples)
        if _UPLOAD_ID.fullmatch(identifier):
            from xai_vit.demo_cache import load_saved_upload

            with active_state.lock:
                saved = _saved_upload(root, identifier)
                if saved is None:
                    raise HTTPException(status_code=404, detail="Saved upload not found")
                needs_more_methods = not set(selected).issubset(saved.methods)
                changed_samples = (
                    saved.samples is not None and saved.samples != sample_count
                    and bool(set(selected) & {"lime", "shap"})
                )
                if needs_more_methods or changed_samples:
                    raise HTTPException(status_code=409, detail="Analysis requires live processing")
                result = load_saved_upload(saved.archive)
                if result is None or not set(selected).issubset(result.maps):
                    raise HTTPException(status_code=422, detail="Cannot read the saved analysis")
                result_id = _store_result(
                    active_state, result, saved.title, selected,
                    recent_id=identifier, samples=saved.samples,
                )
            return _serialise_result(active_state, result_id)
        with active_state.lock:
            item = _find_recent(root, identifier)
            result = _prepared_result(active_state, item, selected, sample_count)
            if result is None:
                raise HTTPException(status_code=409, detail="Analysis requires live processing")
            result_id = _store_result(
                active_state, result, item.title, selected,
                recent_id=identifier, samples=sample_count,
            )
        return _serialise_result(active_state, result_id)

    @app.post("/api/recent/{identifier}/analyze")
    def analyze_recent(
        identifier: str, methods: str = Form(...), samples: int = Form(200)
    ) -> dict[str, str]:
        selected = _parse_methods(methods)
        sample_count = _parse_samples(samples)
        if _UPLOAD_ID.fullmatch(identifier):
            from PIL import Image

            from xai_vit.demo_cache import load_saved_upload

            with active_state.lock:
                saved = _saved_upload(root, identifier)
                if saved is None:
                    raise HTTPException(status_code=404, detail="Saved upload not found")
                prior = load_saved_upload(saved.archive)
                if prior is None:
                    raise HTTPException(status_code=422, detail="The saved image could not be read")
                preview = Image.fromarray(prior.input_rgb)
                job = _new_job(
                    active_state, saved.title, selected, sample_count, recent_id=identifier
                )
                active_state.executor.submit(
                    _run_live_job, active_state, job, lambda: preview.copy()
                )
            return {"job_id": job.identifier}
        with active_state.lock:
            item = _find_recent(root, identifier)
            job = _new_job(active_state, item.title, selected, sample_count, recent_id=identifier)
            active_state.executor.submit(
                _run_live_job, active_state, job, lambda: _pil_from_path(item.source)
            )
        return {"job_id": job.identifier}

    @app.post("/api/analyze")
    async def analyze_upload(
        image: UploadFile = File(...), methods: str = Form(...), samples: int = Form(200)
    ) -> dict[str, str]:
        selected = _parse_methods(methods)
        sample_count = _parse_samples(samples)
        if not image.filename or Path(image.filename).suffix.lower() not in IMAGE_SUFFIXES:
            raise HTTPException(status_code=422, detail="Upload a JPG or PNG image")
        payload = await image.read(MAX_UPLOAD_BYTES + 1)
        if not payload or len(payload) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Upload an image smaller than 12 MB")
        try:
            preview = _pil_from_bytes(payload)
        except Exception as exc:
            raise HTTPException(
                status_code=422, detail="The uploaded file is not a valid image"
            ) from exc
        title = _friendly_title(Path(image.filename))
        job = _new_job(active_state, title, selected, sample_count)
        active_state.executor.submit(_run_live_job, active_state, job, lambda: preview.copy())
        return {"job_id": job.identifier}

    @app.get("/api/jobs/{identifier}")
    def job_status(identifier: str) -> dict[str, object]:
        with active_state.lock:
            job = active_state.jobs.get(identifier)
            if job is None:
                raise HTTPException(status_code=404, detail="Analysis not found")
            return _job_payload(job)

    @app.get("/api/jobs/{identifier}/result")
    def job_result(identifier: str) -> dict[str, object]:
        with active_state.lock:
            job = active_state.jobs.get(identifier)
            if job is None:
                raise HTTPException(status_code=404, detail="Analysis not found")
            if job.status == "error":
                raise HTTPException(status_code=422, detail=job.error)
            if job.status != "complete" or job.result_id is None:
                raise HTTPException(status_code=409, detail="Analysis is still running")
            result_id = job.result_id
        return _serialise_result(active_state, result_id)

    @app.post("/api/jobs/{identifier}/presented")
    def result_presented(identifier: str) -> dict[str, str | None]:
        with active_state.lock:
            job = active_state.jobs.get(identifier)
            if job is None:
                raise HTTPException(status_code=404, detail="Analysis not found")
            if job.status != "complete":
                raise HTTPException(status_code=409, detail="Analysis is still running")
            save = _begin_history_save(active_state, job)
        if save is not None:
            save.result()
        return {"history_warning": job.history_warning}

    @app.get("/api/results/{result_id}/download")
    def download(result_id: str) -> Response:
        payload = _download_zip(active_state, result_id)
        return Response(
            content=payload,
            media_type="application/zip",
            headers={"Content-Disposition": "attachment; filename=vit-explanations.zip"},
        )

    @app.get("/api/results/{result_id}/report")
    def download_report(result_id: str) -> Response:
        stored = _get_stored_result(active_state, result_id)

        from app.evidence_report import build_evidence_report

        result = _serialise_stored_result(stored, result_id)
        try:
            original = _report_original_image(root, str(result["original_url"]))
            payload = build_evidence_report(result, original, samples=stored.samples)
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=422, detail="Could not read the report images") from exc
        name = re.sub(r"[^a-z0-9]+", "-", stored.title.lower()).strip("-")[:64].rstrip("-")
        filename = f"{name or 'vit'}-evidence-report.pdf"
        return Response(
            content=payload,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Cache-Control": "no-store",
            },
        )

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
