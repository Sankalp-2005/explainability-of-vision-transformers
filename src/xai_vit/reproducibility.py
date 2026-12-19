"""Immutable metadata records for reproducible experiment invocations."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import torch

from xai_vit.config import AppConfig


def canonical_config_bytes(config: AppConfig) -> bytes:
    """Serialize the fully resolved config deterministically for fingerprinting."""

    return json.dumps(
        config.as_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")


def config_sha256(config: AppConfig) -> str:
    """Return the SHA-256 fingerprint of a resolved configuration."""

    return hashlib.sha256(canonical_config_bytes(config)).hexdigest()


def _file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_revision(project_root: Path) -> str | None:
    """Read the current commit when this checkout is a Git working tree."""

    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    revision = completed.stdout.strip()
    return revision if completed.returncode == 0 and revision else None


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in ("torch", "timm", "quantus"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def _resolved_device(config: AppConfig) -> str:
    """Resolve the requested device without constructing a model."""

    requested = config.model.device
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return str(torch.device(requested))


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _read_manifest(path: Path) -> dict[str, Any]:
    """Return a prior manifest only when it is a valid JSON object."""

    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _full_method_set(config: AppConfig) -> list[str]:
    return [*config.explain.methods, config.explain.reference]


def _snapshot_from_manifest(
    manifest: dict[str, Any], expected_methods: Sequence[str]
) -> dict[str, Any] | None:
    """Read a full-run snapshot, including the schema used before snapshots existed."""

    candidate = manifest.get("frozen_run")
    if isinstance(candidate, dict):
        return dict(candidate)
    required = {"config_sha256", "methods", "n_images", "timestamp_utc"}
    if required <= set(manifest) and manifest.get("methods") == list(expected_methods):
        return {
            key: value
            for key, value in manifest.items()
            if key not in {"frozen_run", "invocations"}
        }
    return None


def _frozen_snapshot(
    previous: dict[str, Any], invocation: dict[str, Any], config: AppConfig
) -> dict[str, Any] | None:
    """Keep a full-method run immutable when later partial commands are issued."""

    existing = _snapshot_from_manifest(previous, _full_method_set(config))
    if invocation["methods"] != _full_method_set(config):
        return existing

    same_run = (
        existing is not None
        and existing.get("config_sha256") == invocation["config_sha256"]
        and existing.get("methods") == invocation["methods"]
        and existing.get("n_images") == invocation["n_images"]
    )
    if same_run:
        resumed = dict(existing)
        resumed["last_resume_timestamp_utc"] = invocation["timestamp_utc"]
        return resumed

    frozen = dict(invocation)
    frozen["started_timestamp_utc"] = invocation["timestamp_utc"]
    return frozen


def write_run_metadata(
    config: AppConfig,
    *,
    results_dir: str | Path,
    stage: str,
    n_images: int,
    methods: Sequence[str],
    project_root: str | Path | None = None,
    timestamp: datetime | None = None,
) -> Path:
    """Atomically write the manifest that freezes one requested experiment run.

    ``n_images`` is the resolved cohort size for this invocation, rather than a
    configured maximum. The resolved configuration itself is included so inherited
    YAML files can be reconstructed without relying on their original layout.
    """

    if not stage.strip():
        raise ValueError("stage must not be blank")
    if n_images < 1:
        raise ValueError("n_images must be positive")
    if not methods:
        raise ValueError("methods must not be empty")

    root = Path(project_root) if project_root is not None else _project_root()
    resolved_config = config.as_dict()
    instant = timestamp if timestamp is not None else datetime.now(UTC)
    if instant.tzinfo is None:
        instant = instant.replace(tzinfo=UTC)
    else:
        instant = instant.astimezone(UTC)

    lock_path = root / "requirements.lock.txt"
    invocation: dict[str, Any] = {
        "schema_version": 1,
        "timestamp_utc": instant.isoformat().replace("+00:00", "Z"),
        "stage": stage,
        "n_images": n_images,
        "methods": list(methods),
        "config": resolved_config,
        "config_sha256": config_sha256(config),
        "lock_file": str(lock_path),
        "lock_file_sha256": _file_sha256(lock_path),
        "git_revision": _git_revision(root),
        "device": _resolved_device(config),
        "package_versions": _package_versions(),
        "seeds": {"experiment": config.seed, "statistics": config.stats.seed},
    }

    destination = Path(results_dir) / "run_meta.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    previous = _read_manifest(destination)
    history = previous.get("invocations")
    invocations = list(history) if isinstance(history, list) else []
    invocations.append(invocation)
    metadata = dict(invocation)
    metadata["invocations"] = invocations
    frozen = _frozen_snapshot(previous, invocation, config)
    if frozen is not None:
        metadata["frozen_run"] = frozen
    temporary = destination.with_name(f"{destination.name}.tmp")
    temporary.write_text(
        json.dumps(metadata, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    return destination
