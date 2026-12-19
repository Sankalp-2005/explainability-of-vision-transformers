"""Tests for atomic P4 run metadata generation."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime

from xai_vit import reproducibility
from xai_vit.config import AppConfig


def test_write_run_metadata_captures_resolved_environment(tmp_path, monkeypatch) -> None:
    project_root = tmp_path / "project"
    project_root.mkdir()
    lock_contents = "torch==2.7.0\n"
    (project_root / "requirements.lock.txt").write_text(lock_contents, encoding="utf-8")
    monkeypatch.setattr(reproducibility, "_git_revision", lambda root: "deadbeef")
    monkeypatch.setattr(
        reproducibility,
        "_package_versions",
        lambda: {"torch": "2.7.0", "timm": "1.0.31", "quantus": "0.6.0"},
    )
    monkeypatch.setattr(reproducibility, "_resolved_device", lambda config: "cpu")
    config = AppConfig(seed=42)
    config.stats.seed = 7

    destination = reproducibility.write_run_metadata(
        config,
        results_dir=tmp_path / "results",
        stage="explain",
        n_images=50,
        methods=("rollout", "random"),
        project_root=project_root,
        timestamp=datetime(2026, 11, 9, 3, 4, 5, tzinfo=UTC),
    )

    metadata = json.loads(destination.read_text(encoding="utf-8"))
    assert destination.name == "run_meta.json"
    assert not destination.with_name("run_meta.json.tmp").exists()
    assert metadata["timestamp_utc"] == "2026-11-09T03:04:05Z"
    assert metadata["stage"] == "explain"
    assert metadata["n_images"] == 50
    assert metadata["methods"] == ["rollout", "random"]
    assert metadata["config"] == config.as_dict()
    assert metadata["config_sha256"] == reproducibility.config_sha256(config)
    assert (
        metadata["lock_file_sha256"]
        == hashlib.sha256((project_root / "requirements.lock.txt").read_bytes()).hexdigest()
    )
    assert metadata["git_revision"] == "deadbeef"
    assert metadata["device"] == "cpu"
    assert metadata["seeds"] == {"experiment": 42, "statistics": 7}


def test_write_run_metadata_handles_missing_provenance_and_validates_request(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(reproducibility, "_git_revision", lambda root: None)
    monkeypatch.setattr(reproducibility, "_package_versions", lambda: {})
    monkeypatch.setattr(reproducibility, "_resolved_device", lambda config: "cpu")
    config = AppConfig()

    destination = reproducibility.write_run_metadata(
        config,
        results_dir=tmp_path / "results",
        stage="evaluate",
        n_images=1,
        methods=("rollout",),
        project_root=tmp_path / "no-lock-project",
    )
    metadata = json.loads(destination.read_text(encoding="utf-8"))
    assert metadata["lock_file_sha256"] is None
    assert metadata["git_revision"] is None

    for kwargs in (
        {"stage": " ", "n_images": 1, "methods": ("rollout",)},
        {"stage": "evaluate", "n_images": 0, "methods": ("rollout",)},
        {"stage": "evaluate", "n_images": 1, "methods": ()},
    ):
        try:
            reproducibility.write_run_metadata(
                config,
                results_dir=tmp_path / "results",
                project_root=tmp_path,
                **kwargs,
            )
        except ValueError:
            continue
        raise AssertionError("Invalid metadata request was accepted")


def test_partial_command_preserves_the_full_frozen_invocation(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(reproducibility, "_git_revision", lambda root: None)
    monkeypatch.setattr(reproducibility, "_package_versions", lambda: {})
    monkeypatch.setattr(reproducibility, "_resolved_device", lambda config: "cpu")
    config = AppConfig()
    full_methods = [*config.explain.methods, config.explain.reference]
    root = tmp_path / "project"
    root.mkdir()
    results = tmp_path / "results"

    reproducibility.write_run_metadata(
        config,
        results_dir=results,
        stage="explain",
        n_images=50,
        methods=full_methods,
        project_root=root,
        timestamp=datetime(2026, 11, 9, 3, 4, 5, tzinfo=UTC),
    )
    reproducibility.write_run_metadata(
        config,
        results_dir=results,
        stage="explain",
        n_images=1,
        methods=("random",),
        project_root=root,
        timestamp=datetime(2026, 11, 9, 3, 5, 5, tzinfo=UTC),
    )

    metadata = json.loads((results / "run_meta.json").read_text(encoding="utf-8"))
    assert metadata["methods"] == ["random"]
    assert len(metadata["invocations"]) == 2
    assert metadata["frozen_run"]["methods"] == full_methods
    assert metadata["frozen_run"]["n_images"] == 50
    assert metadata["frozen_run"]["timestamp_utc"] == "2026-11-09T03:04:05Z"
