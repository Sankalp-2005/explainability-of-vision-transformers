"""Fast P0 checks that do not need weights, data, or optional ML libraries."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from xai_vit.cli import app
from xai_vit.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_default_config_exposes_protocol_defaults() -> None:
    config = load_config(ROOT / "configs" / "default.yaml")

    assert config.model.name == "vit_base_patch16_224"
    assert config.baseline.value == 0.0
    assert config.explain.methods == ["rollout", "gradcam", "ig", "lrp", "lime", "shap"]
    assert config.eval.patch_size == 16


def test_cli_help_lists_pipeline_commands() -> None:
    result = CliRunner().invoke(app, ["--help"])

    assert result.exit_code == 0, result.output
    for command in (
        "subsample",
        "explain",
        "evaluate",
        "report",
        "walkthrough",
        "demo-cache",
        "run-all",
    ):
        assert command in result.output


def test_demo_cache_help_exposes_recent_image_display_metadata() -> None:
    result = CliRunner().invoke(app, ["demo-cache", "--help"])

    assert result.exit_code == 0, result.output
    assert "--title" in result.output
    assert "--description" in result.output
