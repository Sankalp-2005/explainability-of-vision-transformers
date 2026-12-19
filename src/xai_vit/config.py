"""Configuration loading for the experiment pipeline.

All protocol defaults live in YAML so no explainer or evaluator owns a hidden
hyper-parameter.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import isfinite
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when an experiment configuration is incomplete or invalid."""


@dataclass(slots=True)
class ModelConfig:
    name: str = "vit_base_patch16_224"
    pretrained: bool = True
    device: str = "auto"


@dataclass(slots=True)
class DataConfig:
    imagenet_root: str | None = None
    n_per_class: int = 1
    dev_n: int = 50


@dataclass(slots=True)
class BaselineConfig:
    value: float = 0.0


@dataclass(slots=True)
class ExplainConfig:
    target: str = "predicted"
    methods: list[str] = field(
        default_factory=lambda: ["rollout", "gradcam", "ig", "lrp", "lime", "shap"]
    )
    reference: str = "random"


@dataclass(slots=True)
class GradCamConfig:
    target_layer: str = "blocks[-1].norm1"


@dataclass(slots=True)
class IGConfig:
    n_steps: int = 100
    method: str = "gausslegendre"
    internal_batch_size: int = 32


@dataclass(slots=True)
class LimeConfig:
    n_segments: int = 50
    compactness: float = 10.0
    sigma: float = 1.0
    num_samples: int = 1000
    batch_size: int = 64


@dataclass(slots=True)
class ShapConfig:
    nsamples: int = 1000
    batch_size: int = 64


@dataclass(slots=True)
class EvalConfig:
    patch_size: int = 16
    batch_size: int = 64
    chunk: int = 100


@dataclass(slots=True)
class StatsConfig:
    n_boot: int = 10_000
    alpha: float = 0.05
    seed: int = 0


@dataclass(slots=True)
class PathsConfig:
    results: str = "results"


@dataclass(slots=True)
class AppConfig:
    seed: int = 42
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)
    explain: ExplainConfig = field(default_factory=ExplainConfig)
    gradcam: GradCamConfig = field(default_factory=GradCamConfig)
    ig: IGConfig = field(default_factory=IGConfig)
    lime: LimeConfig = field(default_factory=LimeConfig)
    shap: ShapConfig = field(default_factory=ShapConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    stats: StatsConfig = field(default_factory=StatsConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


_SECTIONS: dict[str, type[Any]] = {
    "model": ModelConfig,
    "data": DataConfig,
    "baseline": BaselineConfig,
    "explain": ExplainConfig,
    "gradcam": GradCamConfig,
    "ig": IGConfig,
    "lime": LimeConfig,
    "shap": ShapConfig,
    "eval": EvalConfig,
    "stats": StatsConfig,
    "paths": PathsConfig,
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"Cannot read config: {path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(f"Config root must be a mapping: {path}")
    return raw


def _load_raw(path: Path, seen: set[Path] | None = None) -> dict[str, Any]:
    path = path.resolve()
    seen = set() if seen is None else seen
    if path in seen:
        raise ConfigError(f"Circular config inheritance at {path}")
    seen.add(path)
    raw = _read_yaml(path)
    extends = raw.pop("extends", None)
    if extends is None:
        return raw
    if not isinstance(extends, str):
        raise ConfigError("'extends' must be a relative config path")
    parent = _load_raw(path.parent / extends, seen)
    return _deep_merge(parent, raw)


def _section(name: str, cls: type[Any], raw: dict[str, Any]) -> Any:
    value = raw.pop(name, {})
    if not isinstance(value, dict):
        raise ConfigError(f"'{name}' must be a mapping")
    known = set(cls.__dataclass_fields__)
    unknown = set(value) - known
    if unknown:
        raise ConfigError(f"Unknown {name} keys: {', '.join(sorted(unknown))}")
    try:
        return cls(**value)
    except TypeError as exc:
        raise ConfigError(f"Invalid {name} config: {exc}") from exc


def _validate(config: AppConfig) -> None:
    if config.explain.target not in {"predicted", "ground_truth"}:
        raise ConfigError("explain.target must be 'predicted' or 'ground_truth'")
    if not isfinite(config.baseline.value):
        raise ConfigError("baseline.value must be finite")
    if config.eval.patch_size < 1:
        raise ConfigError("eval.patch_size must be positive")
    if config.data.n_per_class < 1 or config.data.dev_n < 1:
        raise ConfigError("data.n_per_class and data.dev_n must be positive")
    if config.ig.n_steps < 1 or config.lime.num_samples < 1 or config.shap.nsamples < 1:
        raise ConfigError("Explainer sample counts must be positive")


def load_config(path: str | Path) -> AppConfig:
    """Load a validated YAML config, resolving an optional relative ``extends`` key."""

    raw = _load_raw(Path(path))
    seed = raw.pop("seed", 42)
    if not isinstance(seed, int):
        raise ConfigError("seed must be an integer")
    sections = {name: _section(name, cls, raw) for name, cls in _SECTIONS.items()}
    if raw:
        raise ConfigError(f"Unknown config keys: {', '.join(sorted(raw))}")
    config = AppConfig(seed=seed, **sections)
    _validate(config)
    return config
