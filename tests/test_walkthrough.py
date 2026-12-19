"""Tests for the shared single-image walkthrough core without checkpoint downloads."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from xai_vit import walkthrough
from xai_vit.config import load_config
from xai_vit.data import PreprocessedImage

ROOT = Path(__file__).resolve().parents[1]


class _FakeModel(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros((x.shape[0], 6), dtype=torch.float32, device=x.device)
        logits[:, 3] = 5.0
        logits[:, 1] = 3.0
        return logits


class _FakePreprocessor:
    def preprocess(self, _: Image.Image) -> PreprocessedImage:
        return PreprocessedImage(
            x=torch.zeros((1, 3, 224, 224), dtype=torch.float32),
            x_raw=np.full((224, 224, 3), 0.5, dtype=np.float32),
        )


class _FakeExplainer:
    def __init__(self, name: str) -> None:
        self.name = name
        self.context: tuple[str, int] | None = None

    def set_image_context(self, image_id: str, index: int) -> None:
        self.context = image_id, index

    def explain(self, _: torch.Tensor, target: int, x_raw: np.ndarray | None = None) -> np.ndarray:
        del target, x_raw
        ramp = np.linspace(0.0, 1.0, 224 * 224, dtype=np.float32).reshape(224, 224)
        return ramp + {"rollout": 0.0, "lime": 0.1, "random": 0.2}[self.name]

    def stages(self) -> dict[str, np.ndarray]:
        if self.name == "lime":
            return {"segments": np.indices((224, 224), dtype=np.int16)[0] % 3}
        return {}

    def close(self) -> None:
        pass


def test_run_walkthrough_reuses_registry_and_curve_adapter(tmp_path: Path, monkeypatch) -> None:
    config = load_config(ROOT / "configs" / "default.yaml")
    config.paths.results = str(tmp_path / "results")
    engine = walkthrough.WalkthroughEngine(
        model=_FakeModel().eval(),
        lrp_model=_FakeModel().eval(),
        data_cfg={"mean": (0.5, 0.5, 0.5), "std": (0.5, 0.5, 0.5)},
        device=torch.device("cpu"),
        preprocessor=_FakePreprocessor(),
    )
    created: list[_FakeExplainer] = []

    def fake_create(name: str, **_: object) -> _FakeExplainer:
        explainer = _FakeExplainer(name)
        created.append(explainer)
        return explainer

    def fake_curves(*args: object, **__: object) -> tuple[np.ndarray, np.ndarray]:
        probabilities = np.asarray(args[4], dtype=np.float32)
        deletion = np.linspace(float(probabilities[0]), 0.02, 197, dtype=np.float32)[None, :]
        insertion = deletion[:, ::-1].copy()
        return deletion, insertion

    monkeypatch.setattr(walkthrough, "create_explainer", fake_create)
    monkeypatch.setattr(walkthrough, "curves", fake_curves)
    image_path = tmp_path / "sample.jpg"
    Image.new("RGB", (32, 48), "white").save(image_path)
    progress: list[tuple[str, int, int]] = []

    result = walkthrough.run_walkthrough(
        config,
        image_path,
        methods=["rollout", "lime", "random"],
        engine=engine,
        progress=lambda method, done, total: progress.append((method, done, total)),
    )

    assert result.target_idx == 3
    assert result.top5[0].index == 3
    assert result.top5[0].probability > result.top5[1].probability
    assert result.x_raw.shape == (224, 224, 3)
    assert result.normalized_input.shape == (1, 3, 224, 224)
    assert tuple(result.maps) == ("rollout", "lime", "random")
    assert result.stages["lime"]["segments"].shape == (224, 224)
    assert all(curve.shape == (197,) for curve in result.deletion.values())
    assert all(curve.shape == (197,) for curve in result.insertion.values())
    assert progress == [("rollout", 1, 3), ("lime", 2, 3), ("random", 3, 3)]
    assert all(explainer.context is not None and explainer.context[1] == 0 for explainer in created)
