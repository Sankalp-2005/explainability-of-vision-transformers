"""P1 tests for the frozen timm backbone without downloading weights."""

from __future__ import annotations

import pytest
import torch

from xai_vit.config import ModelConfig
from xai_vit.model import load_backbone, resolve_device


@pytest.fixture(scope="module")
def backbone() -> tuple[torch.nn.Module, dict[str, object], torch.device]:
    return load_backbone(ModelConfig(pretrained=False, device="cpu"))


def test_auto_device_uses_an_available_backend() -> None:
    device = resolve_device("auto")

    assert device.type in {"cpu", "cuda"}
    assert device.type == "cuda" if torch.cuda.is_available() else device.type == "cpu"


def test_backbone_has_protocol_preprocessing_and_attention_hooks(
    backbone: tuple[torch.nn.Module, dict[str, object], torch.device],
) -> None:
    model, data_cfg, device = backbone

    assert device.type == "cpu"
    assert not model.training
    assert tuple(data_cfg["input_size"]) == (3, 224, 224)
    assert tuple(data_cfg["mean"]) == (0.5, 0.5, 0.5)
    assert tuple(data_cfg["std"]) == (0.5, 0.5, 0.5)
    assert data_cfg["crop_pct"] == 0.9
    assert all(not block.attn.fused_attn for block in model.blocks)
    assert all(parameter.requires_grad for parameter in model.parameters())


def test_backbone_outputs_imagenet_logits(
    backbone: tuple[torch.nn.Module, dict[str, object], torch.device],
) -> None:
    model, _, device = backbone
    input_tensor = torch.randn(1, 3, 224, 224, device=device)

    with torch.no_grad():
        output = model(input_tensor)

    assert tuple(output.shape) == (1, 1000)
