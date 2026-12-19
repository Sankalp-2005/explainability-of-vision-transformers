"""F4 walkthrough rendering tests using only deterministic in-memory artifacts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from xai_vit.walkthrough import Prediction, WalkthroughResult
from xai_vit.walkthrough_viz import render_walkthrough


def _result() -> WalkthroughResult:
    raw = np.linspace(0.0, 1.0, 224 * 224 * 3, dtype=np.float32).reshape(224, 224, 3)
    ramp = np.linspace(-1.0, 1.0, 224 * 224, dtype=np.float32).reshape(224, 224)
    methods = ("rollout", "gradcam", "ig", "lrp", "lime", "shap", "random")
    maps = {method: ramp + index * 0.01 for index, method in enumerate(methods)}
    deletion = {method: np.linspace(0.9, 0.1, 197, dtype=np.float32) for method in methods}
    insertion = {method: values[::-1].copy() for method, values in deletion.items()}
    segments = np.indices((224, 224), dtype=np.int16)[0] // 16
    rollout_stages = {
        layer: maps["rollout"] + index * 0.02
        for index, layer in enumerate(("L1", "L4", "L8", "L12"))
    }
    rollout_stages["final"] = maps["rollout"]
    return WalkthroughResult(
        source_id="synthetic",
        input_rgb=np.round(raw * 255).astype(np.uint8),
        x_raw=raw,
        normalized_input=np.zeros((1, 3, 224, 224), dtype=np.float32),
        target_idx=1,
        target_probability=0.9,
        top5=(Prediction(index=1, probability=0.9),),
        maps=maps,
        stages={"rollout": rollout_stages, "lime": {"segments": segments}},
        deletion=deletion,
        insertion=insertion,
        deletion_auc={method: 0.4 for method in methods},
        insertion_auc={method: 0.6 for method in methods},
        runtime_s={method: 0.1 for method in methods},
        families={method: "gradient" for method in methods},
        data_cfg={"mean": (0.5, 0.5, 0.5), "std": (0.5, 0.5, 0.5)},
        device="cpu",
    )


def test_render_walkthrough_writes_every_required_f4_stage(tmp_path: Path) -> None:
    written = render_walkthrough(_result(), tmp_path)
    names = {path.name for path in written}

    expected = {
        "01_input.png",
        "02_preprocessed_224.png",
        "03_patch_grid.png",
        "04_rollout_L1.png",
        "04_rollout_L4.png",
        "04_rollout_L8.png",
        "04_rollout_L12.png",
        "04_rollout_final.png",
        "05_gradcam.png",
        "06_ig_signed.png",
        "07_lrp.png",
        "08_superpixels.png",
        "09_lime.png",
        "10_shap.png",
        "13_curves.png",
    }
    expected.update(f"11_deletion_strip_{method}.png" for method in _result().maps)
    expected.update(f"12_insertion_strip_{method}.png" for method in _result().maps)
    assert names == expected
    for path in written:
        assert path.is_file() and path.stat().st_size > 0
        with Image.open(path) as image:
            image.verify()
