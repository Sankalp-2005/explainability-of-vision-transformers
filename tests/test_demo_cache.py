"""Fast integrity checks for the presentation-only walkthrough cache."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from xai_vit import demo_cache
from xai_vit.config import AppConfig, load_config
from xai_vit.explainers.registry import EXPLAINERS
from xai_vit.walkthrough import Prediction, WalkthroughResult

ROOT = Path(__file__).resolve().parents[1]


def _config() -> AppConfig:
    return load_config(ROOT / "configs" / "demo.yaml")


def _result(methods: tuple[str, ...]) -> WalkthroughResult:
    raw = np.linspace(0.0, 1.0, 224 * 224 * 3, dtype=np.float32).reshape(224, 224, 3)
    ramp = np.linspace(-1.0, 1.0, 224 * 224, dtype=np.float32).reshape(224, 224)
    target_probability = 0.9
    deletion = {
        method: np.linspace(target_probability, 0.1, 197, dtype=np.float32) for method in methods
    }
    stages = {
        "rollout": {"L1": ramp + 0.01},
        "lime": {"segments": np.indices((224, 224), dtype=np.int16)[0] // 16},
    }
    return WalkthroughResult(
        source_id="synthetic_cache_result",
        input_rgb=np.full((40, 32, 3), 128, dtype=np.uint8),
        x_raw=raw,
        normalized_input=np.zeros((1, 3, 224, 224), dtype=np.float32),
        target_idx=3,
        target_probability=target_probability,
        top5=(
            Prediction(index=3, probability=target_probability),
            Prediction(index=1, probability=0.08),
        ),
        maps={method: ramp + index * 0.01 for index, method in enumerate(methods)},
        stages={method: stages.get(method, {}) for method in methods},
        deletion=deletion,
        insertion={method: values[::-1].copy() for method, values in deletion.items()},
        deletion_auc={method: 0.4 + index * 0.001 for index, method in enumerate(methods)},
        insertion_auc={method: 0.6 + index * 0.001 for index, method in enumerate(methods)},
        runtime_s={method: 0.1 + index * 0.01 for index, method in enumerate(methods)},
        families={method: EXPLAINERS[method].family for method in methods},
        data_cfg={"mean": (0.5, 0.5, 0.5), "std": (0.5, 0.5, 0.5)},
        device="cpu",
    )


def test_upload_cache_round_trip_preserves_complete_walkthrough(tmp_path: Path) -> None:
    config = _config()
    image = Image.new("RGB", (32, 40), "slateblue")
    methods = ("rollout", "lime")

    path = demo_cache.save_upload_cache(
        config, image, _result(methods), methods, root=tmp_path / "demo_cache"
    )
    loaded = demo_cache.load_upload_cache(
        config, image, methods, root=tmp_path / "demo_cache"
    )

    assert path.is_file()
    assert loaded is not None
    assert tuple(loaded.maps) == methods
    assert loaded.maps["rollout"].shape == (224, 224)
    assert loaded.stages["rollout"]["L1"].shape == (224, 224)
    assert loaded.stages["lime"]["segments"].dtype == np.int16
    assert loaded.deletion["lime"].shape == (197,)
    assert loaded.top5[0] == Prediction(index=3, probability=0.9)


def test_upload_cache_rejects_mismatch_and_corrupt_archive(tmp_path: Path) -> None:
    config = _config()
    image = Image.new("RGB", (32, 40), "slateblue")
    methods = ("rollout", "lime")
    root = tmp_path / "demo_cache"
    path = demo_cache.save_upload_cache(config, image, _result(methods), methods, root=root)

    changed_config = copy.deepcopy(config)
    changed_config.lime.num_samples += 1
    assert demo_cache.load_upload_cache(changed_config, image, methods, root=root) is None
    assert (
        demo_cache.load_upload_cache(
            config, Image.new("RGB", (32, 40), "tomato"), methods, root=root
        )
        is None
    )
    assert demo_cache.load_upload_cache(config, image, tuple(reversed(methods)), root=root) is None

    np.savez_compressed(path, malformed=np.asarray("not a walkthrough"))
    assert demo_cache.load_upload_cache(config, image, methods, root=root) is None


def test_gallery_manifest_serves_a_method_subset_without_live_work(
    tmp_path: Path, monkeypatch
) -> None:
    config = _config()
    methods = ("rollout", "gradcam", "lime", "shap")
    project_root = tmp_path / "project"
    source = project_root / "samples" / "cat.png"
    source.parent.mkdir(parents=True)
    Image.new("RGB", (32, 40), "slateblue").save(source)
    calls: list[Path] = []

    def fake_run(_: AppConfig, image: Path, **__: object) -> WalkthroughResult:
        calls.append(Path(image))
        return _result(methods)

    monkeypatch.setattr(demo_cache, "run_walkthrough", fake_run)
    root = tmp_path / "demo_cache"
    created = demo_cache.precompute_gallery_cache(
        config,
        source,
        methods=methods,
        root=root,
        project_root=project_root,
        gallery_id="original-cat",
        display_name="Cat on sofa",
        description="Compare the evidence highlighted by six explanation methods.",
    )
    loaded = demo_cache.load_gallery_cache(config, source, ("gradcam", "shap"), root=root)

    assert not created.reused
    assert created.path.is_file()
    assert calls == [source.resolve()]
    assert loaded is not None
    assert tuple(loaded.maps) == ("gradcam", "shap")
    assert tuple(loaded.deletion) == ("gradcam", "shap")
    assert tuple(loaded.stages) == ("gradcam", "shap")
    manifest = json.loads((root / "manifest.v1.json").read_text(encoding="utf-8"))
    assert manifest["benchmark_excluded"] is True
    assert manifest["not_for_quantitative_reporting"] is True
    assert manifest["entries"][0]["source"]["relative_path"] == "samples/cat.png"
    assert manifest["entries"][0]["display_name"] == "Cat on sofa"
    assert (
        manifest["entries"][0]["description"]
        == "Compare the evidence highlighted by six explanation methods."
    )
    web_payload = manifest["entries"][0]["web_payload"]
    assert web_payload["schema_version"] == demo_cache.WEB_PAYLOAD_SCHEMA_VERSION
    assert web_payload["samples"] == config.lime.num_samples == config.shap.nsamples
    payload_path = root / web_payload["relative_path"]
    assert payload_path.is_file()
    assert demo_cache._file_sha256(payload_path) == web_payload["sha256"]
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == demo_cache.WEB_PAYLOAD_SCHEMA_VERSION
    assert payload["samples"] == config.lime.num_samples == config.shap.nsamples
    assert {method["name"] for method in payload["methods"]} == set(methods)
    assert "random" not in {method["name"] for method in payload["methods"]}
    assert all(
        method["overlay"].startswith("data:image/png;base64,")
        for method in payload["methods"]
    )
    assert all(isinstance(method["signed"], bool) for method in payload["methods"])
    assert len(payload["curves"]["x"]) == 197
    assert set(payload["curves"]["deletion"]) == set(methods)
    trace = payload["trace"]
    assert trace["token_grid"] == {
        "rows": 14,
        "columns": 14,
        "patch_size": 16,
        "patch_count": 196,
    }
    assert trace["challenge"]["baseline_rgb"] == [128, 128, 128]
    milestones = trace["challenge"]["milestones"]
    assert [milestone["patch_count"] for milestone in milestones] == [0, 49, 98, 147, 196]
    challenge = trace["challenge"]["methods"]
    assert set(challenge) == set(methods)
    assert all(
        sorted(entry["patch_order"]) == list(range(196))
        and len(entry["deletion_probabilities"]) == len(milestones)
        and len(entry["insertion_probabilities"]) == len(milestones)
        for entry in challenge.values()
    )
    assert challenge["rollout"]["deletion_probabilities"] == pytest.approx(
        [float(_result(methods).deletion["rollout"][index]) for index in (0, 49, 98, 147, 196)]
    )
    assert trace["consensus"]["eligible_methods"] == ["gradcam", "lime", "shap"]
    assert len(trace["consensus"]["agreement_counts"]) == 196
    assert trace["consensus"]["max_agreement"] == 3
    assert trace["verdict"] == {
        "available_method_count": 4,
        "class_specific_method_count": 3,
        "best_deletion_method": "rollout",
        "best_insertion_method": "shap",
        "shared_top_patch_count": 40,
    }

    payload_path.unlink()
    reused = demo_cache.precompute_gallery_cache(
        config,
        source,
        methods=methods,
        root=root,
        project_root=project_root,
        gallery_id="original-cat",
    )
    assert reused.reused
    assert payload_path.is_file()
    assert calls == [source.resolve()]


def test_live_method_policy_marks_lime_and_shap_as_expensive() -> None:
    assert demo_cache.FAST_LIVE_METHODS == ("rollout", "gradcam")
    assert not demo_cache.has_expensive_live_method(("rollout", "ig", "lrp"))
    assert demo_cache.has_expensive_live_method(("rollout", "lime"))
    assert demo_cache.has_expensive_live_method(("shap",))


def test_cache_rejects_a_result_that_disagrees_with_target_or_protocol(tmp_path: Path) -> None:
    config = _config()
    image = Image.new("RGB", (32, 40), "slateblue")
    methods = ("rollout",)

    with pytest.raises(ValueError, match="explicit cache target"):
        demo_cache.save_upload_cache(
            config,
            image,
            _result(methods),
            methods,
            root=tmp_path / "demo_cache",
            target_idx=1,
        )

    wrong_baseline = _result(methods)
    wrong_baseline.baseline_value = 0.25
    with pytest.raises(ValueError, match="baseline"):
        demo_cache.save_upload_cache(
            config, image, wrong_baseline, methods, root=tmp_path / "demo_cache"
        )
