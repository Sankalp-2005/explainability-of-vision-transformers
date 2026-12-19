"""P1 pipeline tests using local records and a tiny deterministic model."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from xai_vit import pipeline
from xai_vit.config import load_config
from xai_vit.data import DataUnavailableError, ImageRecord, PreprocessedImage, write_subsample
from xai_vit.reproducibility import config_sha256

ROOT = Path(__file__).resolve().parents[1]


class _FakeModel(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros((x.shape[0], 1_000), dtype=torch.float32, device=x.device)
        logits[:, 4] = 10.0
        return logits


class _FakePreprocessor:
    def __init__(self, _: object) -> None:
        pass

    def load_and_preprocess(self, _: Path) -> PreprocessedImage:
        return PreprocessedImage(
            x=torch.zeros((1, 3, 224, 224), dtype=torch.float32),
            x_raw=np.zeros((224, 224, 3), dtype=np.float32),
        )


def test_subsample_requires_explicit_local_imagenet(tmp_path: Path) -> None:
    config = load_config(ROOT / "configs" / "default.yaml")
    config.paths.results = str(tmp_path / "results")

    with pytest.raises(DataUnavailableError, match="imagenet_root"):
        pipeline.create_subsample(config)


def test_generate_predictions_writes_required_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config(ROOT / "configs" / "default.yaml")
    config.paths.results = str(tmp_path / "results")
    image_path = tmp_path / "image.JPEG"
    Image.new("RGB", (32, 32), "white").save(image_path)
    write_subsample(
        [
            ImageRecord(
                image_id="sample-1",
                path=image_path,
                gt_idx=4,
                wnid="n01484850",
                class_name="great white shark",
            )
        ],
        Path(config.paths.results) / "subsample.csv",
    )
    monkeypatch.setattr(
        pipeline,
        "load_backbone",
        lambda _: (_FakeModel(), {"mean": (0.5, 0.5, 0.5)}, torch.device("cpu")),
    )
    monkeypatch.setattr(pipeline, "Preprocessor", _FakePreprocessor)

    destination = pipeline.generate_predictions(config)

    with destination.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows == [
        {
            "image_id": "sample-1",
            "pred_idx": "4",
            "pred_prob": rows[0]["pred_prob"],
            "gt_idx": "4",
            "correct": "True",
        }
    ]
    assert float(rows[0]["pred_prob"]) > 0.5


def test_explain_writes_resumable_random_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config(ROOT / "configs" / "default.yaml")
    config.paths.results = str(tmp_path / "results")
    image_path = tmp_path / "image.JPEG"
    Image.new("RGB", (32, 32), "white").save(image_path)
    record = ImageRecord(
        image_id="sample-1",
        path=image_path,
        gt_idx=4,
        wnid="n01484850",
        class_name="great white shark",
    )
    write_subsample([record], Path(config.paths.results) / "subsample.csv")
    predictions_path = Path(config.paths.results) / "predictions.csv"
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    with predictions_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("image_id", "pred_idx", "pred_prob", "gt_idx", "correct"),
        )
        writer.writeheader()
        writer.writerow(
            {
                "image_id": "sample-1",
                "pred_idx": 4,
                "pred_prob": 0.9,
                "gt_idx": 4,
                "correct": True,
            }
        )
    monkeypatch.setattr(
        pipeline,
        "load_backbone",
        lambda _: (_FakeModel(), {"mean": (0.5, 0.5, 0.5)}, torch.device("cpu")),
    )
    monkeypatch.setattr(pipeline, "Preprocessor", _FakePreprocessor)

    pipeline.explain_images(config, methods=["random"], resume=False)
    map_path = Path(config.paths.results) / "attributions" / "random" / "sample-1.npy"
    first_map = np.load(map_path, allow_pickle=False)
    runtime_path = map_path.parent / "_runtime.csv"
    assert first_map.shape == (224, 224)
    assert runtime_path.is_file()
    metadata = json.loads(
        (Path(config.paths.results) / "run_meta.json").read_text(encoding="utf-8")
    )
    assert metadata["stage"] == "explain"
    assert metadata["n_images"] == 1
    assert metadata["methods"] == ["random"]

    pipeline.explain_images(config, methods=["random"], resume=True)
    assert np.array_equal(first_map, np.load(map_path, allow_pickle=False))

    pipeline.evaluate_images(config, methods=["random"], n_images=1)
    with (Path(config.paths.results) / "metrics_per_image.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        metric_rows = list(csv.DictReader(handle))
    assert len(metric_rows) == 1
    assert metric_rows[0]["method"] == "random"
    assert metric_rows[0]["family"] == "reference"
    assert float(metric_rows[0]["p0"]) > 0.5


def test_curve_cache_key_rejects_stale_chunks(tmp_path: Path) -> None:
    path = tmp_path / "chunk_000.npz"
    image_ids = ["sample-1"]
    curve = np.zeros((1, 197), dtype=np.float32)

    pipeline._atomic_save_curves(path, image_ids, curve, curve, "current-key")

    assert pipeline._load_cached_curves(path, image_ids, 196, "current-key") is not None
    assert pipeline._load_cached_curves(path, image_ids, 196, "changed-key") is None


def test_map_cache_keys_invalidate_changed_explainer_settings(tmp_path: Path) -> None:
    config = load_config(ROOT / "configs" / "default.yaml")
    image_path = tmp_path / "image.JPEG"
    Image.new("RGB", (32, 32), "white").save(image_path)
    record = ImageRecord(
        image_id="sample-1",
        path=image_path,
        gt_idx=4,
        wnid="n01484850",
        class_name="great white shark",
    )
    lime_key = pipeline._map_cache_key(config, "lime", record, 0, 4)
    rollout_key = pipeline._map_cache_key(config, "rollout", record, 0, 4)
    config.lime.num_samples = 200
    changed_lime_key = pipeline._map_cache_key(config, "lime", record, 0, 4)
    changed_rollout_key = pipeline._map_cache_key(config, "rollout", record, 0, 4)
    path = tmp_path / "map.npy"
    values = np.linspace(0.0, 1.0, 224 * 224, dtype=np.float32).reshape(224, 224)
    pipeline._atomic_save_map(path, values, lime_key)

    assert lime_key != changed_lime_key
    assert rollout_key == changed_rollout_key
    assert pipeline._load_cached_map(path, lime_key) is not None
    assert pipeline._load_cached_map(path, changed_lime_key) is None


def test_report_examples_rejects_mismatched_map_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config(ROOT / "configs" / "default.yaml")
    results_dir = tmp_path / "results"
    image_path = tmp_path / "image.JPEG"
    Image.new("RGB", (32, 32), "white").save(image_path)
    record = ImageRecord(
        image_id="sample-1",
        path=image_path,
        gt_idx=4,
        wnid="n01484850",
        class_name="great white shark",
    )
    attribution = np.linspace(0.0, 1.0, 224 * 224, dtype=np.float32).reshape(224, 224)
    pipeline._atomic_save_map(
        pipeline._map_path(results_dir, "random", record.image_id),
        attribution,
        "stale-cache-key",
    )
    monkeypatch.setattr(pipeline, "Preprocessor", _FakePreprocessor)

    with pytest.raises(DataUnavailableError, match="Missing or stale attribution cache"):
        pipeline._report_examples(
            config,
            [record],
            [record.image_id],
            ["random"],
            results_dir,
            {"mean": (0.5, 0.5, 0.5), "std": (0.5, 0.5, 0.5)},
            {
                record.image_id: {
                    "pred_idx": "4",
                    "pred_prob": "0.9",
                    "gt_idx": "4",
                    "correct": "True",
                }
            },
        )


def test_report_manifest_requires_the_matching_frozen_invocation(tmp_path: Path) -> None:
    config = load_config(ROOT / "configs" / "default.yaml")
    selected = [*config.explain.methods, config.explain.reference]
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    (results_dir / "run_meta.json").write_text(
        json.dumps(
            {
                "frozen_run": {
                    "config_sha256": config_sha256(config),
                    "methods": selected,
                    "n_images": 2,
                }
            }
        ),
        encoding="utf-8",
    )

    pipeline._validate_report_manifest(config, results_dir, selected, ["a", "b"])

    config.seed = 99
    with pytest.raises(DataUnavailableError, match="does not match"):
        pipeline._validate_report_manifest(config, results_dir, selected, ["a", "b"])


def test_create_walkthrough_delegates_to_shared_core_and_renderer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config(ROOT / "configs" / "default.yaml")
    image = tmp_path / "sample.jpg"
    output = tmp_path / "walkthrough"
    sentinel = object()
    captured: dict[str, object] = {}

    def fake_run(received_config: object, received_image: Path) -> object:
        captured["run"] = received_config, received_image
        return sentinel

    def fake_render(received_result: object, received_output: Path) -> list[Path]:
        captured["render"] = received_result, received_output
        return [received_output / "01_input.png"]

    monkeypatch.setattr(pipeline, "run_walkthrough", fake_run)
    monkeypatch.setattr(pipeline, "render_walkthrough", fake_render)

    pipeline.create_walkthrough(config, image, output)

    assert captured["run"] == (config, image)
    assert captured["render"] == (sentinel, output)


def test_run_all_resumes_cached_attributions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config(ROOT / "configs" / "default.yaml")
    config.paths.results = str(tmp_path / "results")
    resume_values: list[bool] = []
    monkeypatch.setattr(pipeline, "create_subsample", lambda _: None)
    monkeypatch.setattr(pipeline, "generate_predictions", lambda _: None)
    monkeypatch.setattr(
        pipeline,
        "explain_images",
        lambda _, resume=False: resume_values.append(resume),
    )
    monkeypatch.setattr(pipeline, "evaluate_images", lambda _: None)
    monkeypatch.setattr(pipeline, "build_report", lambda _: None)

    pipeline.run_all(config)

    assert resume_values == [True]


def test_build_report_writes_complete_tables_and_figures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config(ROOT / "configs" / "default.yaml")
    config.paths.results = str(tmp_path / "results")
    config.explain.methods = ["rollout"]
    config.explain.reference = "random"
    config.stats.n_boot = 10
    config.stats.alpha = 0.05
    result_dir = Path(config.paths.results)
    records = []
    for index in range(2):
        image_path = tmp_path / f"image-{index}.JPEG"
        Image.new("RGB", (32, 32), "white").save(image_path)
        records.append(
            ImageRecord(
                image_id=f"sample-{index}",
                path=image_path,
                gt_idx=4,
                wnid="n01484850",
                class_name="great white shark",
            )
        )
    write_subsample(records, result_dir / "subsample.csv")
    predictions_path = result_dir / "predictions.csv"
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    with predictions_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("image_id", "pred_idx", "pred_prob", "gt_idx", "correct"),
        )
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "image_id": record.image_id,
                    "pred_idx": 4,
                    "pred_prob": 0.9,
                    "gt_idx": 4,
                    "correct": True,
                }
            )

    ramp = np.linspace(0.0, 1.0, 224 * 224, dtype=np.float32).reshape(224, 224)
    metric_rows: dict[tuple[str, str], dict[str, str]] = {}
    curve = np.linspace(0.9, 0.1, 197, dtype=np.float32)[None, :]
    image_ids = [record.image_id for record in records]
    for method, offset in (("rollout", 0.0), ("random", 0.1)):
        for index, record in enumerate(records):
            pipeline._atomic_save_map(
                result_dir / "attributions" / method / f"{record.image_id}.npy",
                ramp + offset,
                pipeline._map_cache_key(config, method, record, index, 4),
            )
        pipeline._atomic_save_curves(
            result_dir / "curves" / method / "chunk_000.npz",
            image_ids,
            np.repeat(curve + offset, 2, axis=0),
            np.repeat(curve[:, ::-1] + offset, 2, axis=0),
            f"{method}-key",
        )
        for index, record in enumerate(records):
            deletion_auc = 0.2 + offset + index * 0.01
            insertion_auc = 0.7 - offset + index * 0.01
            metric_rows[(record.image_id, method)] = {
                "image_id": record.image_id,
                "method": method,
                "family": pipeline.EXPLAINERS[method].family,
                "pred_idx": "4",
                "p0": "0.9",
                "p_baseline": "0.1",
                "deletion_auc": str(deletion_auc),
                "insertion_auc": str(insertion_auc),
                "ins_minus_del": str(insertion_auc - deletion_auc),
                "runtime_s": "1.0",
            }
    pipeline._write_metrics(result_dir / "metrics_per_image.csv", metric_rows)
    monkeypatch.setattr(
        pipeline,
        "load_backbone",
        lambda _: (_FakeModel(), {"mean": (0.5, 0.5, 0.5)}, torch.device("cpu")),
    )
    monkeypatch.setattr(pipeline, "Preprocessor", _FakePreprocessor)
    cat_calls: list[Path] = []

    def fake_walkthrough(
        _: object, image: Path, *, methods: list[str] | None = None
    ) -> SimpleNamespace:
        cat_calls.append(image)
        return SimpleNamespace(
            x_raw=np.full((224, 224, 3), 0.5, dtype=np.float32),
            maps={method: ramp for method in methods or []},
            data_cfg={"mean": (0.5, 0.5, 0.5), "std": (0.5, 0.5, 0.5)},
        )

    monkeypatch.setattr(pipeline, "run_walkthrough", fake_walkthrough)

    pipeline.build_report(config)

    for name in ("summary.csv", "pairwise_tests.csv", "ranks.csv"):
        assert (result_dir / name).is_file()
    for stem in ("F1_qualitative_grid", "F2_mean_curves", "F3_auc_bars"):
        assert (result_dir / "figures" / f"{stem}.png").is_file()
        assert (result_dir / "figures" / f"{stem}.pdf").is_file()
    with (result_dir / "summary.csv").open(encoding="utf-8", newline="") as handle:
        summary = list(csv.DictReader(handle))
    assert {row["cohort"] for row in summary} == {"all", "correct_only"}
    assert [path.name for path in cat_calls] == ["cat.jpg"]
    assert (
        pipeline._load_sample_cat_cache(
            result_dir,
            config,
            ["rollout", "random"],
            pipeline._sample_cat_path(),
        )
        is not None
    )
