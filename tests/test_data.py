"""P1 data tests that never need ImageNet or pretrained weights."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import xai_vit.data as data_module
from xai_vit.data import (
    DataUnavailableError,
    ImageRecord,
    Preprocessor,
    discover_imagenet_val,
    read_subsample,
    require_complete_imagenet,
    stratified_subsample,
    write_subsample,
)


def _record(tmp_path: Path, class_idx: int, number: int) -> ImageRecord:
    path = tmp_path / f"class-{class_idx}-{number}.JPEG"
    path.touch()
    return ImageRecord(
        image_id=f"{class_idx:04d}_{number}",
        path=path,
        gt_idx=class_idx,
        wnid=f"n{class_idx:08d}",
        class_name=f"class {class_idx}",
    )


def test_stratified_subsample_is_deterministic_and_checks_class_size(tmp_path: Path) -> None:
    records = [
        _record(tmp_path, class_idx, number) for class_idx in range(3) for number in range(3)
    ]

    first = stratified_subsample(records, n_per_class=2, seed=42)
    second = stratified_subsample(records, n_per_class=2, seed=42)

    assert first == second
    assert [record.gt_idx for record in first] == [0, 0, 1, 1, 2, 2]
    with pytest.raises(DataUnavailableError, match="fewer than"):
        stratified_subsample(records, n_per_class=4, seed=42)


def test_subsample_csv_round_trip_preserves_contract(tmp_path: Path) -> None:
    records = [_record(tmp_path, 2, 1), _record(tmp_path, 7, 3)]
    csv_path = write_subsample(records, tmp_path / "results" / "subsample.csv")

    assert read_subsample(csv_path) == records
    assert csv_path.read_text(encoding="utf-8").splitlines()[0] == (
        "image_id,path,gt_idx,wnid,class_name"
    )


def test_folder_layout_maps_standard_wnids_to_model_indices(tmp_path: Path) -> None:
    val = tmp_path / "val"
    first = val / "n01440764"
    second = val / "n01443537"
    first.mkdir(parents=True)
    second.mkdir()
    Image.new("RGB", (24, 24), "red").save(first / "a.JPEG")
    Image.new("RGB", (24, 24), "blue").save(second / "b.jpg")

    records = discover_imagenet_val(tmp_path)

    assert [(record.wnid, record.gt_idx) for record in records] == [
        ("n01440764", 0),
        ("n01443537", 1),
    ]
    with pytest.raises(DataUnavailableError, match="1,000"):
        require_complete_imagenet(records)


def test_preprocessor_converts_cmyk_image_to_matching_model_and_raw_spaces(tmp_path: Path) -> None:
    image_path = tmp_path / "cmyk.jpg"
    Image.new("CMYK", (320, 280), (0, 255, 255, 0)).save(image_path)
    preprocessor = Preprocessor(
        {
            "input_size": (3, 224, 224),
            "interpolation": "bicubic",
            "mean": (0.5, 0.5, 0.5),
            "std": (0.5, 0.5, 0.5),
            "crop_pct": 0.9,
        }
    )

    prepared = preprocessor.load_and_preprocess(image_path)

    assert tuple(prepared.x.shape) == (1, 3, 224, 224)
    assert prepared.x.dtype == torch.float32
    assert prepared.x_raw.shape == (224, 224, 3)
    assert prepared.x_raw.dtype == np.float32
    assert np.isfinite(prepared.x_raw).all()
    assert 0.0 <= prepared.x_raw.min() <= prepared.x_raw.max() <= 1.0


def _write_hf_validation_shard(path: Path, image_bytes: bytes, label: int) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    image_type = pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())])
    table = pa.table(
        {
            "image": pa.array([{"bytes": image_bytes, "path": None}], type=image_type),
            "label": pa.array([label], type=pa.int64()),
        }
    )
    pq.write_table(table, path)


def test_huggingface_validation_parquet_materializes_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    image_bytes = b"\xff\xd8\xff\xe0minimal-jpeg-bytes"
    for shard_index in range(14):
        _write_hf_validation_shard(
            data_dir / f"validation-{shard_index:05d}-of-00014.parquet",
            image_bytes,
            shard_index,
        )
    monkeypatch.setattr(data_module, "_HF_VALIDATION_IMAGES", 14)

    first = discover_imagenet_val(tmp_path)
    outputs = [record.path for record in first]
    before = {path: path.stat().st_mtime_ns for path in outputs}
    second = discover_imagenet_val(tmp_path)

    assert [(record.gt_idx, record.wnid) for record in first] == [
        (index, data_module.ImageNetInfo().label_names()[index]) for index in range(14)
    ]
    assert second == first
    assert all(path.read_bytes() == image_bytes for path in outputs)
    assert {path: path.stat().st_mtime_ns for path in outputs} == before


def test_huggingface_validation_parquet_rejects_invalid_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for shard_index in range(14):
        _write_hf_validation_shard(
            data_dir / f"validation-{shard_index:05d}-of-00014.parquet",
            b"bytes",
            1_000 if shard_index == 0 else shard_index,
        )
    monkeypatch.setattr(data_module, "_HF_VALIDATION_IMAGES", 14)

    with pytest.raises(DataUnavailableError, match="invalid label 1000"):
        discover_imagenet_val(tmp_path)
