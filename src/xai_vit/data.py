"""ImageNet discovery, deterministic sampling, and checkpoint preprocessing."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from timm.data import ImageNetInfo, create_transform, resolve_data_config


class DataUnavailableError(RuntimeError):
    """Raised when a locally supplied ImageNet validation set is unavailable."""


@dataclass(frozen=True, slots=True)
class ImageRecord:
    """One ImageNet validation image and its standard model-head label."""

    image_id: str
    path: Path
    gt_idx: int
    wnid: str
    class_name: str


@dataclass(slots=True)
class PreprocessedImage:
    """The normalized model input and matching raw pixel-space image."""

    x: torch.Tensor
    x_raw: np.ndarray


_CSV_FIELDS = ("image_id", "path", "gt_idx", "wnid", "class_name")
_IMAGE_SUFFIXES = {".jpeg", ".jpg"}
_HF_VALIDATION_SHARDS = 14
_HF_VALIDATION_IMAGES = 50_000
_HF_IMPORT_MANIFEST = ".xai_vit_hf_validation_import.json"


def _imagenet_labels() -> tuple[dict[str, int], dict[int, str]]:
    info = ImageNetInfo()
    wnid_to_idx = {wnid: index for index, wnid in enumerate(info.label_names())}
    descriptions = {index: info.index_to_description(index) for index in range(len(wnid_to_idx))}
    return wnid_to_idx, descriptions


def _image_id(path: Path, gt_idx: int) -> str:
    digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:12]
    return f"{gt_idx:04d}_{digest}"


def _folder_records(val_dir: Path) -> list[ImageRecord]:
    wnid_to_idx, descriptions = _imagenet_labels()
    records: list[ImageRecord] = []
    folders = sorted(path for path in val_dir.iterdir() if path.is_dir())
    if not folders:
        raise DataUnavailableError(f"No class folders found in {val_dir}")

    for folder in folders:
        wnid = folder.name
        if wnid not in wnid_to_idx:
            raise DataUnavailableError(
                f"Unknown ImageNet WNID folder '{wnid}' in {val_dir}; expected standard wnids."
            )
        gt_idx = wnid_to_idx[wnid]
        images = sorted(
            path
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
        )
        for image_path in images:
            records.append(
                ImageRecord(
                    image_id=_image_id(image_path, gt_idx),
                    path=image_path,
                    gt_idx=gt_idx,
                    wnid=wnid,
                    class_name=descriptions[gt_idx],
                )
            )
    return records


def _torchvision_records(root: Path) -> list[ImageRecord]:
    try:
        from torchvision.datasets import ImageNet

        dataset = ImageNet(root, split="val")
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        raise DataUnavailableError(
            "Could not find a supplied torchvision ImageNet validation set. Expected "
            "ILSVRC2012_img_val.tar and ILSVRC2012_devkit_t12.tar.gz under "
            f"{root}, or folders val/<wnid>/*.JPEG."
        ) from exc

    wnid_to_idx, descriptions = _imagenet_labels()
    wnids = getattr(dataset, "wnids", None)
    if not isinstance(wnids, list):
        raise DataUnavailableError("torchvision ImageNet dataset did not expose WNID metadata")

    records: list[ImageRecord] = []
    for image_path, dataset_idx in dataset.samples:
        try:
            wnid = wnids[dataset_idx]
            gt_idx = wnid_to_idx[wnid]
        except (IndexError, KeyError) as exc:
            raise DataUnavailableError("Invalid torchvision ImageNet class metadata") from exc
        path = Path(image_path).absolute()
        records.append(
            ImageRecord(
                image_id=_image_id(path, gt_idx),
                path=path,
                gt_idx=gt_idx,
                wnid=wnid,
                class_name=descriptions[gt_idx],
            )
        )
    return records


def _huggingface_validation_shards(root: Path) -> list[Path]:
    return sorted((root / "data").glob("validation-*.parquet"))


def _read_hf_import_manifest(path: Path) -> dict[str, Any] | None:
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return content if isinstance(content, dict) else None


def _image_bytes(image: object, shard: Path, row_number: int) -> bytes:
    if isinstance(image, dict):
        image = image.get("bytes")
    if isinstance(image, memoryview):
        image = image.tobytes()
    if not isinstance(image, (bytes, bytearray)) or not image:
        raise DataUnavailableError(
            f"Hugging Face ImageNet shard {shard.name} row {row_number} has no image bytes"
        )
    return bytes(image)


def _write_image_bytes(destination: Path, image_bytes: bytes) -> None:
    if destination.is_file() and destination.stat().st_size == len(image_bytes):
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(f"{destination.suffix}.tmp")
    temporary.write_bytes(image_bytes)
    temporary.replace(destination)


def _materialize_huggingface_validation(root: Path, shards: list[Path]) -> None:
    """Convert approved Hugging Face validation Parquet shards to standard class folders."""

    if len(shards) != _HF_VALIDATION_SHARDS:
        raise DataUnavailableError(
            "Hugging Face ImageNet validation download is incomplete: expected "
            f"{_HF_VALIDATION_SHARDS} shards, found {len(shards)}."
        )

    manifest_path = root / _HF_IMPORT_MANIFEST
    manifest = _read_hf_import_manifest(manifest_path)
    shard_names = [shard.name for shard in shards]
    if manifest == {"image_count": _HF_VALIDATION_IMAGES, "shards": shard_names, "version": 1}:
        return

    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise DataUnavailableError(
            "Reading Hugging Face ImageNet validation shards requires pyarrow. "
            "Install the project's pinned dependencies before importing them."
        ) from exc

    wnids = ImageNetInfo().label_names()
    image_number = 0
    for shard in shards:
        reader = pq.ParquetFile(shard)
        columns = set(reader.schema_arrow.names)
        missing = {"image", "label"} - columns
        if missing:
            raise DataUnavailableError(
                f"Hugging Face ImageNet shard {shard.name} is missing columns: "
                f"{', '.join(sorted(missing))}"
            )
        for batch in reader.iter_batches(columns=["image", "label"], batch_size=128):
            for row in batch.to_pylist():
                image_number += 1
                label = row.get("label")
                if isinstance(label, bool) or not isinstance(label, Integral):
                    raise DataUnavailableError(
                        f"Hugging Face ImageNet shard {shard.name} row {image_number} has "
                        "a non-integer label"
                    )
                label_index = int(label)
                if not 0 <= label_index < len(wnids):
                    raise DataUnavailableError(
                        f"Hugging Face ImageNet shard {shard.name} row {image_number} has "
                        f"invalid label {label_index}"
                    )
                image_bytes = _image_bytes(row.get("image"), shard, image_number)
                destination = (
                    root
                    / "val"
                    / wnids[label_index]
                    / f"ILSVRC2012_val_{image_number:08d}.JPEG"
                )
                _write_image_bytes(destination, image_bytes)

    if image_number != _HF_VALIDATION_IMAGES:
        raise DataUnavailableError(
            "Hugging Face ImageNet validation shards contain "
            f"{image_number} images; expected {_HF_VALIDATION_IMAGES}."
        )
    manifest_path.write_text(
        json.dumps({"image_count": image_number, "shards": shard_names, "version": 1}, indent=2)
        + "\n",
        encoding="utf-8",
    )


def discover_imagenet_val(root: str | Path) -> list[ImageRecord]:
    """Discover only a locally supplied ImageNet validation set; never download data."""

    dataset_root = Path(root).expanduser().resolve()
    if not dataset_root.exists():
        raise DataUnavailableError(f"ImageNet root does not exist: {dataset_root}")

    hf_shards = _huggingface_validation_shards(dataset_root)
    if hf_shards:
        _materialize_huggingface_validation(dataset_root, hf_shards)

    val_dir = dataset_root / "val"
    if val_dir.is_dir() and any(path.is_dir() for path in val_dir.iterdir()):
        return _folder_records(val_dir)
    return _torchvision_records(dataset_root)


def stratified_subsample(
    records: Iterable[ImageRecord], n_per_class: int, seed: int
) -> list[ImageRecord]:
    """Choose a reproducible number of images per represented ImageNet class."""

    if n_per_class < 1:
        raise ValueError("n_per_class must be positive")
    grouped: dict[int, list[ImageRecord]] = defaultdict(list)
    for record in records:
        grouped[record.gt_idx].append(record)
    if not grouped:
        raise DataUnavailableError("No validation images were found")

    rng = random.Random(seed)
    selected: list[ImageRecord] = []
    for gt_idx in sorted(grouped):
        candidates = sorted(grouped[gt_idx], key=lambda record: str(record.path))
        if len(candidates) < n_per_class:
            raise DataUnavailableError(
                f"Class {gt_idx} contains {len(candidates)} images, fewer than "
                f"n_per_class={n_per_class}"
            )
        selected.extend(
            sorted(rng.sample(candidates, n_per_class), key=lambda record: str(record.path))
        )
    return selected


def require_complete_imagenet(records: Iterable[ImageRecord]) -> None:
    """Ensure the supplied validation data includes all standard 1,000 ImageNet classes."""

    classes = {record.gt_idx for record in records}
    if len(classes) != 1000:
        raise DataUnavailableError(
            f"Expected all 1,000 ImageNet validation classes, found {len(classes)}. "
            "Use a complete supplied ImageNet validation set for the benchmark."
        )


def write_subsample(records: Iterable[ImageRecord], path: str | Path) -> Path:
    """Write the protocol's stable five-column subsample CSV."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "image_id": record.image_id,
                    "path": str(record.path),
                    "gt_idx": record.gt_idx,
                    "wnid": record.wnid,
                    "class_name": record.class_name,
                }
            )
    return destination


def read_subsample(path: str | Path) -> list[ImageRecord]:
    """Read a subsample CSV while enforcing its required schema."""

    source = Path(path)
    try:
        handle = source.open(encoding="utf-8", newline="")
    except OSError as exc:
        raise DataUnavailableError(f"Subsample CSV not found: {source}") from exc
    with handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != _CSV_FIELDS:
            raise DataUnavailableError(f"Unexpected subsample CSV schema in {source}")
        return [
            ImageRecord(
                image_id=row["image_id"],
                path=Path(row["path"]),
                gt_idx=int(row["gt_idx"]),
                wnid=row["wnid"],
                class_name=row["class_name"],
            )
            for row in reader
        ]


class Preprocessor:
    """Resolved checkpoint preprocessing for normalized and raw representations."""

    def __init__(self, data_cfg: dict[str, Any]) -> None:
        self.data_cfg = dict(data_cfg)
        self.transform = create_transform(**self.data_cfg)
        self.raw_transform = create_transform(**self.data_cfg, normalize=False)
        input_size = self.data_cfg.get("input_size")
        if not isinstance(input_size, tuple) or len(input_size) != 3:
            raise ValueError(f"Unexpected resolved input_size: {input_size!r}")
        self.height, self.width = input_size[-2:]

    @classmethod
    def from_model(cls, model: torch.nn.Module) -> Preprocessor:
        return cls(resolve_data_config({}, model=model))

    def preprocess(self, image: Image.Image) -> PreprocessedImage:
        """Transform a PIL image once into the two spaces required by the protocol."""

        normalized = self.transform(image).to(dtype=torch.float32)
        raw_chw = self.raw_transform(image)
        # timm deliberately returns uint8 from ``normalize=False``. Convert only its
        # pixel representation to [0, 1]; resize/crop remain the checkpoint transform.
        raw_chw = raw_chw.to(dtype=torch.float32)
        if raw_chw.max() > 1.0:
            raw_chw = raw_chw.div(255.0)
        expected_shape = (3, self.height, self.width)
        if tuple(normalized.shape) != expected_shape or tuple(raw_chw.shape) != expected_shape:
            raise ValueError(
                f"Expected transformed tensors {expected_shape}, got {tuple(normalized.shape)} "
                f"and {tuple(raw_chw.shape)}"
            )
        x_raw = raw_chw.permute(1, 2, 0).contiguous().numpy().astype(np.float32, copy=False)
        if not np.isfinite(x_raw).all() or x_raw.min() < 0.0 or x_raw.max() > 1.0:
            raise ValueError("Raw preprocessing output must be finite pixel values in [0, 1]")
        return PreprocessedImage(x=normalized.unsqueeze(0), x_raw=x_raw)

    def load_and_preprocess(self, path: str | Path) -> PreprocessedImage:
        with Image.open(path) as image:
            return self.preprocess(image.convert("RGB"))
