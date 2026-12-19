"""Interactive, single-image XAI walkthrough for the frozen ViT-B/16 study.

Run from the repository root with ``streamlit run app/streamlit_app.py``.  This
module deliberately contains presentation code only: all prediction,
attribution, and insertion/deletion work is delegated to
``xai_vit.walkthrough`` so the app uses the same protocol as the benchmark.
"""

from __future__ import annotations

import copy
import io
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
from PIL import Image
from timm.data import ImageNetInfo

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from xai_vit.config import AppConfig, load_config  # noqa: E402
from xai_vit.demo_cache import (  # noqa: E402
    FAST_LIVE_METHODS,
    SLOW_LIVE_METHODS,
    cache_identity,
    has_expensive_live_method,
    load_gallery_cache,
    load_upload_cache,
    save_upload_cache,
)
from xai_vit.viz import SIGNED_METHODS, overlay_attribution  # noqa: E402
from xai_vit.walkthrough import (  # noqa: E402
    WalkthroughResult,
    load_walkthrough_engine,
    run_walkthrough,
)

METHODS = ("rollout", "gradcam", "ig", "lrp", "lime", "shap")
FAMILY_ORDER = ("attention", "gradient", "perturbation", "reference")
CONFIG_PATH = ROOT / "configs" / "demo.yaml"
DEMO_CACHE_ROOT = ROOT / "demo_cache"
DEMO_SEGMENTS = DEMO_CACHE_ROOT / "segments"


@dataclass(slots=True)
class _DemoResult:
    """The UI's small presentation-level combination of per-method core results."""

    result: WalkthroughResult
    methods: tuple[str, ...]
    maps: dict[str, np.ndarray]
    deletion: dict[str, np.ndarray]
    insertion: dict[str, np.ndarray]
    deletion_auc: dict[str, float]
    insertion_auc: dict[str, float]
    runtime_s: dict[str, float]
    families: dict[str, str]


@dataclass(frozen=True, slots=True)
class _ImageChoice:
    """One UI image and whether it is an explicitly curated gallery asset."""

    image: Image.Image
    curated: bool
    label: str
    path: Path | None = None


def _config_for_demo(samples: int) -> AppConfig:
    """Return an isolated config, retaining every benchmark setting except UI samples."""

    config = copy.deepcopy(load_config(CONFIG_PATH))
    config.lime.num_samples = samples
    config.shap.nsamples = samples
    return config


@st.cache_resource(show_spinner="Loading the frozen ViT-B/16 model once…")
def _engine_for_demo() -> Any:
    """Cache only immutable model/preprocessing resources across Streamlit reruns."""

    return load_walkthrough_engine(load_config(CONFIG_PATH))


def _sample_paths() -> list[Path]:
    samples = ROOT / "samples"
    if not samples.is_dir():
        return []
    return sorted(
        path
        for path in samples.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )


def _open_uploaded(uploaded: Any) -> Image.Image:
    with Image.open(uploaded) as image:
        return image.convert("RGB").copy()


def _label(index: int) -> str:
    """Use timm's ImageNet class text when available, retaining the stable index."""

    try:
        text = ImageNetInfo().index_to_description(index)
    except (AttributeError, IndexError, KeyError):
        text = "ImageNet class"
    return f"{index}: {text}"


def _demo_result(result: WalkthroughResult, methods: tuple[str, ...]) -> _DemoResult:
    """Adapt one complete shared-core result for the presentation renderers."""

    return _DemoResult(
        result=result,
        methods=methods,
        maps=dict(result.maps),
        deletion=dict(result.deletion),
        insertion=dict(result.insertion),
        deletion_auc=dict(result.deletion_auc),
        insertion_auc=dict(result.insertion_auc),
        runtime_s=dict(result.runtime_s),
        families=dict(result.families),
    )


def _run_live_methods(image: Image.Image, methods: tuple[str, ...], samples: int) -> _DemoResult:
    """Compute an upload only after explicit UI action, then persist an exact private hit."""

    config = _config_for_demo(samples)
    cached = load_upload_cache(config, image, methods, root=DEMO_CACHE_ROOT)
    if cached is not None:
        st.success("Loaded the exact cached upload result; no explanation was recomputed.")
        return _demo_result(cached, methods)

    engine = _engine_for_demo()
    progress = st.progress(0, text="Preparing the image and frozen ViT-B/16…")
    status = st.empty()

    def report_progress(method: str, complete: int, total: int) -> None:
        progress.progress(complete / total, text=f"Finished {method} ({complete}/{total})")
        if complete < total:
            status.info(f"Starting the next selected explanation ({complete + 1}/{total})…")

    result = run_walkthrough(
        config,
        image,
        methods=methods,
        engine=engine,
        segment_cache_dir=DEMO_SEGMENTS,
        progress=report_progress,
    )
    try:
        save_upload_cache(config, image, result, methods, root=DEMO_CACHE_ROOT)
    except (OSError, ValueError) as exc:
        status.warning(
            f"The walkthrough completed, but its private upload cache was not saved: {exc}"
        )
    else:
        status.success("All selected explanations and faithfulness curves are ready and cached.")
    return _demo_result(result, methods)


def _normalised_preview(result: WalkthroughResult) -> np.ndarray:
    """Turn the exact model tensor back into a displayable RGB preview."""

    tensor = np.asarray(result.normalized_input, dtype=np.float32)
    if tensor.shape != (1, 3, 224, 224):
        raise ValueError(f"Unexpected normalized demo input shape: {tensor.shape}")
    mean = np.asarray(result.data_cfg["mean"], dtype=np.float32)
    std = np.asarray(result.data_cfg["std"], dtype=np.float32)
    return np.clip(tensor[0].transpose(1, 2, 0) * std + mean, 0.0, 1.0)


def _overlay_archive(demo: _DemoResult) -> bytes:
    """Package display overlays without recalculating any attribution data."""

    stream = io.BytesIO()
    with zipfile.ZipFile(stream, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for method in demo.methods:
            overlay = overlay_attribution(
                demo.result.x_raw,
                demo.maps[method],
                signed=method in SIGNED_METHODS,
            )
            image = Image.fromarray(np.round(overlay * 255.0).astype(np.uint8), mode="RGB")
            payload = io.BytesIO()
            image.save(payload, format="PNG")
            archive.writestr(f"{method}_overlay.png", payload.getvalue())
    return stream.getvalue()


def _render_top_predictions(result: WalkthroughResult) -> None:
    rows = [
        {
            "rank": rank,
            "class": _label(prediction.index),
            "probability": f"{prediction.probability:.2%}",
        }
        for rank, prediction in enumerate(result.top5, start=1)
    ]
    st.subheader("Prediction")
    st.success(f"Top-1: {_label(result.target_idx)} ({result.target_probability:.2%} probability)")
    st.table(rows)


def _render_maps(demo: _DemoResult) -> None:
    st.subheader("Attribution overlays")
    for family in FAMILY_ORDER:
        methods = [method for method in demo.methods if demo.families[method] == family]
        if not methods:
            continue
        st.caption(family.capitalize())
        columns = st.columns(len(methods))
        for column, method in zip(columns, methods, strict=True):
            overlay = overlay_attribution(
                demo.result.x_raw,
                demo.maps[method],
                signed=method in SIGNED_METHODS,
            )
            column.image(overlay, caption=method, use_container_width=True)


def _render_metrics(demo: _DemoResult) -> None:
    st.subheader("Per-method faithfulness")
    rows = [
        {
            "method": method,
            "family": demo.families[method],
            "deletion AUC ↓": f"{demo.deletion_auc[method]:.4f}",
            "insertion AUC ↑": f"{demo.insertion_auc[method]:.4f}",
            "runtime (s)": f"{demo.runtime_s[method]:.2f}",
        }
        for method in demo.methods
    ]
    st.dataframe(rows, hide_index=True, use_container_width=True)


def _render_curves(demo: _DemoResult) -> None:
    st.subheader("Insertion and deletion curves")
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    patch_size = demo.result.patch_size
    if patch_size < 1 or 224 % patch_size:
        raise ValueError("Walkthrough patch size must be a positive divisor of 224")
    region_count = (224 // patch_size) ** 2
    point_count = region_count + 1
    x_values = np.linspace(0.0, 1.0, point_count)
    for axis, values_by_method, title, note in (
        (axes[0], demo.deletion, "Deletion", "lower is better"),
        (axes[1], demo.insertion, "Insertion", "higher is better"),
    ):
        for method in demo.methods:
            values = np.asarray(values_by_method[method], dtype=np.float32).reshape(-1)
            if values.shape != (point_count,):
                raise ValueError(
                    f"Unexpected {title.lower()} curve shape for {method}: {values.shape}"
                )
            axis.plot(x_values, values, label=method, linewidth=2)
        axis.set_title(f"{title} ({note})")
        axis.set_xlabel(f"Fraction of {region_count} ViT patches")
        axis.set_ylabel("Explained-class probability")
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1.0)
        axis.grid(alpha=0.25)
        axis.legend(fontsize="small")
    st.pyplot(figure, clear_figure=True, use_container_width=True)


def _render_result(demo: _DemoResult) -> None:
    left, right = st.columns(2)
    left.image(demo.result.input_rgb, caption="Original image", use_container_width=True)
    right.image(
        _normalised_preview(demo.result),
        caption="Checkpoint resize/crop (224 × 224)",
        use_container_width=True,
    )
    _render_top_predictions(demo.result)
    _render_maps(demo)
    _render_metrics(demo)
    _render_curves(demo)
    st.download_button(
        "Download selected overlays (.zip)",
        data=_overlay_archive(demo),
        file_name="vit_xai_overlays.zip",
        mime="application/zip",
    )


def _choose_image() -> _ImageChoice | None:
    uploaded = st.file_uploader("Upload a JPG or PNG", type=["jpg", "jpeg", "png"])
    samples = _sample_paths()
    choices = ["Choose a bundled sample…", *(path.name for path in samples)]
    chosen_name = st.selectbox("Or choose a bundled sample", choices)
    if uploaded is not None:
        return _ImageChoice(_open_uploaded(uploaded), curated=False, label="uploaded image")
    if chosen_name != choices[0]:
        sample = next(path for path in samples if path.name == chosen_name)
        with Image.open(sample) as image:
            return _ImageChoice(
                image.convert("RGB").copy(),
                curated=True,
                label=f"bundled sample: {sample.name}",
                path=sample,
            )
    return None


def main() -> None:
    base_config = load_config(CONFIG_PATH)
    st.set_page_config(page_title="ViT XAI walkthrough", page_icon="🔎", layout="wide")
    st.title("ViT-B/16 XAI walkthrough")
    st.write(
        "Use a prepared gallery example for an instant six-method comparison, or upload an "
        "image for an explicit live walkthrough under the study's shared protocol."
    )
    st.caption(
        f"Fixed baseline: {base_config.baseline.value:g} in normalized space "
        "(converted through the checkpoint mean/std for pixel-space perturbations)."
    )
    if not torch.cuda.is_available():
        st.warning(
            "CPU mode is active. Prepared gallery examples do not recompute explanations. "
            "For uploads, LIME and KernelSHAP are deliberately opt-in and can take minutes."
        )

    image_choice = _choose_image()
    curated = image_choice is not None and image_choice.curated
    if image_choice is not None:
        st.caption(f"Selected: {image_choice.label}")

    if curated:
        samples = int(base_config.lime.num_samples)
        st.info(
            "Bundled samples are presentation-only gallery items. The app will load only a "
            "validated precomputed result and will never start a live multi-method run here."
        )
        allow_expensive_live = True
    else:
        samples = st.slider(
            "LIME / KernelSHAP samples (uploaded images only)",
            min_value=50,
            max_value=1_000,
            value=int(base_config.lime.num_samples),
            step=50,
            help=(
                "This changes only a live demo request. The frozen benchmark configuration "
                "remains at 1,000 samples."
            ),
        )
        allow_expensive_live = st.checkbox(
            "Enable live LIME and KernelSHAP for this upload",
            value=False,
            help="These methods are intentionally not started unless you opt in.",
        )

    st.subheader("Methods")
    check_columns = st.columns(3)
    mode = "gallery" if curated else "upload"
    if not curated and not allow_expensive_live:
        for method in SLOW_LIVE_METHODS:
            st.session_state[f"method_upload_{method}"] = False
    selected = tuple(
        method
        for index, method in enumerate(METHODS)
        if check_columns[index % len(check_columns)].checkbox(
            method,
            value=curated or method in FAST_LIVE_METHODS,
            key=f"method_{mode}_{method}",
            disabled=not curated and method in SLOW_LIVE_METHODS and not allow_expensive_live,
        )
        and (curated or method not in SLOW_LIVE_METHODS or allow_expensive_live)
    )
    if not selected:
        st.info("Select at least one explanation method to continue.")

    config = _config_for_demo(samples)
    active_key: str | None = None
    if image_choice is not None and selected:
        active_key = cache_identity(config, image_choice.image, selected).key
        if st.session_state.get("demo_result_key") != active_key:
            st.session_state.pop("demo_result", None)
            st.session_state.pop("demo_result_key", None)

    gallery_result: WalkthroughResult | None = None
    if image_choice is not None and curated and selected:
        gallery_result = load_gallery_cache(
            config, image_choice.image, selected, root=DEMO_CACHE_ROOT
        )
        if gallery_result is None:
            cache_image = (
                image_choice.path.relative_to(ROOT).as_posix()
                if image_choice.path is not None
                else "samples/cat.jpg"
            )
            st.warning(
                "No matching prepared gallery cache is available for this configuration. "
                "Precompute it before the presentation; this screen will not fall back to "
                "slow live explanations."
            )
            st.code(
                ".\\.venv\\Scripts\\xai-vit.exe demo-cache --config configs/demo.yaml "
                f'--image "{cache_image}"',
                language="powershell",
            )
        else:
            st.success("Prepared gallery cache is ready; loading it requires no model inference.")

    button_label = "Load prepared gallery" if curated else "Run selected explanations"
    run = st.button(
        button_label,
        type="primary",
        disabled=(
            image_choice is None
            or not selected
            or (curated and gallery_result is None)
        ),
    )
    if run and image_choice is not None and selected:
        try:
            if curated:
                if gallery_result is None:  # Defensive: the disabled button should prevent this.
                    raise RuntimeError("No matching prepared gallery cache is available")
                demo_result = _demo_result(gallery_result, selected)
            else:
                if has_expensive_live_method(selected) and not allow_expensive_live:
                    raise RuntimeError("Live LIME and KernelSHAP require explicit opt-in")
                demo_result = _run_live_methods(image_choice.image, selected, samples)
            st.session_state["demo_result"] = demo_result
            st.session_state["demo_result_key"] = active_key
        except (
            Exception
        ) as exc:  # Surface model/explainer failures in the app, with no silent fallback.
            st.error(f"The walkthrough could not complete: {exc}")
            st.exception(exc)
            st.stop()

    demo = st.session_state.get("demo_result")
    if isinstance(demo, _DemoResult) and st.session_state.get("demo_result_key") == active_key:
        _render_result(demo)


if __name__ == "__main__":
    main()
