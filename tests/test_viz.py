"""P5 static-figure helpers operate on small synthetic cached-result arrays."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from xai_vit.viz import (
    mean_curve_ci,
    overlay_attribution,
    save_auc_bar_figure,
    save_mean_curve_figure,
    save_qualitative_grid,
)


def _assert_figure_pair(paths: tuple[Path, Path]) -> None:
    for path in paths:
        assert path.is_file()
        assert path.stat().st_size > 0


def test_overlay_handles_nonnegative_and_signed_maps() -> None:
    raw = np.full((12, 16, 3), 0.5, dtype=np.float32)
    nonnegative = np.linspace(0.0, 1.0, 192, dtype=np.float32).reshape(12, 16)
    signed = np.linspace(-1.0, 1.0, 192, dtype=np.float32).reshape(12, 16)

    assert overlay_attribution(raw, nonnegative, signed=False).shape == raw.shape
    assert overlay_attribution(raw, signed, signed=True).shape == raw.shape


def test_qualitative_grid_saves_png_and_pdf(tmp_path: Path) -> None:
    raw = np.full((12, 16, 3), 0.5, dtype=np.float32)
    ramp = np.linspace(-1.0, 1.0, 192, dtype=np.float32).reshape(12, 16)
    maps = {method: ramp if method in {"ig", "lime", "shap"} else np.abs(ramp) for method in (
        "rollout", "gradcam", "ig", "lrp", "lime", "shap", "random"
    )}

    _assert_figure_pair(
        save_qualitative_grid([("example-1", raw, maps)], tmp_path / "qualitative_grid")
    )


def test_mean_curve_ci_and_curve_figure_are_reproducible(tmp_path: Path) -> None:
    values = np.array([[0.1, 0.2, 0.3], [0.3, 0.4, 0.5]], dtype=np.float32)
    first = mean_curve_ci(values, n_boot=100, alpha=0.05, seed=3)
    second = mean_curve_ci(values, n_boot=100, alpha=0.05, seed=3)
    assert all(np.array_equal(left, right) for left, right in zip(first, second, strict=True))
    curves = {
        "rollout": {"deletion": values, "insertion": values[:, ::-1]},
        "random": {"deletion": values * 0.9, "insertion": values[:, ::-1] * 0.9},
    }

    _assert_figure_pair(
        save_mean_curve_figure(curves, tmp_path / "mean_curves", n_boot=100, alpha=0.05, seed=3)
    )


def test_auc_bar_figure_saves_png_and_pdf(tmp_path: Path) -> None:
    summary = []
    for method, family, mean in (("rollout", "attention", 0.3), ("random", "reference", 0.5)):
        for metric in ("deletion_auc", "insertion_auc", "ins_minus_del"):
            summary.append(
                {
                    "method": method,
                    "family": family,
                    "metric": metric,
                    "mean": mean,
                    "ci_low": mean - 0.05,
                    "ci_high": mean + 0.05,
                }
            )

    _assert_figure_pair(save_auc_bar_figure(summary, tmp_path / "auc_bars"))
