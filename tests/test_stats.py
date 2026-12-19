"""P5 statistical summaries, pairing, correction, and rank-direction tests."""

from __future__ import annotations

import numpy as np
import pytest

from xai_vit.evaluate.stats import (
    bootstrap_mean_ci,
    compute_statistics,
    holm_adjust,
    paired_wilcoxon_rows,
    rank_rows,
    summary_rows,
)


def _rows() -> list[dict[str, str | float]]:
    values = {
        "rollout": ((0.2, 0.6, 0.4), (0.4, 0.7, 0.3)),
        "random": ((0.7, 0.3, -0.4), (0.7, 0.3, -0.4)),
        "ig": ((0.4, 0.4, 0.0), (0.3, 0.7, 0.4)),
    }
    families = {"rollout": "attention", "random": "reference", "ig": "gradient"}
    output: list[dict[str, str | float]] = []
    for method, per_image_values in values.items():
        for index, (deletion, insertion, difference) in enumerate(per_image_values):
            output.append(
                {
                    "image_id": f"image-{index}",
                    "method": method,
                    "family": families[method],
                    "deletion_auc": deletion,
                    "insertion_auc": insertion,
                    "ins_minus_del": difference,
                }
            )
    return output


def test_bootstrap_mean_ci_is_reproducible_and_singleton_safe() -> None:
    values = np.array([0.1, 0.2, 0.7, 0.8], dtype=np.float64)
    first = bootstrap_mean_ci(values, n_boot=1_000, alpha=0.05, seed=5)
    second = bootstrap_mean_ci(values, n_boot=1_000, alpha=0.05, seed=5)

    assert first == second
    assert first[0] <= values.mean() <= first[1]
    assert bootstrap_mean_ci([0.3], n_boot=10, alpha=0.05, seed=0) == (0.3, 0.3)


def test_summary_rows_have_protocol_metric_summary_and_ci() -> None:
    summary = summary_rows(_rows(), n_boot=500, alpha=0.05, seed=0)
    rollout_deletion = next(
        row
        for row in summary
        if row["method"] == "rollout" and row["metric"] == "deletion_auc"
    )

    assert len(summary) == 9
    assert rollout_deletion["n"] == 2
    assert np.isclose(float(rollout_deletion["mean"]), 0.3)
    assert np.isclose(float(rollout_deletion["median"]), 0.3)
    assert rollout_deletion["std"] > 0.0
    assert rollout_deletion["ci_low"] <= rollout_deletion["mean"] <= rollout_deletion["ci_high"]


def test_holm_correction_is_monotonic_in_sorted_p_value_order() -> None:
    adjusted = holm_adjust([0.01, 0.04, 0.03])

    assert np.allclose(adjusted, [0.03, 0.06, 0.06])


def test_paired_tests_use_same_image_ids_and_correct_all_pairs() -> None:
    pairs = paired_wilcoxon_rows(_rows(), metrics=("deletion_auc",))

    assert len(pairs) == 3
    assert all(pair["n"] == 2 for pair in pairs)
    assert all(0.0 <= float(pair["p_value_holm"]) <= 1.0 for pair in pairs)
    assert {(row["method_a"], row["method_b"]) for row in pairs} == {
        ("ig", "random"),
        ("ig", "rollout"),
        ("random", "rollout"),
    }


def test_paired_statistics_reject_an_incomplete_method_image_matrix() -> None:
    incomplete = [
        row
        for row in _rows()
        if not (row["method"] == "ig" and row["image_id"] == "image-1")
    ]

    with pytest.raises(ValueError, match="identical image set"):
        paired_wilcoxon_rows(incomplete)
    with pytest.raises(ValueError, match="identical image set"):
        rank_rows(incomplete)


def test_rank_direction_treats_lower_deletion_as_better() -> None:
    ranked = rank_rows(_rows(), metrics=("deletion_auc", "insertion_auc"))
    deletion = {row["method"]: row for row in ranked if row["metric"] == "deletion_auc"}
    insertion = {row["method"]: row for row in ranked if row["metric"] == "insertion_auc"}

    assert deletion["rollout"]["mean_rank"] < deletion["random"]["mean_rank"]
    assert insertion["rollout"]["mean_rank"] < insertion["random"]["mean_rank"]


def test_compute_statistics_returns_all_three_tables() -> None:
    summary, pairwise, ranks = compute_statistics(_rows(), n_boot=100, alpha=0.05, seed=3)

    assert len(summary) == 9
    assert len(pairwise) == 9
    assert len(ranks) == 9
