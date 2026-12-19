"""Reproducible summaries and paired tests for cached faithfulness metrics."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from hashlib import sha256
from typing import Any

import numpy as np
from scipy.stats import rankdata, wilcoxon

METRICS = ("deletion_auc", "insertion_auc", "ins_minus_del")
"""The protocol's three per-image faithfulness metrics."""

_HIGHER_IS_BETTER = {
    "deletion_auc": False,
    "insertion_auc": True,
    "ins_minus_del": True,
}


def _validate_metric_names(metrics: Sequence[str]) -> tuple[str, ...]:
    names = tuple(metrics)
    unknown = set(names) - set(METRICS)
    if unknown:
        raise ValueError(f"Unknown metric(s): {', '.join(sorted(unknown))}")
    if not names or len(set(names)) != len(names):
        raise ValueError("metrics must be a non-empty sequence without duplicates")
    return names


def _float(row: Mapping[str, Any], key: str) -> float:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Metric row has no valid {key!r} value: {row!r}") from exc
    if not np.isfinite(value):
        raise ValueError(f"Metric row contains non-finite {key!r}: {row!r}")
    return value


def _string(row: Mapping[str, Any], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Metric row has no non-empty {key!r} value: {row!r}")
    return value


def _bootstrap_seed(seed: int, *parts: str) -> int:
    """Derive order-independent reproducible streams from the configured seed."""

    payload = "\0".join((str(seed), *parts)).encode("utf-8")
    return int.from_bytes(sha256(payload).digest()[:8], byteorder="little", signed=False)


def bootstrap_mean_ci(
    values: np.ndarray | Sequence[float],
    *,
    n_boot: int,
    alpha: float,
    seed: int,
) -> tuple[float, float]:
    """Return a percentile bootstrap CI for the mean of finite per-image values."""

    data = np.asarray(values, dtype=np.float64)
    if data.ndim != 1 or data.size == 0 or not np.isfinite(data).all():
        raise ValueError("values must be a non-empty finite one-dimensional array")
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be strictly between zero and one")
    if data.size == 1:
        value = float(data[0])
        return value, value

    rng = np.random.default_rng(seed)
    estimates = np.empty(n_boot, dtype=np.float64)
    # This cap limits a full N=1,000 / 10,000-resample CI to a modest working set.
    batch_size = max(1, min(n_boot, 512))
    for start in range(0, n_boot, batch_size):
        stop = min(start + batch_size, n_boot)
        indices = rng.integers(0, data.size, size=(stop - start, data.size))
        estimates[start:stop] = data[indices].mean(axis=1)
    lower, upper = np.quantile(estimates, (alpha / 2.0, 1.0 - alpha / 2.0))
    return float(lower), float(upper)


def summary_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    n_boot: int,
    alpha: float,
    seed: int,
    metrics: Sequence[str] = METRICS,
) -> list[dict[str, str | int | float]]:
    """Summarise each method and metric with a mean bootstrap confidence interval."""

    metric_names = _validate_metric_names(metrics)
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        method = _string(row, "method")
        family = _string(row, "family")
        grouped[(method, family)].append(row)
    if not grouped:
        raise ValueError("No per-image metric rows were supplied")

    output: list[dict[str, str | int | float]] = []
    for (method, family), method_rows in sorted(grouped.items()):
        for metric in metric_names:
            values = np.asarray([_float(row, metric) for row in method_rows], dtype=np.float64)
            ci_low, ci_high = bootstrap_mean_ci(
                values,
                n_boot=n_boot,
                alpha=alpha,
                seed=_bootstrap_seed(seed, method, metric),
            )
            output.append(
                {
                    "method": method,
                    "family": family,
                    "metric": metric,
                    "n": int(values.size),
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
                    "median": float(np.median(values)),
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                }
            )
    return output


def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Apply the Holm step-down correction while preserving input order."""

    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("p_values must be a finite one-dimensional array in [0, 1]")
    count = p.size
    if count == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(p, kind="stable")
    adjusted_sorted = np.empty(count, dtype=np.float64)
    running_max = 0.0
    for rank, index in enumerate(order):
        running_max = max(running_max, min(1.0, p[index] * (count - rank)))
        adjusted_sorted[rank] = running_max
    adjusted = np.empty(count, dtype=np.float64)
    adjusted[order] = adjusted_sorted
    return adjusted


def _method_metric_values(
    rows: Iterable[Mapping[str, Any]], metric: str
) -> dict[str, dict[str, float]]:
    grouped: dict[str, dict[str, float]] = defaultdict(dict)
    for row in rows:
        method = _string(row, "method")
        image_id = _string(row, "image_id")
        if image_id in grouped[method]:
            raise ValueError(f"Duplicate per-image metric for {method}/{image_id}")
        grouped[method][image_id] = _float(row, metric)
    return dict(grouped)


def _require_complete_pairing(values_by_method: Mapping[str, Mapping[str, float]]) -> list[str]:
    """Require every compared method to represent precisely the same image IDs."""

    methods = sorted(values_by_method)
    if not methods:
        raise ValueError("No per-image metric rows were supplied")
    expected = set(values_by_method[methods[0]])
    if not expected:
        raise ValueError(f"Method {methods[0]!r} has no per-image metrics")
    for method in methods[1:]:
        observed = set(values_by_method[method])
        if observed != expected:
            missing = len(expected - observed)
            extra = len(observed - expected)
            raise ValueError(
                "Paired statistics require an identical image set for every method; "
                f"{method!r} is missing {missing} and has {extra} extra image IDs."
            )
    return sorted(expected)


def paired_wilcoxon_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    metrics: Sequence[str] = METRICS,
) -> list[dict[str, str | int | float]]:
    """Run two-sided paired Wilcoxon tests for every method pair, per metric."""

    metric_names = _validate_metric_names(metrics)
    materialised_rows = list(rows)
    output: list[dict[str, str | int | float]] = []
    for metric in metric_names:
        values_by_method = _method_metric_values(materialised_rows, metric)
        methods = sorted(values_by_method)
        complete_ids = _require_complete_pairing(values_by_method)
        pending: list[dict[str, str | int | float]] = []
        p_values: list[float] = []
        for first_index, method_a in enumerate(methods):
            for method_b in methods[first_index + 1 :]:
                differences = np.asarray(
                    [
                        values_by_method[method_a][image_id]
                        - values_by_method[method_b][image_id]
                        for image_id in complete_ids
                    ],
                    dtype=np.float64,
                )
                if np.all(differences == 0.0):
                    statistic, p_value = 0.0, 1.0
                else:
                    result = wilcoxon(differences, alternative="two-sided", zero_method="wilcox")
                    statistic, p_value = float(result.statistic), float(result.pvalue)
                pending.append(
                    {
                        "metric": metric,
                        "method_a": method_a,
                        "method_b": method_b,
                        "n": len(complete_ids),
                        "wilcoxon_statistic": statistic,
                        "p_value": p_value,
                        "median_difference": float(np.median(differences)),
                    }
                )
                p_values.append(p_value)
        adjusted = holm_adjust(p_values)
        for result, adjusted_p in zip(pending, adjusted, strict=True):
            result["p_value_holm"] = float(adjusted_p)
        output.extend(pending)
    return output


def rank_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    metrics: Sequence[str] = METRICS,
) -> list[dict[str, str | int | float]]:
    """Compute per-image ranks, then aggregate them by method and protocol direction."""

    metric_names = _validate_metric_names(metrics)
    materialised_rows = list(rows)
    output: list[dict[str, str | int | float]] = []
    for metric in metric_names:
        values_by_method = _method_metric_values(materialised_rows, metric)
        methods = sorted(values_by_method)
        complete_ids = _require_complete_pairing(values_by_method)
        all_ranks: dict[str, list[float]] = {method: [] for method in methods}
        for image_id in complete_ids:
            values = np.asarray([values_by_method[method][image_id] for method in methods])
            ranks = rankdata(-values if _HIGHER_IS_BETTER[metric] else values, method="average")
            for method, rank in zip(methods, ranks, strict=True):
                all_ranks[method].append(float(rank))
        for method in methods:
            ranks = np.asarray(all_ranks[method], dtype=np.float64)
            output.append(
                {
                    "metric": metric,
                    "method": method,
                    "n": int(ranks.size),
                    "mean_rank": float(ranks.mean()),
                    "median_rank": float(np.median(ranks)),
                }
            )
    return output


def compute_statistics(
    rows: Iterable[Mapping[str, Any]],
    *,
    n_boot: int,
    alpha: float,
    seed: int,
    metrics: Sequence[str] = METRICS,
) -> tuple[
    list[dict[str, str | int | float]],
    list[dict[str, str | int | float]],
    list[dict[str, str | int | float]],
]:
    """Return summary, paired-test, and rank rows from one metrics-per-image table."""

    materialised_rows = list(rows)
    return (
        summary_rows(materialised_rows, n_boot=n_boot, alpha=alpha, seed=seed, metrics=metrics),
        paired_wilcoxon_rows(materialised_rows, metrics=metrics),
        rank_rows(materialised_rows, metrics=metrics),
    )
