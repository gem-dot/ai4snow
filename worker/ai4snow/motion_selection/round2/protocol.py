"""Pre-registered metrics and decision rules for Round2."""

from __future__ import annotations

from typing import Any

import numpy as np


METRIC_SCALES: dict[str, float] = {
    "alignment_score": 100.0,
    "alignment_rate": 100.0,
    "knee_lock_ratio": 100.0,
    "mean_knee_angle_deg": 180.0,
    "trunk_stability_score": 100.0,
    "trunk_compensation_ratio": 100.0,
}
PASS_MIN_CASE_WINS = 4
PASS_MEAN_ERROR_REDUCTION_PERCENT = 10.0
MIN_VALID_FRAMES = 5


def metrics_are_valid(metrics: dict[str, Any]) -> bool:
    if int(metrics.get("frame_count", 0)) < MIN_VALID_FRAMES:
        return False
    for field in METRIC_SCALES:
        value = metrics.get(field)
        if value is None or not np.isfinite(float(value)):
            return False
    return True


def aggregate_segments(segments: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [segment for segment in segments if metrics_are_valid(segment["metrics"])]
    weights = np.asarray([segment["metrics"]["frame_count"] for segment in valid], dtype=np.float64)
    aggregate: dict[str, float] = {}
    if len(valid) == len(segments) and len(valid) > 0 and float(weights.sum()) > 0.0:
        for field in METRIC_SCALES:
            values = np.asarray([segment["metrics"][field] for segment in valid], dtype=np.float64)
            aggregate[field] = float(np.average(values, weights=weights))
    return {
        "valid": bool(len(valid) == len(segments) and len(valid) > 0),
        "segment_count": len(segments),
        "valid_segment_count": len(valid),
        "frame_count": int(weights.sum()) if len(weights) else 0,
        "metrics": aggregate,
    }


def normalized_error(group_metrics: dict[str, Any], full_metrics: dict[str, Any]) -> float:
    if not metrics_are_valid({**group_metrics, "frame_count": max(int(group_metrics.get("frame_count", 0)), MIN_VALID_FRAMES)}):
        raise ValueError("group metric vector is incomplete or non-finite")
    if not metrics_are_valid(full_metrics):
        raise ValueError("full-reference metric vector is incomplete or non-finite")
    differences = [
        abs(float(group_metrics[field]) - float(full_metrics[field])) / scale
        for field, scale in METRIC_SCALES.items()
    ]
    return float(np.mean(differences))


def utility_from_error(error: float) -> float:
    if not np.isfinite(error) or error < 0.0:
        raise ValueError("error must be finite and nonnegative")
    return float(1.0 / (1.0 + error))


def compare_groups(selected: dict[str, Any], random: dict[str, Any], full_metrics: dict[str, Any]) -> dict[str, Any]:
    valid_no_regression = bool(selected["valid"] and selected["valid_segment_count"] >= random["valid_segment_count"])
    if not selected["valid"] or not random["valid"] or not metrics_are_valid(full_metrics):
        return {
            "valid": False,
            "valid_output_no_regression": valid_no_regression,
            "reason": "one or more downstream metric vectors is invalid",
        }
    selected_metrics = {**selected["metrics"], "frame_count": selected["frame_count"]}
    random_metrics = {**random["metrics"], "frame_count": random["frame_count"]}
    selected_error = normalized_error(selected_metrics, full_metrics)
    random_error = normalized_error(random_metrics, full_metrics)
    selected_utility = utility_from_error(selected_error)
    random_utility = utility_from_error(random_error)
    error_reduction = float((random_error - selected_error) / max(random_error, 1e-12) * 100.0)
    utility_improvement = float((selected_utility - random_utility) / max(random_utility, 1e-12) * 100.0)
    return {
        "valid": True,
        "valid_output_no_regression": valid_no_regression,
        "selected_normalized_error": selected_error,
        "random_normalized_error": random_error,
        "selected_utility": selected_utility,
        "random_utility": random_utility,
        "error_reduction_percent": error_reduction,
        "utility_improvement_percent": utility_improvement,
        "selected_better": bool(selected_error < random_error),
        "absolute_error_gain": float(random_error - selected_error),
    }


def summarize_cases(results: list[dict[str, Any]]) -> dict[str, Any]:
    comparisons = [result["comparison"] for result in results]
    valid = [comparison for comparison in comparisons if comparison.get("valid")]
    selected_errors = np.asarray([item["selected_normalized_error"] for item in valid], dtype=np.float64)
    random_errors = np.asarray([item["random_normalized_error"] for item in valid], dtype=np.float64)
    selected_utilities = np.asarray([item["selected_utility"] for item in valid], dtype=np.float64)
    random_utilities = np.asarray([item["random_utility"] for item in valid], dtype=np.float64)
    wins = int(sum(bool(item["selected_better"]) for item in valid))
    if len(valid):
        selected_error_mean = float(np.mean(selected_errors))
        random_error_mean = float(np.mean(random_errors))
        error_reduction = float((random_error_mean - selected_error_mean) / max(random_error_mean, 1e-12) * 100.0)
        selected_utility_mean = float(np.mean(selected_utilities))
        random_utility_mean = float(np.mean(random_utilities))
        utility_improvement = float((selected_utility_mean - random_utility_mean) / max(random_utility_mean, 1e-12) * 100.0)
    else:
        selected_error_mean = random_error_mean = error_reduction = None
        selected_utility_mean = random_utility_mean = utility_improvement = None
    return {
        "case_count": len(results),
        "valid_case_count": len(valid),
        "selected_win_count": wins,
        "selected_mean_normalized_error": selected_error_mean,
        "random_mean_normalized_error": random_error_mean,
        "mean_error_reduction_percent": error_reduction,
        "selected_mean_utility": selected_utility_mean,
        "random_mean_utility": random_utility_mean,
        "mean_utility_improvement_percent": utility_improvement,
        "valid_output_no_regression": bool(
            len(valid) == len(results)
            and all(item.get("valid_output_no_regression", False) for item in comparisons)
        ),
    }


def final_pass(overall: dict[str, Any], determinism_pass: bool) -> bool:
    reduction = overall.get("mean_error_reduction_percent")
    return bool(
        overall.get("valid_case_count") == overall.get("case_count") == 5
        and overall.get("selected_win_count", 0) >= PASS_MIN_CASE_WINS
        and reduction is not None
        and float(reduction) >= PASS_MEAN_ERROR_REDUCTION_PERCENT
        and overall.get("valid_output_no_regression", False)
        and determinism_pass
    )
