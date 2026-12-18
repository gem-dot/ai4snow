#!/usr/bin/env python3
"""Run the pre-registered Round3 artifact-free runtime benchmark twice."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable

import numpy as np
import torch


AI4SNOW_ROOT = Path(__file__).resolve().parents[2]
if str(AI4SNOW_ROOT) not in sys.path:
    sys.path.insert(0, str(AI4SNOW_ROOT))

from motion_selection.features import SelectionConfig
from motion_selection.round2.protocol import METRIC_SCALES, metrics_are_valid, normalized_error
from motion_selection.round3.fast_path import compute_pose_metrics, evaluate_selected_evidence, select_evidence_ranges


CASE_IDS = ("test1", "test2", "test3", "test4", "test5")
ROUND2_SELECTED_ERRORS = {
    "test1": 0.03178888888888889,
    "test2": 0.03800185185185185,
    "test3": 0.06606458333333334,
    "test4": 0.05907777777777776,
    "test5": 0.012587026862026868,
}
ROUND2_MEAN_ERROR = 0.041504025742775744
QUALITY_ABS_TOLERANCE = 1e-12
WARMUP_RUNS = 1
TIMED_RUNS = 3
COMPONENTS = (
    "selection_s",
    "pose_slice_s",
    "metric_core_s",
    "aggregation_s",
    "artifact_s",
    "metric_downstream_s",
    "downstream_total_s",
)


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_ready(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _stats(samples: list[float]) -> dict[str, Any]:
    values = np.asarray(samples, dtype=np.float64)
    return {
        "median_s": float(np.median(values)),
        "min_s": float(np.min(values)),
        "max_s": float(np.max(values)),
        "mean_s": float(np.mean(values)),
        "samples_s": [float(value) for value in values],
    }


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(_json_ready(payload), ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _selection_payload(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "ranges": result["ranges"],
        "segment_metrics": [segment["metrics"] for segment in result["segments"]],
        "aggregate": result["aggregate"],
    }


def _load_npz(path: Path, fields: tuple[str, ...]) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        missing = set(fields) - set(payload.files)
        if missing:
            raise ValueError(f"{path} missing fields: {sorted(missing)}")
        return {field: np.asarray(payload[field]).copy() for field in fields}


def load_case_inputs(case_id: str) -> dict[str, Any]:
    round1_path = AI4SNOW_ROOT / "output" / "motion_selection_round1" / case_id / "selection.json"
    round2_path = AI4SNOW_ROOT / "output" / "motion_selection_round2" / case_id / "result.json"
    demo_path = AI4SNOW_ROOT / "output" / "wam_demo_full" / case_id / "result.json"
    round1 = json.loads(round1_path.read_text(encoding="utf-8"))
    round2 = json.loads(round2_path.read_text(encoding="utf-8"))
    demo = json.loads(demo_path.read_text(encoding="utf-8"))
    config = SelectionConfig()
    if round1["config"] != config.to_dict():
        raise ValueError(f"{case_id}: frozen Round1 config differs from SelectionConfig")

    state_path = Path(round1["cache"]["ski_state"])
    action_path = Path(round1["cache"]["wam_action"])
    pose_path = Path(round1["cache"]["foundation_pose"])
    state = _load_npz(state_path, ("states", "timestamps", "quality_mask"))
    action = _load_npz(action_path, ("current_timestamp", "action_probabilities"))
    pose_payload = torch.load(pose_path, map_location="cpu", weights_only=False)
    required_pose = {"keypoints", "timestamp", "source_frame_index", "boxes_xyxy"}
    if not isinstance(pose_payload, dict) or required_pose - set(pose_payload):
        raise ValueError(f"{case_id}: invalid PoseSequence at {pose_path}")
    pose = {
        "keypoints": np.asarray(pose_payload["keypoints"], dtype=np.float32),
        "timestamps": np.asarray(pose_payload["timestamp"], dtype=np.float64),
        "source_frame_index": np.asarray(pose_payload["source_frame_index"], dtype=np.int64),
        "boxes": np.asarray(pose_payload["boxes_xyxy"], dtype=np.float32),
    }
    if pose["keypoints"].shape != (len(pose["timestamps"]), 17, 3):
        raise ValueError(f"{case_id}: invalid PoseSequence keypoint shape")
    probability = np.asarray(action["action_probabilities"][:, 0], dtype=np.float32)
    if probability.ndim != 3 or probability.shape[1:] != (3, 16):
        raise ValueError(f"{case_id}: invalid WAM probability shape {probability.shape}")
    return {
        "case_id": case_id,
        "config": config,
        "state": state,
        "wam_timestamps": np.asarray(action["current_timestamp"], dtype=np.float64),
        "wam_probability": probability,
        "pose": pose,
        "duration_s": float(demo["video"]["decodable_duration_s"]),
        "foundation_s": float(demo["runtime"]["foundation_saved_runtime_s"]),
        "round1": round1,
        "round2": round2,
        "paths": {
            "round1_manifest": round1_path,
            "round2_result": round2_path,
            "wam_demo_result": demo_path,
            "ski_state": state_path,
            "wam_action": action_path,
            "pose_sequence": pose_path,
        },
    }


def benchmark_io(case_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    for _ in range(WARMUP_RUNS):
        load_case_inputs(case_id)
    samples: list[float] = []
    loaded: dict[str, Any] | None = None
    for _ in range(TIMED_RUNS):
        started = time.perf_counter()
        loaded = load_case_inputs(case_id)
        samples.append(float(time.perf_counter() - started))
    if loaded is None:
        raise RuntimeError("no timed IO result")
    return loaded, _stats(samples)


def benchmark_path(action: Callable[[], tuple[dict[str, Any], dict[str, float]]]) -> dict[str, Any]:
    for _ in range(WARMUP_RUNS):
        action()
    records: list[dict[str, float]] = []
    outputs: list[dict[str, Any]] = []
    for _ in range(TIMED_RUNS):
        started = time.perf_counter()
        result, components = action()
        total_s = float(time.perf_counter() - started)
        record = {component: float(components.get(component, 0.0)) for component in COMPONENTS}
        record["downstream_total_s"] = total_s
        records.append(record)
        outputs.append(result)
    payloads = [_selection_payload(output) if "aggregate" in output else output for output in outputs]
    hashes = [_canonical_sha256(payload) for payload in payloads]
    return {
        "warmup_runs": WARMUP_RUNS,
        "timed_runs": TIMED_RUNS,
        "components": {
            component: _stats([record[component] for record in records])
            for component in COMPONENTS
        },
        "deterministic_within_run": len(set(hashes)) == 1,
        "payload_sha256": hashes[-1],
        "result": outputs[-1],
    }


def _expected_starts(inputs: dict[str, Any]) -> list[int]:
    return [int(segment["state_frame_start"]) for segment in inputs["round1"]["segments"]]


def _full_action(inputs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, float]]:
    started = time.perf_counter()
    metrics = compute_pose_metrics(
        inputs["pose"]["keypoints"],
        inputs["pose"]["timestamps"],
        run_name=f"{inputs['case_id']}_full",
    )
    metric_s = float(time.perf_counter() - started)
    return {"metrics": metrics}, {
        "metric_core_s": metric_s,
        "metric_downstream_s": metric_s,
        "artifact_s": 0.0,
    }


def _selected_action(
    inputs: dict[str, Any],
    *,
    expected_starts: list[int] | None,
) -> tuple[dict[str, Any], dict[str, float]]:
    selection_started = time.perf_counter()
    ranges, windows = select_evidence_ranges(
        states=inputs["state"]["states"],
        state_timestamps=inputs["state"]["timestamps"],
        quality_mask=inputs["state"]["quality_mask"],
        pose_timestamps=inputs["pose"]["timestamps"],
        pose_boxes=inputs["pose"]["boxes"],
        wam_timestamps=inputs["wam_timestamps"],
        wam_action_probability=inputs["wam_probability"],
        config=inputs["config"],
    )
    selection_s = float(time.perf_counter() - selection_started)
    starts = [window.start for window in windows]
    if len(ranges) != inputs["config"].segment_count:
        raise RuntimeError(f"{inputs['case_id']}: selector returned {len(ranges)} segments")
    if expected_starts is not None and starts != expected_starts:
        raise RuntimeError(f"{inputs['case_id']}: selection changed from {expected_starts} to {starts}")
    result, components = evaluate_selected_evidence(
        inputs["pose"], ranges, run_name=f"{inputs['case_id']}_selected"
    )
    components["selection_s"] = selection_s
    components["metric_downstream_s"] = float(
        components["pose_slice_s"] + components["metric_core_s"] + components["aggregation_s"]
    )
    return result, components


def benchmark_case(case_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    inputs, io_stats = benchmark_io(case_id)
    full = benchmark_path(lambda: _full_action(inputs))
    selected = benchmark_path(lambda: _selected_action(inputs, expected_starts=_expected_starts(inputs)))
    selected_result = selected["result"]
    full_metrics = full["result"]["metrics"]
    aggregate = selected_result["aggregate"]
    selected_metrics = {**aggregate["metrics"], "frame_count": aggregate["frame_count"]}
    error = normalized_error(selected_metrics, full_metrics)
    expected_error = ROUND2_SELECTED_ERRORS[case_id]
    round2_metrics = inputs["round2"]["selected"]["aggregate"]["metrics"]
    metric_differences = {
        field: abs(float(aggregate["metrics"][field]) - float(round2_metrics[field]))
        for field in METRIC_SCALES
    }
    full_s = full["components"]["downstream_total_s"]["median_s"]
    selected_s = selected["components"]["downstream_total_s"]["median_s"]
    quality_pass = bool(
        aggregate["valid"]
        and metrics_are_valid(selected_metrics)
        and abs(error - expected_error) <= QUALITY_ABS_TOLERANCE
        and max(metric_differences.values(), default=0.0) <= QUALITY_ABS_TOLERANCE
    )
    result = {
        "schema": "Key-Motion-Selection-Round3-case-v1",
        "case_id": case_id,
        "duration_s": inputs["duration_s"],
        "identity_risk": case_id == "test4",
        "selection_signature": inputs["round1"]["selection_signature"],
        "full_pose_frames": int(len(inputs["pose"]["keypoints"])),
        "selected_pose_frames": int(aggregate["frame_count"]),
        "frame_reduction_percent": float((1.0 - aggregate["frame_count"] / len(inputs["pose"]["keypoints"])) * 100.0),
        "foundation_s": inputs["foundation_s"],
        "io_s": io_stats,
        "full": full,
        "selected": selected,
        "quality_regression": {
            "round2_selected_error": expected_error,
            "round3_fast_path_error": error,
            "absolute_difference": abs(error - expected_error),
            "metric_absolute_differences": metric_differences,
            "valid": aggregate["valid"],
            "pass": quality_pass,
        },
        "runtime_comparison": {
            "full_downstream_median_s": full_s,
            "selected_combined_median_s": selected_s,
            "reduction_percent": float((1.0 - selected_s / full_s) * 100.0),
            "speedup": float(full_s / selected_s),
            "selected_strictly_faster": bool(selected_s < full_s),
            "full_estimated_end_to_end_s": float(inputs["foundation_s"] + full_s),
            "selected_estimated_end_to_end_s": float(inputs["foundation_s"] + selected_s),
            "artifact_s": 0.0,
        },
        "runtime_breakdown": {
            "full": {
                "foundation_s": inputs["foundation_s"],
                "selection_s": 0.0,
                "pose_slice_s": 0.0,
                "metric_core_s": full["components"]["metric_core_s"]["median_s"],
                "aggregation_s": 0.0,
                "artifact_s": 0.0,
                "io_s": io_stats["median_s"],
                "downstream_total_s": full_s,
                "estimated_end_to_end_s": float(inputs["foundation_s"] + full_s),
            },
            "selected": {
                "foundation_s": inputs["foundation_s"],
                "selection_s": selected["components"]["selection_s"]["median_s"],
                "pose_slice_s": selected["components"]["pose_slice_s"]["median_s"],
                "metric_core_s": selected["components"]["metric_core_s"]["median_s"],
                "aggregation_s": selected["components"]["aggregation_s"]["median_s"],
                "artifact_s": 0.0,
                "io_s": io_stats["median_s"],
                "downstream_total_s": selected_s,
                "estimated_end_to_end_s": float(inputs["foundation_s"] + selected_s),
            },
        },
        "paths": inputs["paths"],
    }
    return result, inputs


def prefix_inputs(inputs: dict[str, Any], duration_s: float, label: str) -> dict[str, Any]:
    state_mask = inputs["state"]["timestamps"] < duration_s - 1e-9
    pose_mask = inputs["pose"]["timestamps"] < duration_s - 1e-9
    wam_mask = inputs["wam_timestamps"] < duration_s - 1e-9
    prefix = {
        **inputs,
        "case_id": label,
        "duration_s": duration_s,
        "state": {field: values[state_mask] for field, values in inputs["state"].items()},
        "wam_timestamps": inputs["wam_timestamps"][wam_mask],
        "wam_probability": inputs["wam_probability"][wam_mask],
        "pose": {field: values[pose_mask] for field, values in inputs["pose"].items()},
    }
    return prefix


def benchmark_scaling(loaded: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    definitions = (
        ("~5s", "test5", 5.0, True),
        ("~15s", "test1", loaded["test1"]["duration_s"], False),
        ("~30s", "test3", loaded["test3"]["duration_s"], False),
    )
    results = []
    for label, source_case, duration_s, truncate in definitions:
        inputs = prefix_inputs(loaded[source_case], duration_s, f"{label}_{source_case}") if truncate else loaded[source_case]
        expected = None if truncate else _expected_starts(inputs)
        full = benchmark_path(lambda inputs=inputs: _full_action(inputs))
        selected = benchmark_path(lambda inputs=inputs, expected=expected: _selected_action(inputs, expected_starts=expected))
        aggregate = selected["result"]["aggregate"]
        full_s = full["components"]["downstream_total_s"]["median_s"]
        selected_s = selected["components"]["downstream_total_s"]["median_s"]
        results.append({
            "label": label,
            "source_case": source_case,
            "duration_s": float(duration_s),
            "full_pose_frames": int(len(inputs["pose"]["keypoints"])),
            "selected_pose_frames": int(aggregate["frame_count"]),
            "frame_reduction_percent": float((1.0 - aggregate["frame_count"] / len(inputs["pose"]["keypoints"])) * 100.0),
            "ranges": selected["result"]["ranges"],
            "full": full,
            "selected": selected,
            "runtime_comparison": {
                "full_downstream_median_s": full_s,
                "selection_median_s": selected["components"]["selection_s"]["median_s"],
                "selected_metric_downstream_median_s": selected["components"]["metric_downstream_s"]["median_s"],
                "selected_combined_median_s": selected_s,
                "reduction_percent": float((1.0 - selected_s / full_s) * 100.0),
                "speedup": float(full_s / selected_s),
            },
        })
    return results


def run_complete(execution: int) -> dict[str, Any]:
    case_results: list[dict[str, Any]] = []
    loaded: dict[str, dict[str, Any]] = {}
    for case_id in CASE_IDS:
        result, inputs = benchmark_case(case_id)
        case_results.append(result)
        loaded[case_id] = inputs
    scaling = benchmark_scaling(loaded)
    return {
        "schema": "Key-Motion-Selection-Round3-execution-v1",
        "execution": execution,
        "warmup_runs_per_path": WARMUP_RUNS,
        "timed_runs_per_path": TIMED_RUNS,
        "cases": case_results,
        "scaling": scaling,
    }


def _merge_component_stats(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    return _stats([*left["samples_s"], *right["samples_s"]])


def merge_executions(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    merged_cases = []
    for first_case, second_case in zip(first["cases"], second["cases"]):
        if first_case["case_id"] != second_case["case_id"]:
            raise ValueError("execution case ordering changed")
        merged = {key: value for key, value in first_case.items() if key not in {"io_s", "full", "selected", "runtime_comparison"}}
        merged["io_s"] = _merge_component_stats(first_case["io_s"], second_case["io_s"])
        merged["full"] = {
            "components": {
                component: _merge_component_stats(
                    first_case["full"]["components"][component], second_case["full"]["components"][component]
                )
                for component in COMPONENTS
            },
            "result": first_case["full"]["result"],
        }
        merged["selected"] = {
            "components": {
                component: _merge_component_stats(
                    first_case["selected"]["components"][component], second_case["selected"]["components"][component]
                )
                for component in COMPONENTS
            },
            "result": first_case["selected"]["result"],
        }
        full_s = merged["full"]["components"]["downstream_total_s"]["median_s"]
        selected_s = merged["selected"]["components"]["downstream_total_s"]["median_s"]
        merged["runtime_comparison"] = {
            "full_downstream_median_s": full_s,
            "selected_combined_median_s": selected_s,
            "reduction_percent": float((1.0 - selected_s / full_s) * 100.0),
            "speedup": float(full_s / selected_s),
            "selected_strictly_faster": bool(selected_s < full_s),
            "full_estimated_end_to_end_s": float(merged["foundation_s"] + full_s),
            "selected_estimated_end_to_end_s": float(merged["foundation_s"] + selected_s),
            "artifact_s": 0.0,
        }
        merged["runtime_breakdown"] = {
            "full": {
                "foundation_s": merged["foundation_s"],
                "selection_s": 0.0,
                "pose_slice_s": 0.0,
                "metric_core_s": merged["full"]["components"]["metric_core_s"]["median_s"],
                "aggregation_s": 0.0,
                "artifact_s": 0.0,
                "io_s": merged["io_s"]["median_s"],
                "downstream_total_s": full_s,
                "estimated_end_to_end_s": float(merged["foundation_s"] + full_s),
            },
            "selected": {
                "foundation_s": merged["foundation_s"],
                "selection_s": merged["selected"]["components"]["selection_s"]["median_s"],
                "pose_slice_s": merged["selected"]["components"]["pose_slice_s"]["median_s"],
                "metric_core_s": merged["selected"]["components"]["metric_core_s"]["median_s"],
                "aggregation_s": merged["selected"]["components"]["aggregation_s"]["median_s"],
                "artifact_s": 0.0,
                "io_s": merged["io_s"]["median_s"],
                "downstream_total_s": selected_s,
                "estimated_end_to_end_s": float(merged["foundation_s"] + selected_s),
            },
        }
        merged_cases.append(merged)

    merged_scaling = []
    for first_item, second_item in zip(first["scaling"], second["scaling"]):
        merged = {key: value for key, value in first_item.items() if key not in {"full", "selected", "runtime_comparison"}}
        merged["full"] = {"components": {
            component: _merge_component_stats(first_item["full"]["components"][component], second_item["full"]["components"][component])
            for component in COMPONENTS
        }}
        merged["selected"] = {"components": {
            component: _merge_component_stats(first_item["selected"]["components"][component], second_item["selected"]["components"][component])
            for component in COMPONENTS
        }}
        full_s = merged["full"]["components"]["downstream_total_s"]["median_s"]
        selected_s = merged["selected"]["components"]["downstream_total_s"]["median_s"]
        merged["runtime_comparison"] = {
            "full_downstream_median_s": full_s,
            "selection_median_s": merged["selected"]["components"]["selection_s"]["median_s"],
            "selected_metric_downstream_median_s": merged["selected"]["components"]["metric_downstream_s"]["median_s"],
            "selected_combined_median_s": selected_s,
            "reduction_percent": float((1.0 - selected_s / full_s) * 100.0),
            "speedup": float(full_s / selected_s),
        }
        merged_scaling.append(merged)
    return {"cases": merged_cases, "scaling": merged_scaling, "headline_sample_count_per_path": 6}


def reproducibility(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    cases = []
    for left, right in zip(first["cases"], second["cases"]):
        exact_payload = {
            "selection_signature": left["selection_signature"],
            "full": left["full"]["result"],
            "selected": _selection_payload(left["selected"]["result"]),
            "quality": left["quality_regression"],
        }
        other_payload = {
            "selection_signature": right["selection_signature"],
            "full": right["full"]["result"],
            "selected": _selection_payload(right["selected"]["result"]),
            "quality": right["quality_regression"],
        }
        ratios = {}
        magnitude_ok = True
        for path in ("full", "selected"):
            a = left[path]["components"]["downstream_total_s"]["median_s"]
            b = right[path]["components"]["downstream_total_s"]["median_s"]
            ratio = float(b / max(a, 1e-12))
            ratios[path] = ratio
            magnitude_ok = magnitude_ok and 0.1 <= ratio <= 10.0
        exact = exact_payload == other_payload
        cases.append({"case_id": left["case_id"], "exact_ranges_and_metrics": exact, "runtime_ratios": ratios, "runtime_magnitude_ok": magnitude_ok, "pass": exact and magnitude_ok})
    scaling_exact = all(
        left["ranges"] == right["ranges"]
        and left["selected"]["result"]["aggregate"] == right["selected"]["result"]["aggregate"]
        for left, right in zip(first["scaling"], second["scaling"])
    )
    return {
        "cases": cases,
        "matched_case_count": sum(item["pass"] for item in cases),
        "scaling_ranges_and_metrics_exact": scaling_exact,
        "pass": all(item["pass"] for item in cases) and scaling_exact,
    }


def aggregate_decision(official: dict[str, Any], replay: dict[str, Any]) -> dict[str, Any]:
    cases = official["cases"]
    full_mean = float(np.mean([item["runtime_comparison"]["full_downstream_median_s"] for item in cases]))
    selection_mean = float(np.mean([item["selected"]["components"]["selection_s"]["median_s"] for item in cases]))
    metric_mean = float(np.mean([item["selected"]["components"]["metric_downstream_s"]["median_s"] for item in cases]))
    combined_mean = float(np.mean([item["runtime_comparison"]["selected_combined_median_s"] for item in cases]))
    quality_mean = float(np.mean([item["quality_regression"]["round3_fast_path_error"] for item in cases]))
    quality_pass = bool(
        all(item["quality_regression"]["pass"] for item in cases)
        and abs(quality_mean - ROUND2_MEAN_ERROR) <= QUALITY_ABS_TOLERANCE
    )
    absolute_speed_pass = all(item["runtime_comparison"]["selected_strictly_faster"] for item in cases)
    aggregate_speedup = float(full_mean / combined_mean)
    aggregate_reduction = float((1.0 - combined_mean / full_mean) * 100.0)
    aggregate_speed_pass = combined_mean <= 0.5 * full_mean and aggregate_speedup >= 2.0
    passed = quality_pass and absolute_speed_pass and aggregate_speed_pass and replay["pass"]
    return {
        "quality_mean_error": quality_mean,
        "round2_quality_mean_error": ROUND2_MEAN_ERROR,
        "quality_mean_absolute_difference": abs(quality_mean - ROUND2_MEAN_ERROR),
        "quality_pass": quality_pass,
        "mean_full_downstream_s": full_mean,
        "mean_selection_s": selection_mean,
        "mean_selected_metric_downstream_s": metric_mean,
        "mean_selected_combined_s": combined_mean,
        "mean_reduction_percent": aggregate_reduction,
        "aggregate_speedup": aggregate_speedup,
        "all_cases_selected_strictly_faster": absolute_speed_pass,
        "aggregate_at_least_50_percent_faster": aggregate_speed_pass,
        "reproducibility_pass": replay["pass"],
        "pass": passed,
        "status": "PASS" if passed else "FAIL",
    }


def _seconds(value: float) -> str:
    return f"{value:.6f}"


def write_report(path: Path, official: dict[str, Any], decision: dict[str, Any], replay: dict[str, Any]) -> None:
    lines = [
        "# Key Motion Selection Round3 — End-to-End Runtime Integration",
        "",
        f"KEY MOTION SELECTION ROUND3: {decision['status']}",
        "",
        "## Architecture Before / After",
        "",
        "Round2 ran each selected window as an independent full CASI research job. Every job finalized JSON/compatibility JSON, CSV/compatibility CSV, and PNG/compatibility PNG, so fixed artifact overhead was paid three times.",
        "",
        "Round3 adds `CASIEvaluator.compute_metrics()` and a production batch path: frozen selection -> PoseSequence slices -> unchanged per-window CASI numeric core -> one frame-weighted aggregation -> one structured result. The existing `finalize()` research path still emits all prior artifacts.",
        "",
        "Official timing disables artifacts; `artifact_s = 0`. Foundation is not rerun. Both branches share the saved historical Foundation runtime and the exact same saved PoseSequence.",
        "",
        "## Quality Regression",
        "",
        "| Video | Round2 Selected Error | Round3 Fast-path Error | Difference | Status |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for item in official["cases"]:
        quality = item["quality_regression"]
        lines.append(
            f"| {item['case_id']} | {quality['round2_selected_error']:.15f} | {quality['round3_fast_path_error']:.15f} | "
            f"{quality['absolute_difference']:.3e} | {'PASS' if quality['pass'] else 'FAIL'} |"
        )
    lines += [
        "",
        f"Aggregate error: Round2 `{ROUND2_MEAN_ERROR:.15f}`, Round3 `{decision['quality_mean_error']:.15f}`, difference `{decision['quality_mean_absolute_difference']:.3e}`.",
        "",
        "## Runtime",
        "",
        "Headline values are medians of six samples pooled from two complete executions; each execution contains one warm-up and three timed runs per path.",
        "",
        "| Video | Duration | Full frames | Selected frames | Selection | Full downstream | Selected metric downstream | Selected combined | Reduction | Speedup | Status |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for item in official["cases"]:
        comparison = item["runtime_comparison"]
        selection_s = item["selected"]["components"]["selection_s"]["median_s"]
        metric_s = item["selected"]["components"]["metric_downstream_s"]["median_s"]
        lines.append(
            f"| {item['case_id']} | {item['duration_s']:.2f}s | {item['full_pose_frames']} | {item['selected_pose_frames']} | "
            f"{selection_s:.6f}s | {comparison['full_downstream_median_s']:.6f}s | {metric_s:.6f}s | "
            f"{comparison['selected_combined_median_s']:.6f}s | {comparison['reduction_percent']:.1f}% | "
            f"{comparison['speedup']:.2f}x | {'PASS' if comparison['selected_strictly_faster'] else 'FAIL'} |"
        )
    lines += [
        "",
        "## Aggregate",
        "",
        f"- Mean Full downstream: {_seconds(decision['mean_full_downstream_s'])} s",
        f"- Mean Selection: {_seconds(decision['mean_selection_s'])} s",
        f"- Mean Selected metric downstream: {_seconds(decision['mean_selected_metric_downstream_s'])} s",
        f"- Mean Selected combined: {_seconds(decision['mean_selected_combined_s'])} s",
        f"- Mean reduction: {decision['mean_reduction_percent']:.1f}%",
        f"- Aggregate speedup: {decision['aggregate_speedup']:.2f}x",
        f"- Every formal case strictly faster: {'YES' if decision['all_cases_selected_strictly_faster'] else 'NO'}",
        "",
        "## Scaling",
        "",
        "| Input | Source | Duration | Full frames | Selected frames | Frame reduction | Full downstream | Selection | Selected downstream | Combined | Speedup |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in official["scaling"]:
        runtime = item["runtime_comparison"]
        lines.append(
            f"| {item['label']} | {item['source_case']} | {item['duration_s']:.2f}s | {item['full_pose_frames']} | {item['selected_pose_frames']} | "
            f"{item['frame_reduction_percent']:.1f}% | {runtime['full_downstream_median_s']:.6f}s | {runtime['selection_median_s']:.6f}s | "
            f"{runtime['selected_metric_downstream_median_s']:.6f}s | {runtime['selected_combined_median_s']:.6f}s | {runtime['speedup']:.2f}x |"
        )
    test1 = next(item for item in official["cases"] if item["case_id"] == "test1")
    test1_selected = test1["selected"]["components"]
    core_only_reduction = (1.0 - decision["mean_selected_metric_downstream_s"] / decision["mean_full_downstream_s"]) * 100.0
    selector_over_full = decision["mean_selection_s"] / decision["mean_full_downstream_s"]
    break_even_selection = decision["mean_full_downstream_s"] - decision["mean_selected_metric_downstream_s"]
    target_selection = 0.5 * decision["mean_full_downstream_s"] - decision["mean_selected_metric_downstream_s"]
    lines += [
        "",
        "## Bottleneck",
        "",
        f"Artifact-free Selected metric computation alone is {core_only_reduction:.1f}% faster than Full. However, the frozen selector costs {selector_over_full:.2f}x the entire Full CASI metric path, so selection dominates the combined path and grows with input length.",
        "",
        f"At the observed mean, selection must fall below {break_even_selection:.6f} s merely to break even and below {max(target_selection, 0.0):.6f} s to satisfy the 2x target. These are diagnostic budgets, not post-hoc selector changes.",
        "",
        "## Runtime Breakdown and 15-second Target",
        "",
        "For test1 (~15 s), the selected production metric path breakdown is:",
        "",
        f"- Foundation: {test1['foundation_s']:.6f} s (saved historical actual; shared; not rerun)",
        f"- Selection: {test1_selected['selection_s']['median_s']:.6f} s",
        f"- Pose slice: {test1_selected['pose_slice_s']['median_s']:.6f} s",
        f"- Metric core: {test1_selected['metric_core_s']['median_s']:.6f} s",
        f"- Aggregation: {test1_selected['aggregation_s']['median_s']:.6f} s",
        "- Artifact: 0.000000 s (production metric mode)",
        f"- Saved-input IO: {test1['io_s']['median_s']:.6f} s (measured separately; excluded from the live in-memory modeled formula)",
        f"- Selected combined downstream: {test1['runtime_comparison']['selected_combined_median_s']:.6f} s",
        f"- Modeled live Foundation + Selected downstream: {test1['runtime_comparison']['selected_estimated_end_to_end_s']:.6f} s",
        "",
        "15 s <= 30 s status: **NOT FULLY MEASURABLE IN ROUND3**. Round3 covers the Foundation + production metric formula only; SkiState/WAM production generation, final product rendering, service/network overhead, and later product stages are unmeasured. Moreover, the saved historical Foundation runtime alone exceeds 30 seconds, so current evidence does not yet establish the target.",
        "",
        "## Reproducibility",
        "",
        f"Two complete executions: {'PASS' if replay['pass'] else 'FAIL'}; exact ranges/metrics in {replay['matched_case_count']}/5 cases; scaling exact: {replay['scaling_ranges_and_metrics_exact']}.",
        "",
        "## Known Cases",
        "",
        "- test2 remains the frozen Round2 selection-quality negative case. Round3 does not tune or reinterpret it.",
        "- test4 remains `UPSTREAM_IDENTITY_RISK`; no subject repair, manual reselection, or Foundation change was made.",
        "",
        "## Final Answers",
        "",
        f"1. Did the 81.2% core-compute saving become wall-clock speedup? **{'YES' if decision['all_cases_selected_strictly_faster'] else 'NO'}**",
        f"2. Is Selected combined downstream at least 50% faster than Full? **{'YES' if decision['aggregate_at_least_50_percent_faster'] else 'NO'}**",
        f"3. Is Round2 quality preserved? **{'YES' if decision['quality_pass'] else 'NO'}**",
        f"4. Should this production metric path enter the formal pipeline? **{'YES' if decision['pass'] else 'NO'}**",
        "5. 15 s video <= 30 s: **NOT FULLY MEASURABLE IN ROUND3**",
        "",
        f"KEY MOTION SELECTION ROUND3: {decision['status']}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=AI4SNOW_ROOT / "output" / "motion_selection_round3")
    args = parser.parse_args()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    first = run_complete(1)
    write_json(output_root / "run1.json", first)
    second = run_complete(2)
    write_json(output_root / "run2.json", second)
    replay = reproducibility(first, second)
    official = merge_executions(first, second)
    decision = aggregate_decision(official, replay)

    for case in official["cases"]:
        write_json(output_root / case["case_id"] / "result.json", case)
    write_json(output_root / "scaling" / "results.json", official["scaling"])
    write_json(output_root / "aggregate_metrics.json", {"decision": decision, "official": official})
    write_json(output_root / "reproducibility.json", replay)
    write_json(output_root / "protocol.json", {
        "quality_abs_tolerance": QUALITY_ABS_TOLERANCE,
        "warmup_runs": WARMUP_RUNS,
        "timed_runs_per_execution": TIMED_RUNS,
        "complete_executions": 2,
        "headline_samples_per_path": 6,
        "round2_selected_errors": ROUND2_SELECTED_ERRORS,
        "round2_mean_error": ROUND2_MEAN_ERROR,
        "artifact_enabled": False,
    })
    write_report(output_root / "MOTION_SELECTION_ROUND3_REPORT.md", official, decision, replay)
    print(json.dumps(_json_ready(decision), ensure_ascii=False, indent=2))
    return 0 if decision["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
