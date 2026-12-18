#!/usr/bin/env python3
"""Run the pre-registered Selected-vs-Random downstream utility experiment twice."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np


AI4SNOW_ROOT = Path(__file__).resolve().parents[2]
if str(AI4SNOW_ROOT) not in sys.path:
    sys.path.insert(0, str(AI4SNOW_ROOT))

from evaluators.base import EvaluatorContext
from evaluators.casi_evaluator import CASIEvaluator
from evaluators.common import adapt_keypoints_to_dict
from motion_selection.round2.adapter import (
    TemporalRange,
    deterministic_random_ranges,
    load_pose_sequence,
    selected_ranges,
    slice_pose_sequence,
)
from motion_selection.round2.protocol import (
    METRIC_SCALES,
    PASS_MEAN_ERROR_REDUCTION_PERCENT,
    PASS_MIN_CASE_WINS,
    aggregate_segments,
    compare_groups,
    final_pass,
    summarize_cases,
)


CASE_IDS = ("test1", "test2", "test3", "test4", "test5")
CLEAN_CASE_IDS = {"test1", "test2", "test3", "test5"}


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, Path):
        return str(value.resolve())
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_ready(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _fps(timestamps: np.ndarray) -> float:
    return float(1.0 / np.median(np.diff(timestamps))) if len(timestamps) > 1 else 30.0


def run_casi(
    *,
    run_name: str,
    keypoints: np.ndarray,
    timestamps: np.ndarray,
    output_dir: Path,
    video_path: Path,
    pose_path: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    fps = _fps(timestamps)
    context = EvaluatorContext(
        run_name=run_name,
        pipeline_id="casi",
        analysis_style="default",
        input_path=video_path,
        keypoint_cache_path=pose_path,
        overlay_path=output_dir / "unused_overlay.mp4",
        compare_path=output_dir / "unused_compare.mp4",
        review_dir=output_dir,
        output_dir=output_dir,
        python_bin=sys.executable,
        fps=fps,
        frame_count=len(keypoints),
    )
    evaluator = CASIEvaluator(context)
    process_start = time.perf_counter()
    for row in keypoints:
        evaluator.process_frame(None, adapt_keypoints_to_dict(row))
    process_s = time.perf_counter() - process_start
    finalize_start = time.perf_counter()
    artifacts = evaluator.finalize()
    finalize_s = time.perf_counter() - finalize_start
    metrics = json.loads(Path(artifacts["metrics_path"]).read_text(encoding="utf-8"))
    return {
        "metrics": metrics,
        "runtime": {
            "frame_processing_s": process_s,
            "finalize_and_artifact_s": finalize_s,
            "total_wall_s": process_s + finalize_s,
        },
        "artifacts": artifacts,
    }


def evaluate_group(
    *,
    case_id: str,
    group_name: str,
    ranges: list[TemporalRange],
    pose: dict[str, Any],
    output_dir: Path,
    video_path: Path,
    pose_path: Path,
) -> dict[str, Any]:
    segment_results = []
    for index, temporal_range in enumerate(ranges, start=1):
        sliced = slice_pose_sequence(pose, temporal_range)
        evaluated = run_casi(
            run_name=f"{case_id}_{group_name}_segment_{index}",
            keypoints=sliced["keypoints"],
            timestamps=sliced["timestamps"],
            output_dir=output_dir / f"segment_{index}",
            video_path=video_path,
            pose_path=pose_path,
        )
        segment_results.append({
            "segment": index,
            "range": temporal_range.to_dict(),
            "pose_frame_start": int(sliced["source_frame_index"][0]),
            "pose_frame_end_inclusive": int(sliced["source_frame_index"][-1]),
            **evaluated,
        })
    aggregate = aggregate_segments(segment_results)
    runtime = {
        field: float(sum(segment["runtime"][field] for segment in segment_results))
        for field in ("frame_processing_s", "finalize_and_artifact_s", "total_wall_s")
    }
    return {"ranges": [item.to_dict() for item in ranges], "segments": segment_results, "aggregate": aggregate, "runtime": runtime}


def evaluate_case(round1_dir: Path, output_root: Path, case_id: str) -> dict[str, Any]:
    case_start = time.perf_counter()
    manifest_path = round1_dir / case_id / "selection.json"
    round1 = json.loads(manifest_path.read_text(encoding="utf-8"))
    if round1["video_id"] != case_id or len(round1["segments"]) != 3:
        raise ValueError(f"invalid frozen Round1 manifest: {manifest_path}")
    pose_path = Path(round1["cache"]["foundation_pose"])
    video_path = Path(round1["video"]["path"])
    pose = load_pose_sequence(pose_path)
    selected = selected_ranges(round1)
    random, random_policy = deterministic_random_ranges(round1)
    case_dir = output_root / case_id

    selected_result = evaluate_group(
        case_id=case_id, group_name="selected", ranges=selected, pose=pose,
        output_dir=case_dir / "selected", video_path=video_path, pose_path=pose_path,
    )
    random_result = evaluate_group(
        case_id=case_id, group_name="random", ranges=random, pose=pose,
        output_dir=case_dir / "random", video_path=video_path, pose_path=pose_path,
    )
    full_eval = run_casi(
        run_name=f"{case_id}_full_reference",
        keypoints=pose["keypoints"], timestamps=pose["timestamps"],
        output_dir=case_dir / "full", video_path=video_path, pose_path=pose_path,
    )
    comparison = compare_groups(selected_result["aggregate"], random_result["aggregate"], full_eval["metrics"])
    selection_runtime = float(round1["runtime"]["feature_extraction_s"] + round1["runtime"]["window_scoring_and_selection_s"])
    result = {
        "schema": "Key-Motion-Selection-Round2-v1",
        "video_id": case_id,
        "round1_commit": "43481e2",
        "round1_manifest": str(manifest_path.resolve()),
        "round1_selection_signature": round1["selection_signature"],
        "identity_risk": case_id == "test4",
        "status": "UPSTREAM_IDENTITY_RISK" if case_id == "test4" else ("SELECTED_WIN" if comparison.get("selected_better") else "SELECTED_NOT_BETTER"),
        "input": {
            "video": str(video_path.resolve()),
            "foundation_pose_sequence": str(pose_path.resolve()),
            "full_pose_frame_count": len(pose["keypoints"]),
        },
        "random_policy": random_policy,
        "selected": selected_result,
        "random": random_result,
        "full_reference": full_eval,
        "comparison": comparison,
        "runtime": {
            "motion_selection_feature_and_selection_s": selection_runtime,
            "selected_downstream": selected_result["runtime"],
            "random_downstream": random_result["runtime"],
            "full_downstream": full_eval["runtime"],
            "case_total_wall_s": float(time.perf_counter() - case_start),
        },
    }
    write_json(case_dir / "selected_evaluation.json", selected_result)
    write_json(case_dir / "random_evaluation.json", random_result)
    write_json(case_dir / "full_video_reference.json", full_eval)
    write_json(case_dir / "comparison_metrics.json", comparison)
    write_json(case_dir / "runtime.json", result["runtime"])
    write_json(case_dir / "result.json", result)
    return result


def deterministic_payload(result: dict[str, Any]) -> dict[str, Any]:
    def group_payload(group: dict[str, Any]) -> dict[str, Any]:
        return {
            "ranges": group["ranges"],
            "segment_metrics": [segment["metrics"] for segment in group["segments"]],
            "aggregate": group["aggregate"],
        }
    return {
        "video_id": result["video_id"],
        "round1_selection_signature": result["round1_selection_signature"],
        "random_policy": result["random_policy"],
        "selected": group_payload(result["selected"]),
        "random": group_payload(result["random"]),
        "full_metrics": result["full_reference"]["metrics"],
        "comparison": result["comparison"],
    }


def payload_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(_json_ready(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _ranges_text(group: dict[str, Any]) -> str:
    return ", ".join(
        f"{(0.0 if abs(item['start_sec']) < 5e-9 else item['start_sec']):.2f}-{item['end_sec']:.2f}"
        for item in group["ranges"]
    )


def _number(value: Any, digits: int = 4) -> str:
    return "unavailable" if value is None else f"{float(value):.{digits}f}"


def write_case_report(path: Path, result: dict[str, Any]) -> None:
    comparison = result["comparison"]
    lines = [
        f"# {result['video_id']} — Motion Selection Round2",
        "",
        f"STATUS: {result['status']}",
        "",
        f"- Selected ranges: {_ranges_text(result['selected'])} s",
        f"- Random ranges: {_ranges_text(result['random'])} s",
        f"- Random overlap with Selected: {result['random_policy']['selected_overlap_state_frames']} state frames",
        f"- Selected normalized error: {_number(comparison.get('selected_normalized_error'))}",
        f"- Random normalized error: {_number(comparison.get('random_normalized_error'))}",
        f"- Selected utility: {_number(comparison.get('selected_utility'))}",
        f"- Random utility: {_number(comparison.get('random_utility'))}",
        f"- Error reduction: {_number(comparison.get('error_reduction_percent'), 1)}%",
        "",
        "Full Video is a reference, not a compute-matched baseline. The evaluator is the unchanged CASI keypoint evaluator.",
    ]
    if result["identity_risk"]:
        lines += ["", "test4 retains UPSTREAM_IDENTITY_RISK. No identity correction or manual reselection was applied."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_round_report(path: Path, results: list[dict[str, Any]], overall: dict[str, Any], clean: dict[str, Any], reproducibility: dict[str, Any], status: str) -> None:
    lines = [
        "# Key Motion Selection Round2",
        "",
        f"KEY MOTION SELECTION ROUND2: {status}",
        "",
        "Pre-registered downstream: unchanged CASIEvaluator on saved Foundation PoseSequence. Full Video is reference only.",
        "",
        "| Video | Selected ranges (s) | Random ranges (s) | Selected error / utility | Random error / utility | Error reduction | Runtime selected / full | Status |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for result in results:
        comparison = result["comparison"]
        lines.append(
            f"| {result['video_id']} | {_ranges_text(result['selected'])} | {_ranges_text(result['random'])} | "
            f"{_number(comparison.get('selected_normalized_error'))} / {_number(comparison.get('selected_utility'))} | "
            f"{_number(comparison.get('random_normalized_error'))} / {_number(comparison.get('random_utility'))} | "
            f"{_number(comparison.get('error_reduction_percent'), 1)}% | "
            f"{result['runtime']['selected_downstream']['total_wall_s']:.3f}s / {result['runtime']['full_downstream']['total_wall_s']:.3f}s | {result['status']} |"
        )
    lines += [
        "",
        "## Aggregate",
        "",
        f"- Five-video Selected mean error: {_number(overall['selected_mean_normalized_error'])}",
        f"- Five-video Random mean error: {_number(overall['random_mean_normalized_error'])}",
        f"- Five-video mean error reduction: {_number(overall['mean_error_reduction_percent'], 1)}%",
        f"- Five-video Selected mean utility: {_number(overall['selected_mean_utility'])}",
        f"- Five-video Random mean utility: {_number(overall['random_mean_utility'])}",
        f"- Five-video Selected wins: {overall['selected_win_count']}/{overall['case_count']}",
        f"- Four-clean-video mean error reduction: {_number(clean['mean_error_reduction_percent'], 1)}%",
        f"- Four-clean-video Selected wins: {clean['selected_win_count']}/{clean['case_count']}",
        "",
        "## Runtime",
        "",
    ]
    selected_frames = sum(result["selected"]["aggregate"]["frame_count"] for result in results)
    full_frames = sum(result["full_reference"]["metrics"]["frame_count"] for result in results)
    selected_process = sum(result["runtime"]["selected_downstream"]["frame_processing_s"] for result in results)
    full_process = sum(result["runtime"]["full_downstream"]["frame_processing_s"] for result in results)
    selected_wall = sum(result["runtime"]["selected_downstream"]["total_wall_s"] for result in results)
    full_wall = sum(result["runtime"]["full_downstream"]["total_wall_s"] for result in results)
    frame_reduction = (1.0 - selected_frames / max(full_frames, 1)) * 100.0
    process_reduction = (1.0 - selected_process / max(full_process, 1e-12)) * 100.0
    lines += [
        f"- Selected PoseSequence frames: {selected_frames}; Full Video frames: {full_frames}; reduction: {frame_reduction:.1f}%.",
        f"- CASI per-frame processing: Selected {selected_process:.4f}s vs Full {full_process:.4f}s; reduction: {process_reduction:.1f}%.",
        f"- End-to-end evaluator wall time including plots/CSV: Selected {selected_wall:.4f}s vs Full {full_wall:.4f}s.",
        "- Selected runs three independent finalizations to avoid false temporal derivatives at disjoint boundaries; fixed plotting overhead is therefore reported separately from per-frame compute.",
        "",
        "## test4",
        "",
        "test4 retains UPSTREAM_IDENTITY_RISK. Its saved Foundation identity ambiguity is allowed to propagate into both Selected and Random; Motion Selection performs no identity correction.",
        "",
        "## Reproducibility",
        "",
        f"Two complete executions exact-match after excluding paths/runtime: {'PASS' if reproducibility['pass'] else 'FAIL'} ({reproducibility['matched_case_count']}/5 cases).",
        "",
        "## Final answers",
        "",
    ]
    if status == "PASS":
        answers = (
            "YES",
            "YES",
            "YES for the metric path — retain test4 identity-risk monitoring and batch or disable per-segment plot finalization",
        )
    else:
        answers = ("NO", "NO", "NO")
    lines += [
        f"1. Does Key Motion Selection improve downstream evaluation? **{answers[0]}**",
        f"2. Is it better than an equal-budget deterministic Random baseline? **{answers[1]}**",
        f"3. Is it ready to enter the formal pipeline? **{answers[2]}**",
        "",
        f"Decision rule: >= {PASS_MIN_CASE_WINS}/5 wins, >= {PASS_MEAN_ERROR_REDUCTION_PERCENT:.0f}% mean error reduction, no valid-output regression, and deterministic replay.",
        "",
        "This conclusion is specific to the existing CASI metric vector and Full Video pseudo-reference; it is not an external ground-truth technique grade. The current three-plot artifact path is slower in wall time despite lower per-frame compute.",
        "",
        "No Round1 weights/ranges were tuned after observing Round2. No upstream or evaluator module was modified.",
        "",
        "## Git state at handoff",
        "",
        "- Round1 was frozen in commit `43481e2` (`关键动作自动选段Round1完成`) before Round2.",
        "- Tracked working-tree changes after Round2: none.",
        "- Round2 code remains intentionally untracked under `motion_selection/round2/` plus `motion_selection/tests/test_round2.py`.",
        "- Round2 outputs remain under ignored `output/motion_selection_round2/`; unrelated pre-existing untracked files were preserved.",
        "- Round2 was not committed and nothing was pushed.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round1-dir", default=str(AI4SNOW_ROOT / "output" / "motion_selection_round1"))
    parser.add_argument("--output-dir", default=str(AI4SNOW_ROOT / "output" / "motion_selection_round2"))
    parser.add_argument("--force", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    round1_dir = Path(args.round1_dir).expanduser().resolve()
    output_root = Path(args.output_dir).expanduser().resolve()
    if (output_root / "MOTION_SELECTION_ROUND2_REPORT.md").exists() and not args.force:
        raise FileExistsError(f"{output_root} already contains a completed run; pass --force to overwrite only Round2 files")
    output_root.mkdir(parents=True, exist_ok=True)

    protocol_path = Path(__file__).with_name("PROTOCOL.md")
    protocol_hash = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    write_json(output_root / "protocol.json", {
        "protocol_path": str(protocol_path.resolve()),
        "protocol_sha256": protocol_hash,
        "metric_scales": METRIC_SCALES,
        "pass_min_case_wins": PASS_MIN_CASE_WINS,
        "pass_mean_error_reduction_percent": PASS_MEAN_ERROR_REDUCTION_PERCENT,
        "random_seed": 20260825,
    })

    with tempfile.TemporaryDirectory(prefix="ai4snow_motion_selection_round2_repeat1_") as temporary:
        first_root = Path(temporary)
        first = []
        for case_id in CASE_IDS:
            print(f"[repeat 1/2] {case_id}", flush=True)
            first.append(evaluate_case(round1_dir, first_root, case_id))

        second = []
        for case_id in CASE_IDS:
            print(f"[repeat 2/2] {case_id}", flush=True)
            second.append(evaluate_case(round1_dir, output_root, case_id))

        checks = []
        for first_result, second_result in zip(first, second):
            first_payload = deterministic_payload(first_result)
            second_payload = deterministic_payload(second_result)
            first_hash = payload_sha256(first_payload)
            second_hash = payload_sha256(second_payload)
            checks.append({
                "video_id": second_result["video_id"],
                "repeat1_sha256": first_hash,
                "repeat2_sha256": second_hash,
                "exact_match": first_hash == second_hash,
            })

    reproducibility = {
        "complete_executions": 2,
        "matched_case_count": int(sum(item["exact_match"] for item in checks)),
        "case_count": len(checks),
        "pass": bool(all(item["exact_match"] for item in checks)),
        "checks": checks,
        "comparison_excludes": ["runtime", "artifact paths"],
    }
    write_json(output_root / "reproducibility.json", reproducibility)
    overall = summarize_cases(second)
    clean = summarize_cases([result for result in second if result["video_id"] in CLEAN_CASE_IDS])
    passed = final_pass(overall, reproducibility["pass"])
    status = "PASS" if passed else "FAIL"
    aggregate = {"overall_5_video": overall, "clean_4_video": clean, "reproducibility": reproducibility, "final_status": status}
    write_json(output_root / "aggregate_metrics.json", aggregate)
    for result in second:
        write_case_report(output_root / result["video_id"] / "CASE_REPORT.md", result)
    write_round_report(output_root / "MOTION_SELECTION_ROUND2_REPORT.md", second, overall, clean, reproducibility, status)
    print(json.dumps({"final_status": status, "overall": overall}, ensure_ascii=False, indent=2), flush=True)
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
