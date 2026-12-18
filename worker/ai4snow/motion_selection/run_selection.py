#!/usr/bin/env python3
"""Run Key Motion Selection Round1 on every supported input video."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from motion_selection.features import CandidateWindow, SelectionConfig, compute_candidates
    from motion_selection.selector import compare_selected_random, deterministic_random_baseline, select_segments, summarize_set, why_selected
    from motion_selection.visualize import (
        combine_labeled_segments,
        extract_annotated_segment,
        extract_raw_segment,
        inspect_video,
        plot_motion_timeline,
        selected_contact_sheet,
        selected_vs_random_video,
        video_contact_sheet,
    )
else:
    from .features import CandidateWindow, SelectionConfig, compute_candidates
    from .selector import compare_selected_random, deterministic_random_baseline, select_segments, summarize_set, why_selected
    from .visualize import (
        combine_labeled_segments,
        extract_annotated_segment,
        extract_raw_segment,
        inspect_video,
        plot_motion_timeline,
        selected_contact_sheet,
        selected_vs_random_video,
        video_contact_sheet,
    )


AI4SNOW_ROOT = Path(__file__).resolve().parents[1]
SUPPORTED_EXTENSIONS = {".mp4", ".mov", ".m4v"}
VISUAL_QA_BY_SIGNATURE: dict[str, dict[str, Any]] = {
    "test1|S:120,204,291|R:129,237,324": {
        "reviewed": True,
        "selection_visually_informative": "YES",
        "selected_better_than_random_visual": "PARTLY",
        "pose_glitch_selected": "NO",
        "note": "All three clips show continuous rider motion at low image scale: distinct low carve, rise/transition, and opposing deep turn. The random clips are usable but overlap similar phases, so the visual advantage is modest.",
    },
    "test2|S:192,618,672|R:252,540,615": {
        "reviewed": True,
        "selection_visually_informative": "YES",
        "selected_better_than_random_visual": "YES",
        "pose_glitch_selected": "NO",
        "note": "Selections capture three pronounced edge/lean transitions with clear posture change. Occasional non-GOOD pose labels do not create an obvious identity jump or dominant skeleton glitch.",
    },
    "test3|S:339,504,576|R:180,243,435": {
        "reviewed": True,
        "selection_visually_informative": "YES",
        "selected_better_than_random_visual": "YES",
        "pose_glitch_selected": "NO",
        "note": "Selections cover low-to-rise transitions and deep turns at substantially larger subject scale than much of the random evidence. Intermittent BAD/UNCERTAIN frames remain within the fixed quality gate and do not show a visible identity switch.",
    },
    "test4|S:249,336,453|R:45,150,321": {
        "reviewed": True,
        "selection_visually_informative": "PARTLY",
        "selected_better_than_random_visual": "PARTLY",
        "pose_glitch_selected": "NO",
        "note": "The tracked white rider is locally continuous and the clips contain clear motion transitions, but multiple foreground/background riders remain an upstream identity ambiguity. The frozen UPSTREAM_IDENTITY_RISK label is retained without manual subject repair.",
    },
    "test5|S:0,96,201|R:12,204,294": {
        "reviewed": True,
        "selection_visually_informative": "YES",
        "selected_better_than_random_visual": "PARTLY",
        "pose_glitch_selected": "NO",
        "note": "Selections show three continuous turn transitions with large body/board changes and stable subject identity. Two random windows happen to overlap similar phases, so the visual advantage is moderate rather than categorical.",
    },
}


def _resolve(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = AI4SNOW_ROOT / path
    return path.resolve()


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, Path):
        return str(value.resolve())
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(_json_ready(value), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def collect_videos(input_dir: Path) -> list[Path]:
    videos = sorted(
        (path.resolve() for path in input_dir.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS),
        key=lambda path: path.name.lower(),
    )
    if not videos:
        raise ValueError(f"no supported videos in {input_dir}")
    return videos


def load_case_caches(video_id: str) -> dict[str, Any]:
    started = time.perf_counter()
    demo_dir = AI4SNOW_ROOT / "output" / "wam_demo_full" / video_id
    result_path = demo_dir / "result.json"
    state_path = demo_dir / "ski_state_v0.npz"
    action_path = demo_dir / "inference_timeline.npz"
    if not result_path.is_file() or not state_path.is_file() or not action_path.is_file():
        raise FileNotFoundError(
            f"missing exact full-video cache for {video_id}; run the formal Full Input Ski-WAM demo first"
        )
    demo = json.loads(result_path.read_text(encoding="utf-8"))
    state = np.load(state_path, allow_pickle=False)
    action = np.load(action_path, allow_pickle=False)
    pose_path = Path(demo["foundation"]["pose_sequence_path"])
    pose = torch.load(pose_path, map_location="cpu", weights_only=False)
    probability = action["action_probabilities"][:, 0].astype(np.float32)
    required_state = {"states", "timestamps", "quality_mask", "source_frame_index"}
    if required_state - set(state.files):
        raise ValueError(f"SkiState cache missing fields: {required_state - set(state.files)}")
    if probability.ndim != 3 or probability.shape[1:] != (3, 16):
        raise ValueError(f"unexpected Action Prior shape: {probability.shape}")
    return {
        "demo": demo,
        "state": state,
        "action": action,
        "pose": pose,
        "state_path": state_path,
        "action_path": action_path,
        "pose_path": pose_path,
        "runtime_s": float(time.perf_counter() - started),
    }


def _video_metadata(video_path: Path) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open {video_path}")
    metadata = {
        "fps": float(capture.get(cv2.CAP_PROP_FPS)),
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "reported_frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    capture.release()
    return metadata


def _segment_manifest(
    window: CandidateWindow,
    segment_number: int,
    source_fps: float,
    decoded_frames: int,
    config: SelectionConfig,
    *,
    selected: bool,
) -> dict[str, Any]:
    frame_start = int(round(window.start_sec * source_fps))
    frame_count = int(round(config.window_frames / config.target_fps * source_fps))
    frame_end = min(frame_start + frame_count, decoded_frames)
    if frame_end - frame_start != frame_count:
        raise RuntimeError(f"source segment would truncate: {frame_start}:{frame_end}, expected {frame_count}")
    weighted_information = sum(config.component_weights[field] * window.normalized[field] for field in config.component_weights)
    result = {
        "segment": segment_number,
        "start_sec": window.start_sec,
        "end_sec": window.end_sec,
        "state_frame_start": window.start,
        "state_frame_end_exclusive": window.stop,
        "frame_start": frame_start,
        "frame_end_exclusive": frame_end,
        "frame_end_inclusive": frame_end - 1,
        "source_frame_count": frame_count,
        "score": window.motion_value_score,
        "quality_score": window.quality_score,
        "motion_score_before_quality": weighted_information,
        "diversity_score": window.diversity_score if selected else None,
        "selection_score": window.selection_score if selected else None,
        "selection_rank_before_chronological_sort": window.selection_rank if selected else None,
        "main_features": {
            "normalized": window.normalized,
            "raw": window.raw,
        },
    }
    if selected:
        result["why_selected"] = why_selected(window, config)
    return result


def _status(
    video_id: str,
    selected: list[CandidateWindow],
    feature_summary: dict[str, Any],
    selected_summary: dict[str, Any],
    artifacts_ok: bool,
    visual_qa: dict[str, Any],
    config: SelectionConfig,
) -> tuple[str, str]:
    if len(selected) < config.segment_count:
        return "INSUFFICIENT_RELIABLE_MOTION", f"only {len(selected)} quality-gated, separated segments could be selected"
    if not artifacts_ok:
        return "FAIL", "one or more required output artifacts is missing or undecodable"
    if video_id == "test4":
        return "UPSTREAM_IDENTITY_RISK", "test4 retains the frozen upstream identity-risk label; no manual repair or identity selection was applied"
    if feature_summary.get("valid_fraction", 0.0) < 0.10 or (selected_summary.get("quality_score") or 0.0) < 0.60:
        return "QUALITY_RISK", "too little quality-valid coverage or selected mean quality is below the pre-registered threshold"
    if visual_qa.get("selection_visually_informative") == "NO":
        return "QUALITY_RISK", "manual visual QA found the deterministic selections insufficiently informative"
    return "PASS", "three quality-gated, temporally separated, diversity-aware one-second segments were produced"


def _selection_signature(video_id: str, selected: list[CandidateWindow], random: list[CandidateWindow]) -> str:
    return f"{video_id}|S:{','.join(str(item.start) for item in selected)}|R:{','.join(str(item.start) for item in random)}"


def process_video(video_path: Path, output_root: Path, config: SelectionConfig, force: bool) -> dict[str, Any]:
    total_start = time.perf_counter()
    video_id = video_path.stem.lower()
    case_dir = output_root / video_id
    case_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = case_dir / "selection.json"
    if manifest_path.exists() and not force:
        raise FileExistsError(f"{manifest_path} exists; pass --force to replace only Round1 outputs")

    cache = load_case_caches(video_id)
    state = cache["state"]
    action = cache["action"]
    pose = cache["pose"]
    video_meta = _video_metadata(video_path)
    decoded_frames = int(cache["demo"]["video"]["decoded_frames"])

    feature_start = time.perf_counter()
    candidates, feature_summary = compute_candidates(
        states=state["states"],
        timestamps=state["timestamps"],
        quality_mask=state["quality_mask"],
        pose_timestamps=np.asarray(pose["timestamp"], dtype=np.float64),
        pose_boxes=np.asarray(pose["boxes_xyxy"], dtype=np.float32),
        wam_timestamps=action["current_timestamp"],
        wam_action_probability=action["action_probabilities"][:, 0],
        config=config,
    )
    feature_runtime = time.perf_counter() - feature_start

    selection_start = time.perf_counter()
    selected = select_segments(candidates, config)
    random = deterministic_random_baseline(candidates, config, video_id)
    selected_summary = summarize_set(selected, config)
    random_summary = summarize_set(random, config)
    comparison = compare_selected_random(selected_summary, random_summary)
    selection_runtime = time.perf_counter() - selection_start

    selected_specs = [
        _segment_manifest(window, index, video_meta["fps"], decoded_frames, config, selected=True)
        for index, window in enumerate(selected, start=1)
    ]
    random_specs = [
        _segment_manifest(window, index, video_meta["fps"], decoded_frames, config, selected=False)
        for index, window in enumerate(random, start=1)
    ]

    visualization_start = time.perf_counter()
    selected_paths: list[Path] = []
    annotated_paths: list[Path] = []
    for spec in selected_specs:
        raw_path = case_dir / f"segment_{spec['segment']}.mp4"
        annotated_path = case_dir / f"segment_{spec['segment']}_annotated.mp4"
        extract_raw_segment(video_path, raw_path, spec["frame_start"], spec["source_frame_count"])
        extract_annotated_segment(video_path, annotated_path, spec["frame_start"], spec["source_frame_count"], pose)
        selected_paths.append(raw_path)
        annotated_paths.append(annotated_path)
    random_paths: list[Path] = []
    for spec in random_specs:
        raw_path = case_dir / f"random_segment_{spec['segment']}.mp4"
        extract_raw_segment(video_path, raw_path, spec["frame_start"], spec["source_frame_count"])
        random_paths.append(raw_path)
    if len(selected_paths) == config.segment_count:
        combine_labeled_segments(selected_paths, selected_specs, case_dir / "selected_motion_evidence.mp4")
        selected_contact_sheet(video_path, selected_specs, case_dir / "selected_contact_sheet.jpg")
    if len(selected_paths) == len(random_paths) == config.segment_count:
        selected_vs_random_video(selected_paths, random_paths, selected_specs, random_specs, case_dir / "selected_vs_random.mp4")
        video_contact_sheet(case_dir / "selected_vs_random.mp4", case_dir / "selected_vs_random_contact_sheet.jpg")
    plot_motion_timeline(candidates, selected, case_dir / "motion_value_timeline.png")
    visualization_runtime = time.perf_counter() - visualization_start

    required_video_paths = {
        **{f"segment_{index}": case_dir / f"segment_{index}.mp4" for index in range(1, len(selected_paths) + 1)},
        **{f"segment_{index}_annotated": case_dir / f"segment_{index}_annotated.mp4" for index in range(1, len(annotated_paths) + 1)},
    }
    if len(selected_paths) == config.segment_count:
        required_video_paths["selected_motion_evidence"] = case_dir / "selected_motion_evidence.mp4"
    if len(random_paths) == config.segment_count:
        required_video_paths["selected_vs_random"] = case_dir / "selected_vs_random.mp4"
    artifact_checks = {name: inspect_video(path) for name, path in required_video_paths.items()}
    image_paths = {"motion_value_timeline": case_dir / "motion_value_timeline.png"}
    if len(selected_paths) == config.segment_count:
        image_paths["selected_contact_sheet"] = case_dir / "selected_contact_sheet.jpg"
    if len(selected_paths) == len(random_paths) == config.segment_count:
        image_paths["selected_vs_random_contact_sheet"] = case_dir / "selected_vs_random_contact_sheet.jpg"
    for name, path in image_paths.items():
        artifact_checks[name] = {
            "path": str(path.resolve()),
            "exists_nonempty": bool(path.is_file() and path.stat().st_size > 0),
            "decodable": bool(cv2.imread(str(path)) is not None) if path.is_file() else False,
        }
    artifacts_ok = all(item["exists_nonempty"] and item["decodable"] for item in artifact_checks.values())
    signature = _selection_signature(video_id, selected, random)
    visual_qa = VISUAL_QA_BY_SIGNATURE.get(signature, {
        "reviewed": False,
        "selection_visually_informative": "PENDING",
        "selected_better_than_random_visual": "PENDING",
        "pose_glitch_selected": "PENDING",
        "note": "Manual full-timeline contact-sheet/video review pending for this exact selection signature.",
    })
    status, status_reason = _status(video_id, selected, feature_summary, selected_summary, artifacts_ok, visual_qa, config)
    total_runtime = time.perf_counter() - total_start
    result = {
        "schema": "Key-Motion-Selection-Round1-v1",
        "video_id": video_id,
        "video": {
            "path": str(video_path.resolve()),
            "sha256": cache["demo"]["video"]["sha256"],
            "duration_s": cache["demo"]["video"]["decodable_duration_s"],
            "fps": video_meta["fps"],
            "decoded_frames": decoded_frames,
        },
        "status": status,
        "status_reason": status_reason,
        "identity_risk": video_id == "test4",
        "selection_signature": signature,
        "config": config.to_dict(),
        "score_definition": {
            "formula": "MotionValueScore = quality_score * weighted_sum(normalized motion, joint, torso, vertical/root, action, stability)",
            "selection_formula": f"selection_score = {1-config.diversity_weight:.2f} * MotionValueScore + {config.diversity_weight:.2f} * novelty",
            "quality_gate_applied_before_scoring": True,
            "spike_suppression": "global p95 clip followed by 0.6*median + 0.4*p75; single-frame max is never used",
            "random_baseline": "deterministic random sample from the same quality-gated pool with the same temporal-separation constraint",
            "wam_role": "Action distribution/certainty/change is one 0.10-weight feature and never decides selection alone",
        },
        "cache": {
            "status": "REUSED_FULL_VIDEO_CACHES",
            "ski_state": str(cache["state_path"].resolve()),
            "wam_action": str(cache["action_path"].resolve()),
            "foundation_pose": str(cache["pose_path"].resolve()),
        },
        "candidate_summary": feature_summary,
        "segments": selected_specs,
        "random_baseline_segments": random_specs,
        "selected_summary": selected_summary,
        "random_summary": random_summary,
        "selected_vs_random": comparison,
        "visual_qa": visual_qa,
        "all_candidates": [candidate.to_dict() for candidate in candidates],
        "runtime": {
            "cache_loading_s": cache["runtime_s"],
            "feature_extraction_s": feature_runtime,
            "window_scoring_and_selection_s": selection_runtime,
            "visualization_s": visualization_runtime,
            "total_s": total_runtime,
        },
        "artifacts": artifact_checks,
    }
    _write_json(manifest_path, result)
    write_case_report(case_dir / "CASE_REPORT.md", result)
    return result


def write_case_report(path: Path, result: dict[str, Any]) -> None:
    lines = [
        f"# {result['video_id']} — Key Motion Selection Round1",
        "",
        f"STATUS: {result['status']}",
        f"Selection visually informative: {result['visual_qa']['selection_visually_informative']}",
        "",
        "## Selected evidence",
        "",
        "| Segment | Time | Score | Quality | Diversity | Why selected |",
        "| ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for segment in result["segments"]:
        diversity = "n/a" if segment["diversity_score"] is None else f"{segment['diversity_score']:.3f}"
        lines.append(
            f"| {segment['segment']} | {segment['start_sec']:.2f}-{segment['end_sec']:.2f}s | "
            f"{segment['score']:.4f} | {segment['quality_score']:.4f} | {diversity} | {segment['why_selected']} |"
        )
    lines += [
        "",
        f"Selected duration: {result['selected_summary']['duration_s']:.2f} s",
        "",
        "## Selected vs deterministic random",
        "",
        f"- Selected information density: {result['selected_summary']['motion_information_density']}",
        f"- Random information density: {result['random_summary']['motion_information_density']}",
        f"- Relative gain: {result['selected_vs_random'].get('motion_information_density_relative_gain_percent')}%",
        f"- Selected better raw information components: {result['selected_vs_random'].get('selected_better_component_count')}/5",
        "",
        "Random samples come from the same hard-quality-gated candidate pool and obey the same temporal-separation constraint.",
        "",
        "## Visual QA",
        "",
        f"- Selection visually informative: {result['visual_qa']['selection_visually_informative']}",
        f"- Selected better than random visually: {result['visual_qa']['selected_better_than_random_visual']}",
        f"- Pose glitch selected: {result['visual_qa']['pose_glitch_selected']}",
        f"- Note: {result['visual_qa']['note']}",
        "",
        "This is information selection only. It does not judge skiing skill, carve correctness, or technique quality.",
        "",
        "## Runtime",
        "",
    ]
    for key, value in result["runtime"].items():
        lines.append(f"- {key}: {value:.4f} s")
    lines += ["", "## Status rationale", "", result["status_reason"], ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_round_report(path: Path, results: list[dict[str, Any]], config: SelectionConfig) -> None:
    def format_number(value: Any, digits: int) -> str:
        if value is None:
            return "unavailable"
        number = float(value)
        return f"{number:.{digits}f}" if math.isfinite(number) else "unavailable"

    completed = [result for result in results if result["status"] != "FAIL"]
    core = [result for result in completed if result["video_id"] in {"test1", "test2", "test5"}]
    core_stable = sum(result["status"] == "PASS" for result in core)
    density_wins = sum(
        result["selected_vs_random"].get("motion_information_density_relative_gain_percent", -math.inf)
        >= config.baseline_min_relative_gain_percent
        for result in completed
    )
    visual_positive = sum(result["visual_qa"]["selection_visually_informative"] in {"YES", "PARTLY"} for result in core)
    if core_stable >= 2 and density_wins >= 3 and visual_positive >= 2:
        final_status = "PASS"
    elif completed:
        final_status = "PARTIAL"
    else:
        final_status = "FAIL"
    q1 = "YES" if core_stable >= 2 and visual_positive >= 2 else ("PARTLY" if completed else "NO")
    q2 = "YES" if density_wins >= 3 else ("PARTLY" if density_wins >= 2 else "NO")
    lines = [
        "# Key Motion Selection Round1",
        "",
        f"KEY MOTION SELECTION ROUND1: {final_status}",
        "",
        "| Video | Selected Duration | Quality | Diversity | Information gain vs random | Status |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for result in results:
        if result["status"] == "FAIL":
            lines.append(f"| {result['video_id']} | unavailable | unavailable | unavailable | unavailable | FAIL |")
            continue
        comparison = result["selected_vs_random"]
        duration = format_number(result["selected_summary"].get("duration_s"), 2)
        quality = format_number(result["selected_summary"].get("quality_score"), 3)
        diversity = format_number(result["selected_summary"].get("diversity"), 3)
        gain = format_number(comparison.get("motion_information_density_relative_gain_percent"), 1)
        lines.append(
            f"| {result['video_id']} | {duration}{'s' if duration != 'unavailable' else ''} | "
            f"{quality} | {diversity} | {gain}{'%' if gain != 'unavailable' else ''} | {result['status']} |"
        )
    lines += [
        "",
        "## Required questions",
        "",
        f"1. Can ~3 seconds of high-value motion evidence be selected automatically from a full skiing video? **{q1}**",
        "",
        f"2. Do selected segments have better motion-information density than deterministic random 3-second sampling? **{q2}**",
        "",
        f"Pre-registered random win criterion: at least {config.baseline_min_relative_gain_percent:.1f}% information-density gain. Wins: {density_wins}/{len(completed)} videos.",
        "",
        "## Scope",
        "",
        "Selection only. No Foundation, Stage2/3, Ski Solver, Avatar, WAM, model weights, or upstream parameters were modified or retrained.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_failure(video_path: Path, output_root: Path, error: Exception) -> dict[str, Any]:
    video_id = video_path.stem.lower()
    case_dir = output_root / video_id
    case_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "Key-Motion-Selection-Round1-v1",
        "video_id": video_id,
        "status": "FAIL",
        "status_reason": str(error),
        "traceback": traceback.format_exc(),
    }
    _write_json(case_dir / "selection.json", result)
    (case_dir / "CASE_REPORT.md").write_text(f"# {video_id}\n\nSTATUS: FAIL\n\n{error}\n", encoding="utf-8")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Deterministic Key Motion Selection Round1")
    parser.add_argument("--input-dir", default="input")
    parser.add_argument("--output-dir", default="output/motion_selection_round1")
    parser.add_argument("--force", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    input_dir = _resolve(args.input_dir)
    output_root = _resolve(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    config = SelectionConfig()
    _write_json(output_root / "selection_config.json", config.to_dict())
    results = []
    for video in collect_videos(input_dir):
        print(f"\n===== {video.name} =====", flush=True)
        try:
            result = process_video(video, output_root, config, args.force)
        except Exception as error:
            result = write_failure(video, output_root, error)
            print(traceback.format_exc(), file=sys.stderr, flush=True)
        results.append(result)
        print(json.dumps({"video_id": result["video_id"], "status": result["status"]}, ensure_ascii=False), flush=True)
    write_round_report(output_root / "MOTION_SELECTION_ROUND1_REPORT.md", results, config)
    return 0 if all(result["status"] != "FAIL" for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
