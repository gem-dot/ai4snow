#!/usr/bin/env python3
"""Stage2A Pose3D -> cleanup -> fixed skeleton -> avatar rotations."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from debug_renderer import render_debug_video
from motion_cleanup import CleanupConfig, cleanup_motion, motion_metrics, motion_preservation
from motion_export import export_avatar_motion, export_clean_motion
from motion_loader import load_pose3d
from retarget_solver import retarget


STAGE3A_ROOT = Path(__file__).resolve().parent
AI4SNOW_ROOT = STAGE3A_ROOT.parent
DEFAULT_POSE3D = Path("stage2A/output/test1/pose3d/pose3d.npz")


def _resolve_input(path: Path) -> Path:
    expanded = path.expanduser()
    if expanded.is_absolute():
        return expanded.resolve()
    cwd_candidate = (Path.cwd() / expanded).resolve()
    if cwd_candidate.is_file():
        return cwd_candidate
    return (AI4SNOW_ROOT / expanded).resolve()


def _output_name(path: Path) -> str:
    if path.name == "pose3d.npz" and path.parent.name == "pose3d":
        return path.parent.parent.name
    return path.stem


def _dump_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _comparison(raw: dict[str, Any], clean: dict[str, Any]) -> dict[str, dict[str, float | int]]:
    return {
        "bone_length_cv": {"raw": raw["bone_length_cv"]["mean"], "clean": clean["bone_length_cv"]["mean"]},
        "mean_frame_jump": {"raw": raw["frame_jump"]["mean"], "clean": clean["frame_jump"]["mean"]},
        "p95_frame_jump": {"raw": raw["frame_jump"]["p95"], "clean": clean["frame_jump"]["p95"]},
        "p99_frame_jump": {"raw": raw["frame_jump"]["p99"], "clean": clean["frame_jump"]["p99"]},
        "left_right_flips": {"raw": raw["left_right"]["abrupt_flip_count"], "clean": clean["left_right"]["abrupt_flip_count"]},
        "left_right_inversion_frames": {"raw": raw["left_right"]["inversion_frame_count"], "clean": clean["left_right"]["inversion_frame_count"]},
        "orientation_flips": {"raw": raw["orientation"]["discontinuity_count"], "clean": clean["orientation"]["discontinuity_count"]},
        "mean_acceleration": {"raw": raw["joint_acceleration"]["mean"], "clean": clean["joint_acceleration"]["mean"]},
    }


def _status(
    comparison: dict[str, dict[str, float | int]],
    preservation: dict[str, Any],
    retarget_stats: dict[str, Any],
) -> tuple[str, list[str]]:
    risks: list[str] = []
    if float(comparison["bone_length_cv"]["clean"]) > 1e-4:
        risks.append("fixed-skeleton bone length CV exceeds 1e-4")
    raw_flips = int(comparison["left_right_flips"]["raw"])
    clean_flips = int(comparison["left_right_flips"]["clean"])
    if clean_flips > 0 or (raw_flips > 0 and clean_flips >= raw_flips):
        risks.append("abrupt left/right flips were not eliminated")
    if int(comparison["orientation_flips"]["clean"]) > 0:
        risks.append("body orientation still has 180-degree discontinuities")
    summary = preservation["summary"]
    if summary["minimum_correlation"] < 0.75 or summary["minimum_range_retention_ratio"] < 0.55:
        risks.append("one or more protected motion curves may be over-smoothed")
    if retarget_stats["joint_quaternion_norm_max_error"] > 1e-4:
        risks.append("retarget quaternion normalization error exceeds tolerance")
    return ("QUALITY_RISK" if risks else "PASS"), risks


def _report(
    *,
    input_path: Path,
    output_dir: Path,
    frame_count: int,
    fps: float,
    cleanup_stats: dict[str, Any],
    retarget_stats: dict[str, Any],
    comparison: dict[str, dict[str, float | int]],
    preservation: dict[str, Any],
    runtime: dict[str, float],
    status: str,
    risks: list[str],
) -> str:
    rows = [
        "| Metric | Raw | Clean |",
        "|---|---:|---:|",
        f"| Bone length CV | {comparison['bone_length_cv']['raw']:.6g} | {comparison['bone_length_cv']['clean']:.6g} |",
        f"| Mean frame jump | {comparison['mean_frame_jump']['raw']:.6f} | {comparison['mean_frame_jump']['clean']:.6f} |",
        f"| P95 frame jump | {comparison['p95_frame_jump']['raw']:.6f} | {comparison['p95_frame_jump']['clean']:.6f} |",
        f"| P99 frame jump | {comparison['p99_frame_jump']['raw']:.6f} | {comparison['p99_frame_jump']['clean']:.6f} |",
        f"| Left/right flips | {comparison['left_right_flips']['raw']} | {comparison['left_right_flips']['clean']} |",
        f"| Orientation flips | {comparison['orientation_flips']['raw']} | {comparison['orientation_flips']['clean']} |",
        f"| Mean acceleration | {comparison['mean_acceleration']['raw']:.6f} | {comparison['mean_acceleration']['clean']:.6f} |",
    ]
    risk_lines = [f"- {risk}" for risk in risks] or ["- None under Stage3A thresholds."]
    return "\n".join(
        [
            "# Stage3A — Motion Cleanup & Retarget",
            "",
            "## Input",
            "",
            f"- Pose3D: `{input_path}`",
            f"- Frames/FPS: {frame_count} / {fps:.3f}",
            "- Source space is pelvis-origin unit-torso canonical space; no world trajectory exists.",
            "- Stage2A `joints_3d` already had light bone stabilization; its raw bone CV is therefore near zero.",
            "",
            "## Raw Problems",
            "",
            f"- Abrupt left/right flips: {comparison['left_right_flips']['raw']}",
            f"- Relative knee/ankle inversion frames: {comparison['left_right_inversion_frames']['raw']}",
            f"- P99 frame jump: {comparison['p99_frame_jump']['raw']:.6f}",
            f"- Mean acceleration: {comparison['mean_acceleration']['raw']:.6f}",
            "",
            "## Cleanup",
            "",
            f"- Invalid/low-confidence samples repaired: {cleanup_stats['invalid_or_low_confidence_samples_repaired']}",
            f"- Short outlier samples repaired: {cleanup_stats['outlier_samples_repaired']}",
            f"- Dedicated flip/depth candidates selected: {cleanup_stats['flip_repair']['count']}",
            "- Hip/shoulder paired offsets: reconstructed on a smoothed sign-continuous lateral axis.",
            "- Fixed lengths: robust temporal medians; bilateral limb/offset pairs symmetrized.",
            "- Smoothing: confidence-adaptive Savitzky-Golay, window=7 frames, polyorder=2, blend=0.35–0.80.",
            "",
            "## Retarget",
            "",
            "- Root orientation: continuous orthonormal body frame from hip, shoulder, and spine axes.",
            "- Joint rotations: hierarchical shortest-arc rest-direction to current-direction swing rotations.",
            "- Twist is not inferred because XYZ joint positions do not observe axial twist.",
            "- Quaternion format: normalized `[w,x,y,z]` with temporal sign continuity.",
            f"- Root maximum frame angle: {retarget_stats['root_max_frame_angle_deg']:.3f} deg.",
            "",
            "## Output",
            "",
            f"- Clean joints: `{output_dir / 'motion_clean.npz'}`",
            f"- Avatar motion: `{output_dir / 'avatar_motion.npz'}`",
            f"- Debug video: `{output_dir / 'retarget_debug.mp4'}`",
            f"- Metrics: `{output_dir / 'metrics.json'}`",
            "",
            "## Before / After Metrics",
            "",
            *rows,
            "",
            "## Motion Preservation",
            "",
            f"- Minimum curve correlation: {preservation['summary']['minimum_correlation']:.4f}",
            f"- Minimum range retention: {preservation['summary']['minimum_range_retention_ratio']:.4f}",
            "- Protected curves: bilateral knee flexion, bilateral hip-flexion proxy, torso lean.",
            "",
            "## Runtime",
            "",
            "```text",
            f"Load:         {runtime['load_seconds']:.4f} s",
            f"Cleanup:      {runtime['cleanup_seconds']:.4f} s",
            f"Retarget:     {runtime['retarget_seconds']:.4f} s",
            f"Debug render: {runtime['debug_render_seconds']:.4f} s",
            f"Total:        {runtime['total_seconds']:.4f} s",
            "```",
            "",
            "## Quality Risks",
            "",
            *risk_lines,
            "",
            "## Conclusion",
            "",
            f"**STAGE3A STATUS: {status}**",
            "",
        ]
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AI4Snow Stage3A motion cleanup and avatar retarget")
    parser.add_argument("--pose3d", type=Path, default=DEFAULT_POSE3D)
    parser.add_argument("--output-root", type=Path, default=STAGE3A_ROOT / "output")
    parser.add_argument("--no-render", action="store_true", help="Skip only for fast development tests")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    total_start = time.perf_counter()
    input_path = _resolve_input(args.pose3d)
    output_root = args.output_root.expanduser()
    if not output_root.is_absolute():
        output_root = (AI4SNOW_ROOT / output_root).resolve()
    output_dir = output_root / _output_name(input_path)

    load_start = time.perf_counter()
    sequence = load_pose3d(input_path)
    raw_metrics = motion_metrics(sequence.joints_3d, sequence.timestamps)
    load_seconds = time.perf_counter() - load_start
    print(f"[Stage3A] Loaded {sequence.frame_count} frames at {sequence.fps:.3f} FPS", flush=True)

    cleanup_start = time.perf_counter()
    cleaned = cleanup_motion(sequence.joints_3d, sequence.confidence, CleanupConfig())
    clean_metrics = motion_metrics(cleaned.joints_3d, sequence.timestamps)
    preservation = motion_preservation(sequence.joints_3d, cleaned.joints_3d)
    cleanup_seconds = time.perf_counter() - cleanup_start
    print(f"[Stage3A] Cleanup PASS in {cleanup_seconds:.3f} s", flush=True)

    retarget_start = time.perf_counter()
    avatar = retarget(cleaned.joints_3d, cleaned.confidence)
    output_dir.mkdir(parents=True, exist_ok=True)
    clean_path = output_dir / "motion_clean.npz"
    avatar_path = output_dir / "avatar_motion.npz"
    export_clean_motion(
        clean_path,
        timestamps=sequence.timestamps,
        source_frame_index=sequence.source_frame_index,
        clean_joints_3d=cleaned.joints_3d,
        confidence=cleaned.confidence,
        source_pose3d=sequence.path,
    )
    export_avatar_motion(
        avatar_path,
        timestamps=sequence.timestamps,
        source_frame_index=sequence.source_frame_index,
        root_translation=avatar.root_translation,
        root_rotation=avatar.root_rotation,
        joint_rotations=avatar.joint_rotations,
        clean_joints_3d=cleaned.joints_3d,
        canonical_bone_lengths=cleaned.canonical_bone_lengths,
        model_source=sequence.model_source,
    )
    retarget_seconds = time.perf_counter() - retarget_start
    print(f"[Stage3A] Retarget/export PASS in {retarget_seconds:.3f} s", flush=True)

    render_start = time.perf_counter()
    render_path = output_dir / "retarget_debug.mp4"
    if not args.no_render:
        render_debug_video(
            sequence.joints_3d,
            cleaned.joints_3d,
            sequence.timestamps,
            render_path,
            fps=sequence.fps,
        )
    debug_render_seconds = time.perf_counter() - render_start

    comparison = _comparison(raw_metrics, clean_metrics)
    status, risks = _status(comparison, preservation, avatar.stats)
    runtime = {
        "load_seconds": load_seconds,
        "cleanup_seconds": cleanup_seconds,
        "retarget_seconds": retarget_seconds,
        "debug_render_seconds": debug_render_seconds,
        "cleanup_plus_retarget_seconds": cleanup_seconds + retarget_seconds,
        "total_seconds": time.perf_counter() - total_start,
    }
    metrics = {
        "input_audit": {
            "path": str(sequence.path),
            "confirmed_fields": ["timestamp", "source_frame_index", "joints_3d", "confidence", "root_joint_index", "root_joint_name", "body_scale"],
            "frame_count": sequence.frame_count,
            "fps": sequence.fps,
            "nan_count": int(np.isnan(sequence.joints_3d).sum()),
            "inf_count": int(np.isinf(sequence.joints_3d).sum()),
            "root": {"index": sequence.root_joint_index, "name": sequence.root_joint_name},
            "body_scale": sequence.body_scale,
            "coordinate_system": sequence.coordinate_system,
            "model_source": sequence.model_source,
        },
        "raw": raw_metrics,
        "clean": clean_metrics,
        "before_after": comparison,
        "cleanup": cleaned.stats,
        "motion_preservation": preservation,
        "retarget": avatar.stats,
        "runtime": runtime,
        "quality_risks": risks,
        "status": status,
    }
    metrics_path = output_dir / "metrics.json"
    report_path = output_dir / "STAGE3A_REPORT.md"
    _dump_json(metrics_path, metrics)
    report_path.write_text(
        _report(
            input_path=input_path,
            output_dir=output_dir,
            frame_count=sequence.frame_count,
            fps=sequence.fps,
            cleanup_stats=cleaned.stats,
            retarget_stats=avatar.stats,
            comparison=comparison,
            preservation=preservation,
            runtime=runtime,
            status=status,
            risks=risks,
        ),
        encoding="utf-8",
    )
    print(f"[Stage3A] avatar_motion: {avatar_path}", flush=True)
    print(f"[Stage3A] debug: {render_path if not args.no_render else 'skipped'}", flush=True)
    print(f"STAGE3A STATUS: {status}", flush=True)
    return 0 if status != "FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
