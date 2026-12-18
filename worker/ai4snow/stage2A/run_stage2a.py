#!/usr/bin/env python3
"""Single-video Foundation -> MotionAGFormer-XS -> canonical 3D -> render."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from canonicalizer import build_quality_metrics, canonicalize
from foundation_adapter import AI4SNOW_ROOT, resolve_video, run_foundation
from pose_lifter import DEFAULT_STRIDE, lift_foundation_pose
from renderer import render_skeleton_video


STAGE2A_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = STAGE2A_ROOT / "output"


def sanitize_name(value: str) -> str:
    result = re.sub(r"[^0-9A-Za-z._-]+", "_", value).strip("._-")
    return result or "video"


def json_dump(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def save_pose3d(
    path: Path,
    *,
    foundation_pose: Any,
    lift: Any,
    canonical: Any,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        timestamp=foundation_pose.timestamps,
        source_frame_index=foundation_pose.source_frame_index,
        analysis_frame_index=foundation_pose.analysis_frame_index,
        joints_3d=canonical.joints_3d,
        joints_3d_raw_root_relative=lift.joints_3d,
        joints_3d_raw_stabilized=canonical.raw_stabilized_joints_3d,
        confidence=lift.confidence,
        root_joint_index=np.int64(canonical.root_joint),
        root_joint_name=np.array("pelvis"),
        body_scale=np.float32(canonical.body_scale),
        canonical_rotation_basis=canonical.rotation_basis,
        source_2d=np.array(str(foundation_pose.result.pose_sequence_path)),
        model_name=np.array("MotionAGFormer-XS"),
        joint_convention=np.array("H36M17"),
        coordinate_system=np.array("canonical_body_space_root_relative_unit_torso"),
        world_coordinates_recovered=np.array(False),
    )


def determine_status(metrics: dict[str, Any], foundation_quality: dict[str, Any], frame_count: int) -> tuple[str, list[str]]:
    risks: list[str] = []
    before = metrics["bone_length_consistency"]["before_stabilization"]["summary"]
    after = metrics["bone_length_consistency"]["after_stabilization_and_canonicalization"]["summary"]
    if before["mean_cv_major"] > 0.10:
        risks.append(f"raw major-bone variation is high (mean CV {before['mean_cv_major']:.3f})")
    if after["max_cv_major"] > 0.03:
        risks.append(f"major bone CV remains high ({after['max_cv_major']:.3f})")
    smoothness = metrics["temporal_smoothness"]["frame_to_frame"]
    if smoothness.get("p99", 0.0) > 0.35:
        risks.append(f"p99 frame jump is high ({smoothness['p99']:.3f} body units)")
    left_right = metrics["left_right_stability"]["summary"]
    if not left_right["stable"]:
        risks.append(
            f"left/right instability: {left_right['total_inversion_frames']} inversions, "
            f"{left_right['total_abrupt_flip_count']} abrupt flips"
        )
    reprojection = metrics["weak_perspective_reprojection"].get("normalized_error")
    if reprojection is None:
        risks.append("weak-perspective reprojection unavailable")
    elif reprojection["mean"] > 0.15:
        risks.append(f"normalized reprojection error is high ({reprojection['mean']:.3f})")
    if metrics["canonicalization"]["forward_direction_reliability"] < 0.90:
        risks.append("canonical forward direction is not temporally reliable")
    bad_frames = int(foundation_quality["pose_quality"].get("BAD", 0))
    if bad_frames / max(frame_count, 1) > 0.20:
        risks.append(f"Foundation BAD pose fraction is high ({bad_frames}/{frame_count})")
    return ("QUALITY_RISK" if risks else "PASS"), risks


def report_markdown(
    *,
    video: Path,
    foundation_pose: Any,
    lift: Any,
    metrics: dict[str, Any],
    runtime: dict[str, float],
    pose3d_path: Path,
    render_path: Path,
    status: str,
    risks: list[str],
) -> str:
    bone = metrics["bone_length_consistency"]
    before = bone["before_stabilization"]["summary"]
    after = bone["after_stabilization_and_canonicalization"]["summary"]
    temporal = metrics["temporal_smoothness"]
    lr = metrics["left_right_stability"]["summary"]
    reproj = metrics["weak_perspective_reprojection"].get("normalized_error")
    reproj_text = "unavailable" if reproj is None else f"mean={reproj['mean']:.4f}, p95={reproj['p95']:.4f}"
    risk_lines = [f"- {risk}" for risk in risks] or ["- none under Stage2A thresholds"]
    return "\n".join(
        [
            "# Stage2A — Real Skiing 3D Human Modeling",
            "",
            "## Input",
            "",
            f"- Video: `{video}`",
            f"- Frames: {foundation_pose.frame_count}",
            f"- Resolution: {foundation_pose.width}x{foundation_pose.height}",
            f"- Timeline: {foundation_pose.timestamps[0]:.3f}–{foundation_pose.timestamps[-1]:.3f} s",
            "",
            "## Foundation",
            "",
            "- Public API: `from foundation import analyze_video, FoundationResult` — PASS",
            f"- API-reported runtime: {foundation_pose.result.runtime:.3f} s",
            f"- Wall runtime: {runtime['foundation_wall_seconds']:.3f} s",
            f"- PoseSequence: `{foundation_pose.result.pose_sequence_path}`",
            "",
            "## MotionAGFormer",
            "",
            f"- 2D model input: [{foundation_pose.frame_count},17,3] via overlapping [B,27,17,3] windows",
            f"- 3D output: {list(lift.joints_3d.shape)}",
            f"- Device: {lift.device}",
            f"- Windows: {lift.window_count}, stride={lift.window_stride}, flip TTA={lift.flip_augmentation}",
            f"- Model load: {lift.model_load_seconds:.3f} s",
            f"- Sliding-window inference: {lift.inference_seconds:.3f} s",
            "",
            "## Pose3D",
            "",
            f"- Output: `{pose3d_path}`",
            "- Space: pelvis-origin, unit-torso canonical body space; world coordinates not recovered",
            "",
            "## Quality",
            "",
            f"- Major-bone mean CV before/after: {before['mean_cv_major']:.4f} / {after['mean_cv_major']:.4f}",
            f"- Bone stabilization applied: {bone['stabilization_applied']}",
            f"- Frame jump mean/p95/max: {temporal['frame_to_frame']['mean']:.4f} / "
            f"{temporal['frame_to_frame']['p95']:.4f} / {temporal['frame_to_frame']['max']:.4f}",
            f"- Left/right inversions: {lr['total_inversion_frames']}; abrupt flips: {lr['total_abrupt_flip_count']}",
            f"- Weak-perspective normalized reprojection: {reproj_text}",
            "",
            "Quality risks:",
            "",
            *risk_lines,
            "",
            "## Render",
            "",
            f"- 3D skeleton video: `{render_path}`",
            "- Geometry: low-poly joint spheres and bone cylinders; fixed canonical front camera",
            "",
            "## Runtime",
            "",
            "```text",
            f"Foundation:       {runtime['foundation_wall_seconds']:.3f} s",
            f"3D lifting:      {runtime['lifting_wall_seconds']:.3f} s",
            f"Canonicalization:{runtime['canonicalization_seconds']:.3f} s",
            f"Quality metrics: {runtime['quality_metrics_seconds']:.3f} s",
            f"Render:           {runtime['render_seconds']:.3f} s",
            f"Total:            {runtime['total_seconds']:.3f} s",
            "```",
            "",
            "## Human Modeling Overhead",
            "",
            f"在 Foundation 之后额外增加 **{runtime['human_modeling_overhead_seconds']:.3f} 秒**。",
            "",
            "## Conclusion",
            "",
            f"**STAGE2A STATUS: {status}**",
            "",
        ]
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AI4Snow Stage2A real skiing 3D human modeling")
    parser.add_argument("--video", default="input/test1.MOV")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--window-stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--flip-augmentation", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--render-size", type=int, default=512)
    parser.add_argument("--max-analysis-frames", type=int, default=0, help="Zero runs the full video")
    parser.add_argument("--force", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.batch_size < 1 or args.max_analysis_frames < 0:
        raise ValueError("batch-size must be positive and max-analysis-frames non-negative")
    video, used_fallback = resolve_video(args.video)
    if used_fallback:
        print(f"[Stage2A] Requested video unavailable; using first input video: {video}", flush=True)
    name = sanitize_name(video.stem)
    output_root = args.output_root.expanduser()
    if not output_root.is_absolute():
        output_root = (AI4SNOW_ROOT / output_root).resolve()
    video_output = output_root / name
    foundation_output = video_output / "foundation"
    pose3d_output = video_output / "pose3d"
    render_output = video_output / "render"
    pose3d_path = pose3d_output / "pose3d.npz"
    metrics_path = pose3d_output / "metrics.json"
    runtime_path = video_output / "runtime.json"
    render_path = render_output / "skeleton_3d.mp4"
    report_path = video_output / "STAGE2A_REPORT.md"

    total_start = time.perf_counter()
    print(f"[Stage2A] Foundation: {video}", flush=True)
    foundation_start = time.perf_counter()
    foundation_pose = run_foundation(
        video,
        foundation_output,
        force=args.force,
        max_analysis_frames=args.max_analysis_frames,
    )
    foundation_wall = time.perf_counter() - foundation_start
    foundation_end = time.perf_counter()
    foundation_quality = foundation_pose.quality_summary()
    print(
        f"[Stage2A] Foundation PASS: {foundation_pose.frame_count} frames, {foundation_wall:.3f} s",
        flush=True,
    )

    lifting_start = time.perf_counter()
    lift = lift_foundation_pose(
        foundation_pose.keypoints,
        foundation_pose.confidence,
        width=foundation_pose.width,
        height=foundation_pose.height,
        device_name=args.device,
        batch_size=args.batch_size,
        stride=args.window_stride,
        flip_augmentation=args.flip_augmentation,
    )
    lifting_wall = time.perf_counter() - lifting_start
    print(
        f"[Stage2A] MotionAGFormer PASS: {lift.joints_3d.shape}, "
        f"{lift.inference_seconds:.3f} s inference",
        flush=True,
    )

    canonical_start = time.perf_counter()
    canonical = canonicalize(lift.joints_3d, lift.confidence)
    canonical_seconds = time.perf_counter() - canonical_start
    quality_start = time.perf_counter()
    metrics = build_quality_metrics(
        canonical,
        foundation_pose.timestamps,
        lift.normalized_h36m_2d,
        lift.confidence,
    )
    metrics["foundation_input_quality"] = foundation_quality
    quality_seconds = time.perf_counter() - quality_start

    serialization_start = time.perf_counter()
    save_pose3d(
        pose3d_path,
        foundation_pose=foundation_pose,
        lift=lift,
        canonical=canonical,
    )
    status, risks = determine_status(metrics, foundation_quality, foundation_pose.frame_count)
    metrics["stage2a_status"] = status
    metrics["quality_risks"] = risks
    json_dump(metrics_path, metrics)
    serialization_seconds = time.perf_counter() - serialization_start

    render_seconds = render_skeleton_video(
        canonical.joints_3d,
        foundation_pose.timestamps,
        render_path,
        fps=foundation_pose.analysis_fps,
        size=args.render_size,
    )
    total_seconds = time.perf_counter() - total_start
    human_overhead = time.perf_counter() - foundation_end
    runtime = {
        "foundation_api_reported_seconds": float(foundation_pose.result.runtime),
        "foundation_wall_seconds": foundation_wall,
        "model_load_seconds": lift.model_load_seconds,
        "sliding_window_inference_seconds": lift.inference_seconds,
        "lifting_wall_seconds": lifting_wall,
        "canonicalization_seconds": canonical_seconds,
        "quality_metrics_seconds": quality_seconds,
        "serialization_seconds": serialization_seconds,
        "render_seconds": render_seconds,
        "human_modeling_overhead_seconds": human_overhead,
        "total_seconds": total_seconds,
    }
    json_dump(runtime_path, runtime)
    report_path.write_text(
        report_markdown(
            video=video,
            foundation_pose=foundation_pose,
            lift=lift,
            metrics=metrics,
            runtime=runtime,
            pose3d_path=pose3d_path,
            render_path=render_path,
            status=status,
            risks=risks,
        ),
        encoding="utf-8",
    )
    print(f"[Stage2A] Pose3D: {pose3d_path}", flush=True)
    print(f"[Stage2A] Render: {render_path}", flush=True)
    print(f"[Stage2A] Human Modeling overhead: {human_overhead:.3f} s", flush=True)
    print(f"STAGE2A STATUS: {status}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
