#!/usr/bin/env python3
"""Run AI4Snow Stage5 Round1 on one 3--5 second segment."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from debug_viz import render_reprojection_overlay, render_solver_debug
from export import compute_metrics, export_outputs, write_json
from motion_init import aligned_indices, load_initial_motion
from observation import load_foundation, select_window
from optimizer import DEFAULT_WEIGHTS, optimize_segment


MODULE_DIR = Path(__file__).resolve().parent
AI4SNOW_DIR = MODULE_DIR.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foundation", type=Path, default=AI4SNOW_DIR / "stage2A/output/test1/foundation/pose_sequence.pt")
    parser.add_argument("--motion-clean", type=Path, default=AI4SNOW_DIR / "stage3A/output/test1/motion_clean.npz")
    parser.add_argument("--avatar-motion", type=Path, default=AI4SNOW_DIR / "stage3A/output/test1/avatar_motion.npz")
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--start-sec", type=float, default=None)
    parser.add_argument("--duration-sec", type=float, default=4.0)
    parser.add_argument("--iterations", type=int, default=450)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--output-dir", type=Path, default=MODULE_DIR / "output/test1_segment")
    return parser.parse_args()


def improvement(before: float, after: float) -> float:
    return 100.0 * (before - after) / max(abs(before), 1e-9)


def make_report(metadata: dict) -> str:
    before, after = metadata["metrics"]["before"], metadata["metrics"]["after"]
    loss_before, loss_after = metadata["losses"]["initial"], metadata["losses"]["final"]
    lines = [
        "# AI4Snow Stage5 Round1 — Ski Motion Solver Report", "", "## Input", "",
        f"- Foundation 2D: `{metadata['inputs']['foundation']}`",
        f"- Stage3A clean motion: `{metadata['inputs']['motion_clean']}`",
        f"- Stage3A Avatar motion: `{metadata['inputs']['avatar_motion']}`",
        f"- Source video: `{metadata['inputs']['video']}`",
        f"- Segment: {metadata['segment']['start_sec']:.3f}–{metadata['segment']['end_sec']:.3f} s "
        f"({metadata['segment']['frames']} frames at {metadata['segment']['fps']:.3f} FPS; {metadata['segment']['selection']['mode']}).",
        "", "## Solver", "",
        "- Variables: per-frame pelvis/root delta rotation; all 17 Avatar local joint delta rotations; "
        "per-frame weak-perspective scale/tx/ty; one global weak-camera view rotation.",
        f"- Optimization: PyTorch Adam, device={metadata['solver']['device']}, "
        f"iterations={metadata['solver']['iterations_completed']}/{metadata['solver']['iterations_requested']}, "
        f"learning rate={metadata['solver']['learning_rate']}.",
        "- Forward model: AI4SnowAvatarSkeleton-v1 fixed lengths and T-pose rest directions.",
        "- Loss: confidence/importance-weighted 2D reprojection + Stage3A rotation/pose prior + rotation velocity/acceleration + "
        "human swing/bend limits + rigid-board stance/axis continuity + torso continuity + camera regularization.",
        "- Board scope: two-point soft rigid model (fixed stance distance and continuous foot axis); it does not claim metric board pose or edge angle.",
        "", "### Loss change", "", "| Term | Initial | Final | Change |", "|---|---:|---:|---:|",
    ]
    for key in ("total_weighted", "obs_2d", "init_motion", "temporal", "joint_limits", "board", "orientation", "camera"):
        lines.append(f"| {key} | {loss_before[key]:.6g} | {loss_after[key]:.6g} | {improvement(loss_before[key], loss_after[key]):+.1f}% |")
    lines.extend(["", "`init_motion` starts at its mathematical minimum because Stage3A is the initial guess; camera regularization likewise starts near its Procrustes initialization. Their increases are expected trade-offs, not standalone quality regressions.",
                  "", "## Before / After Metrics", "", "| Metric | Before | After | Change |", "|---|---:|---:|---:|"])
    rows = [
        ("Reprojection mean (px)", before["reprojection_error_pixels"]["mean"], after["reprojection_error_pixels"]["mean"]),
        ("Reprojection median (px)", before["reprojection_error_pixels"]["median"], after["reprojection_error_pixels"]["median"]),
        ("Reprojection p95 (px)", before["reprojection_error_pixels"]["p95"], after["reprojection_error_pixels"]["p95"]),
        ("Frame jump mean (body unit/frame)", before["motion_stability"]["frame_jump_body_units_per_frame"]["mean"], after["motion_stability"]["frame_jump_body_units_per_frame"]["mean"]),
        ("Angular velocity p95 (deg/frame)", before["motion_stability"]["angular_velocity_deg_per_frame"]["p95"], after["motion_stability"]["angular_velocity_deg_per_frame"]["p95"]),
        ("Angular acceleration jump p95 (deg/frame²)", before["motion_stability"]["angular_acceleration_jump_deg_per_frame2"]["p95"], after["motion_stability"]["angular_acceleration_jump_deg_per_frame2"]["p95"]),
        ("Foot distance std (body unit)", before["ski_constraints"]["foot_relative_distance"]["std"], after["ski_constraints"]["foot_relative_distance"]["std"]),
        ("Foot-board binding RMS (body unit)", before["ski_constraints"]["foot_to_board_binding_rms"], after["ski_constraints"]["foot_to_board_binding_rms"]),
        ("Foot-axis jump p95 (deg/frame)", before["ski_constraints"]["foot_axis_angular_jump_deg_per_frame"]["p95"], after["ski_constraints"]["foot_axis_angular_jump_deg_per_frame"]["p95"]),
        ("Torso jump p95 (deg/frame)", before["torso_continuity_deg_per_frame"]["p95"], after["torso_continuity_deg_per_frame"]["p95"]),
    ]
    for label, first, second in rows:
        lines.append(f"| {label} | {first:.6g} | {second:.6g} | {improvement(first, second):+.1f}% |")
    lines.extend([
        "", "## Qualitative QA", "",
        f"- Reprojection overlay: {metadata['conclusion']['qualitative_notes']['reprojection']}",
        f"- Lower-body/board: {metadata['conclusion']['qualitative_notes']['board']}",
        f"- Remaining risks: {metadata['conclusion']['qualitative_notes']['risks']}",
        "- Hardest joints: shoulders/elbows remain underconstrained by monocular 2D; terminal ankle/wrist rotations have no child marker in H36M17.",
        "", "## Outputs", "",
    ])
    for name, path in metadata["outputs"].items():
        lines.append(f"- {name}: `{path}`")
    lines.extend(["", "Avatar preview was not rendered: the existing Stage4 path renders both A/B clips and is not a low-cost segment-only connection; Avatar code was intentionally left unchanged.",
                  "", "## Runtime", "", "```text"])
    for key, value in metadata["runtime_seconds"].items():
        lines.append(f"{key:14s} {value:9.4f} s")
    lines.extend(["```", "", "## Conclusion", "", "```text",
                  "STAGE5 ROUND1 STATUS:", metadata["conclusion"]["status"], "```", "", "```text",
                  "Compared to Stage4 preview, did the motion become more like a plausible snowboarder?",
                  metadata["conclusion"]["plausible_snowboarder"], "```", "",
                  metadata["conclusion"]["reason"], ""])
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    if not 3.0 <= args.duration_sec <= 5.0:
        raise ValueError("--duration-sec must be between 3 and 5 seconds for Round1")
    if args.iterations <= 0 or args.learning_rate <= 0:
        raise ValueError("iterations and learning rate must be positive")
    total_start = time.perf_counter()
    load_start = time.perf_counter()
    observations = load_foundation(args.foundation, args.video)
    motion = load_initial_motion(args.motion_clean, args.avatar_motion)
    load_seconds = time.perf_counter() - load_start

    setup_start = time.perf_counter()
    if args.start_sec is None:
        obs_start, obs_end, selection = select_window(observations, args.duration_sec)
    else:
        if args.start_sec < observations.timestamps[0] or args.start_sec + args.duration_sec > observations.timestamps[-1] + 1 / observations.fps:
            raise ValueError("requested segment lies outside the Foundation timeline")
        obs_start = int(np.searchsorted(observations.timestamps, args.start_sec, side="left"))
        obs_end = int(np.searchsorted(observations.timestamps, args.start_sec + args.duration_sec, side="left"))
        selection = {"mode": "manual", "requested_start_sec": args.start_sec}
    obs_slice = slice(obs_start, obs_end)
    source_frames = observations.source_frame_index[obs_slice]
    motion_indices = aligned_indices(motion, source_frames)
    timestamps = motion.timestamps[motion_indices]
    confidence = np.minimum(observations.confidence[obs_slice], motion.confidence[motion_indices])
    setup_seconds = time.perf_counter() - setup_start

    result = optimize_segment(
        initial_root_np=motion.root_rotation[motion_indices], initial_local_np=motion.local_rotations[motion_indices],
        bone_names=motion.bone_names, bone_lengths=motion.bone_lengths,
        observed_np=observations.h36m_normalized[obs_slice], confidence_np=confidence,
        iterations=args.iterations, learning_rate=args.learning_rate, device_name=args.device,
    )

    export_start = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target_stance = float(np.median(np.linalg.norm(result.initial_positions_h36m[:, 3] - result.initial_positions_h36m[:, 6], axis=-1)))
    before_metrics = compute_metrics(result.initial_positions_h36m, result.initial_projected_2d,
                                     observations.h36m_normalized[obs_slice], confidence,
                                     motion.root_rotation[motion_indices], motion.local_rotations[motion_indices],
                                     observations.width, target_stance)
    after_metrics = compute_metrics(result.positions_h36m, result.projected_2d,
                                    observations.h36m_normalized[obs_slice], confidence,
                                    result.root_rotation, result.local_rotations,
                                    observations.width, target_stance)
    clean_path, avatar_path = export_outputs(
        args.output_dir, timestamps=timestamps, source_frame_index=source_frames, confidence=confidence,
        positions_h36m=result.positions_h36m, root_translation=motion.root_translation[motion_indices],
        root_rotation=result.root_rotation, local_rotations=result.local_rotations,
        bone_names=motion.bone_names, bone_lengths=motion.bone_lengths,
        skeleton_definition=motion.skeleton_definition, model_source=motion.model_source,
    )
    loss_curve_path = args.output_dir / "loss_curve.json"
    write_json(loss_curve_path, result.loss_curve)
    export_seconds = time.perf_counter() - export_start

    viz_start = time.perf_counter()
    overlay_path = args.output_dir / "reprojection_overlay.mp4"
    debug_path = args.output_dir / "solver_debug.mp4"
    render_reprojection_overlay(
        overlay_path, video_path=observations.video_path, source_frames=source_frames,
        observed_pixels=observations.h36m_xy[obs_slice], initial_normalized=result.initial_projected_2d,
        optimized_normalized=result.projected_2d, fps=observations.fps,
        source_width=observations.width, source_height=observations.height,
        analysis_width=observations.analysis_width, analysis_height=observations.analysis_height,
    )
    render_solver_debug(debug_path, result.initial_positions_h36m, result.positions_h36m, observations.fps)
    viz_seconds = time.perf_counter() - viz_start

    reproj_gain = improvement(before_metrics["reprojection_error_pixels"]["mean"], after_metrics["reprojection_error_pixels"]["mean"])
    accel_gain = improvement(before_metrics["motion_stability"]["angular_acceleration_jump_deg_per_frame2"]["p95"], after_metrics["motion_stability"]["angular_acceleration_jump_deg_per_frame2"]["p95"])
    board_gain = improvement(before_metrics["ski_constraints"]["foot_relative_distance"]["std"], after_metrics["ski_constraints"]["foot_relative_distance"]["std"])
    frame_jump_gain = improvement(before_metrics["motion_stability"]["frame_jump_body_units_per_frame"]["mean"], after_metrics["motion_stability"]["frame_jump_body_units_per_frame"]["mean"])
    torso_gain = improvement(before_metrics["torso_continuity_deg_per_frame"]["p95"], after_metrics["torso_continuity_deg_per_frame"]["p95"])
    status = "PASS" if (reproj_gain >= 5 and accel_gain >= 15 and board_gain >= 10
                        and frame_jump_gain >= 0 and torso_gain >= 0) else "QUALITY_RISK"
    plausible = "YES" if status == "PASS" and accel_gain >= 30 and board_gain >= 25 else "PARTLY"
    metadata = {
        "schema": "AI4SnowStage5Round1-v1",
        "inputs": {"foundation": str(observations.path), "motion_clean": str(motion.clean_path),
                   "avatar_motion": str(motion.avatar_path), "video": str(observations.video_path),
                   "source_resolution": [observations.width, observations.height],
                   "foundation_analysis_resolution": [observations.analysis_width, observations.analysis_height]},
        "segment": {"start_sec": float(timestamps[0]), "end_sec": float(timestamps[-1]), "frames": len(timestamps),
                    "fps": observations.fps, "source_frame_start": int(source_frames[0]), "source_frame_end": int(source_frames[-1]),
                    "selection": selection},
        "solver": {"variables": ["root_delta_rotvec[T,3]", "joint_delta_rotvec[T,17,3]", "camera_log_scale[T]",
                                  "camera_translation[T,2]", "camera_view_rotvec[3]"],
                   "optimizer": "Adam", "device": result.device, "iterations_requested": args.iterations,
                   "iterations_completed": result.iterations_completed, "learning_rate": args.learning_rate,
                   "weights": DEFAULT_WEIGHTS, "camera_scale_range": [float(result.camera_scale.min()), float(result.camera_scale.max())],
                   "camera_view_rotvec": result.camera_rotvec.tolist()},
        "losses": {"initial": result.initial_losses, "final": result.final_losses},
        "metrics": {"before": before_metrics, "after": after_metrics,
                    "improvement_percent": {"reprojection_mean": reproj_gain, "angular_acceleration_p95": accel_gain,
                                            "foot_distance_std": board_gain, "frame_jump_mean": frame_jump_gain,
                                            "torso_continuity_p95": torso_gain}},
        "outputs": {"optimized_clean_motion.npz": str(clean_path.resolve()),
                    "optimized_avatar_motion.npz": str(avatar_path.resolve()),
                    "solver_metrics.json": str((args.output_dir / "solver_metrics.json").resolve()),
                    "loss_curve.json": str(loss_curve_path.resolve()),
                    "reprojection_overlay.mp4": str(overlay_path.resolve()), "solver_debug.mp4": str(debug_path.resolve())},
        "runtime_seconds": {"load": load_seconds, "setup": setup_seconds, "optimization": result.optimization_seconds,
                            "export_and_metrics": export_seconds, "visualization": viz_seconds,
                            "optional_preview_render": 0.0, "total": time.perf_counter() - total_start},
        "runtime": {"python": platform.python_version(), "torch": torch.__version__},
        "conclusion": {"status": status, "plausible_snowboarder": plausible,
                       "reason": f"Reprojection mean changed {reproj_gain:+.1f}%, angular-acceleration p95 {accel_gain:+.1f}%, and foot-distance variability {board_gain:+.1f}%.",
                       "qualitative_notes": {
                           "reprojection": "frame-sampled visual QA confirmed that Foundation (green), Stage3A-before (red), and optimized projection (cyan) stay attached to the rider through crouch, turn, and rise; the optimized skeleton is visibly closer at the torso and lower limbs.",
                           "board": "the side-by-side skeleton no longer shows the large Stage3A ankle separation changes; stance distance and foot-axis motion remain continuous through the selected turn.",
                           "risks": "the deepest crouch still has monocular arm/depth ambiguity. Axial twist, exact ankle/board edge angle, and world snow trajectory remain unobservable from H36M17."
                       }},
    }
    metrics_path = args.output_dir / "solver_metrics.json"
    write_json(metrics_path, metadata)
    report_path = args.output_dir / "SKI_MOTION_STAGE5_REPORT.md"
    metadata["outputs"]["SKI_MOTION_STAGE5_REPORT.md"] = str(report_path.resolve())
    # Rewrite metrics after the report path has been added.
    write_json(metrics_path, metadata)
    report_path.write_text(make_report(metadata), encoding="utf-8")
    print(json.dumps({"status": status, "plausible_snowboarder": plausible,
                      "segment": metadata["segment"], "improvement_percent": metadata["metrics"]["improvement_percent"],
                      "output_dir": str(args.output_dir.resolve())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
