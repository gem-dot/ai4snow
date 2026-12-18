"""Single-video Stage2B: Foundation → MotionBERT-Lite → canonical 3D render."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


STAGE2B_ROOT = Path(__file__).resolve().parent
AI4SNOW_ROOT = STAGE2B_ROOT.parent
PROJECT_ROOT = AI4SNOW_ROOT.parents[1]
if str(AI4SNOW_ROOT) not in sys.path:
    sys.path.insert(0, str(AI4SNOW_ROOT))
if str(STAGE2B_ROOT) not in sys.path:
    sys.path.insert(0, str(STAGE2B_ROOT))

from foundation import analyze_video
from canonicalizer import canonicalize_pose
from foundation_adapter import prepare_foundation_result
from pose3d_sequence import Pose3DSequence
from pose_lifter import MotionBERTLiteLifter
from quality_metrics import (
    bone_length_statistics,
    left_right_statistics,
    temporal_statistics,
    weak_perspective_reprojection,
    window_boundary_statistics,
)
from renderer import render_pose3d_sequence


VIDEO_EXTENSIONS = {".mov", ".mp4", ".m4v", ".avi", ".mkv"}


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_jsonable(payload), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def resolve_video(requested: str | Path) -> tuple[Path, bool]:
    path = Path(requested).expanduser()
    candidates = [path]
    if not path.is_absolute():
        candidates.extend((Path.cwd() / path, AI4SNOW_ROOT / path, PROJECT_ROOT / path))
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_file():
            return resolved, False

    videos = sorted(
        item
        for item in (AI4SNOW_ROOT / "input").iterdir()
        if item.is_file() and item.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        raise FileNotFoundError(
            f"requested video not found and no fallback video exists: {requested}"
        )
    return videos[0].resolve(), True


def run(video_path: Path, *, device: str = "auto") -> dict[str, Any]:
    total_started = time.perf_counter()
    sample_name = video_path.stem
    sample_root = STAGE2B_ROOT / "output" / sample_name
    foundation_dir = sample_root / "foundation"
    pose3d_dir = sample_root / "pose3d"
    render_dir = sample_root / "render"
    pose3d_path = pose3d_dir / "pose3d.npz"
    metrics_path = pose3d_dir / "metrics.json"
    temporal_path = pose3d_dir / "temporal_metrics.json"
    render_path = render_dir / "skeleton_3d.mp4"

    foundation_wall_started = time.perf_counter()
    foundation_result = analyze_video(video_path, foundation_dir)
    foundation_wall_seconds = time.perf_counter() - foundation_wall_started
    foundation_finished = time.perf_counter()

    adapter_started = time.perf_counter()
    prepared = prepare_foundation_result(foundation_result)
    adapter_seconds = time.perf_counter() - adapter_started

    lifter = MotionBERTLiteLifter(device=device, flip_tta=True)
    lifting = lifter.lift(prepared.h36m17_normalized)

    canonical_started = time.perf_counter()
    canonical = canonicalize_pose(
        lifting.joints_native, prepared.h36m17_pixel[..., 2]
    )
    canonical_seconds = time.perf_counter() - canonical_started

    sequence = Pose3DSequence(
        timestamps=prepared.timestamps,
        source_frame_index=prepared.source_frame_index,
        joints_3d=canonical.joints_3d,
        confidence=prepared.h36m17_pixel[..., 2],
        root_joint=canonical.root_joint,
        body_scale=canonical.body_scale,
        model_name="MotionBERT-Lite",
        metadata={
            "checkpoint": str(lifter.checkpoint),
            "device": lifting.device,
            "flip_tta": lifting.flip_tta,
            "window": 243,
            "stride": 81,
            "overlap": 162,
            "coordinate_convention": (
                "pelvis-centered, body-scale-normalized; x body-right, "
                "y image-up proxy, z body-forward proxy"
            ),
            "normalization_center_xy_px": prepared.normalization.center_xy_px.tolist(),
            "normalization_scale_px": prepared.normalization.scale_px,
            "orientation_reliable_fraction": canonical.orientation_reliable_fraction,
        },
    )
    sequence.save_npz(pose3d_path)

    metrics_started = time.perf_counter()
    temporal = temporal_statistics(sequence)
    bones = bone_length_statistics(sequence)
    left_right = left_right_statistics(sequence)
    boundaries = window_boundary_statistics(sequence, lifting.window_slices)
    reprojection = weak_perspective_reprojection(
        lifting.joints_native,
        prepared.h36m17_normalized,
        prepared.normalization.normalized_unit_px,
    )
    metrics_seconds = time.perf_counter() - metrics_started

    rendered_path, render_seconds, render_fps = render_pose3d_sequence(
        sequence, render_path
    )
    total_seconds = time.perf_counter() - total_started
    human_modeling_overhead = time.perf_counter() - foundation_finished

    tracking_coverage = float(np.mean(prepared.tracking_found))
    quality_risks = []
    if bones["mean_bone_cv"] > 0.10:
        quality_risks.append("mean bone CV exceeds 0.10")
    if left_right["mean_order_violation_rate"] > 0.10:
        quality_risks.append("left/right order violation exceeds 0.10")
    if not boundaries["all_boundaries_below_global_p95"]:
        quality_risks.append("at least one window-boundary jump exceeds global P95")
    if tracking_coverage < 0.90:
        quality_risks.append("Foundation tracking coverage below 90%")
    status = "QUALITY_RISK" if quality_risks else "PASS"

    runtime = {
        "foundation_reported_seconds": foundation_result.runtime,
        "foundation_wall_seconds": foundation_wall_seconds,
        "foundation_adapter_seconds": adapter_seconds,
        "motionbert_model_load_seconds": lifting.model_load_seconds,
        "motionbert_window_inference_seconds": lifting.inference_seconds,
        "temporal_blending_seconds": lifting.blending_seconds,
        "canonicalization_seconds": canonical_seconds,
        "quality_metrics_seconds": metrics_seconds,
        "render_seconds": render_seconds,
        "total_wall_seconds": total_seconds,
        "human_modeling_overhead_after_foundation_seconds": human_modeling_overhead,
    }
    full_metrics = {
        "stage2b_status": status,
        "quality_risks": quality_risks,
        "input": {
            "video": str(video_path),
            "video_duration_seconds": foundation_result.video_duration,
            "source_fps": foundation_result.source_fps,
            "analysis_fps": foundation_result.analysis_fps,
            "frames": len(sequence.timestamps),
        },
        "foundation": {
            "status": foundation_result.status,
            "tracked_frames": foundation_result.tracked_frames,
            "tracking_coverage": tracking_coverage,
            "pose_sequence_path": str(foundation_result.pose_sequence_path),
        },
        "motionbert": {
            "input_shape": [1, len(sequence.timestamps), 17, 3],
            "output_shape": list(lifting.joints_native.shape),
            "device": lifting.device,
            "flip_tta": lifting.flip_tta,
            "parameter_count": lifting.parameter_count,
            "window_count": len(lifting.window_slices),
            "window_slices": [[clip.start, clip.stop] for clip in lifting.window_slices],
            "mps_current_allocated_mb": lifting.mps_current_allocated_mb,
            "mps_driver_allocated_mb": lifting.mps_driver_allocated_mb,
        },
        "canonicalization": {
            "body_scale_native": canonical.body_scale,
            "orientation_reliable_fraction": canonical.orientation_reliable_fraction,
            "pelvis_zero_max_abs": float(np.abs(sequence.joints_3d[:, 0]).max()),
        },
        "temporal": temporal,
        "bone_length_stability": bones,
        "left_right_stability": left_right,
        "window_boundary_stability": boundaries,
        "weak_perspective_reprojection": reprojection,
        "render": {
            "path": str(rendered_path),
            "fps": render_fps,
            "frames": len(sequence.timestamps),
        },
        "runtime": runtime,
        "outputs": {
            "pose3d": str(pose3d_path),
            "metrics": str(metrics_path),
            "temporal_metrics": str(temporal_path),
            "render": str(rendered_path),
        },
    }
    temporal_summary = {
        **temporal,
        "window_boundary_jump": boundaries["mean_boundary_jump"],
        "window_boundary_jump_max": boundaries["max_boundary_jump"],
        "window_boundary_ratio_to_local_median": boundaries[
            "mean_ratio_to_local_median"
        ],
        "bone_cv": bones["mean_bone_cv"],
    }
    _write_json(metrics_path, full_metrics)
    _write_json(temporal_path, temporal_summary)
    return full_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", default="input/test1.MOV")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args()
    video, used_fallback = resolve_video(args.video)
    result = run(video, device=args.device)
    result["input"]["used_fallback_video"] = used_fallback
    print(json.dumps(_jsonable(result), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

