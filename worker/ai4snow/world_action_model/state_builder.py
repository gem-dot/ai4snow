"""从保存的 Foundation PoseSequence 构建 SkiState-v0。

本模块只读既有 ``pose_sequence.pt``，不会运行或修改 Foundation。
主姿态使用 pelvis-centered、body-scale normalized 的 COCO17 2D 坐标；
绝对像素坐标不会进入主状态。屏幕根速度仅作为显式 descriptor 保留。
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


TARGET_FPS = 30.0
QUALITY_TO_MASK = {"BAD": 0, "UNCERTAIN": 1, "GOOD": 2}
MASK_TO_QUALITY = {value: key for key, value in QUALITY_TO_MASK.items()}

JOINT_NAMES = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)

POSE_NAMES = tuple(f"pose2d_norm.{joint}.{axis}" for joint in JOINT_NAMES for axis in ("x", "y"))
CONFIDENCE_NAMES = tuple(f"pose_confidence.{joint}" for joint in JOINT_NAMES)
VELOCITY_NAMES = tuple(f"pose_velocity.{joint}.{axis}" for joint in JOINT_NAMES for axis in ("x", "y"))
ACCELERATION_NAMES = tuple(f"pose_acceleration.{joint}.{axis}" for joint in JOINT_NAMES for axis in ("x", "y"))
DESCRIPTOR_NAMES = (
    "left_knee_angle", "right_knee_angle", "left_hip_angle", "right_hip_angle",
    "torso_lean_2d", "shoulder_axis_x", "shoulder_axis_y",
    "pelvis_axis_x", "pelvis_axis_y", "root_velocity_2d_x",
    "root_velocity_2d_y", "body_scale_change",
)
FEATURE_NAMES = POSE_NAMES + CONFIDENCE_NAMES + VELOCITY_NAMES + ACCELERATION_NAMES + DESCRIPTOR_NAMES
FEATURE_SLICES = {
    "pose2d_norm": [0, 34],
    "pose_confidence": [34, 51],
    "pose_velocity": [51, 85],
    "pose_acceleration": [85, 119],
    "descriptors": [119, 131],
}


@dataclass(frozen=True)
class SourceSpec:
    video_id: str
    video_path: Path
    pose_path: Path
    profile_path: Path


def _to_numpy(value: Any, dtype: Any | None = None) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    return array.astype(dtype, copy=False) if dtype is not None else array


def _interp_columns(source_t: np.ndarray, values: np.ndarray, target_t: np.ndarray) -> np.ndarray:
    flat = values.reshape(len(source_t), -1)
    result = np.empty((len(target_t), flat.shape[1]), dtype=np.float64)
    for index in range(flat.shape[1]):
        result[:, index] = np.interp(target_t, source_t, flat[:, index])
    return result.reshape((len(target_t),) + values.shape[1:]).astype(np.float32)


def _nearest_indices(source_t: np.ndarray, target_t: np.ndarray) -> np.ndarray:
    right = np.searchsorted(source_t, target_t, side="left")
    right = np.clip(right, 0, len(source_t) - 1)
    left = np.clip(right - 1, 0, len(source_t) - 1)
    choose_left = np.abs(target_t - source_t[left]) <= np.abs(source_t[right] - target_t)
    return np.where(choose_left, left, right)


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """返回每帧 a-b-c 的夹角（弧度）；退化向量会被安全限制。"""
    ba = a - b
    bc = c - b
    denom = np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1)
    cosine = np.sum(ba * bc, axis=-1) / np.maximum(denom, 1e-6)
    return np.arccos(np.clip(cosine, -1.0, 1.0)).astype(np.float32)


def _gradient(values: np.ndarray, dt: float) -> np.ndarray:
    if len(values) < 3:
        return np.zeros_like(values, dtype=np.float32)
    return np.gradient(values, dt, axis=0, edge_order=2).astype(np.float32)


def build_video_state(spec: SourceSpec, target_fps: float = TARGET_FPS) -> dict[str, Any]:
    import torch

    payload = torch.load(spec.pose_path, map_location="cpu", weights_only=False)
    required = {"timestamp", "keypoints", "pose_quality", "tracking_found"}
    missing = sorted(required - set(payload))
    if missing:
        raise ValueError(f"{spec.pose_path} 缺少字段: {missing}")

    source_t = _to_numpy(payload["timestamp"], np.float64)
    keypoints = _to_numpy(payload["keypoints"], np.float32)
    if keypoints.ndim != 3 or keypoints.shape[1:] != (17, 3):
        raise ValueError(f"keypoints shape 应为 [T,17,3]，实际为 {keypoints.shape}")
    if len(source_t) != len(keypoints) or np.any(np.diff(source_t) <= 0):
        raise ValueError(f"timestamp 与 keypoints 不一致或非严格递增: {spec.pose_path}")
    if not np.isfinite(keypoints).all() or not np.isfinite(source_t).all():
        raise ValueError(f"Foundation 产物包含 NaN/Inf: {spec.pose_path}")

    # 真实 timestamp 对齐到统一 30 Hz；不依赖 source FPS 的名义值。
    start = np.ceil(source_t[0] * target_fps - 1e-8) / target_fps
    stop = np.floor(source_t[-1] * target_fps + 1e-8) / target_fps
    target_t = np.arange(start, stop + 0.5 / target_fps, 1.0 / target_fps, dtype=np.float64)
    xy = _interp_columns(source_t, keypoints[..., :2], target_t)
    confidence = np.clip(_interp_columns(source_t, keypoints[..., 2], target_t), 0.0, 1.0)
    nearest = _nearest_indices(source_t, target_t)
    quality_labels = np.asarray([str(value).upper() for value in payload["pose_quality"]], dtype="U16")
    unknown = sorted(set(quality_labels) - set(QUALITY_TO_MASK))
    if unknown:
        raise ValueError(f"未知 pose_quality: {unknown}")
    quality_mask = np.asarray([QUALITY_TO_MASK[value] for value in quality_labels[nearest]], dtype=np.int8)
    tracking_found = _to_numpy(payload["tracking_found"], bool)[nearest]
    quality_mask = np.where(tracking_found, quality_mask, 0).astype(np.int8)

    left_shoulder, right_shoulder = xy[:, 5], xy[:, 6]
    left_hip, right_hip = xy[:, 11], xy[:, 12]
    shoulder_mid = 0.5 * (left_shoulder + right_shoulder)
    pelvis = 0.5 * (left_hip + right_hip)
    torso_length = np.linalg.norm(shoulder_mid - pelvis, axis=-1)
    shoulder_width = np.linalg.norm(left_shoulder - right_shoulder, axis=-1)
    hip_width = np.linalg.norm(left_hip - right_hip, axis=-1)
    body_scale = (torso_length + shoulder_width + hip_width) / 3.0
    positive = body_scale[body_scale > 1e-3]
    fallback = float(np.median(positive)) if positive.size else 1.0
    body_scale = np.where(body_scale > 1e-3, body_scale, fallback).astype(np.float32)

    pose_norm = (xy - pelvis[:, None, :]) / body_scale[:, None, None]
    dt = 1.0 / target_fps
    velocity = _gradient(pose_norm, dt)
    acceleration = _gradient(velocity, dt)

    shoulder_axis = (right_shoulder - left_shoulder) / body_scale[:, None]
    pelvis_axis = (right_hip - left_hip) / body_scale[:, None]
    torso_vector = shoulder_mid - pelvis
    # 从竖直向上方向计的有符号 2D lean；图像 y 轴向下。
    torso_lean = np.arctan2(torso_vector[:, 0], -torso_vector[:, 1]).astype(np.float32)
    root_velocity = _gradient(pelvis, dt) / body_scale[:, None]
    scale_change = _gradient(np.log(np.maximum(body_scale, 1e-3))[:, None], dt)[:, 0]
    descriptors = np.column_stack(
        (
            _angle(xy[:, 11], xy[:, 13], xy[:, 15]),
            _angle(xy[:, 12], xy[:, 14], xy[:, 16]),
            _angle(xy[:, 5], xy[:, 11], xy[:, 13]),
            _angle(xy[:, 6], xy[:, 12], xy[:, 14]),
            torso_lean,
            shoulder_axis,
            pelvis_axis,
            root_velocity,
            scale_change,
        )
    ).astype(np.float32)

    state = np.concatenate(
        (
            pose_norm.reshape(len(target_t), -1), confidence,
            velocity.reshape(len(target_t), -1), acceleration.reshape(len(target_t), -1),
            descriptors,
        ),
        axis=1,
    ).astype(np.float32)
    if state.shape[1] != len(FEATURE_NAMES) or not np.isfinite(state).all():
        raise ValueError(f"SkiState 构建失败: shape={state.shape}, finite={np.isfinite(state).all()}")

    with spec.profile_path.open("r", encoding="utf-8") as handle:
        profile = json.load(handle)
    return {
        "video_id": spec.video_id,
        "video_path": str(spec.video_path.resolve()),
        "pose_path": str(spec.pose_path.resolve()),
        "state": state,
        "timestamps": target_t,
        "quality_mask": quality_mask,
        "body_scale_px": body_scale,
        "source_frame_count": int(len(source_t)),
        "source_fps": float(profile.get("video", {}).get("source_fps", 0.0)),
        "source_time_step_median": float(np.median(np.diff(source_t))),
        "resampled_frame_count": int(len(target_t)),
        "quality_counts": {MASK_TO_QUALITY[level]: int(np.sum(quality_mask == level)) for level in (2, 1, 0)},
    }


def default_sources(ai4snow_root: Path) -> list[SourceSpec]:
    foundation_root = ai4snow_root / "output" / "round1 (new)" / "sparse_v1"
    input_root = ai4snow_root / "input"
    extensions = {path.stem.lower(): path for path in input_root.iterdir() if path.suffix.lower() in {".mp4", ".mov", ".m4v"}}
    result = []
    for video_id in ("test1", "test2", "test3", "test5"):
        video_path = extensions.get(video_id)
        if video_path is None:
            raise FileNotFoundError(f"找不到 {video_id} 视频")
        source_dir = foundation_root / video_id
        result.append(SourceSpec(video_id, video_path, source_dir / "pose_sequence.pt", source_dir / "performance_profile.json"))
    return result


def build_dataset(output_dir: Path, ai4snow_root: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    videos = [build_video_state(spec) for spec in default_sources(ai4snow_root)]
    offsets = [0]
    for item in videos:
        offsets.append(offsets[-1] + len(item["state"]))
    states = np.concatenate([item["state"] for item in videos], axis=0)
    timestamps = np.concatenate([item["timestamps"] for item in videos], axis=0)
    quality_mask = np.concatenate([item["quality_mask"] for item in videos], axis=0)
    body_scale = np.concatenate([item["body_scale_px"] for item in videos], axis=0)
    npz_path = output_dir / "ski_state_v0.npz"
    np.savez_compressed(
        npz_path,
        states=states,
        timestamps=timestamps,
        quality_mask=quality_mask,
        body_scale_px=body_scale,
        video_ids=np.asarray([item["video_id"] for item in videos]),
        video_offsets=np.asarray(offsets, dtype=np.int64),
        feature_names=np.asarray(FEATURE_NAMES),
        target_fps=np.asarray(TARGET_FPS, dtype=np.float32),
    )
    manifest = {
        "schema": "SkiState-v0",
        "created_from": "saved Foundation PoseSequence only; no upstream rerun",
        "target_fps": TARGET_FPS,
        "context_frames": 30,
        "future_frames": 15,
        "feature_dim": len(FEATURE_NAMES),
        "feature_slices": FEATURE_SLICES,
        "pose_normalization": "pelvis-centered; per-frame torso/shoulder/hip mean scale",
        "quality_mask": {"0": "BAD", "1": "UNCERTAIN", "2": "GOOD"},
        "optional_3d_features": {"included": False, "reason": "Round0 avoids dependency on uncertain monocular xyz"},
        "included_videos": [
            {key: value for key, value in item.items() if key not in {"state", "timestamps", "quality_mask", "body_scale_px"}}
            for item in videos
        ],
        "excluded_videos": [{"video_id": "test4", "reason": "UPSTREAM_IDENTITY_RISK; explicitly excluded without repair"}],
        "split": {"train": ["test1", "test2", "test3"], "validation": ["test5"], "type": "deterministic video-level"},
        "notes": [
            "Absolute pixel coordinates are not part of the primary pose state.",
            "root_velocity_2d is a screen-space descriptor normalized by body scale and may include camera motion.",
            "No complete 3D MotionAGFormer xyz is included.",
        ],
    }
    manifest_path = output_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return npz_path, manifest_path


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Build SkiState-v0 from saved Foundation outputs")
    parser.add_argument("--output-dir", type=Path, default=here / "output" / "dataset")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    module_root = Path(__file__).resolve().parents[1]
    paths = build_dataset(args.output_dir.resolve(), module_root)
    print("\n".join(str(path) for path in paths))
