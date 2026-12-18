"""Stage3A-compatible Stage3B motion artifact export and validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from motion_cleanup import CleanupResult
from retarget_solver import RetargetResult
from skeleton_definition import BONE_NAMES, JOINT_NAMES


ROTATION_KEYS = ("root_rotation",) + tuple(f"{name}_rotation" for name in JOINT_NAMES)
REQUIRED_AVATAR_KEYS = (
    "timestamps",
    "source_frame_index",
    "root_translation",
    *ROTATION_KEYS,
    "canonical_bone_lengths",
    "canonical_bone_names",
    "skeleton_definition",
    "clean_joints_3d",
    "model_source",
    "quaternion_order",
    "world_coordinates_recovered",
)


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


def write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(_jsonable(payload), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output


def export_clean_motion(
    path: str | Path,
    timestamps: np.ndarray,
    source_frame_index: np.ndarray,
    cleanup: CleanupResult,
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        timestamps=np.asarray(timestamps, dtype=np.float64),
        source_frame_index=np.asarray(source_frame_index, dtype=np.int64),
        clean_joints_3d=cleanup.joints_3d.astype(np.float32),
        confidence=cleanup.confidence.astype(np.float32),
        joint_convention=np.asarray("H36M17"),
        coordinate_system=np.asarray("canonical_body_space_root_relative_unit_torso"),
    )
    return output


def export_avatar_motion(
    path: str | Path,
    timestamps: np.ndarray,
    source_frame_index: np.ndarray,
    cleanup: CleanupResult,
    retarget: RetargetResult,
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    skeleton_json = json.dumps(
        cleanup.skeleton.to_dict(), ensure_ascii=False, separators=(",", ":")
    )
    payload: dict[str, np.ndarray] = {
        "timestamps": np.asarray(timestamps, dtype=np.float64),
        "source_frame_index": np.asarray(source_frame_index, dtype=np.int64),
        "root_translation": cleanup.root_translation.astype(np.float32),
        "root_rotation": retarget.root_rotation.astype(np.float32),
        "canonical_bone_lengths": cleanup.skeleton.ordered_bone_lengths(),
        "canonical_bone_names": np.asarray(BONE_NAMES),
        "skeleton_definition": np.asarray(skeleton_json),
        "clean_joints_3d": cleanup.joints_3d.astype(np.float32),
        "model_source": np.asarray("MotionBERT-Lite"),
        "quaternion_order": np.asarray("wxyz"),
        "world_coordinates_recovered": np.asarray(False),
    }
    for name in JOINT_NAMES:
        payload[f"{name}_rotation"] = retarget.local_rotations[name].astype(np.float32)
    np.savez_compressed(output, **payload)
    validate_avatar_motion(output)
    return output


def validate_avatar_motion(path: str | Path) -> dict[str, Any]:
    with np.load(Path(path), allow_pickle=False) as payload:
        missing = sorted(set(REQUIRED_AVATAR_KEYS) - set(payload.files))
        if missing:
            raise ValueError(f"avatar motion is missing keys: {missing}")
        frames = len(payload["timestamps"])
        if payload["source_frame_index"].shape != (frames,):
            raise ValueError("source_frame_index shape mismatch")
        if payload["root_translation"].shape != (frames, 3):
            raise ValueError("root_translation shape mismatch")
        if payload["clean_joints_3d"].shape != (frames, 17, 3):
            raise ValueError("clean_joints_3d shape mismatch")
        if payload["canonical_bone_lengths"].shape != (len(BONE_NAMES),):
            raise ValueError("canonical_bone_lengths shape mismatch")
        if payload["canonical_bone_names"].shape != (len(BONE_NAMES),):
            raise ValueError("canonical_bone_names shape mismatch")
        if tuple(payload["canonical_bone_names"].tolist()) != BONE_NAMES:
            raise ValueError("canonical_bone_names order mismatch")
        q_errors = {}
        min_continuity_dot = 1.0
        for key in ROTATION_KEYS:
            q = np.asarray(payload[key], dtype=np.float64)
            if q.shape != (frames, 4) or not np.isfinite(q).all():
                raise ValueError(f"invalid quaternion array: {key}")
            q_errors[key] = float(np.max(np.abs(np.linalg.norm(q, axis=1) - 1.0)))
            if frames > 1:
                min_continuity_dot = min(
                    min_continuity_dot,
                    float(np.min(np.sum(q[1:] * q[:-1], axis=1))),
                )
        if max(q_errors.values()) > 1e-5:
            raise ValueError("avatar motion contains non-unit quaternions")
        if min_continuity_dot < -1e-6:
            raise ValueError("avatar motion contains quaternion sign discontinuity")
        return {
            "required_schema_keys_present": True,
            "frames": frames,
            "max_quaternion_norm_error": max(q_errors.values()),
            "min_adjacent_quaternion_dot": min_continuity_dot,
            "model_source": str(payload["model_source"]),
            "quaternion_convention": str(payload["quaternion_order"]),
        }
