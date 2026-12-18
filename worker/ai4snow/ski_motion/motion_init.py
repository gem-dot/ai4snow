"""Load and align Stage3A clean and Avatar motion as the initial guess."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from skeleton import JOINT_NAMES


@dataclass(frozen=True)
class InitialMotion:
    clean_path: Path
    avatar_path: Path
    timestamps: np.ndarray
    source_frame_index: np.ndarray
    clean_joints_h36m: np.ndarray
    confidence: np.ndarray
    root_translation: np.ndarray
    root_rotation: np.ndarray
    local_rotations: np.ndarray
    bone_names: np.ndarray
    bone_lengths: np.ndarray
    skeleton_definition: str
    model_source: str


def load_initial_motion(clean_path: Path, avatar_path: Path) -> InitialMotion:
    clean_resolved = clean_path.expanduser().resolve()
    avatar_resolved = avatar_path.expanduser().resolve()
    with np.load(clean_resolved, allow_pickle=False) as clean:
        timestamps = np.asarray(clean["timestamps"], dtype=np.float64)
        source_frames = np.asarray(clean["source_frame_index"], dtype=np.int64)
        clean_joints = np.asarray(clean["clean_joints_3d"], dtype=np.float32)
        confidence = np.asarray(clean["confidence"], dtype=np.float32)
    with np.load(avatar_resolved, allow_pickle=False) as avatar:
        avatar_times = np.asarray(avatar["timestamps"], dtype=np.float64)
        avatar_frames = np.asarray(avatar["source_frame_index"], dtype=np.int64)
        if not np.array_equal(source_frames, avatar_frames) or not np.allclose(timestamps, avatar_times, atol=1e-8):
            raise ValueError("motion_clean and avatar_motion timelines do not match")
        root_translation = np.asarray(avatar["root_translation"], dtype=np.float32)
        root_rotation = np.asarray(avatar["root_rotation"], dtype=np.float32)
        local = np.stack([np.asarray(avatar[f"{name}_rotation"], dtype=np.float32) for name in JOINT_NAMES], axis=1)
        bone_names = np.asarray(avatar["canonical_bone_names"])
        bone_lengths = np.asarray(avatar["canonical_bone_lengths"], dtype=np.float32)
        skeleton_definition = str(np.asarray(avatar["skeleton_definition"]).item())
        model_source = str(np.asarray(avatar["model_source"]).item())
    if json.loads(skeleton_definition).get("joint_names") != list(JOINT_NAMES):
        raise ValueError("avatar_motion does not use AI4SnowAvatarSkeleton-v1")
    if clean_joints.shape != (len(timestamps), 17, 3) or confidence.shape != (len(timestamps), 17):
        raise ValueError("unexpected Stage3A clean motion shape")
    return InitialMotion(clean_resolved, avatar_resolved, timestamps, source_frames, clean_joints, confidence,
                         root_translation, root_rotation, local, bone_names, bone_lengths,
                         skeleton_definition, model_source)


def aligned_indices(motion: InitialMotion, observation_frames: np.ndarray) -> np.ndarray:
    lookup = {int(frame): index for index, frame in enumerate(motion.source_frame_index)}
    missing = [int(frame) for frame in observation_frames if int(frame) not in lookup]
    if missing:
        raise ValueError(f"Stage3A is missing {len(missing)} Foundation source frames")
    return np.asarray([lookup[int(frame)] for frame in observation_frames], dtype=np.int64)

