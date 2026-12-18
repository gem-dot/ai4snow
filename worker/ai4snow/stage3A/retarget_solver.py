"""Swing-only hierarchical retargeting from joint positions to WXYZ quaternions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from skeleton_definition import (
    AVATAR_TO_H36M,
    H36M_INDEX,
    JOINT_NAMES,
    PARENTS,
    REST_DIRECTIONS,
    ROTATION_CHILD,
)


EPS = 1e-8


@dataclass(frozen=True)
class RetargetResult:
    root_translation: np.ndarray
    root_rotation: np.ndarray
    joint_rotations: np.ndarray
    body_basis: np.ndarray
    stats: dict[str, Any]


def quat_normalize(quaternion: np.ndarray) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float64)
    return q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), EPS)


def quat_conjugate(quaternion: np.ndarray) -> np.ndarray:
    result = np.asarray(quaternion, dtype=np.float64).copy()
    result[..., 1:] *= -1.0
    return result


def quat_multiply(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )


def quat_rotate(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    q = quat_normalize(quaternion)
    v = np.asarray(vector, dtype=np.float64)
    qv = q[..., 1:]
    uv = np.cross(qv, v)
    uuv = np.cross(qv, uv)
    return v + 2.0 * (q[..., :1] * uv + uuv)


def quat_from_two_vectors(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    first = np.asarray(source, dtype=np.float64)
    second = np.asarray(target, dtype=np.float64)
    first /= max(np.linalg.norm(first), EPS)
    second /= max(np.linalg.norm(second), EPS)
    dot = float(np.clip(np.dot(first, second), -1.0, 1.0))
    if dot > 1.0 - 1e-10:
        return np.array([1.0, 0.0, 0.0, 0.0])
    if dot < -1.0 + 1e-8:
        axis_seed = np.array([1.0, 0.0, 0.0]) if abs(first[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(first, axis_seed)
        axis /= max(np.linalg.norm(axis), EPS)
        return np.array([0.0, axis[0], axis[1], axis[2]])
    cross = np.cross(first, second)
    return quat_normalize(np.array([1.0 + dot, cross[0], cross[1], cross[2]]))


def quat_from_matrix(matrix: np.ndarray) -> np.ndarray:
    m = np.asarray(matrix, dtype=np.float64)
    trace = float(np.trace(m))
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        q = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    else:
        index = int(np.argmax(np.diag(m)))
        if index == 0:
            s = np.sqrt(max(1.0 + m[0, 0] - m[1, 1] - m[2, 2], EPS)) * 2.0
            q = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
        elif index == 1:
            s = np.sqrt(max(1.0 + m[1, 1] - m[0, 0] - m[2, 2], EPS)) * 2.0
            q = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
        else:
            s = np.sqrt(max(1.0 + m[2, 2] - m[0, 0] - m[1, 1], EPS)) * 2.0
            q = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    return quat_normalize(q)


def quat_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_normalize(quaternion)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def enforce_quaternion_sign_continuity(quaternions: np.ndarray) -> np.ndarray:
    output = quat_normalize(quaternions).copy()
    for frame in range(1, len(output)):
        if float(np.dot(output[frame - 1], output[frame])) < 0.0:
            output[frame] *= -1.0
    return output


def estimate_body_basis(joints: np.ndarray, confidence: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    source = np.asarray(joints, dtype=np.float64)
    conf = np.asarray(confidence, dtype=np.float64)
    bases = np.empty((len(source), 3, 3), dtype=np.float64)
    reliability = np.empty(len(source), dtype=np.float64)
    previous = np.eye(3, dtype=np.float64)
    for frame in range(len(source)):
        hip_right = source[frame, 1] - source[frame, 4]
        shoulder_right = source[frame, 14] - source[frame, 11]
        up = source[frame, 8] - source[frame, 0]
        right = hip_right + shoulder_right
        right_norm = np.linalg.norm(right)
        up_norm = np.linalg.norm(up)
        frame_confidence = float(np.mean(conf[frame, [0, 1, 4, 8, 11, 14]]))
        reliable = right_norm > 0.04 and up_norm > 0.10 and frame_confidence > 0.20
        if reliable:
            up = up / up_norm
            right = right - up * np.dot(right, up)
            right_norm = np.linalg.norm(right)
            reliable = right_norm > EPS
        if reliable:
            right /= right_norm
            forward = np.cross(right, up)
            forward /= max(np.linalg.norm(forward), EPS)
            right = np.cross(up, forward)
            right /= max(np.linalg.norm(right), EPS)
            candidate = np.stack((right, up, forward), axis=1)
            if frame:
                relative_trace = float(np.trace(previous.T @ candidate))
                frame_angle = np.degrees(np.arccos(np.clip(0.5 * (relative_trace - 1.0), -1.0, 1.0)))
                # At 30 FPS a >60-degree single-frame body yaw is an axis
                # ambiguity, not plausible skiing motion. Advance along the
                # shortest rotation by at most 60 degrees so a real sustained
                # turn is retained instead of freezing the root orientation.
                if frame_angle > 60.0:
                    relative = quat_from_matrix(previous.T @ candidate)
                    if relative[0] < 0.0:
                        relative *= -1.0
                    half_angle = np.arccos(np.clip(relative[0], -1.0, 1.0))
                    axis_norm = np.linalg.norm(relative[1:])
                    if axis_norm > EPS and half_angle > EPS:
                        step_half_angle = np.radians(60.0) * 0.5
                        axis = relative[1:] / axis_norm
                        step = np.concatenate(([np.cos(step_half_angle)], axis * np.sin(step_half_angle)))
                        candidate = previous @ quat_to_matrix(step)
                    else:
                        candidate = previous.copy()
                    reliable = False
            previous = candidate
        bases[frame] = previous
        reliability[frame] = frame_confidence if reliable else 0.0
    return bases, reliability


def retarget(joints: np.ndarray, confidence: np.ndarray) -> RetargetResult:
    source = np.asarray(joints, dtype=np.float64)
    if source.ndim != 3 or source.shape[1:] != (17, 3):
        raise ValueError(f"joints must be [T,17,3], got {source.shape}")
    avatar_positions = source[:, AVATAR_TO_H36M]
    bases, reliability = estimate_body_basis(source, confidence)
    root_rotation = np.stack([quat_from_matrix(matrix) for matrix in bases])
    root_rotation = enforce_quaternion_sign_continuity(root_rotation)
    joint_rotation = np.zeros((len(source), len(JOINT_NAMES), 4), dtype=np.float64)
    joint_rotation[..., 0] = 1.0
    name_to_index = {name: index for index, name in enumerate(JOINT_NAMES)}

    for frame in range(len(source)):
        global_rotation = np.zeros((len(JOINT_NAMES), 4), dtype=np.float64)
        for joint_index, joint_name in enumerate(JOINT_NAMES):
            parent_index = int(PARENTS[joint_index])
            parent_global = root_rotation[frame] if parent_index < 0 else global_rotation[parent_index]
            child_name = ROTATION_CHILD.get(joint_name)
            if child_name is None:
                local = np.array([1.0, 0.0, 0.0, 0.0])
            else:
                child_index = name_to_index[child_name]
                direction_global = avatar_positions[frame, child_index] - avatar_positions[frame, joint_index]
                direction_parent = quat_rotate(quat_conjugate(parent_global), direction_global)
                local = quat_from_two_vectors(REST_DIRECTIONS[joint_name], direction_parent)
            joint_rotation[frame, joint_index] = local
            global_rotation[joint_index] = quat_normalize(quat_multiply(parent_global, local))

    for joint_index in range(len(JOINT_NAMES)):
        joint_rotation[:, joint_index] = enforce_quaternion_sign_continuity(joint_rotation[:, joint_index])
    norms = np.linalg.norm(joint_rotation, axis=2)
    root_delta = np.abs(np.sum(root_rotation[1:] * root_rotation[:-1], axis=1))
    root_angle_deg = np.degrees(2.0 * np.arccos(np.clip(root_delta, -1.0, 1.0)))
    return RetargetResult(
        root_translation=np.zeros((len(source), 3), dtype=np.float32),
        root_rotation=root_rotation.astype(np.float32),
        joint_rotations=joint_rotation.astype(np.float32),
        body_basis=bases.astype(np.float32),
        stats={
            "solver": "hierarchical shortest-arc swing retarget; twist is unobservable from XYZ joints",
            "quaternion_order": "wxyz",
            "root_basis": "hip axis + shoulder axis + spine axis with previous-frame fallback",
            "root_unreliable_frames": int(np.sum(reliability == 0.0)),
            "root_max_frame_angle_deg": float(np.max(root_angle_deg)) if root_angle_deg.size else 0.0,
            "joint_quaternion_norm_max_error": float(np.max(np.abs(norms - 1.0))),
            "sign_continuity_applied": True,
            "root_translation_note": "zero because Stage2A input is pelvis-origin and has no world trajectory",
        },
    )
