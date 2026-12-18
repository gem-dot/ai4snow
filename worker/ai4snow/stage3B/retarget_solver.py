"""Fixed-skeleton XYZ-to-parent-relative-quaternion retargeting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from skeleton_definition import (
    JOINT_NAMES,
    PARENT_INDEX,
    PRIMARY_CHILD,
    CanonicalSkeleton,
)


QUATERNION_CONVENTION = "wxyz; Hamilton product; local parent-relative"


def quat_normalize(q: np.ndarray) -> np.ndarray:
    values = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(values, axis=-1, keepdims=True)
    identity = np.zeros_like(values)
    identity[..., 0] = 1.0
    return np.where(norm > 1e-12, values / np.maximum(norm, 1e-12), identity)


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    result = np.asarray(q, dtype=np.float64).copy()
    result[..., 1:] *= -1.0
    return result


def quat_multiply(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Hamilton product; rotation(first * second) = first after second."""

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


def quat_rotate(q: np.ndarray, vector: np.ndarray) -> np.ndarray:
    rotation = quat_normalize(q)
    xyz = np.asarray(vector, dtype=np.float64)
    qvec = rotation[..., 1:]
    uv = np.cross(qvec, xyz)
    uuv = np.cross(qvec, uv)
    return xyz + 2.0 * (rotation[..., :1] * uv + uuv)


def quat_from_two_vectors(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    first = np.asarray(source, dtype=np.float64)
    second = np.asarray(target, dtype=np.float64)
    first = first / max(float(np.linalg.norm(first)), 1e-12)
    second = second / max(float(np.linalg.norm(second)), 1e-12)
    dot = float(np.clip(np.dot(first, second), -1.0, 1.0))
    if dot > 1.0 - 1e-10:
        return np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    if dot < -1.0 + 1e-8:
        basis = np.asarray([1.0, 0.0, 0.0])
        if abs(first[0]) > 0.8:
            basis = np.asarray([0.0, 1.0, 0.0])
        axis = np.cross(first, basis)
        axis /= max(float(np.linalg.norm(axis)), 1e-12)
        return np.asarray([0.0, *axis], dtype=np.float64)
    cross = np.cross(first, second)
    return quat_normalize(np.asarray([1.0 + dot, *cross], dtype=np.float64))


def ensure_quaternion_continuity(quaternions: np.ndarray) -> np.ndarray:
    result = quat_normalize(quaternions).copy()
    for frame in range(1, len(result)):
        if float(np.dot(result[frame - 1], result[frame])) < 0.0:
            result[frame] *= -1.0
    return result


def matrix_to_quaternion(matrix: np.ndarray) -> np.ndarray:
    """Convert a right-handed 3x3 rotation matrix to a wxyz quaternion."""

    m = np.asarray(matrix, dtype=np.float64)
    trace = float(np.trace(m))
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        q = np.asarray(
            [0.25 * scale, (m[2, 1] - m[1, 2]) / scale,
             (m[0, 2] - m[2, 0]) / scale, (m[1, 0] - m[0, 1]) / scale]
        )
    else:
        index = int(np.argmax(np.diag(m)))
        if index == 0:
            scale = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
            q = np.asarray([(m[2, 1] - m[1, 2]) / scale, 0.25 * scale,
                            (m[0, 1] + m[1, 0]) / scale, (m[0, 2] + m[2, 0]) / scale])
        elif index == 1:
            scale = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
            q = np.asarray([(m[0, 2] - m[2, 0]) / scale, (m[0, 1] + m[1, 0]) / scale,
                            0.25 * scale, (m[1, 2] + m[2, 1]) / scale])
        else:
            scale = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
            q = np.asarray([(m[1, 0] - m[0, 1]) / scale, (m[0, 2] + m[2, 0]) / scale,
                            (m[1, 2] + m[2, 1]) / scale, 0.25 * scale])
    return quat_normalize(q)


@dataclass(slots=True)
class RetargetResult:
    root_rotation: np.ndarray
    local_rotations: dict[str, np.ndarray]
    retargeted_joints: np.ndarray

    def validate(self) -> None:
        frames = len(self.root_rotation)
        if self.root_rotation.shape != (frames, 4) or self.retargeted_joints.shape != (frames, 17, 3):
            raise ValueError("retarget output has invalid shape")
        for name in JOINT_NAMES:
            if self.local_rotations[name].shape != (frames, 4):
                raise ValueError(f"invalid rotation shape for {name}")
        all_q = np.concatenate(
            [self.root_rotation[:, None], np.stack(list(self.local_rotations.values()), axis=1)],
            axis=1,
        )
        if not np.isfinite(all_q).all() or np.max(np.abs(np.linalg.norm(all_q, axis=-1) - 1.0)) > 1e-5:
            raise ValueError("retarget quaternions are not finite unit quaternions")


def retarget_motion(
    clean_joints: np.ndarray,
    root_translation: np.ndarray,
    root_rotation: np.ndarray,
    skeleton: CanonicalSkeleton,
) -> RetargetResult:
    """Fit swing rotations to bone directions, then make them parent-relative."""

    target = np.asarray(clean_joints, dtype=np.float64)
    translation = np.asarray(root_translation, dtype=np.float64)
    root_q = ensure_quaternion_continuity(root_rotation)
    frames = len(target)
    if target.shape != (frames, 17, 3) or translation.shape != (frames, 3):
        raise ValueError("invalid retarget inputs")

    local = np.zeros((frames, 17, 4), dtype=np.float64)
    local[..., 0] = 1.0
    for frame in range(frames):
        global_rotation = np.zeros((17, 4), dtype=np.float64)
        for joint in range(17):
            parent = int(PARENT_INDEX[joint])
            parent_global = root_q[frame] if parent < 0 else global_rotation[parent]
            primary = PRIMARY_CHILD.get(joint)
            if primary is None:
                desired_global = parent_global
            else:
                rest_vector = skeleton.rest_offsets[primary]
                expected = quat_rotate(parent_global, rest_vector)
                observed = target[frame, primary] - target[frame, joint]
                if np.linalg.norm(observed) <= 1e-10:
                    desired_global = parent_global
                else:
                    delta = quat_from_two_vectors(expected, observed)
                    desired_global = quat_multiply(delta, parent_global)
            desired_global = quat_normalize(desired_global)
            local[frame, joint] = quat_multiply(quat_conjugate(parent_global), desired_global)
            global_rotation[joint] = desired_global

    for joint in range(17):
        local[:, joint] = ensure_quaternion_continuity(local[:, joint])

    reconstructed = forward_kinematics(translation, root_q, local, skeleton)
    rotations = {name: local[:, index].astype(np.float32) for index, name in enumerate(JOINT_NAMES)}
    result = RetargetResult(root_q.astype(np.float32), rotations, reconstructed.astype(np.float32))
    result.validate()
    return result


def forward_kinematics(
    root_translation: np.ndarray,
    root_rotation: np.ndarray,
    local_rotations: np.ndarray,
    skeleton: CanonicalSkeleton,
) -> np.ndarray:
    frames = len(root_translation)
    positions = np.zeros((frames, 17, 3), dtype=np.float64)
    for frame in range(frames):
        global_rotation = np.zeros((17, 4), dtype=np.float64)
        for joint in range(17):
            parent = int(PARENT_INDEX[joint])
            if parent < 0:
                positions[frame, joint] = root_translation[frame]
                parent_global = root_rotation[frame]
            else:
                parent_global = global_rotation[parent]
                positions[frame, joint] = (
                    positions[frame, parent]
                    + quat_rotate(parent_global, skeleton.rest_offsets[joint])
                )
            global_rotation[joint] = quat_normalize(
                quat_multiply(parent_global, local_rotations[frame, joint])
            )
    return positions

