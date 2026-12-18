"""Low-frequency camera / relative human-root decomposition for Round2."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

from camera_model import initialize_scale_translation, initialize_view_rotation


@dataclass(frozen=True)
class RootCameraInitialization:
    root_translation: np.ndarray
    camera_rotvec: np.ndarray
    per_frame_scale: np.ndarray
    per_frame_translation: np.ndarray
    control_basis: np.ndarray
    log_scale_controls: np.ndarray
    translation_controls: np.ndarray

    @property
    def camera_scale(self) -> np.ndarray:
        return np.exp(self.control_basis @ self.log_scale_controls)

    @property
    def camera_translation(self) -> np.ndarray:
        return self.control_basis @ self.translation_controls


def linear_control_basis(frame_count: int, control_count: int) -> np.ndarray:
    if control_count < 2 or frame_count < control_count:
        raise ValueError("control_count must be in [2, frame_count]")
    frame_x = np.linspace(0.0, 1.0, frame_count)
    control_x = np.linspace(0.0, 1.0, control_count)
    basis = np.zeros((frame_count, control_count), dtype=np.float32)
    for frame, value in enumerate(frame_x):
        right = int(np.searchsorted(control_x, value, side="right"))
        right = min(max(right, 1), control_count - 1)
        left = right - 1
        alpha = (value - control_x[left]) / max(control_x[right] - control_x[left], 1e-8)
        basis[frame, left] = 1.0 - alpha
        basis[frame, right] = alpha
    return basis


def fit_controls(basis: np.ndarray, values: np.ndarray, ridge: float = 1e-4) -> np.ndarray:
    matrix = basis.T @ basis + ridge * np.eye(basis.shape[1], dtype=np.float32)
    return np.linalg.solve(matrix, basis.T @ np.asarray(values, dtype=np.float32)).astype(np.float32)


def initialize_root_and_camera(
    joints: np.ndarray,
    observed: np.ndarray,
    confidence: np.ndarray,
    *,
    camera_control_count: int = 4,
    camera_rotvec_override: np.ndarray | None = None,
) -> RootCameraInitialization:
    """Move per-frame camera residuals into a zero-mean relative root trajectory."""

    source = np.asarray(joints, dtype=np.float32)
    camera_rotvec = (
        initialize_view_rotation(source, observed, confidence)
        if camera_rotvec_override is None
        else np.asarray(camera_rotvec_override, dtype=np.float32).reshape(3)
    )
    rotation = Rotation.from_rotvec(camera_rotvec).as_matrix().astype(np.float32)
    camera_points = source @ rotation.T
    scale, translation = initialize_scale_translation(camera_points, observed, confidence)
    basis = linear_control_basis(len(source), camera_control_count)
    log_scale_controls = fit_controls(basis, np.log(np.maximum(scale, 1e-5)))
    translation_controls = fit_controls(basis, translation)
    slow_scale = np.exp(basis @ log_scale_controls)
    slow_translation = basis @ translation_controls

    image_residual = (translation - slow_translation) / np.maximum(slow_scale[:, None], 1e-5)
    camera_residual = np.concatenate((image_residual, np.zeros((len(source), 1), dtype=np.float32)), axis=1)
    root = camera_residual @ rotation
    # Apparent-scale residual supplies a weak fore/aft cue along the camera axis.
    depth = -0.18 * (scale / np.maximum(slow_scale, 1e-5) - 1.0)
    root += depth[:, None] * rotation[2][None]
    window = min(9, len(root) if len(root) % 2 else len(root) - 1)
    if window >= 5:
        root = savgol_filter(root, window_length=window, polyorder=2, axis=0, mode="interp").astype(np.float32)
    root -= np.mean(root, axis=0, keepdims=True)
    # Guard the non-metric relative trajectory against a single camera-fit outlier.
    limit = np.maximum(np.percentile(np.abs(root), 95, axis=0), 0.04)
    root = np.clip(root, -1.5 * limit, 1.5 * limit).astype(np.float32)
    # Do not clamp this non-metric trajectory to a small fixed box.  The slow
    # camera deliberately leaves the faster image-plane traversal to the human
    # root; clipping it would hand that motion back to the camera and destroy
    # the analytic reprojection initialization.
    return RootCameraInitialization(
        root_translation=root,
        camera_rotvec=camera_rotvec,
        per_frame_scale=scale.astype(np.float32),
        per_frame_translation=translation.astype(np.float32),
        control_basis=basis,
        log_scale_controls=log_scale_controls,
        translation_controls=translation_controls,
    )
