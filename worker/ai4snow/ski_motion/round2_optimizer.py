"""Two-stage Natural Ski Motion optimizer for Stage5 Round2."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from adaptive_prior import activity_score, smoothness_weight
from board_kinematics import board_binding_positions, initialize_board, virtual_boots_torch
from body_dynamics import approximate_com_torch, motion_features_torch
from camera_model import project_weak_perspective
from constraints import JOINT_OBSERVATION_WEIGHTS, rotation_distance
from joint_limits import bend_loss, limit_loss
from root_motion import initialize_root_and_camera
from skeleton import apply_delta, avatar_to_h36m, forward_kinematics, make_rest_offsets, quat_to_matrix


ROUND2_WEIGHTS = {
    "obs_reprojection": 60.0,
    "initial_motion": 4.0,
    "joint_limits": 4.0,
    "board_binding": 80.0,
    "root_motion": 30.0,
    "camera_regularization": 20.0,
    "adaptive_temporal": 260.0,
    "whole_body_coordination": 12.0,
    "com_continuity": 15.0,
}


@dataclass(frozen=True)
class NaturalMotionResult:
    positions_h36m: np.ndarray
    relative_positions_h36m: np.ndarray
    root_translation: np.ndarray
    root_rotation: np.ndarray
    local_rotations: np.ndarray
    board_translation: np.ndarray
    board_rotation: np.ndarray
    board_matrices: np.ndarray
    binding_positions: np.ndarray
    virtual_boot_positions: np.ndarray
    com_position: np.ndarray
    camera_scale: np.ndarray
    camera_translation: np.ndarray
    camera_rotvec: np.ndarray
    round1_camera_scale_proxy: np.ndarray
    round1_camera_translation_proxy: np.ndarray
    projected_2d: np.ndarray
    round1_positions_h36m: np.ndarray
    root_initialization: np.ndarray
    activity: np.ndarray
    smoothness_weight: np.ndarray
    binding_local: np.ndarray
    loss_curve: list[dict[str, float | int | str]]
    initial_losses: dict[str, float]
    stage_a_losses: dict[str, float]
    final_losses: dict[str, float]
    stage_a_iterations: int
    stage_b_iterations: int
    stage_a_seconds: float
    stage_b_seconds: float
    device: str


def _weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    expanded = weights
    while expanded.ndim < values.ndim:
        expanded = expanded.unsqueeze(-1)
    return torch.sum(values * expanded) / (torch.sum(expanded) * np.prod(values.shape[1:]) / np.prod(expanded.shape[1:])).clamp_min(1e-8)


def _loss_values(losses: dict[str, torch.Tensor], weights: dict[str, float]) -> tuple[torch.Tensor, dict[str, float]]:
    weighted = {name: losses[name] * weights[name] for name in weights}
    total = sum(weighted.values())
    result = {name: float(losses[name].detach().cpu()) for name in weights}
    result.update({f"weighted_{name}": float(value.detach().cpu()) for name, value in weighted.items()})
    result["total_weighted"] = float(total.detach().cpu())
    return total, result


def optimize_natural_motion(
    *,
    round1_root_np: np.ndarray,
    round1_local_np: np.ndarray,
    bone_names: np.ndarray,
    bone_lengths: np.ndarray,
    observed_np: np.ndarray,
    confidence_np: np.ndarray,
    stage_a_iterations: int = 180,
    stage_b_iterations: int = 320,
    stage_a_lr: float = 0.02,
    stage_b_lr: float = 0.012,
    camera_control_count: int = 4,
    camera_rotvec_np: np.ndarray | None = None,
    device_name: str = "cpu",
    weights: dict[str, float] | None = None,
) -> NaturalMotionResult:
    device = torch.device(device_name)
    dtype = torch.float32
    weights = dict(ROUND2_WEIGHTS if weights is None else weights)
    initial_root = torch.as_tensor(round1_root_np, dtype=dtype, device=device)
    initial_local = torch.as_tensor(round1_local_np, dtype=dtype, device=device)
    observed = torch.as_tensor(observed_np, dtype=dtype, device=device)
    confidence = torch.as_tensor(confidence_np, dtype=dtype, device=device)
    offsets = make_rest_offsets(bone_names, bone_lengths, dtype=dtype, device=device)
    with torch.no_grad():
        initial_avatar, _ = forward_kinematics(initial_root, initial_local, offsets)
        initial_relative = avatar_to_h36m(initial_avatar)
    initial_relative_np = initial_relative.cpu().numpy()
    root_camera = initialize_root_and_camera(
        initial_relative_np, observed_np, confidence_np, camera_control_count=camera_control_count,
        camera_rotvec_override=camera_rotvec_np,
    )
    root_initial = torch.as_tensor(root_camera.root_translation, dtype=dtype, device=device)
    base_world = initial_relative + root_initial[:, None]
    board_initial_np = initialize_board(base_world.cpu().numpy())
    board_initial_translation = torch.as_tensor(board_initial_np.translation, dtype=dtype, device=device)
    board_initial_rotation = torch.as_tensor(board_initial_np.rotation, dtype=dtype, device=device)
    binding_local = torch.as_tensor(board_initial_np.binding_positions, dtype=dtype, device=device)
    basis = torch.as_tensor(root_camera.control_basis, dtype=dtype, device=device)
    log_scale_controls_initial = torch.as_tensor(root_camera.log_scale_controls, dtype=dtype, device=device)
    translation_controls_initial = torch.as_tensor(root_camera.translation_controls, dtype=dtype, device=device)
    camera_rotvec_initial = torch.as_tensor(root_camera.camera_rotvec, dtype=dtype, device=device)

    activity_np = activity_score(round1_local_np, round1_root_np, root_camera.root_translation, board_initial_np.rotation)
    smooth_np = smoothness_weight(activity_np)
    smooth = torch.as_tensor(smooth_np, dtype=dtype, device=device)
    # Data-dependent guards preserve the analytic camera/root decomposition
    # while still preventing optimizer excursions far beyond its initialization.
    root_bounds = torch.maximum(torch.amax(torch.abs(root_initial), dim=0) * 1.30 + 0.05,
                                torch.as_tensor([0.30, 0.20, 0.25], dtype=dtype, device=device))

    delta_root = torch.nn.Parameter(torch.zeros((len(observed_np), 3), dtype=dtype, device=device))
    delta_local = torch.nn.Parameter(torch.zeros((len(observed_np), len(round1_local_np[0]), 3), dtype=dtype, device=device))
    root_translation = torch.nn.Parameter(root_initial.clone())
    board_translation = torch.nn.Parameter(board_initial_translation.clone())
    board_delta = torch.nn.Parameter(torch.zeros((len(observed_np), 3), dtype=dtype, device=device))
    log_scale_controls = torch.nn.Parameter(log_scale_controls_initial.clone())
    translation_controls = torch.nn.Parameter(translation_controls_initial.clone())
    camera_rotvec = torch.nn.Parameter(camera_rotvec_initial.clone())

    with torch.no_grad():
        base_board_matrices = quat_to_matrix(board_initial_rotation)
        base_features = motion_features_torch(base_world, base_board_matrices)
        base_com = approximate_com_torch(base_world)

    def evaluate() -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        root_rotation = apply_delta(initial_root, delta_root)
        local_rotation = apply_delta(initial_local, delta_local)
        avatar_positions, _global = forward_kinematics(root_rotation, local_rotation, offsets, root_translation)
        positions = avatar_to_h36m(avatar_positions)
        relative_positions = positions - root_translation[:, None]
        camera_log_scale = basis @ log_scale_controls
        camera_translation = basis @ translation_controls
        projected = project_weak_perspective(positions, camera_log_scale, camera_translation, camera_rotvec)
        predicted_bindings, board_rotation, board_matrices = board_binding_positions(
            board_initial_rotation, board_delta, board_translation, binding_local
        )
        boots = virtual_boots_torch(positions, board_initial_np.virtual_boot_offset)
        com = approximate_com_torch(positions)
        features = motion_features_torch(positions, board_matrices)

        joint_weight = JOINT_OBSERVATION_WEIGHTS.to(device=device, dtype=dtype)
        obs_weight = confidence.square() * joint_weight[None]
        obs_distance = torch.sqrt(torch.sum((projected - observed).square(), dim=-1) + 1e-6)
        obs_loss = torch.sum(obs_weight * obs_distance) / obs_weight.sum().clamp_min(1e-8)

        initial_motion = torch.mean(rotation_distance(root_rotation, initial_root)) + torch.mean(
            rotation_distance(local_rotation, initial_local)
        ) + 0.35 * torch.mean((relative_positions - initial_relative).square())
        human_limits = limit_loss(local_rotation) + 0.5 * bend_loss(positions)

        stance = max(board_initial_np.stance_distance, 1e-5)
        binding_error = torch.mean((predicted_bindings - boots).square()) / (stance * stance)
        board_translation_acc = board_translation[2:] - 2 * board_translation[1:-1] + board_translation[:-2]
        board_matrix_acc = board_matrices[2:] - 2 * board_matrices[1:-1] + board_matrices[:-2]
        board_temporal = _weighted_mean(board_translation_acc.square(), smooth[1:-1]) + _weighted_mean(
            board_matrix_acc.square(), smooth[1:-1]
        )
        board_binding = binding_error + 0.30 * board_temporal

        root_acc = root_translation[2:] - 2 * root_translation[1:-1] + root_translation[:-2]
        root_prior = torch.mean((root_translation - root_initial).square())
        root_center = torch.mean(root_translation, dim=0)
        root_motion = root_prior + 12.0 * _weighted_mean(root_acc.square(), smooth[1:-1]) + 0.1 * torch.mean(root_center.square())

        camera_scale = torch.exp(camera_log_scale)
        camera_control_prior = torch.mean((log_scale_controls - log_scale_controls_initial).square()) + torch.mean(
            (translation_controls - translation_controls_initial).square()
        ) + 0.25 * torch.mean((camera_rotvec - camera_rotvec_initial).square())
        camera_velocity = torch.mean((camera_translation[1:] - camera_translation[:-1]).square()) + torch.mean(
            (camera_scale[1:] - camera_scale[:-1]).square()
        )
        camera_acc = torch.mean((camera_translation[2:] - 2 * camera_translation[1:-1] + camera_translation[:-2]).square()) + torch.mean(
            (camera_scale[2:] - 2 * camera_scale[1:-1] + camera_scale[:-2]).square()
        )
        camera_regularization = camera_control_prior + 20.0 * camera_velocity + 80.0 * camera_acc

        matrices = torch.cat((quat_to_matrix(root_rotation)[:, None], quat_to_matrix(local_rotation)), dim=1)
        rotation_acc = matrices[2:] - 2 * matrices[1:-1] + matrices[:-2]
        relative_acc = relative_positions[2:] - 2 * relative_positions[1:-1] + relative_positions[:-2]
        adaptive_temporal = _weighted_mean(rotation_acc.square(), smooth[1:-1]) + 0.25 * _weighted_mean(
            relative_acc.square(), smooth[1:-1]
        )

        protected_names = ("left_knee_flexion", "right_knee_flexion", "left_hip_flexion", "right_hip_flexion",
                           "pelvis_height", "torso_lean", "shoulder_tilt", "hip_axis_tilt", "board_tilt")
        feature_loss = torch.zeros((), dtype=dtype, device=device)
        derivative_loss = torch.zeros((), dtype=dtype, device=device)
        continuity_loss = torch.zeros((), dtype=dtype, device=device)
        for name in protected_names:
            current = features[name]
            baseline = base_features[name]
            scale = torch.std(baseline).clamp_min(0.05)
            feature_loss = feature_loss + torch.mean(((current - baseline) / scale).square())
            derivative_loss = derivative_loss + torch.mean(((torch.diff(current) - torch.diff(baseline)) / scale).square())
            second = current[2:] - 2 * current[1:-1] + current[:-2]
            continuity_loss = continuity_loss + _weighted_mean((second / scale).square(), smooth[1:-1])
        whole_body_coordination = (0.45 * feature_loss + 0.35 * derivative_loss + 0.20 * continuity_loss) / len(protected_names)

        com_relative = com - positions[:, 0]
        base_com_relative = base_com - base_world[:, 0]
        com_acc = com[2:] - 2 * com[1:-1] + com[:-2]
        com_continuity = torch.mean((com_relative - base_com_relative).square()) + 8.0 * _weighted_mean(
            com_acc.square(), smooth[1:-1]
        )
        losses = {
            "obs_reprojection": obs_loss,
            "initial_motion": initial_motion,
            "joint_limits": human_limits,
            "board_binding": board_binding,
            "root_motion": root_motion,
            "camera_regularization": camera_regularization,
            "adaptive_temporal": adaptive_temporal,
            "whole_body_coordination": whole_body_coordination,
            "com_continuity": com_continuity,
        }
        total, _values = _loss_values(losses, weights)
        state = {
            "positions": positions, "relative_positions": relative_positions, "root_rotation": root_rotation,
            "local_rotation": local_rotation, "projected": projected, "board_translation": board_translation,
            "board_rotation": board_rotation, "board_matrices": board_matrices, "bindings": predicted_bindings,
            "boots": boots, "com": com, "camera_scale": camera_scale, "camera_translation": camera_translation,
        }
        return total, losses, state

    def run_stage(name: str, parameters: list[torch.nn.Parameter], iterations: int, learning_rate: float,
                  curve: list[dict[str, float | int | str]]) -> tuple[int, float, dict[str, float]]:
        optimizer = torch.optim.Adam(parameters, lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.55, patience=35, min_lr=2e-4)
        with torch.no_grad():
            starting_total, _starting_losses, _starting_state = evaluate()
        best = float(starting_total.detach().cpu())
        best_state = [parameter.detach().clone() for parameter in parameters]
        started = time.perf_counter()
        completed = 0
        for iteration in range(1, iterations + 1):
            optimizer.zero_grad(set_to_none=True)
            total, losses, _state = evaluate()
            if not torch.isfinite(total):
                raise RuntimeError(f"non-finite {name} loss at iteration {iteration}")
            total.backward()
            torch.nn.utils.clip_grad_norm_(parameters, max_norm=5.0)
            optimizer.step()
            with torch.no_grad():
                root_translation.copy_(torch.maximum(torch.minimum(root_translation, root_bounds), -root_bounds))
            value = float(total.detach().cpu())
            scheduler.step(value)
            completed = iteration
            if value < best:
                best = value
                best_state = [parameter.detach().clone() for parameter in parameters]
            if iteration == 1 or iteration % 10 == 0 or iteration == iterations:
                _, values = _loss_values(losses, weights)
                curve.append({"stage": name, "iteration": iteration, "learning_rate": float(optimizer.param_groups[0]["lr"]), **values})
        for parameter, saved in zip(parameters, best_state, strict=True):
            parameter.data.copy_(saved)
        elapsed = time.perf_counter() - started
        with torch.no_grad():
            _total, losses, _state = evaluate()
            _, values = _loss_values(losses, weights)
        return completed, elapsed, values

    curve: list[dict[str, float | int | str]] = []
    with torch.no_grad():
        _initial_total, initial_loss_tensors, _initial_state = evaluate()
        _, initial_values = _loss_values(initial_loss_tensors, weights)
    curve.append({"stage": "initial", "iteration": 0, **initial_values})
    stage_a_parameters = [delta_root, root_translation, board_translation, board_delta,
                          log_scale_controls, translation_controls, camera_rotvec]
    stage_a_completed, stage_a_seconds, stage_a_values = run_stage(
        "A_root_board_camera", stage_a_parameters, stage_a_iterations, stage_a_lr, curve
    )
    stage_b_parameters = stage_a_parameters + [delta_local]
    stage_b_completed, stage_b_seconds, final_values = run_stage(
        "B_joint", stage_b_parameters, stage_b_iterations, stage_b_lr, curve
    )
    with torch.no_grad():
        _total, _losses, state = evaluate()
    return NaturalMotionResult(
        positions_h36m=state["positions"].cpu().numpy(),
        relative_positions_h36m=state["relative_positions"].cpu().numpy(),
        root_translation=root_translation.detach().cpu().numpy(), root_rotation=state["root_rotation"].cpu().numpy(),
        local_rotations=state["local_rotation"].cpu().numpy(), board_translation=state["board_translation"].detach().cpu().numpy(),
        board_rotation=state["board_rotation"].cpu().numpy(), board_matrices=state["board_matrices"].cpu().numpy(),
        binding_positions=state["bindings"].cpu().numpy(), virtual_boot_positions=state["boots"].cpu().numpy(),
        com_position=state["com"].cpu().numpy(), camera_scale=state["camera_scale"].cpu().numpy(),
        camera_translation=state["camera_translation"].cpu().numpy(), camera_rotvec=camera_rotvec.detach().cpu().numpy(),
        round1_camera_scale_proxy=root_camera.per_frame_scale, round1_camera_translation_proxy=root_camera.per_frame_translation,
        projected_2d=state["projected"].cpu().numpy(), round1_positions_h36m=initial_relative_np,
        root_initialization=root_camera.root_translation, activity=activity_np, smoothness_weight=smooth_np,
        binding_local=board_initial_np.binding_positions, loss_curve=curve, initial_losses=initial_values,
        stage_a_losses=stage_a_values, final_losses=final_values, stage_a_iterations=stage_a_completed,
        stage_b_iterations=stage_b_completed, stage_a_seconds=stage_a_seconds, stage_b_seconds=stage_b_seconds,
        device=str(device),
    )
