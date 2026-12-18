"""PyTorch autograd segment optimizer for Stage5 Round1."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from camera_model import initialize_scale_translation, initialize_view_rotation, project_weak_perspective
from constraints import assemble_losses
from skeleton import apply_delta, avatar_to_h36m, forward_kinematics, make_rest_offsets


DEFAULT_WEIGHTS = {
    "obs_2d": 50.0,
    "init_motion": 3.0,
    "temporal": 1200.0,
    "joint_limits": 3.0,
    "board": 40.0,
    "orientation": 150.0,
    "camera": 0.5,
}


@dataclass(frozen=True)
class SolverResult:
    positions_h36m: np.ndarray
    root_rotation: np.ndarray
    local_rotations: np.ndarray
    projected_2d: np.ndarray
    initial_positions_h36m: np.ndarray
    initial_projected_2d: np.ndarray
    camera_scale: np.ndarray
    camera_translation: np.ndarray
    camera_rotvec: np.ndarray
    loss_curve: list[dict[str, float | int]]
    initial_losses: dict[str, float]
    final_losses: dict[str, float]
    iterations_completed: int
    optimization_seconds: float
    device: str


def _scalar_losses(losses: dict[str, torch.Tensor], weights: dict[str, float]) -> tuple[torch.Tensor, dict[str, float]]:
    total = sum(weights[name] * losses[name] for name in weights)
    values = {name: float(value.detach().cpu()) for name, value in losses.items()}
    values["total_weighted"] = float(total.detach().cpu())
    return total, values


def optimize_segment(
    *,
    initial_root_np: np.ndarray,
    initial_local_np: np.ndarray,
    bone_names: np.ndarray,
    bone_lengths: np.ndarray,
    observed_np: np.ndarray,
    confidence_np: np.ndarray,
    iterations: int = 450,
    learning_rate: float = 0.02,
    device_name: str = "cpu",
    weights: dict[str, float] | None = None,
) -> SolverResult:
    device = torch.device(device_name)
    dtype = torch.float32
    weights = dict(DEFAULT_WEIGHTS if weights is None else weights)
    initial_root = torch.as_tensor(initial_root_np, dtype=dtype, device=device)
    initial_local = torch.as_tensor(initial_local_np, dtype=dtype, device=device)
    observed = torch.as_tensor(observed_np, dtype=dtype, device=device)
    confidence = torch.as_tensor(confidence_np, dtype=dtype, device=device)
    offsets = make_rest_offsets(bone_names, bone_lengths, dtype=dtype, device=device)
    with torch.no_grad():
        avatar_positions, _ = forward_kinematics(initial_root, initial_local, offsets)
        initial_positions = avatar_to_h36m(avatar_positions)
    initial_positions_np = initial_positions.cpu().numpy()
    initial_camera_rotvec_np = initialize_view_rotation(initial_positions_np, observed_np, confidence_np)
    initial_camera_rotvec = torch.as_tensor(initial_camera_rotvec_np, dtype=dtype, device=device)
    with torch.no_grad():
        # Use the same quaternion implementation as the differentiable camera.
        from skeleton import quat_to_matrix, rotvec_to_quat
        camera_rotation = quat_to_matrix(rotvec_to_quat(initial_camera_rotvec))
        camera_initial_points = torch.matmul(initial_positions, camera_rotation.transpose(-1, -2)).cpu().numpy()
    initial_scale_np, initial_translation_np = initialize_scale_translation(camera_initial_points, observed_np, confidence_np)
    initial_log_scale = torch.as_tensor(np.log(initial_scale_np), dtype=dtype, device=device)
    initial_translation = torch.as_tensor(initial_translation_np, dtype=dtype, device=device)
    target_stance = torch.as_tensor(
        np.median(np.linalg.norm(initial_positions_np[:, 3] - initial_positions_np[:, 6], axis=-1)),
        dtype=dtype,
        device=device,
    )

    delta_root = torch.nn.Parameter(torch.zeros((len(observed_np), 3), dtype=dtype, device=device))
    delta_local = torch.nn.Parameter(torch.zeros((len(observed_np), len(initial_local_np[0]), 3), dtype=dtype, device=device))
    log_scale = torch.nn.Parameter(initial_log_scale.clone())
    translation = torch.nn.Parameter(initial_translation.clone())
    camera_rotvec = torch.nn.Parameter(initial_camera_rotvec.clone())
    parameters = [delta_root, delta_local, log_scale, translation, camera_rotvec]
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.55, patience=35, min_lr=2e-4)

    def evaluate() -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        root = apply_delta(initial_root, delta_root)
        local = apply_delta(initial_local, delta_local)
        avatar, _ = forward_kinematics(root, local, offsets)
        positions = avatar_to_h36m(avatar)
        projected = project_weak_perspective(positions, log_scale, translation, camera_rotvec)
        losses = assemble_losses(
            projected=projected, observed=observed, confidence=confidence,
            positions_h36m=positions, root_rotation=root, local_rotations=local,
            initial_root=initial_root, initial_local=initial_local, initial_positions=initial_positions,
            target_stance=target_stance, log_scale=log_scale, initial_log_scale=initial_log_scale,
            translation=translation, initial_translation=initial_translation, camera_rotvec=camera_rotvec,
            initial_camera_rotvec=initial_camera_rotvec,
        )
        total, _ = _scalar_losses(losses, weights)
        return total, losses, root, local, positions, projected

    with torch.no_grad():
        total, losses, _root, _local, _positions, initial_projected = evaluate()
        _, initial_values = _scalar_losses(losses, weights)
    best_total = float(total.detach().cpu())
    best_state = [parameter.detach().clone() for parameter in parameters]
    curve: list[dict[str, float | int]] = [{"iteration": 0, **initial_values}]
    stale = 0
    started = time.perf_counter()
    completed = 0
    for iteration in range(1, iterations + 1):
        optimizer.zero_grad(set_to_none=True)
        total, losses, _root, _local, _positions, _projected = evaluate()
        if not torch.isfinite(total):
            raise RuntimeError(f"non-finite solver loss at iteration {iteration}")
        total.backward()
        torch.nn.utils.clip_grad_norm_(parameters, max_norm=5.0)
        optimizer.step()
        value = float(total.detach().cpu())
        scheduler.step(value)
        completed = iteration
        if value < best_total - 1e-7:
            best_total = value
            best_state = [parameter.detach().clone() for parameter in parameters]
            stale = 0
        else:
            stale += 1
        if iteration == 1 or iteration % 10 == 0 or iteration == iterations:
            _, values = _scalar_losses(losses, weights)
            curve.append({"iteration": iteration, "learning_rate": float(optimizer.param_groups[0]["lr"]), **values})
        if stale >= 90 and optimizer.param_groups[0]["lr"] <= 6e-4:
            break
    optimization_seconds = time.perf_counter() - started
    with torch.no_grad():
        for parameter, saved in zip(parameters, best_state, strict=True):
            parameter.copy_(saved)
        _total, final_loss_tensors, root, local, positions, projected = evaluate()
        _, final_values = _scalar_losses(final_loss_tensors, weights)
    return SolverResult(
        positions_h36m=positions.cpu().numpy(), root_rotation=root.cpu().numpy(), local_rotations=local.cpu().numpy(),
        projected_2d=projected.cpu().numpy(), initial_positions_h36m=initial_positions_np,
        initial_projected_2d=initial_projected.cpu().numpy(), camera_scale=np.exp(log_scale.detach().cpu().numpy()),
        camera_translation=translation.detach().cpu().numpy(), camera_rotvec=camera_rotvec.detach().cpu().numpy(),
        loss_curve=curve, initial_losses=initial_values, final_losses=final_values,
        iterations_completed=completed, optimization_seconds=optimization_seconds, device=str(device),
    )
